"""The settings history of a method: one frozen entry per version, and a check that the last one is current."""

from __future__ import annotations

import dataclasses
import enum
import functools
import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from tabarena.method import MethodEntry, MethodSettings, register_method
from tabarena.method.history import (
    COMPUTATION,
    FOLDER,
    HISTORY_FILE,
    OPERATIONAL,
    _config_list,
    _plain,
    current_version,
    derived_from,
    freeze,
    frozen,
    history_file,
    lineage,
    lineage_cycle,
    main,
    method_version,
    read_history,
    registry_methods,
    registry_name,
    run_name,
    stale,
    unbuilt,
)
from tabarena.pipeline import DEFAULT_PIPELINE, Holdout, Pipeline, StratifiedSubsample
from tabarena.run import read_record, run_item
from tests.tabarena.run.helpers import ToySystem, register_toy, toy_env, toy_item, toy_task


def _register(configs=({"folds": 3},), **changes) -> None:
    """Register ``VersionedToy``: the toy system with other settings."""

    class VersionedToy(ToySystem):
        settings: ClassVar = dataclasses.replace(ToySystem.settings, name="VersionedToy", **changes)

    register_method(MethodEntry(name="VersionedToy", cls=VersionedToy, configs=configs), replace=True)


def test_a_change_to_the_settings_of_a_method_is_a_version_that_has_to_be_frozen(tmp_path):
    _register()
    assert stale("VersionedToy", tmp_path).startswith("VersionedToy has no settings history")
    first = freeze("VersionedToy", today="2026-12-08", folder=tmp_path)
    assert (first.version, first.frozen_on, first.note) == ("1", "2026-12-08", "")
    assert first.frozen["default_config"] == {"folds": 3} and first.frozen["kind"] == "system"
    assert stale("VersionedToy", tmp_path) is None
    assert freeze("VersionedToy", folder=tmp_path) is None  # nothing changed: no new version

    sampled = ToySystem.settings.pipeline.replace(sampler=StratifiedSubsample(max_rows=5_000), validation=Holdout(0.2))
    _register(pipeline=sampled, fit_metric="rmse")
    why = stale("VersionedToy", tmp_path)
    assert "pipeline.sampler.id, pipeline.sampler.params.max_rows" in why and "settings.fit_metric" in why
    assert "changed since version 1" in why and "freeze VersionedToy" in why
    second = freeze("VersionedToy", note="subsamples to 5,000 rows", folder=tmp_path)
    assert (second.version, second.note) == ("2", "subsamples to 5,000 rows")
    assert stale("VersionedToy", tmp_path) is None and current_version("VersionedToy", tmp_path) == "2"

    # the history keeps what the first version was, and its pipeline can be built again
    old, new = read_history("VersionedToy", tmp_path)
    assert old == first and new == second
    assert Pipeline.from_refs(old.pipeline) == ToySystem.settings.pipeline
    assert Pipeline.from_refs(new.pipeline) == sampled
    _register()
    with pytest.raises(ValueError, match="has a version '2' already"):
        freeze("VersionedToy", version="2", folder=tmp_path)


def test_a_change_to_one_feature_step_or_to_the_config_list_is_named_where_it_is(tmp_path):
    _register()
    freeze("VersionedToy", folder=tmp_path)
    assert frozen("VersionedToy")["configs"]["count"] == 1
    _register(configs=({"folds": 3}, {"folds": 5}))  # the default is the same: the search space grew
    assert "configs.count, configs.sha256 changed since version 1" in stale("VersionedToy", tmp_path)
    _register(configs=({"folds": 3},))

    name, text = DEFAULT_PIPELINE.features.steps[1]
    wider = DEFAULT_PIPELINE.features.swap(name, dataclasses.replace(text, n_components=64))
    _register(pipeline=ToySystem.settings.pipeline.replace(features=wider))
    first = freeze("VersionedToy", folder=tmp_path, note="the pipeline of the models")
    _register(pipeline=ToySystem.settings.pipeline.replace(features=DEFAULT_PIPELINE.features))
    why = stale("VersionedToy", tmp_path)
    assert f"pipeline.features.params.steps[1][1].params.n_components changed since version {first.version}" in why
    _register()


def test_a_change_in_the_code_of_a_method_is_a_version_someone_freezes_with_a_note(tmp_path):
    _register()
    freeze("VersionedToy", folder=tmp_path)
    with pytest.raises(ValueError, match="needs a note"):
        freeze("VersionedToy", folder=tmp_path, code_change=True)
    fixed = freeze("VersionedToy", folder=tmp_path, code_change=True, note="wrapper: categories keep their order")
    assert (fixed.version, fixed.frozen) == ("2", read_history("VersionedToy", tmp_path)[0].frozen)
    assert stale("VersionedToy", tmp_path) is None and current_version("VersionedToy", tmp_path) == "2"
    assert set(fixed.environment) >= {"numpy"}  # where to look when settings read from a package differ

    # a version someone named does not take the number of the next one
    named = freeze("VersionedToy", folder=tmp_path, code_change=True, note="pin", version="4")
    after = freeze("VersionedToy", folder=tmp_path, code_change=True, note="pin again")
    assert (named.version, after.version) == ("4", "5")
    with pytest.raises(ValueError, match="cannot name a version"):
        freeze("VersionedToy", folder=tmp_path, code_change=True, note="a file name", version="../5")


def test_a_method_made_from_another_states_where_it_comes_from(tmp_path, capsys):
    """A new class under a new name keeps both methods; its history names the old one and the version it had."""
    _register()
    freeze("VersionedToy", folder=tmp_path)
    freeze("VersionedToy", folder=tmp_path, code_change=True, note="the pin")

    class SampledToy(ToySystem):
        sampled = ToySystem.settings.pipeline.replace(sampler=StratifiedSubsample(max_rows=5_000))
        settings: ClassVar = dataclasses.replace(ToySystem.settings, name="SampledToy", pipeline=sampled)

    class LaterToy(SampledToy):
        settings: ClassVar = dataclasses.replace(SampledToy.settings, name="LaterToy", fit_metric="rmse")

    register_method(MethodEntry(name="SampledToy", cls=SampledToy, configs=({"folds": 3},)), replace=True)
    register_method(MethodEntry(name="LaterToy", cls=LaterToy, configs=({"folds": 3},)), replace=True)
    assert derived_from("VersionedToy", tmp_path) is None and lineage("VersionedToy", tmp_path) == []
    with pytest.raises(ValueError, match="name another method that has a history"):
        freeze("SampledToy", folder=tmp_path, derived_from="LaterToy")
    with pytest.raises(ValueError, match="name another method that has a history"):
        freeze("SampledToy", folder=tmp_path, derived_from="SampledToy")
    first = freeze("SampledToy", folder=tmp_path, derived_from="VersionedToy", note="subsamples to 5,000 rows")
    assert first.version == "1"
    assert dataclasses.astuple(derived_from("SampledToy", tmp_path)) == ("VersionedToy", "2")
    with pytest.raises(ValueError, match="stated with its first version"):
        freeze("SampledToy", folder=tmp_path, derived_from="VersionedToy", code_change=True, note="late")
    # a later version keeps the origin, and the old method goes on with versions of its own
    freeze("SampledToy", folder=tmp_path, code_change=True, note="the pin")
    freeze("VersionedToy", folder=tmp_path, code_change=True, note="another pin")
    assert dataclasses.astuple(derived_from("SampledToy", tmp_path)) == ("VersionedToy", "2")
    assert stale("SampledToy", tmp_path) is None and stale("VersionedToy", tmp_path) is None

    there = ["--folder", str(tmp_path)]
    assert main(["freeze", "LaterToy", "--derived-from", "SampledToy", *there]) == 0
    assert "LaterToy: version 1 frozen" in (said := capsys.readouterr().out)
    assert "made from SampledToy at version 2" in said
    assert [dataclasses.astuple(o) for o in lineage("LaterToy", tmp_path)] == [
        ("SampledToy", "2"),
        ("VersionedToy", "2"),
    ]
    with pytest.raises(SystemExit):
        main(["freeze", "--derived-from", "SampledToy", *there])
    # a command that is refused for one of its methods writes the history of none of them
    kept = history_file("LaterToy", tmp_path).read_text()
    with pytest.raises(SystemExit):
        main(["freeze", "LaterToy", "SampledToy", "--before-release", "--code-change", "--note", "both", *there])
    assert "The history has 2 versions" in capsys.readouterr().err
    assert history_file("LaterToy", tmp_path).read_text() == kept
    # a method named twice is frozen once
    assert main(["freeze", "LaterToy", "LaterToy", "--code-change", "--note", "the pin", *there]) == 0
    assert [v.version for v in read_history("LaterToy", tmp_path)] == ["1", "2"]
    with pytest.raises(SystemExit):  # two methods are not made from one
        main(["freeze", "LaterToy", "LaterToy", "SampledToy", "--derived-from", "VersionedToy", *there])
    with pytest.raises(SystemExit):  # a name that builds no method ends the command, and nothing is written
        main(["freeze", "LaterToy", "NoSuchToy", "--code-change", "--note", "the pin", *there])
    assert "NoSuchToy builds no method: freeze takes" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # check does not send a name without a method to freeze
        main(["check", "NoSuchToy", *there])
    assert "NoSuchToy builds no method: check takes" in capsys.readouterr().err
    assert [v.version for v in read_history("LaterToy", tmp_path)] == ["1", "2"]
    # one method named twice is one method: it may state its origin and name its version
    register_method(MethodEntry(name="TwiceToy", cls=LaterToy, configs=({"folds": 3},)), replace=True)
    assert main(["freeze", "TwiceToy", "TwiceToy", "--derived-from", "SampledToy", "--version", "a", *there]) == 0
    assert [v.version for v in read_history("TwiceToy", tmp_path)] == ["a"]
    with pytest.raises(SystemExit):  # a check freezes nothing, so it takes no option of a freeze
        main(["check", "LaterToy", "--derived-from", "SampledToy", *there])

    # histories that name each other in a circle are found by the check, and the walk back ends
    file = history_file("VersionedToy", tmp_path)
    kept = file.read_text()
    file.write_text(json.dumps({**json.loads(kept), "derived_from": {"method": "LaterToy", "version": "1"}}))
    assert lineage_cycle("LaterToy", tmp_path) == ["LaterToy", "SampledToy", "VersionedToy", "LaterToy"]
    assert "a circle of methods made from each other" in stale("LaterToy", tmp_path)
    assert [o.method for o in lineage("LaterToy", tmp_path)] == ["SampledToy", "VersionedToy"]
    file.write_text(kept)
    assert lineage_cycle("LaterToy", tmp_path) is None and stale("LaterToy", tmp_path) is None

    # an origin that names a version its method never had is found by the check
    file = history_file("LaterToy", tmp_path)
    content = json.loads(file.read_text())
    content["derived_from"]["version"] = "9"
    file.write_text(json.dumps(content))
    assert "has no such version" in stale("LaterToy", tmp_path)


def test_a_change_before_the_first_release_is_written_into_the_one_entry(tmp_path, capsys):
    _register()
    assert freeze("VersionedToy", folder=tmp_path, before_release=True, today="2026-12-07").version == "1"
    first = read_history("VersionedToy", tmp_path)[0]
    _register(fit_metric="rmse")
    assert "changed since version 1" in stale("VersionedToy", tmp_path)

    again = freeze("VersionedToy", folder=tmp_path, before_release=True, today="2026-12-09", note="rmse")

    assert (again.version, again.frozen_on, again.note) == ("1", "2026-12-09", "rmse")
    assert again.fingerprint != first.fingerprint and read_history("VersionedToy", tmp_path) == [again]
    assert stale("VersionedToy", tmp_path) is None
    assert freeze("VersionedToy", folder=tmp_path, before_release=True) is None  # nothing changed
    with pytest.raises(ValueError, match="keeps its version"):
        freeze("VersionedToy", folder=tmp_path, before_release=True, version="2")
    # a change in the code, which no setting shows, is the note of the one entry
    assert freeze("VersionedToy", folder=tmp_path, before_release=True, note="the pin") is None
    assert read_history("VersionedToy", tmp_path) == [again], "a note alone writes nothing"
    pinned = freeze("VersionedToy", folder=tmp_path, before_release=True, code_change=True, note="the pin")
    assert (pinned.version, pinned.note, pinned.fingerprint) == ("1", "the pin", again.fingerprint)
    assert read_history("VersionedToy", tmp_path) == [pinned]
    with pytest.raises(SystemExit):  # the command ends with the reason
        main(["freeze", "VersionedToy", "--before-release", "--version", "2", "--folder", str(tmp_path)])
    assert "keeps its version" in capsys.readouterr().err

    # after a second version the history is of a release: an entry is never written again
    freeze("VersionedToy", folder=tmp_path, code_change=True, note="the pin")
    assert freeze("VersionedToy", folder=tmp_path, before_release=True) is None, "nothing changed, nothing refused"
    _register()
    with pytest.raises(ValueError, match="The history has 2 versions"):
        freeze("VersionedToy", folder=tmp_path, before_release=True)

    other = tmp_path / "own"
    assert main(["freeze", "VersionedToy", "--folder", str(other)]) == 0
    _register(fit_metric="rmse")
    assert main(["freeze", "VersionedToy", "--before-release", "--folder", str(other)]) == 0
    assert capsys.readouterr().out.count("VersionedToy: version 1 frozen") == 2
    assert [v.version for v in read_history("VersionedToy", other)] == ["1"]
    assert main(["check", "VersionedToy", "--folder", str(other)]) == 0

    # only a refusal ends the command with its reason: a history that cannot be read is no refusal
    history_file("VersionedToy", other).write_text("<<<<<<< ours")
    with pytest.raises(json.JSONDecodeError):
        main(["freeze", "VersionedToy", "--before-release", "--folder", str(other)])


def test_settings_that_only_say_how_a_run_is_carried_out_are_no_new_version(tmp_path):
    _register()
    freeze("VersionedToy", folder=tmp_path)
    _register(
        warmup_modules=("numpy",),
        cheap_hyperparameters={"folds": 2},
        fork_certified=True,
        concurrency=4,
        priority=7,  # facts AutoGluon states about a model class move with AutoGluon and change no result
        min_gpus=1,
        physical_cores_only=False,
        parallel_folds=False,
    )
    assert stale("VersionedToy", tmp_path) is None
    # a method without fallback steps freezes what it froze before they existed
    assert set(frozen("VersionedToy")["settings"]) == set(COMPUTATION) - {"fallbacks"}
    _register(fallbacks=({"folds": 2},))
    assert frozen("VersionedToy")["settings"]["fallbacks"] == [{"folds": 2}]
    assert stale("VersionedToy", tmp_path) is not None, "a fallback step is a new version"
    # a new setting is sorted into one of the two before it can be forgotten
    stated = {field.name for field in dataclasses.fields(MethodSettings)}
    assert stated == {*COMPUTATION, *OPERATIONAL, "pipeline"}
    assert not set(COMPUTATION) & set(OPERATIONAL)


def test_what_is_frozen_reads_the_same_in_every_process():
    class Kind(enum.Enum):
        A = "a"

    values = {
        "scalar": np.float32(0.5),
        "array": np.arange(3),
        "kind": Kind.A,
        "path": Path("a") / "b",
        "partial": functools.partial(max, 1, key=abs),
        "nan": float("nan"),
        "set": {"b", "a"},
        "function": len,
    }
    plain = _plain(values)
    assert plain == {
        "array": [0, 1, 2],
        "function": "builtins.len",
        "kind": "a",
        "nan": "nan",  # NaN equals nothing: as a number the entry would never equal itself
        "partial": {"partial": "builtins.max", "args": [1], "keywords": {"key": "builtins.abs"}},
        "path": "a/b",
        "scalar": 0.5,
        "set": ["a", "b"],
    }
    assert json.loads(json.dumps(plain)) == plain
    with pytest.raises(TypeError, match="cannot be frozen"):
        _plain({"model": object()})  # its text would name a place in memory


def test_an_entry_that_was_edited_and_a_class_that_states_another_version_are_found(tmp_path):
    _register()
    freeze("VersionedToy", folder=tmp_path)
    _register(version="7")
    why = stale("VersionedToy", tmp_path)
    assert "the class states version '7', its history ends with '1'" in why
    assert "freeze VersionedToy --version 7" in why
    _register()
    file = history_file("VersionedToy", tmp_path)
    content = json.loads(file.read_text())
    content["versions"][0]["frozen"]["settings"]["fit_metric"] = "another"
    file.write_text(json.dumps(content))
    assert "were edited after they were frozen" in stale("VersionedToy", tmp_path)


def test_a_record_states_the_version_the_history_of_its_method_ends_with(tmp_path, monkeypatch):
    register_toy()
    task = toy_task(tmp_path)
    monkeypatch.setattr("tabarena.method.history.FOLDER", tmp_path / "frozen")
    without = run_item(toy_item(task), env=toy_env(tmp_path))
    assert without.item.method_version == ""  # a method nobody froze
    freeze("ToySystem", version="3")
    record = run_item(toy_item(task, fold=1), env=toy_env(tmp_path))
    assert record.status == "ok" and record.item.method_version == "3"
    failed = run_item(toy_item(task, config=2), env=toy_env(tmp_path))
    assert failed.status == "failed" and failed.item.method_version == "3"
    # a method outside the registries states its version on its class: its records and failure records read it
    _register(version="v2")
    assert (
        method_version("VersionedToy")
        == "v2"
        == method_version("VersionedToy", ToySystem.settings.replace(version="v2"))
    )
    assert method_version("Nobody registered this") == ""
    _register()
    assert read_record(toy_env(tmp_path).item_dir("ToySystem", toy_item(task, fold=1).key)).item.method_version == "3"


class _Configs:
    def __init__(self, configs):
        self.configs = configs

    def config(self, position):
        return self.configs[position]


def test_the_config_hash_ignores_the_last_bits_of_a_float_but_not_a_change():
    """A config sampled on a log scale differs in its last bits between CPUs with and without AVX-512."""
    rate = float(np.exp(np.float64(-4.6)))
    nudged = float(np.nextafter(rate, 1.0))
    base = _config_list(_Configs([{"lr": rate, "depth": 6, "name": "a"}]))
    assert _config_list(_Configs([{"lr": nudged, "depth": 6, "name": "a"}])) == base
    assert _config_list(_Configs([{"lr": rate * 1.001, "depth": 6, "name": "a"}])) != base
    assert base["count"] == 1


@pytest.mark.parametrize("name", registry_methods())
def test_the_history_of_every_registry_method_covers_its_settings(name):
    assert stale(name) is None, stale(name)


def test_the_command_checks_and_freezes(tmp_path, monkeypatch, capsys):
    _register()
    monkeypatch.setattr("tabarena.method.history.FOLDER", tmp_path)
    assert main(["check", "VersionedToy"]) == 1 and "no settings history" in capsys.readouterr().out
    assert main(["freeze", "VersionedToy", "--note", "first"]) == 0
    assert "VersionedToy: version 1 frozen" in capsys.readouterr().out
    assert main(["check", "VersionedToy"]) == 0 and "1 methods cover their settings" in capsys.readouterr().out
    assert read_history("VersionedToy", tmp_path)[0].note == "first"
    with pytest.raises(SystemExit):
        main(["freeze", "--code-change", "--note", "every method at once is no code change"])
    other = tmp_path / "own"
    assert main(["freeze", "VersionedToy", "--folder", str(other)]) == 0
    assert main(["freeze", "VersionedToy", "--folder", str(other), "--code-change", "--note", "the pin"]) == 0
    assert [v.version for v in read_history("VersionedToy", other)] == ["1", "2"]
    assert main(["check", "VersionedToy", "--folder", str(other)]) == 0


def test_a_registry_name_that_builds_no_method_is_reported():
    assert not set(unbuilt()) & set(registry_methods())


def _run_names() -> list[str]:
    """Every name a run can build a method of TabArena's registries by."""
    from tabarena.models import get_model_registry
    from tabarena.systems import get_system_registry

    names = [name for info in get_model_registry().values() for name in _names_of(info.method_metadata)]
    names += [info.config_generator.name for info in get_system_registry().values()]
    return sorted(set(names))


def _names_of(metadata) -> list[str]:
    return [] if metadata is None else [name for name in (metadata.method, metadata.display_name) if name]


@pytest.mark.parametrize("name", _run_names())
def test_every_name_a_run_builds_a_method_by_reads_the_one_history_of_that_method(name):
    """A record of ``Linear`` or of the system ``AutoGluon`` states the version of its registry entry."""
    from tabarena.method import method_entry

    kept = registry_name(name)
    assert kept in registry_methods()
    assert history_file(name) == history_file(kept) and method_version(name) == current_version(kept) != ""
    # the history froze the method the run builds by that name
    by_name, by_registry = method_entry(name), method_entry(run_name(name))
    assert by_name.cls.__qualname__ == by_registry.cls.__qualname__ and by_name.config(0) == by_registry.config(0)


def test_two_names_of_one_method_are_frozen_and_checked_once(tmp_path, capsys):
    there = ["--folder", str(tmp_path)]
    assert main(["freeze", "Linear", "LinearModel", *there]) == 0
    assert main(["freeze", "LinearModel", "Linear", "--code-change", "--note", "the pin", *there]) == 0
    assert [v.version for v in read_history("Linear", tmp_path)] == ["1", "2"]
    capsys.readouterr()
    assert main(["check", "Linear", "LinearModel", *there]) == 0
    assert "The histories of 1 methods cover their settings." in capsys.readouterr().out


def test_a_display_name_a_generator_name_and_a_name_of_no_registry_are_resolved():
    assert registry_name("Linear") == registry_name("LinearModel") == "LinearModel"
    assert registry_name("AutoGluon") == "AutoGluon_16_extreme" and run_name("AutoGluon_16_extreme") == "AutoGluon"
    assert registry_name("VersionedToy") == run_name("VersionedToy") == "VersionedToy"
    assert frozen("AutoGluon") == frozen("AutoGluon_16_extreme") and frozen("AutoGluon")["kind"] == "system"
    assert unbuilt() == []
    # two registry entries that one name builds share the history of the entry the run finds by that name
    assert registry_name("ModernNCA (CPU)") == registry_name("ModernNCA") == registry_name("ModernNCA_GPU")
    assert registry_name("ModernNCA_GPU") == "ModernNCA_GPU"
    package = history_file("LightGBM").parents[2]
    files = [*package.glob(f"models/*/{HISTORY_FILE}"), *package.glob(f"systems/*/{HISTORY_FILE}")]
    histories = {name for file in files for name in json.loads(file.read_text())}
    assert histories == set(registry_methods())  # no history that nothing reads
    assert history_file("LightGBM") == package / "models" / "lightgbm" / HISTORY_FILE
    assert history_file("AutoGluon") == package / "systems" / "autogluon" / HISTORY_FILE
    assert not FOLDER.exists(), "every history of the registries lives in the folder of its model or system"


def test_a_method_registered_under_a_name_of_the_registries_keeps_its_own_history(tmp_path):
    """The run builds what was registered, so the history of TabArena's method of that name is not its history."""
    from tabarena.method import registry

    class Linear(ToySystem):
        settings: ClassVar = dataclasses.replace(ToySystem.settings, name="Linear")

    held = registry._METHODS.pop("Linear", None), "Linear" in registry._FROM_REGISTRIES
    try:
        register_method(MethodEntry(name="Linear", cls=Linear, configs=({},)), replace=True)
        assert registry_name("Linear") == run_name("Linear") == "Linear"
        assert method_version("Linear", Linear.settings) == "" and frozen("Linear")["kind"] == "system"
        assert freeze("Linear", folder=tmp_path, note="own") is not None
        assert [path.name for path in tmp_path.iterdir()] == ["Linear.json"]
    finally:
        registry._METHODS.pop("Linear", None)
        registry._FROM_REGISTRIES.discard("Linear")
        if held[0] is not None:
            registry._METHODS["Linear"] = held[0]
            if held[1]:
                registry._FROM_REGISTRIES.add("Linear")
    assert registry_name("Linear") == "LinearModel"
