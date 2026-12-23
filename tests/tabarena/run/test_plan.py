"""The plan of a run, the identity of its environment, and the calls a cluster launcher makes around an item."""

from __future__ import annotations

import dataclasses
import subprocess
from types import SimpleNamespace

import data_foundry.release
import pytest

from tabarena.method import MethodEntry, method_entry, register_method
from tabarena.method.registry import ENV_METHOD_MODULES
from tabarena.run import (
    BudgetPolicy,
    SampledTest,
    code_sha,
    code_shas,
    environment,
    item_status,
    lock_hash,
    plan,
    run_item,
    stage,
)
from tabarena.run.recorder import STALE_S
from tests.tabarena.run.helpers import ToySystem, register_toy, toy_env, toy_item, toy_task

POLICY = BudgetPolicy(a=2.0, b=1.0, fit_min_s=100.0, fit_max_s=1_000.0, system_multiple=3.0)


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A release of two toy tasks, as ``get_release`` gives it."""
    register_toy()
    small = toy_task(tmp_path / "small", n=90, name="small")
    large = toy_task(tmp_path / "large", n=600, name="large")
    made = SimpleNamespace(tasks=lambda: [small.spec, large.spec])
    monkeypatch.setattr(data_foundry.release, "get_release", lambda name, store=None: made)
    return small, large


def test_a_plan_has_one_item_per_method_config_split_and_replicate(release):
    small, large = release

    batch = plan("Toy@1", ["ToySystem"], policy=POLICY, on_demand_above_s=2_000.0)

    assert len(batch.items) == 2 * 3 * 5
    assert {item.task.name for item in batch.items} == {"small", "large"}
    assert {(item.task.release, item.task.path) for item in batch.items} == {("Toy@1", None)}
    assert {(item.repeat, item.fold) for item in batch.items} == {(0, 0), (0, 1), (0, 2)}
    assert sorted({item.config for item in batch.items}) == [0, 1, 2, 3, 4]
    budgets = {item.task.name: item.budget for item in batch.items}
    assert budgets["small"].fit_s == 3.0 * POLICY.budget(small.spec).fit_s == 3.0 * 2.0 * 60 * 3
    assert budgets["large"].fit_s == 3.0 * 1_000.0, "a system gets a multiple of the per-config budget"
    assert budgets["large"].predict_s == 1_000.0
    assert {item.task.name for item in batch.items if not item.preemptible} == {"large"}
    assert {item.machine for item in batch.items} == {"default"}  # the policy names no size bound
    assert (batch.release, batch.lock_hash, batch.code_sha) == ("Toy@1", lock_hash(), code_sha())


def test_a_task_above_the_size_bound_of_the_policy_is_planned_for_the_large_machine_tier(release):
    small, large = release
    assert (POLICY.cells(small.spec), POLICY.cells(large.spec)) == (60 * 3, 400 * 3)
    sized = dataclasses.replace(POLICY, large_above_cells=1_000)

    batch = plan("Toy@1", ["ToySystem", "WeightsToy"], policy=sized, configs=1)

    # the tier is the task's: the same for every method, config and split
    assert {(item.task.name, item.machine) for item in batch.items} == {("small", "default"), ("large", "large")}
    assert all(type(item).from_dict(item.to_dict()) == item for item in batch.items)
    assert dataclasses.replace(sized, large_above_cells=1_200).machine(large.spec) == "default"  # above, not at
    old = {key: value for key, value in batch.items[0].to_dict().items() if key != "machine"}
    assert type(batch.items[0]).from_dict(old).machine == "default"  # a batch planned before the tiers


def test_a_study_override_is_stored_as_references_whatever_form_it_is_given_in(release):
    from tabarena.pipeline import Holdout, ref_of

    options = {"policy": POLICY, "configs": {"ToySystem": 1}, "datasets": ["small"], "study_name": "held"}
    as_element = plan("Toy@1", ["ToySystem"], study={"validation": Holdout(fraction=0.25), "decision": None}, **options)
    as_ref = plan("Toy@1", ["ToySystem"], study={"validation": ref_of(Holdout(fraction=0.25))}, **options)

    stored = {"id": "holdout", "version": 2, "params": {"fraction": 0.25}}
    assert {str(item.study) for item in as_element.items} == {str({"validation": stored, "decision": None})}
    assert all(item.study == {"validation": stored} for item in as_ref.items)
    assert all(type(item).from_dict(item.to_dict()) == item for item in as_element.items)
    assert {item.study for item in plan("Toy@1", ["ToySystem"], policy=POLICY, datasets=["small"]).items} == {None}


def test_the_arenas_pipeline_of_a_method_is_no_study_and_a_study_goes_on_top_of_it(release):
    from tabarena.pipeline import Holdout, NoValidation, ref_of

    options = {"policy": POLICY, "configs": {"ToySystem": 1}, "datasets": ["small"]}
    pipelines = {"ToySystem": {"validation": NoValidation(), "decision": None}}

    leaderboard = plan("Toy@1", ["ToySystem"], pipelines=pipelines, **options)
    study = plan(
        "Toy@1",
        ["ToySystem"],
        pipelines=pipelines,
        study={"validation": Holdout(fraction=0.25)},
        study_name="held",
        **options,
    )

    no_validation = dataclasses.asdict(ref_of(NoValidation()))
    assert {item.study_name for item in leaderboard.items} == {""}
    assert all(item.study == {"validation": no_validation, "decision": None} for item in leaderboard.items)
    stored = dataclasses.asdict(ref_of(Holdout(fraction=0.25)))
    assert all(item.study == {"validation": stored, "decision": None} for item in study.items)
    other = plan("Toy@1", ["ToySystem"], pipelines={"Other": {"decision": None}}, **options)
    assert {item.study for item in other.items} == {None}, "the pipelines of other methods"


def test_a_plan_with_a_sample_of_the_test_side_is_a_study_and_every_item_states_the_sample(release):
    sample = SampledTest(max_rows=50, max_cells=1_000, min_rows=20)
    options = {"policy": POLICY, "configs": {"ToySystem": 2}}

    batch = plan("Toy@1", ["ToySystem"], test_sample=sample, study_name="small", **options)

    assert all(item.test_sample == {"max_rows": 50, "max_cells": 1_000, "min_rows": 20} for item in batch.items)
    assert all(type(item).from_dict(item.to_dict()) == item for item in batch.items)
    assert "test sample: {'max_rows': 50" in batch.explain()
    assert {item.test_sample for item in plan("Toy@1", ["ToySystem"], **options).items} == {None}, "the leaderboard"
    with pytest.raises(ValueError, match="a sample of the test side is a study: give it a study_name"):
        plan("Toy@1", ["ToySystem"], test_sample=sample, **options)
    old = {key: value for key, value in batch.items[0].to_dict().items() if key != "test_sample"}
    assert type(batch.items[0]).from_dict(old).test_sample is None  # a batch planned before the sample

    # the sample is drawn with the data seed and belongs to a study: no other seeds, and never the leaderboard
    with pytest.raises(ValueError, match="samples the test side or has a seed replicate other than 0, not both"):
        plan("Toy@1", ["ToySystem"], test_sample=sample, study_name="small", seed_replicates=(0, 1), **options)
    with pytest.raises(ValueError, match="belongs to a study: the leaderboard predicts every test row"):
        dataclasses.replace(batch.items[0], study_name="")
    with pytest.raises(ValueError, match="is of seed replicate 0"):
        dataclasses.replace(batch.items[0], seed_replicate=1)


def test_a_plan_can_be_narrowed_and_names_what_it_cannot_plan(release):
    first = plan(
        "Toy@1",
        ["ToySystem"],
        policy=POLICY,
        configs={"ToySystem": 2},
        datasets=["small"],
        splits=lambda spec: [(f.repeat, f.fold) for f in spec.split_facts[:1]],
        seed_replicates=(0, 1),
        study={"calibration": None},
        study_name="narrow",
    )

    assert [(i.config, i.seed_replicate, i.fold) for i in first.items] == [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0)]
    assert all(item.study == {"calibration": None} and item.preemptible for item in first.items)
    assert {item.study_name for item in first.items} == {"narrow"}
    assert {item.study_name for item in plan("Toy@1", ["ToySystem"], policy=POLICY, datasets=["small"]).items} == {""}
    for departure in ({"seed_replicates": (0, 1)}, {"study": {"calibration": None}}):
        with pytest.raises(ValueError, match="is a study: give it a study_name"):
            plan("Toy@1", ["ToySystem"], policy=POLICY, datasets=["small"], **departure)
    with pytest.raises(ValueError, match="cannot name a study"):
        plan("Toy@1", ["ToySystem"], policy=POLICY, datasets=["small"], study_name="Not a name")
    with pytest.raises(KeyError, match="has no task"):
        plan("Toy@1", ["ToySystem"], policy=POLICY, datasets=["other"])
    register_method(MethodEntry("Generated", ToySystem, lambda position: {"folds": 3 + position}), replace=True)
    with pytest.raises(ValueError, match="needs their number"):
        plan("Toy@1", ["Generated"], policy=POLICY)
    assert len(plan("Toy@1", ["Generated"], policy=POLICY, configs=4, datasets=["small"]).items) == 12


def test_the_environment_hashes_change_with_a_checkout(tmp_path):
    assert lock_hash() == lock_hash() and len(lock_hash()) == 16
    assert "tabarena" in code_shas()
    assert len(code_sha()) == 16

    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.org"]
        subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True, capture_output=True)  # noqa: S603, S607

    git("init", "-q")
    (tmp_path / "a.py").write_text("a = 1\n")
    git("add", "a.py")
    git("commit", "-q", "-m", "first")
    clean = environment._difference(tmp_path)
    (tmp_path / "a.py").write_text("a = 2\n")
    changed = environment._difference(tmp_path)
    git("checkout", "-q", "a.py")
    (tmp_path / "new.py").write_text("b = 1\n")
    added = environment._difference(tmp_path)

    assert clean == b""
    assert changed and added and changed != added


def test_a_shipped_folder_is_named_by_its_stamp(tmp_path):
    (tmp_path / "pkg").mkdir()
    assert environment.checkout_sha(tmp_path / "pkg") is None

    (tmp_path / "pkg" / environment.CODE_STAMP).write_text("0123abcd+89ef\n")

    assert environment.checkout_sha(tmp_path / "pkg") == "0123abcd+89ef"
    assert environment.checkout_sha(tmp_path) is None


def test_the_status_of_an_item_is_read_from_a_folder_or_through_a_function(tmp_path):
    register_toy()
    task = toy_task(tmp_path)
    done, missing = toy_item(task), toy_item(task, fold=1)
    env = toy_env(tmp_path)
    run_item(done, env=env)
    files = {str(path.relative_to(env.out)): path.read_text() for path in env.out.rglob("*.json") if path.is_file()}
    beat = f"{missing.method}/{missing.key}/heartbeat.json"

    assert (item_status(done, env.out), item_status(missing, env.out)) == ("done", "missing")
    assert (item_status(done, files.get), item_status(missing, files.get)) == ("done", "missing")
    assert item_status(missing, {beat: '{"time": 1000.0}'}.get, now=1000.0 + STALE_S - 1) == "running"
    assert item_status(missing, {beat: '{"time": 1000.0}'}.get, now=1000.0 + STALE_S + 1) == "stale"
    assert item_status(missing, {beat: "half a file"}.get) == "missing"


def test_stage_names_the_results_folder_and_a_process_learns_methods_from_the_environment(tmp_path, monkeypatch):
    register_toy()
    item = toy_item(toy_task(tmp_path))

    assert stage(item, tmp_path / "mirror").out == tmp_path / "mirror" / "results"
    assert stage(item, tmp_path / "mirror", out=tmp_path / "elsewhere").out == tmp_path / "elsewhere"

    module = tmp_path / "my_methods.py"
    module.write_text(
        "from tabarena.method import MethodEntry, register_method\n"
        "from tests.tabarena.run.helpers import ToySystem\n"
        "register_method(MethodEntry('FromTheEnvironment', ToySystem))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(KeyError):
        method_entry("FromTheEnvironment")
    monkeypatch.setenv(ENV_METHOD_MODULES, "my_methods")
    assert method_entry("FromTheEnvironment").cls is ToySystem


def test_the_lock_hash_does_not_follow_the_import_path(tmp_path, monkeypatch):
    """Ray adds a folder with the packages it ships to ``sys.path``, so a worker would hash another environment."""
    before = lock_hash.__wrapped__()
    info = tmp_path / "shipped-9.9.9.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: shipped\nVersion: 9.9.9\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert lock_hash.__wrapped__() == before
    assert "shipped" not in code_shas.__wrapped__()


def test_a_plan_starts_a_dataset_at_the_fallback_step_it_is_given_and_keeps_why(release, tmp_path, monkeypatch):
    from tabarena.method import registry
    from tabarena.run import WorkBatch

    why = {"ToySystem": {"large": {"dataset": "large", "step": 1, "source": "carried", "from_version": "1"}}}
    with pytest.raises(ValueError, match="states 0 fallback steps"):
        plan("Toy@1", ["ToySystem"], policy=POLICY, configs=1, start_steps={"ToySystem": {"large": 1}})
    with pytest.raises(KeyError, match="has no task"):
        plan("Toy@1", ["ToySystem"], policy=POLICY, configs=1, start_steps={"ToySystem": {"huge": 0}})
    monkeypatch.setattr(registry, "fallback_steps", lambda name: 2)

    batch = plan(
        "Toy@1", ["ToySystem"], policy=POLICY, configs=1, start_steps={"ToySystem": {"large": 1}}, fallbacks=why
    )

    assert {item.task.name: item.fallback for item in batch.items} == {"small": 0, "large": 1}
    assert batch.fallbacks == why
    batch.save(tmp_path / "batch.jsonl")
    assert WorkBatch.load(tmp_path / "batch.jsonl").fallbacks == why, "the batch keeps why each step was planned"
