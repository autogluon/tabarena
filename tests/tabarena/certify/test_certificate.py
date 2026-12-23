"""The certificate of a method: what the fast tier writes, what its key covers, and when it goes stale."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tabarena.certify import (
    CHECKS,
    Certificate,
    certify,
    read_certificates,
    valid_certificate,
    why_no_certificate,
    write_certificate,
)
from tabarena.certify.cli import main
from tabarena.method import MethodEntry, register_method

from .conftest import child_environment
from .systems import CONFIGS, CertifyToy, config


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    """The fast tier on the honest toy, run once."""
    patch = pytest.MonkeyPatch()
    child_environment(patch)
    folder = tmp_path_factory.mktemp("honest")
    try:
        yield certify("CertifyToy", work=folder / "work", out=folder / "out"), folder / "out"
    finally:
        patch.undo()


def test_the_fast_tier_of_an_honest_method_passes_and_records_its_properties(honest):
    certificate, _ = honest
    fast = [check.name for check in CHECKS if check.tier == "fast"]
    assert [result.name for result in certificate.results] == fast
    assert certificate.passed("fast")
    assert not certificate.passed("contamination")  # no gate of the contamination tier was run
    assert certificate.failing() == []
    assert certificate.gates() == {
        "ignores_test_labels": "pass",
        "validation_report": "pass",
        "weights": "pass",
        "metric_in_fit": "skip",
        "fitted_state": "pass",
        "warmup": "pass",
        "pinned_files": "skip",
        "outbound_calls": "pass",
        "element_suites": "skip",
        "fit_without_validation": "skip",
        "own_split": "skip",
        "respects_groups": "pass",
        "label_time": "pass",
        "predicts_rows_jointly": "pass",
        "predicts_rows_jointly_at_size": "pass",
        "reloads_alike": "pass",
    }
    assert certificate.properties() == {
        "fork_safe": True,
        "seed_sensitive": False,
        "uses_column_names": False,
    }
    assert certificate.probe["study"]["validation"]["params"]["folds"] == 3


def test_the_key_covers_the_method_and_the_code_a_fit_loaded(honest):
    certificate, _ = honest
    inputs = certificate.inputs
    assert inputs["method"]["class"] == "tests.tabarena.certify.systems.CertifyToy"
    assert inputs["method"]["pipeline"]["validation"]["params"]["folds"] == 8  # the method's own, not the probe's
    modules = inputs["code"]["modules"]
    assert {"tabarena.run.item", "tabarena.method.system", "tabarena.pipeline.elements.validation"} <= set(modules)
    assert not any(name.startswith("tabarena.certify") for name in modules)
    assert {"numpy", "pandas", "scikit-learn", "data-foundry"} <= set(inputs["code"]["packages"])
    assert "tabarena" not in inputs["code"]["packages"]
    assert certificate.observed["fetched_files"] == {}
    assert len(certificate.key) == 16


def test_a_certificate_holds_until_a_config_a_setting_or_a_loaded_file_changes(honest):
    certificate, out = honest
    assert certificate.stale() == []
    assert valid_certificate("CertifyToy", out).key == certificate.key
    assert valid_certificate("CertifyToy", out, tiers=("fast", "contamination")) is None

    other = {**certificate.inputs, "code": {**certificate.inputs["code"]}}
    other["code"]["modules"] = {**other["code"]["modules"], "tabarena.run.item": "0" * 64}
    assert certificate.model_copy(update={"inputs": other}).stale() == ["code.modules.tabarena.run.item"]

    register_method(MethodEntry("CertifyToy", CertifyToy, ({"sharper": True}, *CONFIGS.values())), replace=True)
    try:
        assert certificate.stale() == ["method.configs"]
        assert valid_certificate("CertifyToy", out) is None
    finally:
        register_method(MethodEntry("CertifyToy", CertifyToy, tuple(CONFIGS.values())), replace=True)


def test_results_of_a_later_run_join_the_certificate_of_the_same_key(honest, tmp_path):
    certificate, _ = honest
    first = certificate.model_copy(update={"results": certificate.results[:3]})
    write_certificate(first, tmp_path)
    later = certificate.model_copy(update={"results": certificate.results[2:5]})
    path = write_certificate(later, tmp_path)
    merged = Certificate.model_validate_json(path.read_text())
    assert [r.name for r in merged.results] == [r.name for r in (*certificate.results[2:5], *certificate.results[:2])]
    assert [c.key for c in read_certificates("CertifyToy", tmp_path)] == [certificate.key]
    with pytest.raises(ValueError, match="other keys"):
        certificate.merged(certificate.model_copy(update={"key": "0" * 16}))


def _recorded(name: str, detail: dict, **fields) -> dict:
    """A joint-prediction result as a certificate holds it that recorded a property."""
    stored = {"name": name, "kind": "property", "tier": "fast", "status": "recorded", "value": True, "detail": detail}
    return stored | fields


def test_a_stored_shift_is_judged_when_the_certificate_is_read(honest, tmp_path):
    certificate, _ = honest
    small, large = {"half": 3e-4, "single_rows": 7e-4}, {"half": 3e-4, "single_rows": 0.2}
    names = ("predicts_rows_jointly", "predicts_rows_jointly_at_size")

    def stored(first: dict, second: dict) -> tuple[Certificate, Path]:
        data = certificate.model_dump(mode="json")
        data["results"] = [found for found in data["results"] if found["name"] not in names] + [first, second]
        folder = tmp_path / str(len(list(tmp_path.iterdir()))) / "CertifyToy"
        folder.mkdir(parents=True)
        (folder / f"{certificate.key}.json").write_text(json.dumps(data))
        (found,) = read_certificates("CertifyToy", folder.parent)
        assert found.stale() == [], "the rule reads stored numbers, so no certificate is made again for it"
        return found, folder.parent

    rows, at_size = (_recorded(name, {"distances": small, "repeat_noise": 0.0}) for name in names)
    found, folder = stored(rows, at_size)
    assert [found.gates()[name] for name in names] == ["pass", "pass"] and found.results[-1].value == 7e-4
    assert valid_certificate("CertifyToy", folder).key == certificate.key
    assert not set(names) & set(found.properties())

    found, folder = stored(rows, _recorded(names[1], {"distances": large, "repeat_noise": 0.0}))
    assert found.failing("fast") == [names[1]] and found.results[-1].value == 0.2
    assert valid_certificate("CertifyToy", folder) is None

    for unknown in (_recorded(names[0], {}), _recorded(names[0], {}, status="error", value=None, note="it broke")):
        found, folder = stored(unknown, at_size)
        assert found.failing("fast") == [names[0]] and "not checked" in found.results[-2].note
        assert names[0] in why_no_certificate("CertifyToy", folder)


def test_a_failing_gate_fails_the_tier_and_the_command(tmp_path, capsys):
    out, work = tmp_path / "out", tmp_path / "work"
    args = ["CertifyToy", "--config", str(config("ignore_weights")), "--only", "weights", "validation_report"]
    assert main([*args, "--out", str(out), "--work", str(work), "--json", str(tmp_path / "c.json")]) == 2
    printed = capsys.readouterr().out
    assert "fail     gate     weights" in printed
    assert "failing gates: weights" in printed
    certificate = Certificate.model_validate_json((tmp_path / "c.json").read_text())
    assert certificate.failing("fast") == ["weights"]
    assert certificate.configs == [config("ignore_weights")]
    assert valid_certificate("CertifyToy", out) is None

    assert main(["CertifyToy", "--status", "--out", str(out)]) == 2
    status = capsys.readouterr().out
    assert "failing gates: weights" in status
    assert "holds for the installed code" in status
    assert main(["MetricToy", "--status", "--out", str(out)]) == 2
    assert "no certificate" in capsys.readouterr().out


def test_unknown_checks_and_tiers_are_refused(tmp_path):
    with pytest.raises(ValueError, match="are no checks"):
        certify("CertifyToy", only=["ignores_labels"], work=tmp_path)
    with pytest.raises(ValueError, match="tiers are fast, contamination"):
        certify("CertifyToy", tier="slow", work=tmp_path)


def test_the_command_starts_again_without_the_thread_variables_of_the_shell(monkeypatch, capsys):
    """SkyPilot starts a job with ``OMP_NUM_THREADS=1``, and an item runs without it."""
    import os
    import sys

    from tabarena.certify import cli

    started = []
    monkeypatch.setattr(os, "execve", lambda *args: started.append(args))
    for name in cli.THREAD_ENV:
        monkeypatch.delenv(name, raising=False)

    cli.restart_without_thread_limits()
    assert not started

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("KEPT", "yes")
    cli.restart_without_thread_limits()

    ((executable, argv, env),) = started
    assert (executable, argv) == (sys.executable, [sys.executable, *sys.orig_argv[1:]])
    assert "OMP_NUM_THREADS" not in env and env["KEPT"] == "yes"
    assert "OMP_NUM_THREADS" in capsys.readouterr().out


def test_a_certificate_of_some_checks_lets_no_method_be_scheduled(tmp_path):
    """``--only`` is for looking at one check. Its certificate holds results and passes no tier."""
    from tabarena.certify import CheckResult, new_certificate, write_certificate
    from tabarena.certify.certificate import gate_names

    names = gate_names("fast")
    some = [CheckResult(name=name, kind="gate", tier="fast", status="pass") for name in names[:2]]
    partial = new_certificate("CertifyToy", (0,), modules={}, packages={}, results=some)
    write_certificate(partial, tmp_path)
    assert partial.passed("fast") and not partial.complete("fast")
    assert partial.missing("fast") == list(names[2:])
    assert valid_certificate("CertifyToy", tmp_path) is None
    assert "only some checks were run" in why_no_certificate("CertifyToy", tmp_path)

    rest = [CheckResult(name=name, kind="gate", tier="fast", status="pass") for name in names[2:]]
    write_certificate(partial.model_copy(update={"results": rest}), tmp_path)  # merged with the first two
    assert valid_certificate("CertifyToy", tmp_path).missing("fast") == []


def test_a_probe_run_gives_a_system_a_short_fit_budget_and_a_model_a_cap(tmp_path):
    """A system searches for as long as its budget lasts, so the hour that caps a model would be an hour per run."""
    from tabarena.certify.probe import MODEL_FIT_S, SYSTEM_FIT_S, Probe
    from tabarena.method import method_entry
    from tabarena.run import Budget

    assert method_entry("CertifyToy").kind == "system"
    assert Probe("CertifyToy", tmp_path / "a").budget.fit_s == SYSTEM_FIT_S < MODEL_FIT_S
    assert method_entry("LightGBM").kind == "model"
    assert Probe("LightGBM", tmp_path / "b").budget.fit_s == MODEL_FIT_S
    given = Budget(fit_s=7.0, predict_s=8.0, setup_s=9.0)
    assert Probe("CertifyToy", tmp_path / "c", budget=given).budget == given


def test_the_fit_budget_of_a_run_can_be_set(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_certify(method, **kwargs):
        seen.update(kwargs)
        return certify(method, only=["element_suites"], work=tmp_path / "w", write=False)

    monkeypatch.setattr("tabarena.certify.cli.certify", fake_certify)
    main(["CertifyToy", "--fit-budget", "600", "--out", str(tmp_path / "out")])
    assert seen["fit_budget_s"] == 600.0
    main(["CertifyToy", "--out", str(tmp_path / "out")])
    assert seen["fit_budget_s"] is None


def test_a_certificate_made_with_a_pipeline_is_kept_apart_from_the_method_s_own(honest, tmp_path):
    certificate, out = honest
    pipeline = {"calibration": None}  # a stage switched off, as an item stores it
    made = certify("CertifyToy", work=tmp_path / "work", out=out, only=["validation_report"], pipeline=pipeline)
    assert made.pipeline == pipeline and made.probe["study"]["calibration"] is None
    assert made.inputs["pipeline"] == pipeline and made.key != certificate.key
    assert made.stale() == []
    assert [found.key for found in read_certificates("CertifyToy", out, pipeline=pipeline)] == [made.key]
    assert made.key not in {found.key for found in read_certificates("CertifyToy", out)}, "not the method's own"
    assert valid_certificate("CertifyToy", out).key == certificate.key


def test_a_certificate_of_feature_steps_holds_whatever_follows_the_model(tmp_path, monkeypatch):
    """The planner asks with every element a method runs with; the certificate is made with the steps alone."""
    from tabarena.certify import certificate as module

    steps = {"features": {"id": "feature_steps", "version": 1, "params": {}}}
    asked = []
    monkeypatch.setattr(module, "read_certificates", lambda method, folder, *, pipeline: asked.append(pipeline) or [])
    module.why_not_covered("A", {**steps, "validation": None, "calibration": None, "decision": None}, tmp_path)
    module.why_not_covered("A", {**steps, "sampler": None}, tmp_path)
    assert asked == [steps, {**steps, "sampler": None}]
