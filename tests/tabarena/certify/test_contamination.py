"""The contamination tier: the tasks of a release as the probe takes them, and its verdicts as one gate."""

from __future__ import annotations

import json

import numpy as np
import pytest
from data_foundry.release import get_release
from data_foundry.task import Task

from tabarena.certify import (
    CHECKS,
    CheckResult as CertificateResult,
    Probe,
    Session,
    certify,
    leak_faults,
    new_certificate,
    run_check,
    valid_certificate,
    why_no_certificate,
    write_certificate,
)
from tabarena.certify.contamination import plain_tasks, probe_data, probe_release
from tabarena.tools import audit_contamination as audit
from tabarena.tools.audit_system import CheckResult
from tests.tabarena.store.helpers import RELEASE, release

GATE = next(check for check in CHECKS if check.name == "contamination")
PLAIN = ["toy_binary", "toy_multi", "toy_reg"]


@pytest.fixture
def released(tmp_path, monkeypatch):
    """A release of three plain toy tasks and two with a datetime feature."""
    release(tmp_path, monkeypatch, temporal=True)
    return RELEASE


def test_the_probe_runs_on_the_tasks_with_numeric_and_categorical_features_only(released):
    specs = list(get_release(released).tasks())

    assert [spec.name for spec in plain_tasks(specs)] == PLAIN, "a task with a datetime feature is left out"
    assert [spec.name for spec in plain_tasks(specs, ["toy_reg", "toy_binary"])] == ["toy_reg", "toy_binary"]
    with pytest.raises(KeyError, match="toy_time"):
        plain_tasks(specs, ["toy_time"])


def test_a_split_reaches_the_probe_with_the_labels_of_its_test_rows(released):
    task = Task.load("toy_binary", release=released)
    split = task.split(0, 0)

    data = probe_data(task)

    assert (data.name, data.problem_type, data.target_name) == ("toy_binary", "binary", task.info.target)
    assert list(data.X_train.columns) == task.info.features == list(data.X_test.columns)
    assert len(data.X_train) == len(split.train().X) and len(data.X_test) == len(split.positions("test"))
    labels = task.frame(split.positions("test"))[task.info.target]
    assert np.array_equal(data.y_test.to_numpy(), labels.to_numpy())
    assert data.y_test.index.equals(data.X_test.index)

    capped = probe_data(task, max_train_rows=50, max_test_rows=20, seed=3)
    assert (len(capped.X_train), len(capped.y_train), len(capped.X_test), len(capped.y_test)) == (50, 50, 20, 20)
    assert capped.y_test.index.equals(capped.X_test.index)


def _verdicts(**by_dataset: str):
    """An audit that fits nothing and gives each dataset the named verdict."""
    seen = {}

    def run(model, *, datasets, log, **options):
        seen.update(model=model, datasets=[data.name for data in datasets], options=options)
        return [CheckResult(audit.VERDICT_CHECK, data.name, by_dataset[data.name], "order") for data in datasets]

    return run, seen


def test_the_verdicts_of_the_probe_are_one_gate(released, monkeypatch):
    run, seen = _verdicts(toy_binary=audit.PASS, toy_multi=audit.WARN, toy_reg=audit.PASS)
    monkeypatch.setattr(audit, "audit_contamination", run)
    status, detail, note = probe_release("LightGBM", released, n_random_orders=2, max_train_rows=40)
    assert (status, detail["failed"], detail["warned"]) == ("pass", [], ["toy_multi"])
    assert "3 tasks" in note and "toy_multi" in note
    assert detail["left_out"] == ["toy_time", "toy_time_gap"] and detail["release"] == released
    assert (seen["model"], seen["datasets"]) == ("LightGBM", PLAIN)
    assert seen["options"]["n_random_orders"] == 2 and "max_train_rows" not in seen["options"]
    assert seen["options"]["num_gpus"] in (0, 1)

    run, _ = _verdicts(toy_binary=audit.FAIL, toy_reg=audit.PASS)
    monkeypatch.setattr(audit, "audit_contamination", run)
    status, detail, note = probe_release("LightGBM", released, datasets=["toy_binary", "toy_reg"])
    assert (status, detail["failed"]) == ("fail", ["toy_binary"]) and "toy_binary" in note

    run, _ = _verdicts(toy_binary=audit.PASS, toy_reg=audit.PASS)
    monkeypatch.setattr(audit, "audit_contamination", run)
    status, detail, note = probe_release("LightGBM", released, datasets=["toy_binary", "toy_reg"])
    assert status == "recorded" and "not probed" in note, "a part of the release passes no gate"
    assert detail["chosen"] == ["toy_binary", "toy_reg"]

    run, _ = _verdicts(toy_binary=audit.SKIP, toy_multi=audit.SKIP, toy_reg=audit.SKIP)
    monkeypatch.setattr(audit, "audit_contamination", run)
    status, _, note = probe_release("LightGBM", released)
    assert status == "error" and "no verdict" in note, "a probe that decided nothing passes no gate"


def test_the_gate_passes_nothing_without_a_release_and_is_skipped_for_a_method_outside_the_registry(tmp_path, released):
    without = run_check(GATE, Session(Probe("CertifyToy", tmp_path / "a")))
    assert (without.status, without.tier, without.kind) == ("error", "contamination", "gate")
    assert "release" in without.note
    with pytest.raises(ValueError, match="name one"):
        certify("CertifyToy", tier="contamination", write=False)

    system = run_check(GATE, Session(Probe("CertifyToy", tmp_path / "b"), release=released))
    assert system.status == "skip" and "registry" in system.note


def test_the_tier_writes_its_gate_into_the_certificate(tmp_path, released):
    certificate = certify(
        "CertifyToy", tier="contamination", work=tmp_path / "work", out=tmp_path / "out", release=released
    )

    assert certificate.tiers() == ["contamination"]
    assert certificate.gates("contamination") == {"contamination": "skip"}
    assert certificate.probe["release"] == released
    assert not certificate.passed("fast")
    with pytest.raises(ValueError, match="contamination"):
        certify("CertifyToy", tier="everything", write=False)


def test_a_certificate_counts_for_the_release_its_gate_probed(tmp_path, released, monkeypatch):
    from tabarena.certify import contamination

    def probe(method, release, **options):
        return "pass", {"release": release, "failed": []}, "no memory of a test table"

    monkeypatch.setattr(audit, "resolve_model", lambda name: None)
    monkeypatch.setattr(contamination, "probe_release", probe)
    out, tiers = tmp_path / "out", ("contamination",)
    certificate = certify("CertifyToy", tier="contamination", work=tmp_path / "work", out=out, release=released)

    assert certificate.gates("contamination") == {"contamination": "pass"}
    assert valid_certificate("CertifyToy", out, tiers=tiers, release=released).key == certificate.key
    assert valid_certificate("CertifyToy", out, tiers=tiers).key == certificate.key, "no release to hold it against"
    assert valid_certificate("CertifyToy", out, tiers=tiers, release="Other@1") is None
    assert "another release" in why_no_certificate("CertifyToy", out, tiers=tiers, release="Other@1")


def _probed(status: str, release: str = "Toy@1", created: str = "2026-12-01T00:00:00Z", **options):
    """A certificate of the toy system with a verdict of the contamination tier."""
    found = CertificateResult(
        name="contamination",
        kind="gate",
        tier="contamination",
        status=status,
        detail={"release": release},
        note="known tables: a." if status == "fail" else "",
    )
    made = new_certificate("CertifyToy", (0,), results=[found], **options)
    return made.model_copy(update={"created": created})


def test_a_pretrained_method_needs_a_passed_contamination_tier(tmp_path):
    assert leak_faults("CertifyToy", tmp_path, pretrained=False) == []
    (missing,) = leak_faults("CertifyToy", tmp_path)
    assert "has no certificate of the contamination tier" in missing and "--tier contamination" in missing

    write_certificate(_probed("pass"), tmp_path)
    assert leak_faults("CertifyToy", tmp_path) == [] == leak_faults("CertifyToy", tmp_path, release="Toy@1")
    (other,) = leak_faults("CertifyToy", tmp_path, release="Toy@2")
    assert "another release than Toy@2" in other

    for status in ("fail", "skip", "error", "recorded"):
        write_certificate(_probed(status), tmp_path / status)
        (fault,) = leak_faults("CertifyToy", tmp_path / status)
        assert f"did not pass: {status}" in fault
    assert "known tables: a" in leak_faults("CertifyToy", tmp_path / "fail")[0]


def test_a_passed_probe_stands_until_the_model_itself_can_have_changed(tmp_path):
    def changed(folder, path: str) -> list[str]:
        beside = "tests.tabarena.certify"
        made = _probed("pass", modules={"tabarena.run.item": "", f"{beside}.systems": "", f"{beside}.info": ""})
        inputs = json.loads(json.dumps(made.inputs))
        section, name = path.split("/")
        inputs["code"][section][name] = "other"
        write_certificate(made.model_copy(update={"inputs": inputs}), folder)
        return leak_faults("CertifyToy", folder)

    assert changed(tmp_path / "a", "modules/tabarena.run.item") == [], "TabArena's runner holds no weights"
    assert changed(tmp_path / "d", "modules/tests.tabarena.certify.info") == [], "an info.py holds metadata"
    assert "may load another model" in changed(tmp_path / "b", "modules/tests.tabarena.certify.systems")[0]
    assert "code.packages.numpy" in changed(tmp_path / "c", "packages/numpy")[0]


@pytest.mark.models
def test_the_probe_fits_a_model_of_the_registry_on_the_tasks_of_a_release(released):
    pytest.importorskip("lightgbm")

    status, detail, note = probe_release("LightGBM", released, log=lambda line: None, n_random_orders=2, confirm=False)

    assert set(detail["verdicts"]) == set(PLAIN), "every plain task was fitted under its column orders"
    assert status == "error" and "calibrates" in note, "three tasks are too few for the probe to calibrate"
