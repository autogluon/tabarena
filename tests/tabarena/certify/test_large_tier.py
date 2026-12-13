"""The large tier on toy systems: the time limit, the declared limits, the inference profile and the memory."""

from __future__ import annotations

import pytest

from tabarena.certify import CHECKS, Probe, Session, certify, run_check, toys

from .systems import config

BY_NAME = {check.name: check for check in CHECKS}


@pytest.fixture
def small(tmp_path):
    """A task for the large tier that fits in a second."""
    return toys.build(toys.toy_frame("binary", rows=2_400, seed=9), tmp_path / "tasks", name="large", problem="binary")


def test_a_fit_ends_in_time_as_ok_or_as_a_graceful_time_limit(tmp_path, small):
    def run(fault, **more):
        probe = Probe("CertifyToy", tmp_path / fault, config=config(fault))
        return run_check(BY_NAME["time_limit"], Session(probe, large_task=small, short_budget_s=5.0, **more))

    plain = run("honest", limit_configs=(config("graceful"),))
    assert plain.status == "pass"
    assert plain.detail["c0"]["outcome"] == "ok"
    assert plain.detail[f"c{config('graceful')}"]["outcome"] == "graceful_time_limit"
    assert plain.detail["deadline_s"] == pytest.approx(1.1 * 5.0 + 120.0)

    broken = run("crash")
    assert broken.status == "fail"
    assert broken.detail[f"c{config('crash')}"]["outcome"] == "exception"


def test_a_fit_at_a_declared_limit_has_to_work_and_one_above_it_is_recorded(tmp_path):
    assert run_check(BY_NAME["limits"], Session(Probe("CertifyToy", tmp_path / "a"))).status == "skip"

    limited = run_check(BY_NAME["limits"], Session(Probe("LimitedToy", tmp_path / "b")))
    assert limited.status == "pass"
    entry = limited.detail["max_rows"]
    assert entry["limit"] == 900
    assert entry["at"]["outcome"] == "ok"
    assert entry["above"]["outcome"] == "exception"


def test_the_large_tier_writes_its_gates_and_properties_into_the_certificate(tmp_path, small):
    certificate = certify(
        "CertifyToy", tier="large", work=tmp_path / "work", out=tmp_path / "out", large_task=small, short_budget_s=5.0
    )
    assert certificate.tiers() == ["large"]
    assert certificate.gates("large") == {"time_limit": "pass", "limits": "skip"}
    assert certificate.passed("large")
    assert not certificate.passed("fast")
    properties = certificate.properties()
    assert set(properties["inference_profile"]) == {"1", "100", "full"}
    assert properties["memory"]["peak_memory_gb"] > 0
    assert properties["memory"]["memory_estimate_gb"] is None  # a toy system estimates nothing
    assert certificate.probe["large_task"] == "large"
