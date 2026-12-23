"""The TabArena-v0.2 context: what it plans, under which budgets, and that a method needs a certificate."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from tabarena.certify import CheckResult, new_certificate, write_certificate
from tabarena.certify.certificate import gate_names
from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import POLICY, STUDY_PLANS, CertificateError, SplitSet, TabArenaV0pt2Alpha
from tabarena.contexts.tabarena_v0pt2.studies import SMOKE_CELLS, SMOKE_MIN_ROWS, SMOKE_ROWS
from tabarena.method import MethodEntry, register_method, settings_of
from tabarena.pipeline import DefaultValidation, StratifiedSubsample
from tabarena.run import BudgetPolicy, RunEnv, WorkBatch, run_item
from tests.tabarena.run.helpers import ToySystem
from tests.tabarena.store.helpers import RELEASE, register_toys, release


@pytest.fixture(autouse=True)
def _every_split(monkeypatch):
    """The toy tasks have no core split count, so a call that names no splits is on all of them."""
    monkeypatch.setattr(TabArenaV0pt2Alpha, "splits", "full")


def _certify(folder, method: str, *, status: str = "pass", tier: str = "fast") -> str:
    """Write a certificate of ``method`` with every gate of ``tier``, the first with ``status``; its key."""
    names = gate_names(tier)
    gates = [
        CheckResult(name=name, kind="gate", tier=tier, status=status if name == names[0] else "pass") for name in names
    ]
    certificate = new_certificate(method, (0,), modules={}, packages={}, results=gates)
    write_certificate(certificate, folder)
    return certificate.key


@pytest.fixture
def context(tmp_path, monkeypatch) -> TabArenaV0pt2Context:
    register_toys()
    release(tmp_path, monkeypatch)
    return TabArenaV0pt2Context(RELEASE, certificates=tmp_path / "certificates")


def test_the_context_reads_the_tasks_and_subsets_of_its_release(context):
    assert sorted(context.specs()) == ["toy_binary", "toy_multi", "toy_reg"]
    assert [spec.name for spec in context.tasks(datasets=["toy_reg"])] == ["toy_reg"]
    assert context.split_set("lite").pairs(context.specs()["toy_reg"]) == [(0, 0)]
    assert len(context.split_set("full").pairs(context.specs()["toy_reg"])) == 3
    assert not context.split_set("lite").published
    with pytest.raises(KeyError, match="has no split set"):
        context.split_set("pilot")
    with pytest.raises(KeyError, match="has no task"):
        context.tasks(datasets=["other"])


def test_a_plan_has_the_budgets_and_the_config_counts_of_the_arena(context):
    assert context.configs_of("ToySystem") == 1, "a method the current run does not name runs its default config"
    counts = {"ToySystem": 25, "Generated": 25}
    context = TabArenaV0pt2Context(RELEASE, certificates=context.certificates, n_configs=counts)
    batch = context.plan(["ToySystem"], uncertified="a test")

    assert len(batch.items) == 3 * 3 * 5, "three tasks, three splits, the five configs of the toy"
    assert {item.budget.fit_s for item in batch.items} == {POLICY.system_multiple * POLICY.fit_min_s}
    assert {item.budget.predict_s for item in batch.items} == {POLICY.fit_min_s}
    assert context.configs_of("ToySystem") == 5, "the toy's list of five configs caps its count"

    register_method(MethodEntry("Generated", ToySystem, lambda position: {"folds": 3 + position}), replace=True)
    assert context.configs_of("Generated") == 25
    lite = context.plan(["Generated"], splits="lite", datasets=["toy_reg"], uncertified="a test")
    assert sorted(item.config for item in lite.items) == list(range(25))
    assert {(item.repeat, item.fold) for item in lite.items} == {(0, 0)}

    short = {
        "splits": SplitSet("one", tasks=lambda spec: spec.name == "toy_multi"),
        "budget": BudgetPolicy(a=1.0, b=1.0, fit_min_s=60.0, fit_max_s=60.0),
        "configs": 1,
        "uncertified": "a test",
    }
    with pytest.raises(ValueError, match="another budget policy than the arena's is a study"):
        context.plan(["ToySystem"], **short)
    study = context.plan(["ToySystem"], **short, study_name="short")
    assert {(item.task.name, item.budget.predict_s) for item in study.items} == {("toy_multi", 60.0)}
    assert {item.study_name for item in study.items} == {"short"}
    assert {item.study_name for item in lite.items} == {""}


def test_a_method_without_a_certificate_is_planned_only_with_a_reason_that_the_batch_keeps(context, tmp_path):
    with pytest.raises(CertificateError, match="ToySystem: it has no certificate"):
        context.plan(["ToySystem"])
    with pytest.raises(CertificateError, match="ToySystem: it has no certificate"):
        context.plan(["ToySystem"], uncertified=" ")  # an empty reason is none

    batch = context.plan(["ToySystem"], datasets=["toy_reg"], uncertified="a smoke run")
    assert batch.uncertified == {"ToySystem": "a smoke run (it has no certificate)"}
    assert {item.certificate for item in batch.items} == {""}
    batch.save(tmp_path / "batch.jsonl")
    assert WorkBatch.load(tmp_path / "batch.jsonl") == batch


def test_items_and_records_state_the_certificate_their_method_was_planned_under(context, tmp_path):
    key = _certify(context.certificates, "ToySystem")

    batch = context.plan(["ToySystem"], splits="lite", datasets=["toy_binary"], configs=1)
    (item,) = batch.items
    assert (item.certificate, batch.uncertified) == (key, {})
    assert context.certificate("ToySystem").key == key

    record = run_item(item, env=RunEnv(out=tmp_path / "items", scratch=tmp_path / "scratch"))
    assert record.status == "ok"
    assert record.versions.certificate == key
    assert dataclasses.replace(item, certificate="").key == item.key, "the certificate is no part of the item's path"


def test_a_failing_gate_a_missing_tier_and_a_changed_method_keep_a_method_out_of_a_plan(context):
    _certify(context.certificates, "ToyCalibrated", status="fail")
    with pytest.raises(CertificateError, match=r"the gates \['ignores_test_labels'\] of its newest certificate"):
        context.plan(["ToyCalibrated"])

    key = _certify(context.certificates, "ToySystem")
    both = TabArenaV0pt2Context(RELEASE, certificates=context.certificates, certify_tiers=("fast", "contamination"))
    with pytest.raises(CertificateError, match=rf"{key} has no result of the tiers \['contamination'\]"):
        both.plan(["ToySystem"])

    register_method(MethodEntry(name="ToySystem", cls=ToySystem, configs=({}, {"folds": 7})), replace=True)
    with pytest.raises(CertificateError, match=rf"{key} is stale \(method.configs changed\)"):
        context.plan(["ToySystem"])
    assert context.plan(["ToySystem"], configs=1, uncertified="a study").uncertified["ToySystem"].startswith("a study")


def test_a_study_the_arena_names_is_planned_with_its_change_on_the_tasks_it_runs_on(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch, temporal=True)
    context = TabArenaV0pt2Context(RELEASE, certificates=tmp_path / "certificates")
    options = {"configs": 1, "uncertified": "a test"}

    forward = context.plan_study("temporal-forward-windows", ["ToySystem"], **options)

    assert {item.task.name for item in forward.items} == {"toy_time", "toy_time_gap"}
    assert {item.study_name for item in forward.items} == {"temporal-forward-windows"}
    stored = forward.items[0].study
    assert stored["validation"]["id"] == "default_validation", "an item states the element as its reference"
    assert stored["validation"]["params"]["temporal"] == "forward"
    forward.save(tmp_path / "batch.json")
    assert WorkBatch.load(tmp_path / "batch.json") == forward
    assert settings_of(ToySystem, {}, stored).pipeline.validation == DefaultValidation(temporal="forward")

    with_gap = context.plan_study("temporal-gap", ["ToySystem"], **options)
    assert {item.task.name for item in with_gap.items} == {"toy_time_gap"}, "without a gap the change changes nothing"
    one = context.plan_study("temporal-forward-windows", ["ToySystem"], datasets=["toy_time", "toy_reg"], **options)
    assert {item.task.name for item in one.items} == {"toy_time"}

    with pytest.raises(ValueError, match="runs on no task"):
        context.plan_study("temporal-entities-together", ["ToySystem"], **options)
    with pytest.raises(KeyError, match="names no study"):
        context.plan_study("other", ["ToySystem"], **options)
    assert all(plan.question.endswith("?") for plan in STUDY_PLANS.values())


def test_the_smoke_study_plans_the_first_split_of_every_task_under_its_own_short_budget(context):
    smoke = STUDY_PLANS["smoke"]
    register_method(MethodEntry("Generated", ToySystem, lambda position: {"folds": 3 + position}), replace=True)

    batch = context.plan_study("smoke", ["ToySystem", "Generated"], uncertified="a test")

    assert len(batch.items) == 2 * 3, "two methods, the first split of three tasks, the default config"
    assert {(item.repeat, item.fold, item.config, item.study_name) for item in batch.items} == {(0, 0, 0, "smoke")}
    assert smoke.budget.system_multiple == 1.0, "a system gets the limit of a fit"
    assert {item.budget.fit_s for item in batch.items} == {1_800.0}
    on_leaderboard = context.plan(["ToySystem"], splits="lite", uncertified="a test")
    assert {item.test_sample for item in on_leaderboard.items} == {None}, "the leaderboard predicts every test row"
    sampled = {"max_rows": SMOKE_ROWS, "max_cells": SMOKE_CELLS, "min_rows": SMOKE_MIN_ROWS}
    assert all(item.test_sample == sampled for item in batch.items), "the test side under the bounds of the train side"
    assert {item.budget.predict_s for item in batch.items} == {1_800.0}, "so a prediction gets the limit of a fit"
    assert {item.machine for item in batch.items} == {"default"}
    plain = SimpleNamespace(features=range(400), columns=lambda kind: [], grouping_context="none")
    wide = SimpleNamespace(split_facts=[SimpleNamespace(n_train=200_000)], info=plain)
    on_leaderboard, in_smoke = context.policy.budget(wide), smoke.budget.budget(wide)
    assert (on_leaderboard.predict_s, context.policy.machine(wide)) == (14_400.0, "large"), "80 million train cells"
    texts = SimpleNamespace(features=range(10), grouping_context="none")
    texts.columns = lambda kind: ["note", "title"] if kind == "text" else []
    worded = SimpleNamespace(split_facts=[SimpleNamespace(n_train=100_000)], info=texts)
    as_shipped = dataclasses.replace(context.policy, features=None)
    assert (as_shipped.cells(worded), as_shipped.machine(worded)) == (1_000_000, "default")
    assert (context.policy.cells(worded), context.policy.machine(worded)) == (7_200_000, "large"), (
        "the arena counts the columns a model gets: two text columns are 64"
    )
    assert (in_smoke.fit_s, in_smoke.predict_s, smoke.budget.machine(wide)) == (1_800.0, 1_800.0, "default"), (
        "no task of the smoke study needs the large machine"
    )
    assert smoke.test_sample.size(1_000_000, 400) == 2_500 and smoke.test_sample.size(300, 400) == 300
    pipeline = settings_of(ToySystem, {}, batch.items[0].study).pipeline
    assert pipeline.validation == DefaultValidation(folds=3)
    small = StratifiedSubsample(max_rows=SMOKE_ROWS, max_cells=SMOKE_CELLS, min_rows=SMOKE_MIN_ROWS)
    assert pipeline.sampler == small, "every method fits the same small sample"

    counts = {"ToySystem": 9, "Generated": 2}
    more = context.plan_study("smoke", ["ToySystem", "Generated"], configs=counts, splits="full", uncertified="a test")
    per_method = {name: {item.config for item in more.items if item.method == name} for name in counts}
    assert per_method == {"ToySystem": set(range(5)), "Generated": {0, 1}}, "a shorter list runs whole"
    assert len(more.items) == (5 + 2) * 3 * 3, "every split when the plan names the full splits"

    of_smoke = context.of_study("smoke", n_configs={"Generated": 2})
    assert of_smoke.policy == smoke.budget
    assert (of_smoke.configs_of("Generated"), of_smoke.configs_of("ToySystem")) == (2, 1)
    assert len(of_smoke.planned("Generated", "lite")) == 3 * 2
    assert context.of_study("smoke").configs_of("Generated") == 1
    assert context.of_study("temporal-gap").policy == context.policy
    with pytest.raises(KeyError, match="names no study"):
        context.of_study("other")
