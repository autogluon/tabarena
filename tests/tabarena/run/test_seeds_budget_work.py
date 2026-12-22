from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from data_foundry.task import TaskRef

from tabarena.pipeline import DEFAULT_FEATURES
from tabarena.run import Budget, BudgetPolicy, Seeds, WorkBatch, WorkItem, deadline

from .helpers import toy_task

# The derivation is frozen: these values hold for every release.
SEED_TABLE = {
    (1307086681, 0, 0, 0, 0): (482732168, 930940222, 4267362),
    (1307086681, 0, 1, 0, 0): (39205625, 946902454, 391813065),
    (1307086681, 2, 3, 17, 0): (117833036, 1073433911, 1043490821),
    (1307086681, 0, 0, 0, 3): (944810605, 34841571, 262685081),
    (42, 1, 0, 200, 0): (474123357, 941755935, 1043828719),
}


def test_the_seed_derivation_is_frozen():
    for (root, repeat, fold, config, replicate), expected in SEED_TABLE.items():
        seeds = Seeds.derive(root, repeat, fold, config, replicate)
        assert (seeds.data, seeds.model, seeds.refit) == expected, (root, repeat, fold, config, replicate)


def test_seeds_follow_the_rules_of_the_leaderboard():
    a, b = Seeds.derive(7, 0, 0, 0), Seeds.derive(7, 0, 0, 5)
    assert a.data == b.data  # every config of a method shares its inner folds
    assert a.model != b.model
    assert Seeds.derive(7, 0, 1, 0).data != a.data  # the data seed follows the outer split
    assert Seeds.derive(7, 0, 0, 0, replicate=1).data != a.data
    assert a.refit not in (a.model, a.data)
    assert a.children(3, vary=True) == (a.model, a.model + 1, a.model + 2)
    assert a.children(3, vary=False) == (a.model,) * 3
    assert (a.final(vary=True), a.final(vary=False)) == (a.refit, a.model)  # one seed stays one seed
    assert Seeds.derive(7, 0, 0, 0) == a
    seeds = [Seeds.derive(root, 0, 0, c) for root in range(50) for c in range(50)]
    assert all(0 <= s.model < 2**30 and 0 <= s.data < 2**30 and 0 <= s.refit < 2**30 for s in seeds)
    assert len({s.model for s in seeds}) > 2_450
    by_hand = np.random.SeedSequence([7, 0, 0, 0]).generate_state(1, dtype=np.uint32)[0] >> 2
    assert a.data == int(by_hand)


def test_a_budget_follows_the_cells_of_the_task(tmp_path):
    spec = toy_task(tmp_path, n=240).spec
    cells = 160 * 3
    policy = BudgetPolicy(a=10.0, b=1.0, fit_min_s=100.0, fit_max_s=100_000.0)
    assert policy.budget(spec) == Budget(fit_s=10.0 * cells, predict_s=10.0 * cells)
    assert BudgetPolicy(a=1e-9, b=1.0).budget(spec).fit_s == 3_600.0
    for crossed in ({"fit_min_s": 9.0, "fit_max_s": 7.0}, {"fit_max_s": 5.0}, {"fit_min_s": -1.0}):
        with pytest.raises(ValueError, match="0 <= fit_min_s <= fit_max_s"):
            BudgetPolicy(a=1.0, b=1.0, **crossed)
    assert BudgetPolicy(a=1e9, b=1.0).budget(spec).fit_s == 36_000.0
    system = policy.budget(spec, system=True)
    assert (system.fit_s, system.predict_s) == (4 * 10.0 * cells, 10.0 * cells)
    fixed = dataclasses.replace(policy, predict=600.0, part_caps={"sampler": 60.0}).budget(spec)
    assert (fixed.predict_s, fixed.limit("sampler"), fixed.limit("features")) == (600.0, 60.0, None)
    assert dataclasses.replace(policy, predict=None).budget(spec).predict_s is None
    # a policy for the fits of a sample that takes the predict limit of another policy, which reads the whole task
    sampled = BudgetPolicy(a=0.0, b=1.0, fit_min_s=50.0, fit_max_s=50.0, predict=policy, system_multiple=1.0)
    assert sampled.budget(spec) == Budget(fit_s=50.0, predict_s=10.0 * cells)
    assert sampled.budget(spec, system=True) == Budget(fit_s=50.0, predict_s=10.0 * cells)
    assert deadline(1_000.0, grace_s=120.0) == pytest.approx(1_220.0)
    assert deadline(None) is None


def test_the_size_of_a_task_counts_the_columns_the_feature_steps_of_the_policy_hand_a_model():
    kinds = {"numeric": ["a", "b"], "text": ["note", "title"]}
    info = SimpleNamespace(features=["a", "b", "note", "title"], columns=lambda kind: kinds.get(kind, []))
    info.grouping_context = "none"
    spec = SimpleNamespace(split_facts=[SimpleNamespace(n_train=100), SimpleNamespace(n_train=90)], info=info)
    shipped = BudgetPolicy(a=1.0, b=1.0, fit_min_s=0.0, large_above_cells=1_000)
    counted = dataclasses.replace(shipped, features=DEFAULT_FEATURES)

    assert (shipped.cells(spec), counted.cells(spec)) == (100 * 4, 100 * (2 + 2 * 32))
    assert (shipped.machine(spec), counted.machine(spec)) == ("default", "large")
    assert (shipped.budget(spec).fit_s, counted.budget(spec).fit_s) == (400.0, 6_600.0)
    no_text = dataclasses.replace(shipped, features=DEFAULT_FEATURES.without("text"))
    assert no_text.cells(spec) == shipped.cells(spec), "the steps of the policy decide, whatever a method runs"


def test_a_work_batch_round_trips_through_its_file(tmp_path):
    budget = Budget(fit_s=3_600.0, predict_s=3_600.0, part_caps={"sampler": 60.0})
    study = {"validation": {"id": "holdout", "version": 1, "params": {"fraction": 0.2}}, "calibration": None}
    items = (
        WorkItem("LightGBM", 0, TaskRef("credit_g", release="TabArena-v0.2@2026.12.0"), 0, 0, budget),
        WorkItem(
            "LightGBM",
            3,
            TaskRef("credit_g", release="TabArena-v0.2@2026.12.0"),
            1,
            2,
            budget,
            seed_replicate=2,
            study=study,
        ),
        WorkItem("ToySystem", 0, TaskRef("toy", path="/data/toy"), 0, 0, budget, preemptible=False, attempt=1),
    )
    batch = WorkBatch(items=items, release="TabArena-v0.2@2026.12.0", lock_hash="abc", code_sha="def")
    batch.save(tmp_path / "plan" / "batch.jsonl")
    assert WorkBatch.load(tmp_path / "plan" / "batch.jsonl") == batch
    assert [item.key for item in items] == ["credit_g/r0_f0/c0/a0", "credit_g/r1_f2/c3_s2/a0", "toy/r0_f0/c0/a1"]
    assert items[0].retry().attempt == 1
    with pytest.raises(ValueError, match="once"):
        WorkBatch(items=(items[0], items[0]), release="r", lock_hash="", code_sha="")
