"""A planned run from a release to records: plan, the batch in the store, the mirror, staged items, progress."""

from __future__ import annotations

import numpy as np
from data_foundry.release import RELEASE_STORE_ENV, build_release
from data_foundry.task import source_from_frame
from tabflow.progress import progress

from tabarena.run import BudgetPolicy, plan, prepare
from tabflow import Queue, work
from tests.tabarena.run.helpers import toy_frame
from tests.tabflow.conftest import FAST

RELEASE = "Toy-v1@2026.12.1"


def _source(name: str, problem: str, metric: str, n: int):
    rows = np.arange(n)
    splits = [(rows[rows % 3 != k], rows[rows % 3 == k]) for k in range(3)]
    return source_from_frame(
        toy_frame(n, problem=problem), name=name, target="y", metric=metric, splits=splits, problem_type=problem
    )


def test_a_planned_run_goes_from_a_release_to_records_through_the_mirror(flow, monkeypatch):
    released, mirror = flow.tmp / "released", flow.tmp / "mirror"
    build_release(
        RELEASE, [_source("toy_a", "binary", "roc_auc", 240), _source("toy_b", "regression", "rmse", 180)], released
    )
    monkeypatch.setenv(RELEASE_STORE_ENV, str(released))
    policy = BudgetPolicy(a=1.0, b=0.5, fit_min_s=20.0, fit_max_s=60.0, setup_s=30.0)

    batch = plan(RELEASE, ["ForkToy"], policy=policy, configs=1)
    flow.store.save_batch(batch)
    prepare(batch, mirror)
    monkeypatch.delenv(RELEASE_STORE_ENV)  # a worker reads the mirror and nothing else
    queue = Queue(flow.store, owner="worker")
    ended = work(
        queue,
        mirror,
        local=flow.tmp / "local",
        stage_to=flow.tmp / "staged",
        benchmark_s=0.02,
        handle_signals=False,
        **FAST,
    )

    assert ended == 0
    assert len(batch.items) == 6
    assert {(item.task.name, item.task.release) for item in batch.items} == {("toy_a", RELEASE), ("toy_b", RELEASE)}
    assert all(20.0 <= i.budget.predict_s <= 60.0 and i.budget.fit_s == 4 * i.budget.predict_s for i in batch.items)
    assert dict(progress(flow.store).counts["ForkToy"]) == {"done": 6}
    record = flow.store.record(batch.items[0])
    assert (record.data.release, record.versions.lock_hash) == (RELEASE, batch.lock_hash)
    assert record.data.manifest_sha256
    assert (flow.tmp / "staged" / "data").is_dir(), "the tasks were copied to the worker's disk before they were read"
