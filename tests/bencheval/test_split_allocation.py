"""Split allocation on bencheval's own column names; the arena wrappers are tested in tabarena."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bencheval.evaluator import BenchmarkEvaluator
from bencheval.split_allocation import (
    bootstrap_disagreement,
    cost_weighted_path,
    lite_allocation,
    per_split_ranks,
    runtime_s,
    split_costs,
    split_noise,
    splits_needed,
    stability_rule_counts,
)


def _results(errors: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per-split results from ``{task: array (n_splits, n_methods)}``."""
    rows = [
        {"task": task, "seed": split, "method": f"m{m}", "metric_error": float(e[split, m])}
        for task, e in errors.items()
        for split in range(e.shape[0])
        for m in range(e.shape[1])
    ]
    return pd.DataFrame(rows)


def test_the_splits_a_reliability_needs():
    assert splits_needed(0.3, 0.8, cap=100) == 10, "0.8 * 0.7 / (0.3 * 0.2) = 9.3, rounded up"
    assert splits_needed(0.7, 0.9, cap=100) == 4
    assert splits_needed(0.5, 0.8, cap=100) == 4, "exactly 4, which floating point puts just above 4"
    assert splits_needed(0.5, 0.9, cap=100) == 9
    assert splits_needed(1.0, 0.9, cap=100) == 1
    assert splits_needed(0.01, 0.9, cap=30) == 30
    assert splits_needed(0.0, 0.9, cap=30) == splits_needed(float("nan"), 0.9, cap=30) == 30
    with pytest.raises(ValueError, match=r"must be in \(0, 1\)"):
        splits_needed(0.5, 1.0, cap=10)

    rule = BenchmarkEvaluator().estimate_folds_for_stable_ordering(0.3, num_folds=3, target_reliability=0.8)
    assert rule["k_required"] == 10
    capped = BenchmarkEvaluator().estimate_folds_for_stable_ordering(0.3, num_folds=3, target_reliability=0.8, cap=6)
    assert capped["k_required"] == 6 and "exceed cap (6)" in " ".join(capped["notes"])


def test_the_greedy_path_prefers_cheap_and_noisy_tasks():
    cost = {"cheap": [1.0] * 10, "expensive": [100.0] * 10, "single": [5.0]}
    start = lite_allocation({task: list(range(len(c))) for task, c in cost.items()})
    path = cost_weighted_path(start, cost, dict.fromkeys(cost, 1.0), targets=[3, 6, 21, 50])

    assert path[3] == start and sum(path[6].values()) == 6
    assert (path[6]["cheap"], path[6]["expensive"]) == (4, 1)
    assert path[21] == {"cheap": 10, "expensive": 10, "single": 1} == path[50]
    assert runtime_s({"cheap": 2, "single": 1}, cost) == 7.0
    noisy = cost_weighted_path({"a": 1, "b": 1}, {"a": [1.0] * 20, "b": [1.0] * 20}, {"a": 2.0, "b": 1.0}, [12])
    assert noisy[12]["a"] > noisy[12]["b"]


def test_ranks_noise_cost_and_the_scores_of_an_allocation_read_named_columns():
    rng = np.random.default_rng(0)
    results = _results({"a": rng.random((6, 4)), "b": rng.random((6, 4)), "one": rng.random((1, 4))})
    splits = {"a": list(range(6)), "b": list(range(6)), "one": [0]}
    ranks = per_split_ranks(results)
    assert per_split_ranks(_results({"t": np.array([[0.1, 0.1, 0.3]])}))["rank"].tolist() == [1.5, 1.5, 3.0]

    sigma = split_noise(ranks, splits)
    assert sigma["one"] == pytest.approx(np.median([sigma["a"], sigma["b"]]))
    disagreement = bootstrap_disagreement(ranks, splits, {"a": 1, "b": 6, "one": 1}, pairs=50)
    assert disagreement["b"] < disagreement["a"] and np.isnan(disagreement["one"])
    counts = stability_rule_counts(ranks, splits, cap=4)
    assert counts["one"] == 1 and 1 <= counts["a"] <= 4

    timed = results.assign(time_train_s=2.0, time_infer_s=np.where(results.method == "m0", np.nan, 1.0))
    assert split_costs(timed, {"a": [0, 1], "one": [0, 5]}) == {"a": [11.0, 11.0], "one": [11.0, 0.0]}

    renamed = results.rename(columns={"task": "dataset", "seed": "fold"})
    other = per_split_ranks(renamed, task="dataset", split="fold")
    assert other["rank"].tolist() == ranks["rank"].tolist()
    assert split_noise(other, splits, task="dataset", split="fold") == sigma
    assert stability_rule_counts(other, splits, cap=4, task="dataset", split="fold") == counts
