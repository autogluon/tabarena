"""Two methods on every task, and how much the seeds of a task agree."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bencheval.task_analysis import compare_methods_per_task, pairwise_seed_agreement, seed_agreement_per_task


def _results() -> pd.DataFrame:
    errors = {
        ("t1", "A"): [0.1, 0.2, 0.3],
        ("t1", "B"): [0.2, 0.4, 0.3],
        ("t1", "C"): [0.5, 0.1, 0.6],
        ("t2", "A"): [0.4, 0.4, 0.4],
        ("t2", "B"): [0.2, 0.2, 0.2],
        ("t2", "C"): [0.3, 0.5, 0.1],
    }
    rows = [
        {"task": task, "method": method, "seed": seed, "metric_error": error}
        for (task, method), values in errors.items()
        for seed, error in enumerate(values)
    ]
    return pd.DataFrame(rows)


def test_two_methods_are_compared_on_every_task():
    stats = compare_methods_per_task(_results(), method_a="A", method_b="B").set_index("task")

    first = stats.loc["t1"]
    assert (first.n_splits, first.winner_by_mean) == (3, "A")
    assert first.mean_diff_A_minus_B == pytest.approx(-0.1)
    assert (first.win_rate_A, first.tie_rate, first.loss_rate_A) == pytest.approx((2 / 3, 1 / 3, 0))
    assert first.mean_rel_impr_A_vs_B == pytest.approx((0.5 + 0.5 + 0) / 3)
    assert first.z_score_mean_diff == pytest.approx(-0.1 / (0.1 / np.sqrt(3)))
    second = stats.loc["t2"]
    assert second.winner_by_mean == "B" and np.isnan(second.z_score_mean_diff), "every seed has the same difference"

    unpaired = _results().query("not (method == 'B' and task == 't1' and seed == 2)")
    assert compare_methods_per_task(unpaired, method_a="A", method_b="B").set_index("task").n_splits["t1"] == 2
    with pytest.raises(ValueError, match="missing columns"):
        compare_methods_per_task(_results().drop(columns="seed"), method_a="A", method_b="B")


def test_the_agreement_of_the_seeds_of_a_task():
    data = _results()
    first = pairwise_seed_agreement(data[data.task == "t1"])
    # A-B: 2 wins and a tie, 5/6. A-C: 2 of 3. B-C: 2 of 3.
    assert first["avg_pairwise_agreement"] == pytest.approx((5 / 6 + 2 / 3 + 2 / 3) / 3)
    assert (first["n_methods"], first["n_splits"]) == (3.0, 3.0)
    ignored = pairwise_seed_agreement(data[data.task == "t1"], tie_policy="ignore")
    assert ignored["avg_pairwise_agreement"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)
    strict = pairwise_seed_agreement(data[data.task == "t1"], tie_policy="count_as_disagree")
    assert strict["avg_pairwise_agreement"] == pytest.approx((2 / 3 + 2 / 3 + 2 / 3) / 3)
    assert np.isnan(pairwise_seed_agreement(data[(data.task == "t1") & (data.seed == 0)])["avg_pairwise_agreement"])
    with pytest.raises(ValueError, match="tie_policy must be one of"):
        pairwise_seed_agreement(data[data.task == "t1"], tie_policy="none")

    per_task = seed_agreement_per_task(data).set_index("task")
    assert per_task.avg_pairwise_agreement["t1"] == pytest.approx(first["avg_pairwise_agreement"])
    assert per_task.avg_pairwise_agreement["t2"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)
