"""The per-task scores, and that the evaluator computes them through the same functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bencheval.evaluator import BenchmarkEvaluator
from bencheval.metrics import (
    improvability_per_task,
    normalized_error_per_task,
    rank_per_task,
    rescaled_loss_per_task,
)


@pytest.fixture
def data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "method": ["A", "B", "C", "A", "B", "C", "A", "B", "C"],
            "task": ["t1"] * 3 + ["t2"] * 3 + ["t3"] * 3,
            "metric_error": [0.1, 0.2, 0.4, 0.3, 0.3, 0.6, 0.0, 0.0, 0.0],
        }
    )


def test_each_score_is_computed_within_the_task(data):
    assert rank_per_task(data, "task").tolist() == [1, 2, 3, 1.5, 1.5, 3, 2, 2, 2]
    assert improvability_per_task(data, "task").tolist() == pytest.approx([0, 0.5, 0.75, 0, 0, 0.5, 0, 0, 0])
    assert rescaled_loss_per_task(data, "task").tolist() == pytest.approx([0, 1 / 3, 1, 0, 0, 1, 0, 0, 0])
    assert [s.name for s in (rank_per_task(data, "task"), improvability_per_task(data, ["task"]))] == [
        "rank",
        "improvability",
    ]


def test_the_normalized_error_runs_from_the_best_to_a_baseline(data):
    by_median = normalized_error_per_task(data, "task")
    assert by_median.tolist() == pytest.approx([0, 1, 1, 0, 0, 1, 0, 0, 0]), "the median method and worse are 1"
    by_method = normalized_error_per_task(data, "task", baseline="C")
    assert by_method.tolist() == pytest.approx([0, 1 / 3, 1, 0, 0, 1, 0, 0, 0])
    assert normalized_error_per_task(data[data.task != "t3"], ["task"], baseline="B").iloc[2] == 1.0

    partial = data[~((data.method == "C") & (data.task == "t2"))]
    assert np.isnan(normalized_error_per_task(partial, "task", baseline="C")[partial.task == "t2"]).all()
    with pytest.raises(ValueError, match="the baseline 'Z' is not a method"):
        normalized_error_per_task(data, "task", baseline="Z")


def test_the_evaluator_scores_rows_with_the_same_functions(data):
    evaluator = BenchmarkEvaluator(columns_to_agg_extra=None)
    per_task = evaluator.compute_results_per_task(data)
    for column, function in (
        ("rank", rank_per_task),
        ("improvability", improvability_per_task),
        ("loss_rescaled", rescaled_loss_per_task),
    ):
        pd.testing.assert_series_equal(per_task[column], function(per_task, "task"))
