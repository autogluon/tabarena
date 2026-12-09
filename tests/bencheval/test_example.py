"""The example tables bencheval ships."""

from __future__ import annotations

import pytest

from bencheval import (
    BenchmarkEvaluator,
    ResultsSchema,
    SchemaError,
    check_datasets,
    check_results,
    load_example_datasets,
    load_example_results,
    missing_results,
)

SCHEMA = ResultsSchema(seed="seed")


def test_the_complete_results_meet_the_contract():
    results = load_example_results()

    check_results(results, SCHEMA)
    assert list(results.columns) == ["method", "task", "seed", "metric_error", "time_train_s", "time_infer_s"]
    assert (results.method.nunique(), results.task.nunique(), sorted(results.seed.unique())) == (8, 8, [0, 1, 2])
    assert len(results) == 8 * 8 * 3


def test_all_results_have_the_gap_of_the_method_without_regression():
    results = load_example_results(complete=False)
    datasets = load_example_datasets()

    check_datasets(datasets, results=results)
    assert datasets.groupby("problem_type").metric.agg(["size", "first"]).to_dict("index") == {
        "binary": {"size": 4, "first": "roc_auc"},
        "multiclass": {"size": 4, "first": "log_loss"},
        "regression": {"size": 4, "first": "rmse"},
    }
    missing = missing_results(results, SCHEMA)
    assert set(missing.method) == {"TabICL (default)"}
    assert set(missing.task) == set(datasets.task[datasets.problem_type == "regression"])
    assert len(missing) == 4 * 3 and len(results) == 8 * 12 * 3 - len(missing)
    with pytest.raises(SchemaError, match="12 results are missing"):
        check_results(results, SCHEMA)


def test_the_complete_results_give_a_leaderboard():
    leaderboard = BenchmarkEvaluator(seed_column="seed").leaderboard(load_example_results())

    assert len(leaderboard) == 8
    assert leaderboard["rank"].is_monotonic_increasing
    assert leaderboard["rank"].sum() == pytest.approx(8 * 9 / 2)
