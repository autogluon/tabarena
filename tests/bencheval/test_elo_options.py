"""The options of the Elo fit as arguments: the solver and its tolerance, the tie tolerance, the bootstrap seed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bencheval.elo_utils import EloHelper
from bencheval.evaluator import BenchmarkEvaluator


def _results(n_methods: int = 6, n_tasks: int = 12, n_seeds: int = 2, *, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    skill = np.linspace(0.2, 0.6, n_methods)
    rows = [
        {"method": f"m{m}", "task": f"t{t}", "seed": s, "metric_error": float(skill[m] * rng.uniform(0.5, 1.5))}
        for m in range(n_methods)
        for t in range(n_tasks)
        for s in range(n_seeds)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def evaluator() -> BenchmarkEvaluator:
    return BenchmarkEvaluator(seed_column="seed", columns_to_agg_extra=None)


def _elo(evaluator: BenchmarkEvaluator, data: pd.DataFrame, **options) -> pd.DataFrame:
    per_task = evaluator.compute_results_per_task(data, include_seed_col=True)
    return evaluator.compute_elo(per_task, round_decimals=None, **options)


def test_both_solvers_give_the_same_ratings_on_complete_results(evaluator):
    data = _results()
    ranks = _elo(evaluator, data, solver="ranks", BOOTSTRAP_ROUNDS=1, include_quantiles=False)
    battles = _elo(evaluator, data, solver="battles", BOOTSTRAP_ROUNDS=1, include_quantiles=False)
    auto = _elo(evaluator, data, BOOTSTRAP_ROUNDS=1, include_quantiles=False)

    pd.testing.assert_series_equal(ranks.elo, auto.elo)
    assert np.abs(ranks.elo - battles.elo.loc[ranks.index]).max() < 1e-3
    with pytest.raises(ValueError, match="requires every method to have every task"):
        _elo(evaluator, data.iloc[1:], solver="ranks", BOOTSTRAP_ROUNDS=1, include_quantiles=False)
    with pytest.raises(ValueError, match="solver is 'auto', 'ranks' or 'battles', not 'fast'"):
        _elo(evaluator, data, solver="fast")


def test_a_solver_tolerance_reaches_the_fit_on_battles(evaluator):
    data = _results(n_methods=10, n_tasks=30)
    loose = _elo(evaluator, data, solver_tol=1e-1, BOOTSTRAP_ROUNDS=1, include_quantiles=False)
    forced = _elo(evaluator, data, solver="battles", solver_tol=1e-1, BOOTSTRAP_ROUNDS=1, include_quantiles=False)
    tight = _elo(evaluator, data, BOOTSTRAP_ROUNDS=1, include_quantiles=False)

    pd.testing.assert_series_equal(loose.elo, forced.elo)  # a tolerance makes the default fit on battles
    assert np.abs(loose.elo - tight.elo.loc[loose.index]).max() > 1e-3, "a fit that stops early gives other ratings"
    assert EloHelper(solver_tol=0.5)._solver_tol() == 0.5 and EloHelper()._solver_tol() == 1e-10


def test_errors_within_the_tie_tolerance_tie_under_both_solvers(evaluator):
    data = _results(n_methods=4, n_tasks=10, n_seeds=1)
    twin = data[data.method == "m0"].assign(method="twin", metric_error=lambda d: d.metric_error * 1.004)
    data = pd.concat([data, twin], ignore_index=True)

    exact = _elo(evaluator, data, BOOTSTRAP_ROUNDS=1, include_quantiles=False).elo
    assert exact["m0"] > exact["twin"], "m0 is 0.4% better on every task"
    for solver in ("ranks", "battles"):
        tied = _elo(evaluator, data, tie_tol=0.01, solver=solver, BOOTSTRAP_ROUNDS=1, include_quantiles=False).elo
        assert tied["m0"] == pytest.approx(tied["twin"], abs=1e-3), solver
    by_ranks = _elo(evaluator, data, tie_tol=0.05, solver="ranks", BOOTSTRAP_ROUNDS=1, include_quantiles=False).elo
    by_battles = _elo(evaluator, data, tie_tol=0.05, solver="battles", BOOTSTRAP_ROUNDS=1, include_quantiles=False)
    assert np.abs(by_ranks - by_battles.elo.loc[by_ranks.index]).max() < 1e-3

    helper = EloHelper(tie_tol=0.1)
    assert [helper.calc_battle_outcome(*pair) for pair in ((1.0, 1.05), (1.0, 1.2), (1.2, 1.0), (0.0, 0.0))] == [
        "tie",
        "1",
        "2",
        "tie",
    ]
    with pytest.raises(ValueError, match=r"a share of the larger error in \[0, 1\)"):
        EloHelper(tie_tol=1.0)


def test_the_win_count_with_a_tolerance_is_the_pairwise_count():
    rng = np.random.default_rng(1)
    wide = pd.DataFrame(rng.uniform(0.1, 1.0, size=(7, 5)).round(2))
    helper = EloHelper(tie_tol=0.15)
    errors = wide.to_numpy()
    expected = np.zeros_like(errors)
    for unit in range(errors.shape[1]):
        for i, mine in enumerate(errors[:, unit]):
            for j, other in enumerate(errors[:, unit]):
                if i != j:
                    expected[i, unit] += {"1": 1.0, "tie": 0.5, "2": 0.0}[helper.calc_battle_outcome(mine, other)]

    assert helper._wins_per_unit(wide) == pytest.approx(expected)
    plain = EloHelper()
    assert plain._wins_per_unit(wide) == pytest.approx(len(wide) - wide.rank(axis=0).to_numpy())


def test_the_bootstrap_seed_decides_the_intervals(evaluator):
    data = _results()
    one = _elo(evaluator, data, BOOTSTRAP_ROUNDS=20, bootstrap_seed=1)
    same = _elo(evaluator, data, BOOTSTRAP_ROUNDS=20, bootstrap_seed=1)
    other = _elo(evaluator, data, BOOTSTRAP_ROUNDS=20, bootstrap_seed=2)

    pd.testing.assert_frame_equal(one, same)
    pd.testing.assert_series_equal(one.elo, other.elo)  # the point estimate is no draw
    assert not np.allclose(one["elo+"], other["elo+"])
    leaderboard = evaluator.leaderboard(
        data, elo_kwargs={"bootstrap_seed": 2, "BOOTSTRAP_ROUNDS": 20, "round_decimals": None}
    )
    assert np.allclose(leaderboard["elo+"].sort_index(), other["elo+"].sort_index())


def test_a_leaderboard_over_tasks_with_different_metrics_is_flagged(evaluator):
    data = _results(n_methods=3, n_tasks=4, n_seeds=1)
    one_metric = pd.DataFrame({"task": [f"t{t}" for t in range(4)], "metric": "rmse"})
    two_metrics = one_metric.assign(metric=["rmse", "rmse", "log_loss", "roc_auc"])

    assert evaluator.leaderboard(data, datasets=one_metric, include_elo=False).attrs["mixed_metrics"] == []
    leaderboard = evaluator.leaderboard(data, datasets=two_metrics, include_elo=False)
    assert leaderboard.attrs["mixed_metrics"] == ["log_loss", "rmse", "roc_auc"]
    with pytest.warns(UserWarning, match="averages the errors of 3 metrics"):
        evaluator.leaderboard(data, datasets=two_metrics, include_elo=False, include_error=True)
    assert "mixed_metrics" not in evaluator.leaderboard(data, include_elo=False).attrs
    with pytest.raises(ValueError, match="values of 'task' in the results have no row"):
        evaluator.leaderboard(data, datasets=one_metric.iloc[:2], include_elo=False)
