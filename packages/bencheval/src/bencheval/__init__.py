"""Benchmark evaluation: a leaderboard with Elo, ranks, win rates and improvability from a table of results.

The public names are importable from the package and are loaded on first use, so ``import bencheval`` does not
import scipy or scikit-learn::

    from bencheval import BenchmarkEvaluator, impute, load_example_results

    leaderboard = BenchmarkEvaluator(seed_column="seed").leaderboard(load_example_results())

The modules behind them:

``evaluator``
    :class:`BenchmarkEvaluator` and the types of a custom leaderboard column.
``schema``
    The dataframe contracts and their checks.
``imputation``
    Values for the runs that have no result.
``metrics``
    The scores of one result against the other results of its task.
``elo_utils``, ``winrate_utils``
    Elo and win rates.
``split_allocation``, ``task_analysis``
    How many splits a task needs, and two methods compared task by task.
``plotting``
    Plots; they need the ``plot`` extra.
``example``
    A small results table to try the package on.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "BenchmarkEvaluator": "evaluator",
    "LeaderboardContext": "evaluator",
    "LeaderboardMetric": "evaluator",
    "MetricSpec": "evaluator",
    "EloHelper": "elo_utils",
    "ResultsSchema": "schema",
    "SchemaError": "schema",
    "check_datasets": "schema",
    "check_methods": "schema",
    "check_results": "schema",
    "check_splits": "schema",
    "missing_results": "schema",
    "mixed_metrics": "schema",
    "ImputationPolicy": "imputation",
    "common_tasks": "imputation",
    "impute": "imputation",
    "imputed_share": "imputation",
    "improvability_per_task": "metrics",
    "normalized_error_per_task": "metrics",
    "rank_per_task": "metrics",
    "rescaled_loss_per_task": "metrics",
    "compute_winrate": "winrate_utils",
    "compute_winrate_matrix": "winrate_utils",
    "compute_weighted_mean_by_task": "mean_utils",
    "cost_weighted_path": "split_allocation",
    "splits_needed": "split_allocation",
    "compare_methods_per_task": "task_analysis",
    "seed_agreement_per_task": "task_analysis",
    "load_example_datasets": "example",
    "load_example_results": "example",
}
"""Each public name and the module that defines it."""

__all__ = [
    "BenchmarkEvaluator",
    "EloHelper",
    "ImputationPolicy",
    "LeaderboardContext",
    "LeaderboardMetric",
    "MetricSpec",
    "ResultsSchema",
    "SchemaError",
    "check_datasets",
    "check_methods",
    "check_results",
    "check_splits",
    "common_tasks",
    "compare_methods_per_task",
    "compute_weighted_mean_by_task",
    "compute_winrate",
    "compute_winrate_matrix",
    "cost_weighted_path",
    "improvability_per_task",
    "impute",
    "imputed_share",
    "load_example_datasets",
    "load_example_results",
    "missing_results",
    "mixed_metrics",
    "normalized_error_per_task",
    "rank_per_task",
    "rescaled_loss_per_task",
    "seed_agreement_per_task",
    "splits_needed",
]


def __getattr__(name: str) -> Any:
    """Load a public name from its module on first use."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
