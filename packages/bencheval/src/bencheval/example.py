"""A small results table to try the package on.

The tables are results of TabArena-v0.1: the default config of eight methods on twelve datasets, four each for
binary classification (scored by ROC AUC), multiclass classification (log loss) and regression (RMSE), on the
first three folds of every dataset. The error is ``1 - AUC``, the log loss or the RMSE, so lower is better.

TabICL has no result on the four regression tasks, because the version that was run fits classification only.
That gap is real, and :func:`bencheval.imputation.impute` is how a leaderboard deals with it.
"""

from __future__ import annotations

from importlib import resources

import pandas as pd


def _read(name: str) -> pd.DataFrame:
    with resources.as_file(resources.files("bencheval") / "data" / name) as path:
        return pd.read_csv(path)


def load_example_results(*, complete: bool = True) -> pd.DataFrame:
    """The example results: one row per method, task and seed.

    Args:
        complete: Keep only the tasks on which every method has a result for every seed: the eight
            classification tasks, 192 rows. ``False`` returns all twelve tasks, 276 rows, where TabICL lacks the
            regression tasks.

    Returns:
        The columns ``method``, ``task``, ``seed``, ``metric_error``, ``time_train_s`` and ``time_infer_s``.
    """
    results = _read("example_results.csv")
    if not complete:
        return results
    runs = results.groupby("task")["method"].size()
    full = results["method"].nunique() * results.groupby("task")["seed"].nunique()
    return results[results["task"].isin(runs.index[runs == full])].reset_index(drop=True)


def load_example_datasets() -> pd.DataFrame:
    """The tasks of the example results: one row per task with its ``problem_type`` and its ``metric``."""
    return _read("example_datasets.csv")
