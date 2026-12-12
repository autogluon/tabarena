"""The scores of one result against the other results of its task.

Each function takes results with one row per method and task (or method, task and seed) and gives one value per
row, computed within the groups that ``by`` names. They are the one place these scores are defined:
:class:`~bencheval.evaluator.BenchmarkEvaluator` aggregates them into a leaderboard, and code that needs a score
per row calls them directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._common import IMPROVABILITY, LOSS_RESCALED, NORMALIZED_ERROR, RANK

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

NORMALIZED_ERROR_FLOOR = 1e-5
"""The smallest gap between the baseline and the best error that a normalized error divides by."""


def rank_per_task(data: pd.DataFrame, by: Sequence[str] | str, *, error: str = "metric_error") -> pd.Series:
    """The rank of each row among the rows of its task: 1 for the lowest error, ties share the average rank.

    Args:
        data: Results with the columns of ``by`` and ``error``.
        by: The columns that identify a task, with the seed when ranks are per seed.
        error: The error column.

    Returns:
        The ranks, on the index of ``data``.
    """
    rank = data.groupby(_columns(by), sort=False)[error].rank(method="average", ascending=True)
    return rank.rename(RANK)


def improvability_per_task(data: pd.DataFrame, by: Sequence[str] | str, *, error: str = "metric_error") -> pd.Series:
    """How far each row is from the best of its task: ``1 - best_error / error``.

    It is 0 for the best row and approaches 1 as the error grows. A row with an error of 0 is the best of its
    task and has 0.

    Args:
        data: Results with the columns of ``by`` and ``error``.
        by: The columns that identify a task, with the seed when the best is per seed.
        error: The error column.

    Returns:
        The improvability in [0, 1], on the index of ``data``.
    """
    best = data.groupby(_columns(by))[error].transform("min")
    return (1 - best / data[error]).fillna(0).rename(IMPROVABILITY)


def rescaled_loss_per_task(data: pd.DataFrame, by: Sequence[str] | str, *, error: str = "metric_error") -> pd.Series:
    """Each error between the best and the worst of its task: ``(error - best) / (worst - best)``.

    It is 0 for the best row and 1 for the worst. On a task where every row has the same error it is 0.

    Args:
        data: Results with the columns of ``by`` and ``error``.
        by: The columns that identify a task, with the seed when the range is per seed.
        error: The error column.

    Returns:
        The rescaled loss in [0, 1], on the index of ``data``.
    """
    grouped = data.groupby(_columns(by))[error]
    best, worst = grouped.transform("min"), grouped.transform("max")
    return ((data[error] - best) / (worst - best)).fillna(0).rename(LOSS_RESCALED)


def normalized_error_per_task(
    data: pd.DataFrame,
    by: Sequence[str] | str,
    *,
    error: str = "metric_error",
    method: str = "method",
    baseline: str | None = None,
) -> pd.Series:
    """Each error between the best of its task and a baseline: ``(error - best) / (baseline - best)``, clipped
    to [0, 1].

    It is 0 for the best row, and 1 for the baseline and for every row that is worse. The baseline is the median
    error of the task, or the lowest error of one named method on it. The divisor is at least
    :data:`NORMALIZED_ERROR_FLOOR`.

    Args:
        data: Results with the columns of ``by``, ``error`` and, with a named baseline, ``method``.
        by: The columns that identify a task, with the seed when the range is per seed.
        error: The error column.
        method: The method column; read only with a named baseline.
        baseline: The method whose error is the baseline; the median of the task when ``None``.

    Returns:
        The normalized error in [0, 1], on the index of ``data``. It is missing on a task where the named
        baseline has no row.

    Raises:
        ValueError: The named baseline is not a method of ``data``.
    """
    by = _columns(by)
    best = data.groupby(by)[error].transform("min")
    if baseline is None:
        reference = data.groupby(by)[error].transform("median")
    else:
        rows = data[data[method] == baseline]
        if rows.empty:
            raise ValueError(f"the baseline {baseline!r} is not a method of the results.")
        lowest = rows.groupby(by)[error].min().rename("_baseline").reset_index()
        reference = data[by].merge(lowest, on=by, how="left")["_baseline"].set_axis(data.index)
    scaled = (data[error] - best) / np.clip(reference - best, a_min=NORMALIZED_ERROR_FLOOR, a_max=None)
    return scaled.clip(0, 1).rename(NORMALIZED_ERROR)


def _columns(by: Sequence[str] | str) -> list[str]:
    return [by] if isinstance(by, str) else list(by)
