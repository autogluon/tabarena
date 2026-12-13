"""Win rates: the share of comparisons a method wins against another method, or against all others.

Two methods are compared on each task and seed they both ran. The lower error wins and equal errors are half a
win for each. Every task has the same weight, however many seeds it has.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_winrate_matrix(
    results_per_task: pd.DataFrame,
    task_col: str | list[str] = "task",
    method_col: str = "method",
    error_col: str = "error",
    seed_col: str | None = None,
    tie_decimals: int | None = None,
) -> pd.DataFrame:
    """Pairwise win-rate matrix with optional seeding.

    - If seed_col is provided:
        * Compare methods only within the same (task, seed).
        * Each task contributes equally, regardless of #seeds.
    - If seed_col is None:
        * Treat each task as having a single dummy seed.
    - If tie_decimals is set:
        * Round error to this many decimals before comparison so two methods
          that hit the same metric via different code paths (floating-point
          noise in the last few bits) still count as tied. Default None
          preserves the original exact-equality behavior.

    Returns:
    -------
    pd.DataFrame
        Square DataFrame [methods x methods], (i,j) = win-rate of i vs j.
        Diagonal is NaN.
    """
    # If no seed_col, create a dummy one so logic is unified
    if seed_col is None:
        seed_col = "__dummy_seed__"
        results_per_task = results_per_task.copy()
        results_per_task[seed_col] = 0

    if tie_decimals is not None:
        results_per_task = results_per_task.copy()
        results_per_task[error_col] = results_per_task[error_col].round(tie_decimals)

    methods = pd.Index(results_per_task[method_col].unique())
    midx = {m: i for i, m in enumerate(methods)}
    n = len(methods)

    wins_global = np.zeros((n, n), dtype=np.float32)
    matches_global = np.zeros((n, n), dtype=np.float32)

    # Group by task
    for _task, df_task in results_per_task.groupby(task_col, sort=False):
        wins_task = np.zeros((n, n), dtype=np.float32)
        matches_task = np.zeros((n, n), dtype=np.float32)

        seeds = df_task[seed_col].unique()
        n_seeds = len(seeds)

        for _, g in df_task.groupby(seed_col, sort=False):
            idx = g[method_col].map(midx).to_numpy()
            err = g[error_col].to_numpy()

            # this logic ensures infinity values are handled correctly
            err_i = err[:, None]
            err_j = err[None, :]

            # win: err_i < err_j
            wins = (err_i < err_j).astype(np.float32)
            # tie: err_i == err_j
            ties = (err_i == err_j).astype(np.float32)

            block_wins = wins + 0.5 * ties
            np.fill_diagonal(block_wins, 0.0)

            block_matches = np.ones((len(idx), len(idx)), dtype=np.float32)
            np.fill_diagonal(block_matches, 0.0)

            ix = np.ix_(idx, idx)
            wins_task[ix] += block_wins
            matches_task[ix] += block_matches

        # Normalize so each task contributes equally
        if n_seeds > 0:
            wins_task /= n_seeds
            matches_task /= n_seeds

        wins_global += wins_task
        matches_global += matches_task

    with np.errstate(divide="ignore", invalid="ignore"):
        win_rates = wins_global / matches_global
    np.fill_diagonal(win_rates, np.nan)

    # Sort by average win-rate
    avg_wr = np.nanmean(win_rates, axis=1)
    order = np.argsort(-avg_wr)

    win_rates_df = pd.DataFrame(win_rates, index=methods, columns=methods)
    return win_rates_df.iloc[order, order]


def _avg_winrate_from_ranks(
    results_per_task: pd.DataFrame,
    task_col: str | list[str],
    method_col: str,
    error_col: str,
    seed_col: str | None,
) -> pd.Series | None:
    """Average win-rate without building the pairwise matrix, or ``None`` if that is not valid.

    A method's rank on a unit is one plus the number of methods beating it, so it wins
    ``n_methods - rank`` of its ``n_methods - 1`` comparisons there -- ties included at half a win,
    since ranks are averaged over them. Averaging over opponents therefore needs only the ranks, not
    the n x n table that `compute_winrate` would otherwise build and immediately collapse.

    Returns ``None`` unless every method has a result on every unit: with a hole, two methods can
    meet on a different number of units and the per-opponent averages stop sharing a denominator.
    """
    task_cols = list(task_col) if isinstance(task_col, list) else [task_col]
    unit_cols = task_cols if seed_col is None else [*task_cols, seed_col]
    wide = results_per_task.pivot_table(index=method_col, columns=unit_cols, values=error_col)
    if len(wide) < 2 or wide.isna().to_numpy().any():
        return None

    n_methods = len(wide)
    wins_per_unit = n_methods - wide.rank(axis=0, method="average", ascending=True).to_numpy()

    # Each task contributes weight 1 however many seeds it ran, matching `compute_winrate_matrix`.
    task_of_unit = pd.MultiIndex.from_arrays([wide.columns.get_level_values(c) for c in task_cols]).factorize()[0]
    weights = 1.0 / np.bincount(task_of_unit)[task_of_unit]
    n_tasks = task_of_unit.max() + 1

    avg = (wins_per_unit * weights).sum(axis=1) / (n_tasks * (n_methods - 1))
    return pd.Series(avg, index=wide.index)


def compute_winrate(
    results_per_task: pd.DataFrame,
    task_col: str | list[str] = "task",
    method_col: str = "method",
    error_col: str = "error",
    seed_col: str | None = None,
    sort_desc: bool = True,
    tie_decimals: int | None = None,
) -> pd.Series:
    """Average win-rate per method.

    Averaging over opponents needs only each method's rank on each unit, so on a complete schedule
    this reads the answer off the ranks instead of building the n x n matrix and collapsing it.
    Falls back to `compute_winrate_matrix` when that shortcut does not apply. Seeding and task
    weighting behave identically either way.

    Parameters
    ----------
    results_per_task : pd.DataFrame
        Must contain task, method, and error columns.
    task_col : str or list[str], default="task"
        Column(s) identifying tasks.
    method_col : str, default="method"
        Column identifying methods.
    error_col : str, default="error"
        Column with error values.
    seed_col : str or None, default=None
        Column indicating random seeds for tasks. If None, tasks are treated
        as having a single dummy seed.
    sort_desc : bool, default=True
        If True, return methods sorted from highest to lowest avg win-rate.

    Returns:
    -------
    pd.Series
        Index = methods, Values = average win-rate.
    """
    avg_wr = None
    if tie_decimals is None:
        # Rounding for ties changes which comparisons are equal, so only the exact path shortcuts.
        avg_wr = _avg_winrate_from_ranks(
            results_per_task=results_per_task,
            task_col=task_col,
            method_col=method_col,
            error_col=error_col,
            seed_col=seed_col,
        )

    if avg_wr is None:
        winrate_matrix = compute_winrate_matrix(
            results_per_task=results_per_task,
            task_col=task_col,
            method_col=method_col,
            error_col=error_col,
            seed_col=seed_col,
            tie_decimals=tie_decimals,
        )
        avg_wr = winrate_matrix.mean(axis=1, skipna=True)
    avg_wr.name = "winrate"
    avg_wr.index.name = method_col
    return avg_wr.sort_values(ascending=False) if sort_desc else avg_wr
