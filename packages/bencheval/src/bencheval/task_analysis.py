"""Two methods, or all of them, on one task at a time: who wins on how many seeds, and how much the seeds agree.

These functions read results with one row per task, seed and method. They need no leaderboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compare_methods_per_task(
    df: pd.DataFrame,
    *,
    method_a: str,
    method_b: str,
    task_col: str = "task",
    method_col: str = "method",
    seed_col: str = "seed",
    error_col: str = "metric_error",
    require_paired_splits: bool = True,
    zscore_ddof: int = 1,  # 1 = sample std (recommended), 0 = population std
) -> pd.DataFrame:
    """Two methods against each other on every task, paired by seed.

    Per task it gives the mean, median and standard deviation of each method's error, of the paired difference
    ``A - B`` (negative when A is better), the share of seeds A wins, ties and loses, the mean relative
    improvement of A over B, and a z-score of the mean difference: ``mean(diff) / (std(diff) / sqrt(n))``.
    The z-score is missing with fewer than two seeds or with differences that are equal up to rounding, and it
    is unstable with few seeds.

    Args:
        df: Results with one row per task, seed and method.
        method_a: The method called A.
        method_b: The method called B.
        task_col: The task column.
        method_col: The method column.
        seed_col: The column that tells the runs of a task apart.
        error_col: The error column; lower is better.
        require_paired_splits: Keep only the seeds both methods have.
        zscore_ddof: The degrees of freedom of the standard deviation in the z-score: 1 for the sample, 0 for
            the population.

    Returns:
        One row per task, with ``winner_by_mean`` naming the method with the lower mean error, or ``"tie"``.

    Raises:
        ValueError: A column is missing.
    """
    needed = {task_col, method_col, seed_col, error_col}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"df missing columns: {sorted(missing)}")

    sub = df[df[method_col].isin([method_a, method_b])][[task_col, seed_col, method_col, error_col]].copy()

    # Align A/B on the same (dataset, split)
    wide = sub.pivot_table(
        index=[task_col, seed_col],
        columns=method_col,
        values=error_col,
        aggfunc="mean",  # handle duplicates
    ).rename(columns={method_a: "A", method_b: "B"})

    if require_paired_splits:
        wide = wide.dropna(subset=["A", "B"])

    # Paired quantities
    wide["diff_A_minus_B"] = wide["A"] - wide["B"]  # <0 => A better
    wide["A_wins"] = (wide["A"] < wide["B"]).astype(float)
    wide["ties"] = (wide["A"] == wide["B"]).astype(float)
    wide["A_losses"] = (wide["A"] > wide["B"]).astype(float)
    wide["rel_impr_A_vs_B"] = np.where(wide["B"] > 0, (wide["B"] - wide["A"]) / wide["B"], np.nan)

    def _z_from_diffs(diffs: pd.Series) -> float:
        diffs = diffs.dropna()
        n = int(diffs.shape[0])
        if n < 2:
            return np.nan
        s = diffs.std(ddof=zscore_ddof)
        # differences that are equal up to rounding have no spread to divide by
        if not np.isfinite(s) or s <= 1e-12 * max(1.0, float(diffs.abs().max())):
            return np.nan
        return float(diffs.mean() / (s / np.sqrt(n)))

    def _agg(g: pd.DataFrame) -> pd.Series:
        paired = g.dropna(subset=["A", "B"])
        diffs = paired["diff_A_minus_B"]

        out = {
            "n_splits": len(paired),
            "mean_error_A": paired["A"].mean(),
            "mean_error_B": paired["B"].mean(),
            "median_error_A": paired["A"].median(),
            "median_error_B": paired["B"].median(),
            "std_error_A": paired["A"].std(ddof=1),
            "std_error_B": paired["B"].std(ddof=1),
            "mean_diff_A_minus_B": diffs.mean(),
            "median_diff_A_minus_B": diffs.median(),
            "std_diff_A_minus_B": diffs.std(ddof=1),
            "win_rate_A": paired["A_wins"].mean(),
            "tie_rate": paired["ties"].mean(),
            "loss_rate_A": paired["A_losses"].mean(),
            "mean_rel_impr_A_vs_B": paired["rel_impr_A_vs_B"].mean(),
            # z-score based on variability across splits ("seeds")
            "z_score_mean_diff": _z_from_diffs(diffs),
        }
        return pd.Series(out)

    stats = wide.groupby(level=0, sort=True).apply(_agg)

    stats["winner_by_mean"] = np.where(
        stats["mean_error_A"] < stats["mean_error_B"],
        method_a,
        np.where(stats["mean_error_A"] > stats["mean_error_B"], method_b, "tie"),
    )

    return stats.reset_index(names=[task_col])


def pairwise_seed_agreement(
    df_task: pd.DataFrame,
    *,
    method_col: str = "method",
    seed_col: str = "seed",
    error_col: str = "metric_error",
    tie_policy: str = "half",  # {"ignore", "half", "count_as_disagree"}
    min_splits: int = 2,
    tie_decimals: int | None = None,
) -> dict[str, float]:
    """How often the seeds of one task agree on which of two methods is better, averaged over all method pairs.

    For a pair ``(i, j)``, ``p`` is the share of seeds where ``i`` has the lower error, and the agreement of the
    pair is ``max(p, 1 - p)``: 1 when every seed orders the two the same way, 0.5 when the seeds are split.

    Args:
        df_task: The results of one task, with one row per seed and method.
        method_col: The method column.
        seed_col: The column that tells the runs of the task apart.
        error_col: The error column; lower is better.
        tie_policy: ``"ignore"`` leaves a tied seed out of the pair's count, ``"half"`` counts it as half a
            win for both sides, and ``"count_as_disagree"`` counts it for neither.
        min_splits: With fewer seeds the agreement is missing.
        tie_decimals: Round the errors to this many decimals before comparing them, so that errors that differ
            in the last bits tie. ``None`` compares them as they are.

    Returns:
        ``n_methods``, ``n_splits``, ``avg_pairwise_agreement`` (between 0.5 and 1) and
        ``avg_pairwise_agreement_weighted``, where a pair weighs as many seeds as it could be compared on.

    Raises:
        ValueError: An unknown ``tie_policy``.
    """
    # Pivot to a dense matrix: rows=splits, cols=methods, values=error
    wide = df_task.pivot_table(
        index=seed_col,
        columns=method_col,
        values=error_col,
        aggfunc="mean",
    )
    # Keep only methods that appear on >=1 split (already true) and splits with >=2 methods
    if wide.shape[0] < min_splits or wide.shape[1] < 2:
        return {
            "n_methods": float(wide.shape[1]),
            "n_splits": float(wide.shape[0]),
            "avg_pairwise_agreement": np.nan,
            "avg_pairwise_agreement_weighted": np.nan,
        }

    X = wide.to_numpy(dtype=float)  # shape (S, M)
    S, M = X.shape

    # Optional: round to tie_decimals so two methods that hit the same
    # metric via different code paths (floating-point noise in the last
    # few bits) still count as tied. Default None preserves the original
    # exact-equality behavior.
    X_cmp = np.round(X, tie_decimals) if tie_decimals is not None else X

    # Broadcast comparisons: for each split s, compare all method pairs (i,j)
    # win[s,i,j] = 1 if X[s,i] < X[s,j]
    # tie[s,i,j] = 1 if X[s,i] == X[s,j]
    win = X_cmp[:, :, None] < X_cmp[:, None, :]
    tie = X_cmp[:, :, None] == X_cmp[:, None, :]

    # Handle missing values: comparisons where either side is NaN should not count
    valid = np.isfinite(X)
    valid_pair = valid[:, :, None] & valid[:, None, :]  # shape (S,M,M)
    win = win & valid_pair
    tie = tie & valid_pair & tie

    wins = win.sum(axis=0).astype(float)  # (M,M): #splits i beats j
    ties = tie.sum(axis=0).astype(float)  # (M,M): #split ties
    usable = valid_pair.sum(axis=0).astype(float)  # (M,M): #splits with both present

    # We only want i<j pairs (upper triangle) to avoid double counting.
    iu = np.triu_indices(M, k=1)

    if tie_policy == "ignore":
        denom = usable - ties
        # avoid divide-by-zero (all ties or no usable splits for that pair)
        p = np.divide(wins, denom, out=np.full_like(wins, np.nan), where=denom > 0)
        agree = np.maximum(p, 1.0 - p)

        agree_pairs = agree[iu]
        denom_pairs = denom[iu]

        avg = float(np.nanmean(agree_pairs))
        # weighted by how many non-tie split comparisons each pair had
        wavg = (
            float(np.nansum(agree_pairs * denom_pairs) / np.nansum(denom_pairs))
            if np.nansum(denom_pairs) > 0
            else np.nan
        )

    elif tie_policy == "half":
        # treat ties as half-win for both sides
        denom = usable
        p = np.divide(wins + 0.5 * ties, denom, out=np.full_like(wins, np.nan), where=denom > 0)
        agree = np.maximum(p, 1.0 - p)

        agree_pairs = agree[iu]
        denom_pairs = denom[iu]

        avg = float(np.nanmean(agree_pairs))
        wavg = (
            float(np.nansum(agree_pairs * denom_pairs) / np.nansum(denom_pairs))
            if np.nansum(denom_pairs) > 0
            else np.nan
        )

    elif tie_policy == "count_as_disagree":
        # ties count in denom but not in wins => they push p toward 0 and agreement downward
        denom = usable
        p = np.divide(wins, denom, out=np.full_like(wins, np.nan), where=denom > 0)
        agree = np.maximum(p, 1.0 - p)

        agree_pairs = agree[iu]
        denom_pairs = denom[iu]

        avg = float(np.nanmean(agree_pairs))
        wavg = (
            float(np.nansum(agree_pairs * denom_pairs) / np.nansum(denom_pairs))
            if np.nansum(denom_pairs) > 0
            else np.nan
        )

    else:
        raise ValueError("tie_policy must be one of: {'ignore','half','count_as_disagree'}")

    return {
        "n_methods": float(M),
        "n_splits": float(S),
        "avg_pairwise_agreement": avg,
        "avg_pairwise_agreement_weighted": wavg,
    }


def seed_agreement_per_task(
    df: pd.DataFrame,
    *,
    task_col: str = "task",
    method_col: str = "method",
    seed_col: str = "seed",
    error_col: str = "metric_error",
    tie_policy: str = "half",
) -> pd.DataFrame:
    """:func:`pairwise_seed_agreement` of every task.

    Returns:
        One row per task with the task column and the values of :func:`pairwise_seed_agreement`.
    """
    rows = []
    for task, of_task in df.groupby(task_col, sort=True):
        out = pairwise_seed_agreement(
            of_task, method_col=method_col, seed_col=seed_col, error_col=error_col, tie_policy=tie_policy
        )
        out[task_col] = task
        rows.append(out)
    return pd.DataFrame(rows)
