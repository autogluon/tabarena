"""Cost-weighted split allocation: how many evaluation splits each task of a benchmark gets.

A task's score is a mean over its splits, so its noise shrinks as it gets more splits, while one split of a large
task can cost as much compute as hundreds of splits of a small one. :func:`cost_weighted_path` starts from a
minimum allocation (one split per task, :func:`lite_allocation`) and repeatedly adds the split with the largest
reduction in split-to-split noise per second of compute,

    gain_d = sigma_d^2 / (n_d (n_d + 1) c_d),

where ``sigma_d^2`` is the split-to-split variance of the methods' ranks on task ``d``, ``n_d`` its current split
count and ``c_d`` the compute of its next split. This greedy procedure approximates the optimal allocation for
stratified sampling with unequal costs (Neyman allocation), ``n_d ~ sigma_d / sqrt(c_d)``.

:func:`bootstrap_disagreement` scores an allocation by how much two independent draws of the chosen number of
splits disagree on the methods' harmonic mean ranks; it does not treat the full set of splits as the truth.
:func:`stability_rule_counts` gives the split counts of the fold-similarity stability rule, for comparison, and
:func:`splits_needed` is the formula behind it. Every allocation uses each task's first ``n_d`` splits.

The frames these functions read have one row per task, split and method. The column names are arguments, with
bencheval's defaults ``task``, ``seed`` (the argument ``split``) and ``method``.
"""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from .metrics import rank_per_task

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

Splits = dict[str, list[int]]
"""Per task, its split indices in the order splits are added."""
Allocation = dict[str, int]
"""Per task, the number of splits it uses: its first ``n``."""


def splits_needed(rho: float, target_reliability: float, cap: int) -> int:
    """The splits a task needs for its mean over splits to reach a reliability (Spearman-Brown).

    The mean over ``k`` splits whose pairwise correlation is ``rho`` has the reliability
    ``k rho / (1 + (k - 1) rho)``. Solved for ``k`` at the target ``tau``:
    ``k >= tau (1 - rho) / (rho (1 - tau))``.

    Args:
        rho: The mean correlation between two splits of the task.
        target_reliability: The reliability to reach, in (0, 1).
        cap: The most splits to return; also the answer when ``rho`` is not positive, where no number of
            splits reaches the target.

    Returns:
        The split count, between 1 and ``cap``.

    Raises:
        ValueError: ``target_reliability`` is not in (0, 1).
    """
    tau = float(target_reliability)
    if not 0 < tau < 1:
        raise ValueError(f"target_reliability must be in (0, 1), got {target_reliability!r}.")
    if not np.isfinite(rho) or rho <= 0:
        return int(cap)
    # a ratio that is a whole number in exact arithmetic can land just above it in floating point
    needed = int(np.ceil(tau * (1.0 - rho) / (rho * (1.0 - tau)) - 1e-9))
    return max(1, min(int(cap), needed))


def per_split_ranks(
    results_per_split: pd.DataFrame,
    *,
    task: str = "task",
    split: str = "seed",
    method: str = "method",
    error: str = "metric_error",
) -> pd.DataFrame:
    """Each method's rank on each split: 1 for the lowest error, ties averaged (:func:`~bencheval.metrics.rank_per_task`).

    Args:
        results_per_split: One row per task, split and method with an error.
        task: The task column.
        split: The split column.
        method: The method column.
        error: The error column.

    Returns:
        The four columns and ``rank``.
    """
    out = results_per_split[[task, split, method, error]].copy()
    out["rank"] = rank_per_task(out, [task, split], error=error)
    return out


def split_costs(
    metrics: pd.DataFrame,
    splits: Splits,
    *,
    task: str = "task",
    split: str = "seed",
    cost_columns: tuple[str, ...] = ("time_train_s", "time_infer_s"),
) -> dict[str, list[float]]:
    """Seconds per split: the sum of the cost columns over every row of the split.

    Args:
        metrics: One row per task, split and run (a method, or one config of it), with the cost columns.
        splits: The splits of every task.
        task: The task column.
        split: The split column.
        cost_columns: The columns that are added up; a missing value counts as 0.

    Returns:
        Per task, the cost of each of its splits, in the order of ``splits``. A split without a row costs 0.
    """
    total = sum(metrics[column].fillna(0) for column in cost_columns)
    cost = total.groupby([metrics[task], metrics[split]]).sum()
    return {d: [float(cost.get((d, s), 0.0)) for s in ss] for d, ss in splits.items()}


def split_noise(
    ranks: pd.DataFrame, splits: Splits, *, task: str = "task", split: str = "seed", method: str = "method"
) -> dict[str, float]:
    """Per task, the split-to-split noise of the ranks: the standard deviation over splits of each method's rank
    divided by the number of methods, averaged over methods. A task with a single split takes the median of the
    others.

    Args:
        ranks: The output of :func:`per_split_ranks`.
        splits: The splits of every task.
        task: The task column.
        split: The split column.
        method: The method column.
    """
    r = ranks.copy()
    r["rank_norm"] = r["rank"] / r.groupby([task, split])["rank"].transform("max")
    sigma = r.groupby([task, method])["rank_norm"].std().groupby(level=0).mean()
    sigma = sigma.reindex(list(splits))
    return sigma.fillna(sigma.median()).to_dict()


def lite_allocation(splits: Splits) -> Allocation:
    """One split per task."""
    return dict.fromkeys(splits, 1)


def cost_weighted_path(
    start: Allocation,
    cost_s: Mapping[str, list[float]],
    sigma: Mapping[str, float],
    targets: Iterable[int],
) -> dict[int, Allocation]:
    """The greedy allocation at each total split count in ``targets``, starting from ``start``.

    A task never goes below its ``start`` count or above its available splits (``len(cost_s[d])``); one that
    starts with no split gets its first before any other split is added. Targets past the total number of splits
    return the full allocation.

    Args:
        start: The allocation to start from.
        cost_s: Per task, the cost of each of its splits (:func:`split_costs`).
        sigma: Per task, its rank noise (:func:`split_noise`).
        targets: The total split counts to return an allocation for.
    """
    n = dict(start)
    heap: list[tuple[float, str]] = []

    def push(d: str) -> None:
        if n[d] < len(cost_s[d]):
            gain = np.inf if n[d] == 0 else sigma[d] ** 2 / (n[d] * (n[d] + 1)) / max(cost_s[d][n[d]], 1e-9)
            heapq.heappush(heap, (-gain, d))

    for d in n:
        push(d)
    path, total = {}, sum(n.values())
    for target in sorted(targets):
        while total < target and heap:
            _, d = heapq.heappop(heap)
            n[d] += 1
            total += 1
            push(d)
        path[target] = dict(n)
    return path


def runtime_s(allocation: Allocation, cost_s: Mapping[str, list[float]]) -> float:
    """The total compute of an allocation: the costs of every task's first ``n_d`` splits."""
    return float(sum(sum(cost_s[d][:k]) for d, k in allocation.items()))


def bootstrap_disagreement(
    ranks: pd.DataFrame,
    splits: Splits,
    allocation: Allocation,
    *,
    pairs: int = 200,
    seed: int = 0,
    task: str = "task",
    split: str = "seed",
    method: str = "method",
) -> pd.Series:
    """Per task, how much two independent draws of its allocated number of splits disagree on the methods'
    harmonic mean ranks, averaged over methods, in rank positions.

    The harmonic mean rank is ``1 / mean(1 / rank)``. Splits are drawn with replacement.

    Args:
        ranks: The output of :func:`per_split_ranks`.
        splits: The splits of every task.
        allocation: The number of splits drawn per task.
        pairs: The pairs of draws that are averaged.
        seed: The seed of the draws.
        task: The task column.
        split: The split column.
        method: The method column.

    Returns:
        The disagreement by task, missing for a task with a single available split.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for d, g in ranks.groupby(task):
        rr = (1.0 / g.pivot_table(index=split, columns=method, values="rank")).reindex(splits[d])
        rr = rr.loc[:, rr.notna().any()].to_numpy()
        n = rr.shape[0]
        if n < 2:
            out[d] = np.nan
            continue
        k = allocation[d]
        acc = 0.0
        for _ in range(pairs):
            with np.errstate(invalid="ignore"):
                h1 = 1.0 / np.nanmean(rr[rng.integers(0, n, size=k)], axis=0)
                h2 = 1.0 / np.nanmean(rr[rng.integers(0, n, size=k)], axis=0)
            acc += float(np.nanmean(np.abs(h1 - h2)))
        out[d] = acc / pairs
    return pd.Series(out, name="disagreement")


def stability_rule_counts(
    ranks: pd.DataFrame,
    splits: Splits,
    *,
    target_reliability: float = 0.8,
    value: Literal["rank", "reciprocal_rank"] = "rank",
    correlation: Literal["spearman", "pearson"] = "spearman",
    cap: int = 100,
    task: str = "task",
    split: str = "seed",
    method: str = "method",
) -> Allocation:
    """The split counts of the fold-similarity stability rule.

    ``rho`` is the mean correlation between two splits of the methods' per-split ``value``, and the count is
    :func:`splits_needed` for it, at most the task's available splits. ``value="rank"`` with Spearman is the
    rule of ``BenchmarkEvaluator.rank_datasets_by_fold_similarity``; ``value="reciprocal_rank"`` with Pearson
    weights agreement towards the top of each split's ranking.

    Args:
        ranks: The output of :func:`per_split_ranks`.
        splits: The splits of every task.
        target_reliability: The reliability a task's mean over splits has to reach.
        value: What is correlated between splits.
        correlation: The correlation.
        cap: The most splits a task gets.
        task: The task column.
        split: The split column.
        method: The method column.

    Returns:
        The split count of every task of ``splits``. A task with fewer than two splits in ``ranks`` gets all
        of its splits.
    """
    r = ranks.copy()
    r["reciprocal_rank"] = 1.0 / r["rank"]
    out = {}
    for d, g in r.groupby(task):
        m = g.pivot_table(index=split, columns=method, values=value)
        if m.shape[0] < 2:
            out[d] = len(splits[d])
            continue
        sim = m.T.corr(method=correlation).to_numpy(copy=True)
        np.fill_diagonal(sim, np.nan)
        rho = min(float(np.nanmean(sim)), 1.0)
        out[d] = min(splits_needed(rho, target_reliability, cap), len(splits[d]))
    return {d: out.get(d, len(ss)) for d, ss in splits.items()}
