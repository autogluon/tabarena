"""Cost-weighted split allocation for an arena: how many evaluation splits each dataset gets.

The allocation itself is :mod:`bencheval.split_allocation`: the greedy path from one split per dataset
(:func:`cost_weighted_path`), the rank noise and cost per split it reads, and the scores of an allocation. This
module binds those functions to the arena's column names (``dataset``, ``fold``) and adds what needs an arena:
the splits its tasks define (:func:`available_splits`), the methods that cover them (:func:`full_grid_methods`)
and :func:`elo_error_vs_full`, how far the leaderboard on the chosen splits lands from the leaderboard on every
split. BeyondArena's ``core2k`` subset is the allocation from Lite at 2,000 splits
(``examples/!experimental/run_generate_beyondarena_core2k_subset.py``).
"""

from __future__ import annotations

import contextlib
import io
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from bencheval import split_allocation as _generic
from bencheval.split_allocation import Allocation, Splits, cost_weighted_path, lite_allocation, runtime_s

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from tabarena.contexts.abstract_arena_context import AbstractArenaContext

_COLUMNS = {"task": "dataset", "split": "fold"}

__all__ = [
    "Allocation",
    "Splits",
    "available_splits",
    "bootstrap_disagreement",
    "cost_weighted_path",
    "elo_error_vs_full",
    "full_grid_methods",
    "lite_allocation",
    "per_split_ranks",
    "runtime_s",
    "split_costs",
    "split_noise",
    "stability_rule_counts",
]


def available_splits(ctx: AbstractArenaContext) -> Splits:
    """Every dataset's split indices in the arena's task definitions, ascending."""
    grid = ctx.task_metadata_collection.task_grid()
    return {str(d): sorted(int(s) for s in g["split"].unique()) for d, g in grid.groupby("dataset")}


def full_grid_methods(ctx: AbstractArenaContext, splits: Splits, *, min_coverage: float = 0.95) -> list[str]:
    """The context's methods whose hosted results cover at least ``min_coverage`` of the arena's splits.

    The allocation reads every split's cost and rank noise, so a method that ran on a subset only (e.g. only the core
    splits) would enter with imputed ranks outside it and with its compute counted on its subset's splits alone.
    """
    grid = {(d, s) for d, ss in splits.items() for s in ss}
    keep = []
    for method in ctx.methods:
        metrics = ctx.load_repo(methods=[method], config_fallback=None).metrics().reset_index()
        covered = {(str(d), int(f)) for d, f in zip(metrics["dataset"], metrics["fold"], strict=True)} & grid
        if len(covered) >= min_coverage * len(grid):
            keep.append(method)
    return keep


def per_split_ranks(results_per_split: pd.DataFrame) -> pd.DataFrame:
    """Each method's rank on each split (1 = lowest ``metric_error``, ties averaged), as bencheval ranks them.

    ``results_per_split`` has one row per ``(dataset, fold, method)`` with a ``metric_error``, e.g. the
    ``results_per_split.csv`` that ``compare`` writes to its ``output_dir``.
    """
    return _generic.per_split_ranks(results_per_split, **_COLUMNS)


def split_costs(metrics: pd.DataFrame, splits: Splits) -> dict[str, list[float]]:
    """Seconds per split: train + infer time of every config in ``metrics`` (one row per dataset, fold, config)."""
    return _generic.split_costs(metrics, splits, **_COLUMNS)


def split_noise(ranks: pd.DataFrame, splits: Splits) -> dict[str, float]:
    """Per-dataset split-to-split rank noise (:func:`bencheval.split_allocation.split_noise`)."""
    return _generic.split_noise(ranks, splits, **_COLUMNS)


def bootstrap_disagreement(
    ranks: pd.DataFrame,
    splits: Splits,
    allocation: Allocation,
    *,
    pairs: int = 200,
    seed: int = 0,
) -> pd.Series:
    """Per-dataset disagreement between two draws of the allocated number of splits
    (:func:`bencheval.split_allocation.bootstrap_disagreement`).
    """
    return _generic.bootstrap_disagreement(ranks, splits, allocation, pairs=pairs, seed=seed, **_COLUMNS)


def stability_rule_counts(
    ranks: pd.DataFrame,
    splits: Splits,
    *,
    target_reliability: float = 0.8,
    value: Literal["rank", "reciprocal_rank"] = "rank",
    correlation: Literal["spearman", "pearson"] = "spearman",
    cap: int = 100,
) -> Allocation:
    """Split counts of the fold-similarity stability rule (:func:`bencheval.split_allocation.stability_rule_counts`).

    ``value="rank"`` with Spearman is the rule that picks BeyondArena's committed core at a reliability of 0.8.
    """
    return _generic.stability_rule_counts(
        ranks,
        splits,
        target_reliability=target_reliability,
        value=value,
        correlation=correlation,
        cap=cap,
        **_COLUMNS,
    )


# Worker state for the parallel draws; set before the pool forks so every worker inherits it.
_WORKER: dict[str, Any] = {}


def _init_worker() -> None:
    # One thread per worker: with a process per core, multi-threaded BLAS in every worker oversubscribes the
    # machine and makes the draws about 30 times slower.
    from threadpoolctl import threadpool_limits

    _WORKER["thread_limit"] = threadpool_limits(limits=1)


def _one_draw(job: tuple[str, int]) -> tuple[str, int, float]:
    name, seed = job
    ctx, splits, lb_full = _WORKER["ctx"], _WORKER["splits"], _WORKER["lb_full"]
    allocation = _WORKER["allocations"][name]
    rng = np.random.default_rng(seed)
    tasks = [(d, int(s)) for d, ss in splits.items() for s in rng.choice(ss, size=allocation[d], replace=False)]
    with contextlib.redirect_stdout(io.StringIO()):  # compare prints its leaderboard
        lb = ctx.compare(output_dir=None, tasks=tasks, plot=False)
    lb = (lb.reset_index() if not isinstance(lb.index, pd.RangeIndex) else lb).set_index("method")
    common = lb_full.index.intersection(lb.index)
    return name, seed, float((lb_full.loc[common, "elo"] - lb.loc[common, "elo"]).abs().mean())


def elo_error_vs_full(
    ctx: AbstractArenaContext,
    splits: Splits,
    allocations: Mapping[str, Allocation],
    lb_full: pd.DataFrame,
    *,
    seeds: Iterable[int] = range(32),
    workers: int = 8,
) -> dict[str, list[float]]:
    """For each allocation, the mean absolute Elo difference between the leaderboard on a random draw of each
    dataset's allocated number of splits and ``lb_full`` (the leaderboard on every split, indexed by method), one
    value per seed. Draws run in ``workers`` forked processes; ``workers=1`` runs them in this process.
    """
    _WORKER.update(ctx=ctx, splits=splits, lb_full=lb_full, allocations=dict(allocations))
    jobs = [(name, s) for name in allocations for s in seeds]
    out: dict[str, list[float]] = {name: [] for name in allocations}
    if workers <= 1:
        results = map(_one_draw, jobs)
        for name, _, err in results:
            out[name].append(err)
        return out
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork"), initializer=_init_worker
    ) as pool:
        for name, _, err in pool.map(_one_draw, jobs, chunksize=4):
            out[name].append(err)
    return out
