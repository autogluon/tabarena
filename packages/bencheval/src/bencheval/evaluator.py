"""Leaderboards from a table of results.

:class:`BenchmarkEvaluator` takes results with one row per method and task, or per method, task and seed,
and an error column where lower is better. It gives one row per method with its Elo, mean rank, win rate,
improvability and further scores. ``docs/definitions.md`` in the bencheval package directory defines every
score with its formula, parameters and defaults.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy.stats import gmean

from ._analysis import DatasetAnalysisMixin
from ._common import FRONTIER_ADVANTAGE, IMPROVABILITY, LOSS_RESCALED, RANK
from ._plotting import PlottingMixin
from ._validation import ResultsValidationMixin
from .elo_utils import EloHelper, use_fast_elo
from .mean_utils import compute_weighted_mean_by_task
from .metrics import improvability_per_task, rank_per_task, rescaled_loss_per_task
from .schema import check_datasets, mixed_metrics
from .winrate_utils import compute_winrate, compute_winrate_matrix

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

MetricDirection = Literal["min", "max"]
MetricAlignment = Literal["row", "method"]
InvalidSubsetPolicy = Literal["raise", "nan", "skip"]


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Defines how to (re)compute a metric from a subset of results_per_task and how to
    reduce it to a single scalar score for a given method.

    - compute(): returns either
        * row-aligned Series (index == results_per_task.index)  [alignment="row"]
        * method-aligned Series (index == method names)         [alignment="method"]
    - score(): returns a float score for method_1 given the computed metric result
    """

    name: str
    direction: MetricDirection
    alignment: MetricAlignment
    compute: Callable[[BenchmarkEvaluator, pd.DataFrame], pd.Series]
    score: Callable[[BenchmarkEvaluator, pd.DataFrame, pd.Series, str], float]
    # Methods that must be present in any subset (e.g., Elo calibration framework)
    required_methods: frozenset[str] = frozenset()
    # What to do if required methods are missing from a subset
    invalid_subset_policy: InvalidSubsetPolicy = "raise"


@dataclass
class LeaderboardContext:
    """Mutable state threaded through the leaderboard metric producers.

    ``results_agg`` may be replaced by a producer (e.g. ``improvability`` pops its own
    column out of the aggregate and re-emits it with bootstrap CI bars), so the trailing
    aggregate block is read from the context *after* every producer has run.

    ``results_per_task`` is the input a custom :class:`LeaderboardMetric` scores: one row
    per (method, task[, seed]), already restricted and aggregated the way the built-in
    metrics see it.
    """

    evaluator: BenchmarkEvaluator
    results_per_task: pd.DataFrame
    results_agg: pd.DataFrame
    baseline_method: str | None
    elo_kwargs: dict
    relative_error_kwargs: dict


@dataclass(frozen=True)
class LeaderboardMetric:
    """One column-group of a leaderboard, produced from a :class:`LeaderboardContext`.

    ``produce`` returns the list of Series/DataFrames to concatenate (in order) for this
    metric. Adding a leaderboard column is a single registry entry plus a selector key,
    with no new ``leaderboard()`` parameter or ``if`` branch.

    Instances of this class are also the extension point for callers outside bencheval:
    pass one in ``leaderboard(metrics=[...])`` alongside the built-in metric keys and its
    columns are emitted after the built-in ones. Each produced Series needs a name (it
    becomes the column), and produced rows are indexed by method name; a metric that
    scores only some of the methods leaves the rest NaN.

    ``always_on`` marks a built-in that every leaderboard emits regardless of selection,
    and has no effect on a caller-supplied metric, which is enabled by being passed in.
    """

    key: str
    produce: Callable[[LeaderboardContext], list]
    requires_baseline: bool = False
    always_on: bool = False


def _lb_elo(ctx: LeaderboardContext) -> list:
    return [ctx.evaluator.compute_elo(results_per_task=ctx.results_per_task, **ctx.elo_kwargs)]


def _lb_rank(ctx: LeaderboardContext) -> list:
    return [ctx.results_agg[RANK]]


def _lb_winrate(ctx: LeaderboardContext) -> list:
    return [ctx.evaluator.compute_winrate(results_per_task=ctx.results_per_task).to_frame()]


#: Resamples behind the improvability error bars. Separate from the Elo bootstrap, and not
#: reached by `BOOTSTRAP_ROUNDS`.
IMPROVABILITY_BOOTSTRAP_ROUNDS = 100


def _lb_improvability(ctx: LeaderboardContext) -> list:
    ev = ctx.evaluator
    tasks = list(ctx.results_per_task[ev.task_col].unique())
    results_per_task_avg = ctx.results_per_task.groupby(ev.groupby_columns)[IMPROVABILITY].mean().reset_index()
    improvability_bootstrap = ev._bootstrap_weighted_task_means(
        tasks=tasks,
        data=results_per_task_avg,
        agg_column=IMPROVABILITY,
        num_round=IMPROVABILITY_BOOTSTRAP_ROUNDS,
    )
    improvability = ctx.results_agg[IMPROVABILITY]
    ctx.results_agg = ctx.results_agg.drop(columns=[IMPROVABILITY])
    improvability_quantiles = pd.DataFrame(
        {
            f"{IMPROVABILITY}+": improvability_bootstrap.quantile(0.975) - improvability,
            f"{IMPROVABILITY}-": improvability - improvability_bootstrap.quantile(0.025),
        }
    )
    return [improvability, improvability_quantiles]


def _lb_baseline_advantage(ctx: LeaderboardContext) -> list:
    return [ctx.evaluator.compute_baseline_advantage(ctx.results_per_task, baseline_method=ctx.baseline_method)]


def _lb_frontier_advantage(ctx: LeaderboardContext) -> list:
    return [ctx.evaluator.compute_frontier_advantage(results_per_task=ctx.results_per_task)]


def _lb_mrr(ctx: LeaderboardContext) -> list:
    return [ctx.evaluator.compute_mrr(results_per_task=ctx.results_per_task).to_frame()]


def _lb_relative_error(ctx: LeaderboardContext) -> list:
    return [
        ctx.evaluator.compute_relative_error(
            results_per_task=ctx.results_per_task,
            baseline_method=ctx.baseline_method,
            **ctx.relative_error_kwargs,
        ).to_frame()
    ]


def _lb_skill_score(ctx: LeaderboardContext) -> list:
    return [
        ctx.evaluator.compute_skill_score(results_per_task=ctx.results_per_task, baseline_method=ctx.baseline_method)
    ]


def _lb_rank_counts(ctx: LeaderboardContext) -> list:
    return [ctx.evaluator.compute_rank_counts(results_per_task=ctx.results_per_task)]


# Ordered registry of the built-in metrics: the leaderboard emits these column-groups in this
# order, ahead of any caller-supplied ones. ``always_on`` metrics are always emitted; the rest
# are selected via ``leaderboard(metrics=...)`` (or the legacy ``include_*`` flags).
# ``requires_baseline`` metrics are skipped when no baseline is set.
_LEADERBOARD_METRICS: tuple[LeaderboardMetric, ...] = (
    LeaderboardMetric("elo", _lb_elo),
    LeaderboardMetric("rank", _lb_rank, always_on=True),
    LeaderboardMetric("winrate", _lb_winrate),
    LeaderboardMetric("improvability", _lb_improvability),
    LeaderboardMetric("baseline_advantage", _lb_baseline_advantage, requires_baseline=True),
    LeaderboardMetric("frontier_advantage", _lb_frontier_advantage),
    LeaderboardMetric("mrr", _lb_mrr),
    LeaderboardMetric("relative_error", _lb_relative_error, requires_baseline=True),
    LeaderboardMetric("skill_score", _lb_skill_score, requires_baseline=True),
    LeaderboardMetric("rank_counts", _lb_rank_counts),
)

# Maps the legacy ``include_*`` flags onto registry keys (back-compat selector layer).
_LEADERBOARD_FLAG_TO_KEY = {
    "include_elo": "elo",
    "include_winrate": "winrate",
    "include_improvability": "improvability",
    "include_mrr": "mrr",
    "include_rank_counts": "rank_counts",
    "include_relative_error": "relative_error",
    "include_skill_score": "skill_score",
    "include_baseline_advantage": "baseline_advantage",
    "include_frontier_advantage": "frontier_advantage",
}


def _emitted_columns(results_lst: list) -> set[str]:
    """Column names already claimed by the metrics produced so far."""
    return {c for item in results_lst for c in ([item.name] if isinstance(item, pd.Series) else item.columns)}


def _validate_produced(
    metric: LeaderboardMetric,
    produced: list,
    ctx: LeaderboardContext,
    taken: set[str],
) -> list:
    """Check a caller-supplied metric's output before it joins the leaderboard.

    ``pd.concat`` accepts an unnamed Series, a stray index and a duplicate column name
    without complaint, and the damage only shows up as a mangled leaderboard, so a metric
    from outside this package is checked at the point it is produced.

    Args:
        metric: The metric that produced ``produced``, named in every error message.
        produced: What its ``produce`` returned.
        ctx: The context it was produced from, holding the methods being scored.
        taken: Column names already emitted by earlier metrics.

    Returns:
        ``produced`` unchanged.
    """
    if not isinstance(produced, (list, tuple)):
        raise TypeError(
            f"Leaderboard metric {metric.key!r} must produce a list of Series/DataFrames, "
            f"got {type(produced).__name__}. Wrap a single result in a list.",
        )

    columns: list[str] = []
    for item in produced:
        if isinstance(item, pd.Series):
            if item.name is None:
                raise ValueError(
                    f"Leaderboard metric {metric.key!r} produced an unnamed Series. Name it: the name "
                    "becomes the leaderboard column.",
                )
            columns.append(item.name)
        elif isinstance(item, pd.DataFrame):
            columns.extend(item.columns)
        else:
            raise TypeError(
                f"Leaderboard metric {metric.key!r} produced a {type(item).__name__}, "
                "which is neither a Series nor a DataFrame.",
            )
        unknown_methods = item.index.difference(ctx.results_agg.index)
        if len(unknown_methods) > 0:
            raise ValueError(
                f"Leaderboard metric {metric.key!r} produced rows for {sorted(unknown_methods)}, which are "
                "not methods on the leaderboard. Results must be indexed by method name.",
            )

    clashing = sorted(taken.intersection(columns))
    if clashing:
        raise ValueError(
            f"Leaderboard metric {metric.key!r} produces column(s) another metric already emitted: {clashing}.",
        )
    if len(set(columns)) != len(columns):
        raise ValueError(f"Leaderboard metric {metric.key!r} produces the same column twice: {sorted(columns)}.")
    return produced


# TODO: Should "data" be an init arg? Probably not.
class BenchmarkEvaluator(ResultsValidationMixin, DatasetAnalysisMixin, PlottingMixin):
    """Scores and leaderboards from a results table.

    The results have one row per method and task, or per method, task and seed, with an error where lower is
    better; :mod:`bencheval.schema` states the contract. :meth:`leaderboard` gives one row per method.
    :meth:`compute_results_per_task` gives the per-task table that the single scores are computed from, and
    each ``compute_*`` method gives one score.

    Every score weights tasks equally: a task with more seeds does not count more.

    Args:
        method_col: The column that names the method.
        task_col: The column that names the task.
        error_col: The error column: numeric, lower is better, never negative.
        columns_to_agg_extra: Further numeric columns that are averaged with the error and carried to the
            leaderboard. ``"auto"`` is the fit and predict times, ``time_train_s`` and ``time_infer_s``, which
            the results then have to have. ``None`` or an empty list needs no further column.
        groupby_columns: Further columns that are part of a task's identity.
        seed_column: The column that tells the runs of one task apart (a fold, a repeat, a seed). ``None``
            for one row per method and task.
        negative_error_threshold: :meth:`clean_data` sets an error between this value and 0 to 0, and fails
            for an error below it.
    """

    def __init__(
        self,
        method_col: str = "method",
        task_col: str = "task",
        error_col: str = "metric_error",
        columns_to_agg_extra: list[str] | str | None = "auto",
        groupby_columns: list[str] | None = None,
        seed_column: str | None = None,
        negative_error_threshold: float = -1e-15,
    ):
        self.method_col = method_col
        self.task_col = task_col
        self.error_col = error_col
        if columns_to_agg_extra is None:
            columns_to_agg_extra = []
        elif columns_to_agg_extra == "auto":
            columns_to_agg_extra = ["time_train_s", "time_infer_s"]
        self.columns_to_agg_extra = columns_to_agg_extra
        self.columns_to_agg = [self.error_col, *self.columns_to_agg_extra]
        if groupby_columns is None:
            groupby_columns = []
        self.groupby_columns = [self.method_col, self.task_col, *groupby_columns]
        self.task_groupby_columns = [self.task_col, *groupby_columns]
        self.seed_column = seed_column
        self.negative_error_threshold = negative_error_threshold

        for c in self.columns_to_agg:
            assert c not in self.groupby_columns
        if self.seed_column is not None:
            assert self.seed_column not in self.columns_to_agg
            assert self.seed_column not in self.groupby_columns

    @property
    def required_input_columns(self) -> list[str]:
        """The columns the results have to have: the key columns, the error, the further numeric columns and
        the seed column when one is set.
        """
        required_input_columns = [
            *self.groupby_columns,
            *self.columns_to_agg,
        ]
        if self.seed_column is not None:
            required_input_columns.append(self.seed_column)
        return required_input_columns

    def _resolve_groupby_columns(self, df: pd.DataFrame, *, task_only: bool = False) -> list[str]:
        """Return the groupby columns, appending the seed column iff it is present in ``df``.

        ``task_only=True`` returns the task-level columns (excluding ``method_col``).
        """
        base = self.task_groupby_columns if task_only else self.groupby_columns
        seed_col = self._seed_col_if_present(df)
        return [*base, seed_col] if seed_col is not None else base

    def leaderboard(
        self,
        data: pd.DataFrame,
        average_seeds: bool = False,
        include_error: bool = False,
        include_elo: bool = True,
        include_winrate: bool = True,
        include_improvability: bool = True,
        include_mrr: bool = False,
        include_rescaled_loss: bool = False,
        include_rank_counts: bool = False,
        include_relative_error: bool = False,
        include_skill_score: bool = False,
        include_baseline_advantage: bool = False,
        include_frontier_advantage: bool = False,
        baseline_method: str | None = None,
        relative_error_kwargs: dict | None = None,
        elo_kwargs: dict | None = None,
        sort_by: str | list[str] | None = "rank",
        metrics: Sequence[str | LeaderboardMetric] | None = None,
        datasets: pd.DataFrame | None = None,
        metric_col: str = "metric",
    ):
        """Build a per-method leaderboard.

        Built-in metric columns are produced by the ordered registry ``_LEADERBOARD_METRICS``.
        Select them either with the legacy ``include_*`` flags or, equivalently, by passing
        ``metrics`` — an iterable of metric keys (e.g. ``["elo", "winrate", "mrr"]``) which,
        when given, overrides the flags. ``rank`` is always included. ``baseline_method`` is
        required for ``baseline_advantage`` / ``relative_error`` / ``skill_score`` (they are
        silently skipped without it). ``include_error`` / ``include_rescaled_loss`` toggle
        columns carried over from the aggregate, and ``average_seeds`` controls per-seed
        handling.

        ``metrics`` also accepts :class:`LeaderboardMetric` instances, which score the same
        per-task results the built-ins do without living in this package::

            def my_metric(ctx: LeaderboardContext) -> list:
                per_method = my_score(ctx.results_per_task)  # index: method, name: "my_score"
                return [per_method]

            ev.leaderboard(data, metrics=["elo", LeaderboardMetric("my_score", my_metric)])

        Their columns are emitted after the built-in ones, in the order passed. With no
        metric keys next to them, the ``include_*`` flags still select the built-ins, so
        ``metrics=[LeaderboardMetric(...)]`` adds a column to the default leaderboard.

        ``datasets`` is a frame with one row per task. When its ``metric_col`` column names more
        than one metric among the tasks of ``data``, the result's ``attrs["mixed_metrics"]`` lists
        them, and a leaderboard with the mean error (``include_error``) warns, because that mean
        adds numbers of different units. The other columns compare methods within a task.
        """
        if elo_kwargs is None:
            elo_kwargs = {}
        if relative_error_kwargs is None:
            relative_error_kwargs = {}
        if baseline_method is None:
            baseline_method = elo_kwargs.get("calibration_framework")

        enabled, custom_metrics = self._resolve_leaderboard_metrics(
            metrics,
            {
                "include_elo": include_elo,
                "include_winrate": include_winrate,
                "include_improvability": include_improvability,
                "include_mrr": include_mrr,
                "include_rank_counts": include_rank_counts,
                "include_relative_error": include_relative_error,
                "include_skill_score": include_skill_score,
                "include_baseline_advantage": include_baseline_advantage,
                "include_frontier_advantage": include_frontier_advantage,
            },
        )

        self.verify_data(data=data)
        metrics_of_tasks = None
        if datasets is not None:
            check_datasets(datasets, task=self.task_col, results=data)
            metrics_of_tasks = mixed_metrics(
                datasets, task=self.task_col, metric=metric_col, tasks=data[self.task_col].unique()
            )
            if metrics_of_tasks and include_error:
                warnings.warn(
                    f"The mean of {self.error_col!r} averages the errors of {len(metrics_of_tasks)} metrics "
                    f"({', '.join(metrics_of_tasks)}), which have different units. Compare methods by rank, "
                    "win rate, Elo or improvability, or build one leaderboard per metric.",
                    UserWarning,
                    stacklevel=2,
                )

        # average_seeds=True averages each method's per-task error across seeds first;
        # otherwise metrics are computed per seed and averaged afterwards.
        results_per_task = self.compute_results_per_task(data=data, include_seed_col=not average_seeds)

        ctx = LeaderboardContext(
            evaluator=self,
            results_per_task=results_per_task,
            results_agg=self.aggregate(results_by_dataset=results_per_task),
            baseline_method=baseline_method,
            elo_kwargs=elo_kwargs,
            relative_error_kwargs=relative_error_kwargs,
        )

        results_lst = []
        for metric in _LEADERBOARD_METRICS:
            if not metric.always_on and metric.key not in enabled:
                continue
            if metric.requires_baseline and baseline_method is None:
                continue
            results_lst.extend(metric.produce(ctx))

        for metric in custom_metrics:
            if metric.requires_baseline and baseline_method is None:
                continue
            taken = _emitted_columns(results_lst) | set(ctx.results_agg.columns)
            results_lst.extend(_validate_produced(metric, metric.produce(ctx), ctx, taken))

        # Trailing block: every aggregated column except rank (emitted above). A producer may
        # have popped its own column out of ctx.results_agg (e.g. improvability), so read it
        # here, after the loop.
        cols_to_use = [c for c in ctx.results_agg.columns if c != RANK]
        results_lst.append(ctx.results_agg[cols_to_use])

        results = pd.concat(results_lst, axis=1)

        if sort_by is not None:
            results = results.sort_values(by=sort_by)
        if not include_error:
            results = results.drop(columns=[self.error_col])
        if not include_rescaled_loss:
            results = results.drop(columns=[LOSS_RESCALED])
        if "improvability" not in enabled:
            results = results.drop(columns=[IMPROVABILITY])
        results.index.name = self.method_col
        if metrics_of_tasks is not None:
            results.attrs["mixed_metrics"] = metrics_of_tasks

        return results

    @staticmethod
    def _resolve_leaderboard_metrics(
        metrics: Sequence[str | LeaderboardMetric] | None,
        include_flags: dict[str, bool],
    ) -> tuple[set[str], list[LeaderboardMetric]]:
        """Split ``metrics`` into enabled built-in keys and caller-supplied metrics.

        String entries of ``metrics`` select the built-in keys and override the legacy
        boolean flags. When ``metrics`` holds only :class:`LeaderboardMetric` entries, the
        flags still select the built-ins, so a caller adds its own metrics to the default
        leaderboard without naming the defaults. :class:`LeaderboardMetric` entries are
        returned in the order given. ``rank`` is always emitted and is not part of the key set.
        """
        all_keys = {m.key for m in _LEADERBOARD_METRICS}
        by_flags = {_LEADERBOARD_FLAG_TO_KEY[flag] for flag, on in include_flags.items() if on}
        if metrics is None:
            return by_flags, []

        requested = {m for m in metrics if isinstance(m, str)}
        custom = [m for m in metrics if not isinstance(m, str)]
        if custom and not requested:
            requested = by_flags

        not_a_metric = [m for m in custom if not isinstance(m, LeaderboardMetric)]
        if not_a_metric:
            raise TypeError(
                f"`metrics` takes metric keys and LeaderboardMetric instances, got: {not_a_metric}.",
            )
        unknown = requested - all_keys
        if unknown:
            raise ValueError(
                f"Unknown leaderboard metric(s): {sorted(unknown)}. Available: {sorted(all_keys)}. "
                "Pass a LeaderboardMetric to add one of your own.",
            )
        shadowed = sorted({m.key for m in custom} & all_keys)
        if shadowed:
            raise ValueError(
                f"Custom leaderboard metric(s) reuse a built-in key: {shadowed}. Pick a different key.",
            )
        custom_keys = [m.key for m in custom]
        duplicated = sorted({k for k in custom_keys if custom_keys.count(k) > 1})
        if duplicated:
            raise ValueError(f"Custom leaderboard metric key(s) passed more than once: {duplicated}.")
        return requested, custom

    # TODO: Consider moving this to a different class or finding a better separation.
    #  The eval code becomes a lot more complicated if we need to account for improperly formatted / invalid data.

    # FIXME: Cleanup

    def get_task_groupby_cols(self, include_seed_col: bool = False):
        """The columns that identify a task, with the seed column when ``include_seed_col`` and one is set."""
        task_groupby_cols = self.task_groupby_columns
        if include_seed_col and self.seed_column is not None:
            task_groupby_cols = [*task_groupby_cols, self.seed_column]
        return task_groupby_cols

    def compute_results_per_task(self, data: pd.DataFrame, include_seed_col: bool = False) -> pd.DataFrame:
        """The per-task table every score is computed from.

        Rows of the same method and task (and seed, with ``include_seed_col``) are averaged, and each row gets
        its rank, improvability and rescaled loss within its task (:mod:`bencheval.metrics`).

        Args:
            data: The results.
            include_seed_col: Keep one row per seed, so that scores are computed per seed and averaged
                afterwards. Without it, a method's errors are averaged over the seeds of a task first.

        Returns:
            The columns ``rank``, ``improvability`` and ``loss_rescaled``, then the key columns, the error and
            the further numeric columns.
        """
        groupby_cols = self.groupby_columns
        task_groupby_cols = self.task_groupby_columns
        if include_seed_col and self.seed_column is not None:
            groupby_cols = [*groupby_cols, self.seed_column]
            task_groupby_cols = [*task_groupby_cols, self.seed_column]
        columns_to_agg = self.columns_to_agg
        results_per_task = data[groupby_cols + columns_to_agg].groupby(groupby_cols).mean().reset_index()

        # TODO: Remove `task_groupby_cols` as argument, infer it automatically
        results_per_task_metrics = pd.DataFrame(index=results_per_task.index)
        results_per_task_metrics[RANK] = self.compare_rank_per(results_per_task, task_groupby_cols=task_groupby_cols)
        results_per_task_metrics[IMPROVABILITY] = self.compute_improvability_per(results_per_task, task_groupby_cols)
        results_per_task_metrics[LOSS_RESCALED] = self.compute_loss_rescaled_per(results_per_task, task_groupby_cols)

        return pd.concat(
            [
                results_per_task_metrics,
                results_per_task,
            ],
            axis=1,
        )

    def aggregate(self, results_by_dataset: pd.DataFrame) -> pd.DataFrame:
        """One row per method: the mean and the median over tasks of every numeric column.

        A task's value is the mean over its seeds first, so every task has the same weight.

        Args:
            results_by_dataset: The output of :meth:`compute_results_per_task`.

        Returns:
            A frame indexed by method with each numeric column and its ``median_<column>``.
        """
        if self.seed_column is not None and self.seed_column in results_by_dataset.columns:
            results_by_dataset = results_by_dataset.drop(columns=[self.seed_column])
        results_agg = results_by_dataset.groupby(self.groupby_columns).mean(numeric_only=True)
        # Compute mean
        mean_df = results_agg.groupby([self.method_col]).mean(numeric_only=True)

        # Compute median and prefix column names
        median_df = results_agg.groupby([self.method_col]).median(numeric_only=True)
        median_df.columns = [f"median_{col}" for col in median_df.columns]

        # Combine mean and median
        return pd.concat([mean_df, median_df], axis=1)

    def compute_rank_counts(self, results_per_task: pd.DataFrame) -> pd.DataFrame:
        """How often each method is first, second, third or lower.

        A position that tied methods cover is split equally among them. A task's counts are averaged over its
        seeds and then summed over tasks, so the four counts of a method add up to the number of tasks.

        Args:
            results_per_task: The output of :meth:`compute_results_per_task`.

        Returns:
            A frame indexed by method with ``rank=1_count``, ``rank=2_count``, ``rank=3_count`` and
            ``rank>3_count``.
        """
        df = results_per_task.copy()

        group_cols = self.groupby_columns  # e.g., ["task"] or ["task", "seed"]
        task_cols = self.task_groupby_columns
        if self.seed_column is not None and self.seed_column in results_per_task.columns:
            task_seed_cols = [*task_cols, self.seed_column]
        else:
            task_seed_cols = task_cols

        # Per-(group) min/max ranks (1 = best); ties span [min_rank, max_rank]
        min_rank = df.groupby(task_seed_cols)[RANK].rank(method="min", ascending=True)
        max_rank = df.groupby(task_seed_cols)[RANK].rank(method="max", ascending=True)

        # Size of the tie a row belongs to (within group and exact error value)
        tie_size = df.groupby([*task_seed_cols, RANK])[RANK].transform("size").astype(float)

        # Each position k contributes 1 unit per group; split equally across ties covering k
        df["rank=1_count"] = ((min_rank <= 1) & (max_rank >= 1)).astype(float) / tie_size
        df["rank=2_count"] = ((min_rank <= 2) & (max_rank >= 2)).astype(float) / tie_size
        df["rank=3_count"] = ((min_rank <= 3) & (max_rank >= 3)).astype(float) / tie_size

        # Whatever isn't in top-3 goes to >3
        df["rank>3_count"] = 1.0 - (df["rank=1_count"] + df["rank=2_count"] + df["rank=3_count"])

        # Equal-task weighting: average over group_cols (e.g., seeds) then sum per method across tasks
        return (
            df.groupby(group_cols)[["rank=1_count", "rank=2_count", "rank=3_count", "rank>3_count"]]
            .mean()
            .groupby(self.method_col)
            .sum()
        )

    def compute_mrr(self, results_per_task: pd.DataFrame) -> pd.Series:
        """The mean over tasks of ``1 / rank``, with a task's value averaged over its seeds first; higher is
        better and 1 is a method that is first on every task.
        """
        results_per_task = results_per_task.copy()
        results_per_task["mrr"] = 1 / results_per_task["rank"]
        results_mrr_per_task = results_per_task.groupby(self.groupby_columns)["mrr"].mean()

        results_mrr = results_mrr_per_task.groupby(self.method_col).mean()
        results_mrr.name = "mrr"
        return results_mrr

    def compute_skill_score(
        self,
        results_per_task: pd.DataFrame,
        baseline_method: str,
    ) -> pd.Series:
        """One minus the geometric mean over tasks of the error relative to a baseline
        (:meth:`compute_relative_error`).

        It is 0 for the baseline, positive for a method with lower errors and negative for one with higher
        errors.
        """
        relative_error_gmean = self.compute_relative_error(
            results_per_task=results_per_task,
            baseline_method=baseline_method,
            agg="gmean",
        )
        skill_score = 1 - relative_error_gmean
        skill_score.name = "skill_score"
        return skill_score

    def compute_elo(
        self,
        results_per_task: pd.DataFrame,
        calibration_framework: str | None = None,
        calibration_elo: int | None = None,
        INIT_RATING: float = 1000,
        BOOTSTRAP_ROUNDS: int = 100,
        SCALE: int = 400,
        include_quantiles: bool = True,
        round_decimals: int | None = 1,
        use_bootstrap_median: bool = False,
        use_bootstrap_median_for_quantiles: bool = False,
        clip_negative_ci: bool = True,
        post_calibrate: bool = True,
        solver: Literal["auto", "ranks", "battles"] = "auto",
        solver_tol: float | None = None,
        tie_tol: float = 0.0,
        bootstrap_seed: int = 0,
    ) -> pd.DataFrame:
        """Compute Elo ratings for methods evaluated across multiple tasks.

        This aggregates per-task results into head-to-head “battles” and estimates
        per-method Elo scores either by maximum likelihood (single fit) or by a
        bootstrap procedure. Optionally returns uncertainty bars derived from the
        bootstrap distribution.

        Parameters
        ----------
        results_per_task
            Long-form DataFrame with one row per (method, task) containing an error metric.
            Must contain the columns referenced by ``self.method_col`` (method identifier),
            ``self.task_col`` (task identifier), and ``self.error_col`` (lower is better).
        calibration_framework
            Optional name of a reference method to anchor the Elo scale (e.g.,
            set that method’s Elo to ``calibration_elo``).
        calibration_elo
            Elo value assigned to ``calibration_framework`` when provided.
            Ignored if ``calibration_framework`` is ``None``.
        INIT_RATING
            Initial rating used to start optimization / simulation.
        BOOTSTRAP_ROUNDS
            Number of bootstrap resamples of tasks to estimate uncertainty.
            If set to 1, no resampling is performed and quantiles (if requested) collapse to the point estimate.
        SCALE
            Logistic scale factor in the Elo win-probability model (typical value is 400).
            Larger values make probabilities less sensitive to rating differences.
        include_quantiles
            If ``True``, include 2.5%/97.5% quantile bars (or point bars when ``BOOTSTRAP_ROUNDS == 1``).
        round_decimals
            If not ``None``, round the returned values to this many decimal places.
        use_bootstrap_median
            If ``True``, use the bootstrap median rating as the primary Elo estimate instead of the MLE point estimate.
        use_bootstrap_median_for_quantiles
            If ``True``, center the ± bars around the bootstrap median,
            otherwise they are centered around the chosen Elo point estimate.
        clip_negative_ci
            If ``True``, negative widths for ``elo+``/``elo-`` are clipped to 0.
            Negative width can occur if ``use_bootstrap_median=False`` and ``use_bootstrap_median_for_quantiles=False``.
        post_calibrate
            If ``True``, will perform bootstrapping and elo calculation without calibration to determine the 95% CI.
            After determining the 95% CI, the returned `elo` will be adjusted
            so that the `calibration_framework` has an elo of `calibration_elo`.
            This makes the 95% CI +/- independent of the calibration_framework.
        solver
            How the Bradley-Terry model is fitted. ``"ranks"`` reads each method's win total off its per-task
            ranks, which needs every method on every task and is linear in the number of methods.
            ``"battles"`` builds the table of pairwise battles and fits a logistic regression on it.
            ``"auto"`` takes the ranks when the results allow it. Both give the same ratings on complete
            results. The environment variables ``TABARENA_DISABLE_FAST_ELO`` and
            ``TABARENA_LEGACY_ELO_SOLVER_TOL`` turn ``"auto"`` into ``"battles"``.
        solver_tol
            The tolerance of the fit on battles. ``None`` takes :func:`bencheval.elo_utils.elo_solver_tol`.
            A value given here makes ``"auto"`` fit on battles, so that the value is the one that is used.
        tie_tol
            Two errors tie when they differ by at most this share of the larger one. 0 ties only equal errors.
        bootstrap_seed
            The seed of the task resampling.

        Returns:
        -------
        pd.DataFrame
            DataFrame indexed by method (index name = ``self.method_col``) sorted
            by descending Elo. Always contains:

            - ``elo`` : float
                The Elo rating for each method (rounded if ``round_decimals`` is set).

            If ``include_quantiles`` is ``True``, also contains:

            - ``elo+`` : float
                Upper error bar width (e.g., 97.5% quantile minus center).
            - ``elo-`` : float
                Lower error bar width (e.g., center minus 2.5% quantile).

            When ``BOOTSTRAP_ROUNDS == 1``, ``elo+`` and ``elo-`` will be 0.
        """
        if self.seed_column is not None and self.seed_column in results_per_task.columns:
            split_col = self.seed_column
        else:
            split_col = None

        if post_calibrate:
            post_calibration_framework = calibration_framework
            calibration_framework = None
        else:
            post_calibration_framework = None
        if calibration_elo is None:
            calibration_elo = INIT_RATING

        elo_helper = EloHelper(
            method_col=self.method_col,
            task_col=self.task_col,
            error_col=self.error_col,
            split_col=split_col,
            tie_tol=tie_tol,
            solver_tol=solver_tol,
        )
        # The rank path covers both the single fit and the bootstrap, so when it applies no battle
        # table is built at all.
        if solver == "auto":
            by_default = solver_tol is None and use_fast_elo()
            use_rank_path = by_default and elo_helper.can_compute_elo_from_ranks(results_per_task)
        elif solver in ("ranks", "battles"):
            use_rank_path = solver == "ranks"
        else:
            raise ValueError(f"solver is 'auto', 'ranks' or 'battles', not {solver!r}.")
        needs_bootstrap = use_bootstrap_median or (include_quantiles and BOOTSTRAP_ROUNDS > 1)

        battles = None if use_rank_path else elo_helper.convert_results_to_battles(results_df=results_per_task)

        if not use_rank_path and len(battles) == 0:
            task_groupby_cols = [self.task_col]
            if split_col is not None:
                task_groupby_cols.append(split_col)

            methods_per_task = results_per_task.groupby(task_groupby_cols)[self.method_col].nunique().sort_values()

            task_method_pairs = (
                results_per_task[[*task_groupby_cols, self.method_col]]
                .drop_duplicates()
                .sort_values([*task_groupby_cols, self.method_col])
            )

            observed_methods = sorted(results_per_task[self.method_col].dropna().unique())

            raise ValueError(
                "Cannot compute Elo because no valid pairwise method comparisons exist. "
                "At least one task/split must contain results for at least two methods.\n"
                f"\nTask grouping columns: {task_groupby_cols}"
                f"\nNum rows: {len(results_per_task)}"
                f"\nNum task/split groups: {len(methods_per_task)}"
                f"\nNum methods: {len(observed_methods)}"
                f"\nObserved methods: {observed_methods}"
                f"\n\nMethods per task/split:\n"
                f"{methods_per_task.to_string()}"
                f"\n\nObserved task/method pairs:\n"
                f"{task_method_pairs.head(100).to_string(index=False)}"
                f"\n\nShowing first {min(len(task_method_pairs), 100)} "
                f"of {len(task_method_pairs)} observed task/method pairs.",
            )

        bootstrap_median = None
        bootstrap_elo_lu = None
        bars_quantiles = None
        # Set when there is no bootstrap to take quantiles from, so the bars have no width to report.
        zero_width_bars = False
        if needs_bootstrap:
            bootstrap_fn = (
                elo_helper.compute_elo_ratings_from_ranks if use_rank_path else elo_helper.compute_elo_ratings
            )
            bootstrap_elo_lu = bootstrap_fn(
                **({"results_per_task": results_per_task} if use_rank_path else {"battles": battles}),
                calibration_framework=calibration_framework,
                calibration_elo=calibration_elo,
                INIT_RATING=INIT_RATING,
                BOOTSTRAP_ROUNDS=BOOTSTRAP_ROUNDS,
                SCALE=SCALE,
                show_process=False,
                seed=bootstrap_seed,
            )
            bootstrap_median = bootstrap_elo_lu.quantile(0.5)

        if use_bootstrap_median:
            elo = bootstrap_median
        elif use_rank_path:
            elo = elo_helper.compute_mle_elo_from_ranks(
                results_per_task=results_per_task,
                INIT_RATING=INIT_RATING,
                SCALE=SCALE,
                calibration_framework=calibration_framework,
                calibration_elo=calibration_elo,
            )
        else:
            elo = elo_helper.compute_mle_elo(
                battles=battles,
                INIT_RATING=INIT_RATING,
                SCALE=SCALE,
                calibration_framework=calibration_framework,
                calibration_elo=calibration_elo,
            )

        if include_quantiles:
            if BOOTSTRAP_ROUNDS > 1:
                assert bootstrap_elo_lu is not None
                bars_quantiles = pd.DataFrame(
                    dict(
                        lower=bootstrap_elo_lu.quantile(0.025),
                        upper=bootstrap_elo_lu.quantile(0.975),
                    )
                )
            else:
                print(
                    "Warning: Returning 95% CI quantiles for elo when BOOTSTRAP_ROUNDS<=1. "
                    "The CI is invalid and widths will be set to 0.",
                )
                zero_width_bars = True
                bars_quantiles = pd.DataFrame(
                    dict(
                        lower=elo,
                        upper=elo,
                    )
                )

        bars = pd.DataFrame(
            dict(
                elo=elo,
            )
        )

        if include_quantiles:
            assert bars_quantiles is not None
            # Center the bars on the bootstrap median only when it was actually computed;
            # otherwise (e.g. BOOTSTRAP_ROUNDS <= 1) fall back to the point estimate so the
            # bar widths collapse to 0 instead of raising on `bootstrap_median is None`.
            relative_to = (
                bootstrap_median if (use_bootstrap_median_for_quantiles and bootstrap_median is not None) else elo
            )
            if zero_width_bars:
                # Stated directly rather than as `upper - elo`: that subtraction is only zero for
                # finite ratings, and gives NaN for a method Bradley-Terry places at infinity.
                bars["elo+"] = 0.0
                bars["elo-"] = 0.0
            else:
                bars["elo+"] = bars_quantiles["upper"] - relative_to
                bars["elo-"] = relative_to - bars_quantiles["lower"]

            if clip_negative_ci:
                bars["elo+"] = bars["elo+"].clip(lower=0)
                bars["elo-"] = bars["elo-"].clip(lower=0)

        if post_calibrate and post_calibration_framework is not None:
            offset = calibration_elo - elo.loc[post_calibration_framework]
            bars["elo"] += offset

        bars = bars.sort_values(by="elo", ascending=False)
        if round_decimals is not None:
            bars["elo"] = np.round(bars["elo"], round_decimals)
            if include_quantiles:
                bars["elo+"] = np.round(bars["elo+"], round_decimals)
                bars["elo-"] = np.round(bars["elo-"], round_decimals)

        bars.index.name = self.method_col

        return bars

    def compute_relative_error(
        self,
        results_per_task: pd.DataFrame,
        baseline_method: str | None,
        agg: str = "mean",
        use_optimal: bool = False,
    ) -> pd.Series:
        """The error relative to a baseline, ``error / baseline_error``, averaged over tasks.

        Args:
            results_per_task: The output of :meth:`compute_results_per_task`.
            baseline_method: The method whose error is the divisor.
            agg: ``"mean"`` for the arithmetic mean over tasks, ``"gmean"`` for the geometric mean.
            use_optimal: Divide by the lowest error of the task in place of the baseline's.

        Returns:
            The relative error by method; a value below 1 is better than the baseline.
        """
        assert agg in ["mean", "gmean"]
        results_per_task = results_per_task.copy()
        results_per_task["relative_error"] = self.compute_relative_error_per(
            results_per_task=results_per_task,
            baseline_method=baseline_method,
            use_optimal=use_optimal,
        )
        relative_error_per_task = results_per_task.groupby(self.groupby_columns)["relative_error"].mean()
        if agg == "mean":
            relative_error = relative_error_per_task.groupby(self.method_col).mean()
        elif agg == "gmean":
            relative_error = relative_error_per_task.groupby(self.method_col).apply(gmean)
        else:
            raise ValueError(f"Invalid value for `agg`: {agg}")
        return relative_error

    def compute_relative_error_per(
        self,
        results_per_task: pd.DataFrame,
        baseline_method: str | None,
        use_optimal: bool = False,
    ):
        """``error / baseline_error`` of each row within its task.

        A positive error against a baseline error of 0 is infinite, and 0 against 0 is 1.

        Args:
            results_per_task: The output of :meth:`compute_results_per_task`.
            baseline_method: The method whose error is the divisor.
            use_optimal: Divide by the lowest error of the task in place of the baseline's.

        Returns:
            The relative error of each row, in the row order of ``results_per_task``.
        """
        task_groupby_cols = self._resolve_groupby_columns(results_per_task, task_only=True)
        if use_optimal:
            baseline_result = results_per_task.groupby(task_groupby_cols)[self.error_col].min()
        else:
            assert baseline_method is not None, "baseline_method must not be None!"
            # Collect the baseline error per task (one row per task group)
            baseline_result = results_per_task.loc[
                results_per_task[self.method_col] == baseline_method, [*task_groupby_cols, self.error_col]
            ]
            assert len(baseline_result) > 0, f"Baseline '{baseline_method}' does not exist!"

        baseline_result = baseline_result.rename(columns={self.error_col: "baseline_error"})
        # Map (join) the baseline error back onto every row of its task group
        results_per_task = results_per_task.merge(baseline_result, on=task_groupby_cols, how="left")

        # `relative_error = error / baseline_error` is a deliberate, unbounded ratio. When the
        # baseline is perfect (baseline_error == 0) but a method is not, the ratio is +inf, and
        # that +inf is intended: a positive error is infinitely large *relative* to a zero-error
        # baseline. It is NOT clamped (unlike the bounded baseline/frontier advantage metrics).
        # The only genuinely undefined case is 0 / 0 — method and baseline both perfect on the
        # task — which we treat as a tie, i.e. relative error 1.0.
        with np.errstate(divide="ignore", invalid="ignore"):
            relative_error = results_per_task[self.error_col] / results_per_task["baseline_error"]
        both_zero = (results_per_task[self.error_col] == 0) & (results_per_task["baseline_error"] == 0)
        relative_error = relative_error.mask(both_zero, 1.0)
        relative_error.name = "relative_error"
        return relative_error

    def compute_winrate(self, results_per_task: pd.DataFrame) -> pd.Series:
        """The share of its comparisons each method wins, over all other methods and tasks; a tie is half a win.

        On results where every method has every task it follows from the mean rank:
        ``winrate = 1 - (rank - 1) / (n_methods - 1)``.
        """
        if self.seed_column is not None and self.seed_column not in results_per_task.columns:
            seed_col = None
        else:
            seed_col = self.seed_column
        return compute_winrate(
            results_per_task=results_per_task,
            task_col=self.task_groupby_columns,
            method_col=self.method_col,
            error_col=self.error_col,
            seed_col=seed_col,
        )

    def compute_winrate_matrix(
        self,
        results_per_task: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute pairwise win-rates between methods.

        Parameters
        ----------
        results_per_task : pd.DataFrame

        Returns:
        -------
        pd.DataFrame
            Square DataFrame indexed and columned by methods.
            Entry (i, j) = win-rate of method i vs method j.
        """
        if self.seed_column is not None and self.seed_column not in results_per_task.columns:
            seed_col = None
        else:
            seed_col = self.seed_column
        return compute_winrate_matrix(
            results_per_task=results_per_task,
            task_col=self.task_groupby_columns,
            method_col=self.method_col,
            error_col=self.error_col,
            seed_col=seed_col,
        )

    def compare_rank_per(
        self,
        df: pd.DataFrame,
        task_groupby_cols: list[str],
    ) -> pd.Series:
        """The rank of each row among the rows of its task (:func:`bencheval.metrics.rank_per_task`).

        Args:
            df: Results with ``task_groupby_cols`` and the error column.
            task_groupby_cols: The columns that identify a task, with the seed when ranks are per seed.
        """
        return rank_per_task(df, task_groupby_cols, error=self.error_col)

    def compute_improvability_per(self, results_per_task: pd.DataFrame, task_groupby_cols: list[str]) -> pd.Series:
        """``1 - best_error / error`` of each row within its task
        (:func:`bencheval.metrics.improvability_per_task`).
        """
        return improvability_per_task(results_per_task, task_groupby_cols, error=self.error_col)

    def compute_baseline_advantage(
        self,
        results_per_task: pd.DataFrame,
        baseline_method: str,
    ) -> pd.Series:
        """The mean over tasks of each method's margin over a baseline (:meth:`compute_baseline_advantage_per`);
        higher is better and the baseline has 0.
        """
        task_groupby_cols = self._resolve_groupby_columns(results_per_task, task_only=True)
        seed_col = self.seed_column if self.seed_column in task_groupby_cols else None
        results_per_task = results_per_task.copy()
        results_per_task["baseline_advantage"] = self.compute_baseline_advantage_per(
            results_per_task,
            task_groupby_cols,
            baseline_method,
        )
        return compute_weighted_mean_by_task(
            df=results_per_task,
            value_col="baseline_advantage",
            task_col=self.task_groupby_columns,
            seed_col=seed_col,
            method_col=self.method_col,
            sort_asc=True,
        )

    def compute_baseline_advantage_per(
        self,
        results_per_task: pd.DataFrame,
        task_groupby_cols: list[str],
        baseline_method: str,
    ) -> pd.Series:
        """The signed margin of each row over a baseline on its task:
        ``(baseline_error - error) / max(baseline_error, error)``.

        It is between -1 and 1: positive for a row with a lower error than the baseline, and 0 for the baseline
        and for a row where both errors are 0.

        Args:
            results_per_task: The output of :meth:`compute_results_per_task`.
            task_groupby_cols: The columns that identify a task, with the seed when the margin is per seed.
            baseline_method: The method the rows are compared with.

        Returns:
            The margin of each row, on the index of ``results_per_task``.
        """
        df = results_per_task.copy()

        # Collect the baseline error per task (one row per task group)
        base = df.loc[df[self.method_col] == baseline_method, [*task_groupby_cols, self.error_col]].rename(
            columns={self.error_col: "baseline_error"}
        )

        # Map (join) the baseline error back onto every row of its task group
        df = df.merge(base, on=task_groupby_cols, how="left")

        # Denominator: max(baseline_error, this_row_error) per row. Use ``np.nan``
        # (not ``pd.NA``) to mark divide-by-zero rows as missing so the Series stays
        # float64 — ``pd.NA`` would upcast it to object dtype, and the later
        # ``.fillna(0)`` would then silently downcast back to float (deprecated in
        # pandas 2.2, emits a FutureWarning).
        denominator = df[[self.error_col, "baseline_error"]].max(axis=1).replace(0, np.nan)

        # Baseline advantage: (baseline - current) / denom
        baseline_advantage = ((df["baseline_error"] - df[self.error_col]) / denominator).fillna(0)

        baseline_advantage.name = "baseline_advantage"
        baseline_advantage.index = results_per_task.index  # preserve original alignment
        return baseline_advantage

    @staticmethod
    def _loo_min(errors: pd.Series) -> np.ndarray:
        """Leave-one-out minimum: for each entry, the smallest error among all *other* entries.

        This is the group minimum for any row above the minimum, and the 2nd-smallest value for
        the single row holding a unique minimum. When the minimum is tied, the 2nd-smallest equals
        the minimum, so the tied rows correctly keep the minimum. Returns NaN for singleton groups
        (a method with no competitor on the task).
        """
        arr = errors.to_numpy()
        n = arr.shape[0]
        if n < 2:
            return np.full(n, np.nan)
        order = np.argsort(arr, kind="stable")
        smallest = arr[order[0]]
        second = arr[order[1]]
        return np.where(arr > smallest, smallest, second)

    def compute_frontier_advantage_per(self, results_per_task: pd.DataFrame, task_groupby_cols: list[str]) -> pd.Series:
        """Per-(task) frontier advantage: a method's signed margin over the best *other* method.

        For method ``i`` on a task with error ``e_i`` and best-other ("best-in-hindsight ignoring
        itself") error ``e_loo = min_{j != i} e_j`` — the performance frontier excluding ``i`` ::

            frontier_advantage_i = (e_loo - e_i) / max(e_loo, e_i)

        Bounded to ``[-1, 1]`` (higher is stronger). Positive means ``i`` is the unique best and the
        value is its fractional margin over the runner-up; negative means ``i`` trails the best
        method (there it equals ``-improvability``). Unlike ``rank`` / ``improvability``, it does not
        saturate once a method is best — a method that wins by a wide margin scores higher than one
        that barely edges the runner-up — so per-method frontier advantage sorts tasks from
        strongest to weakest for that method.
        """
        e = results_per_task[self.error_col]
        loo_best = results_per_task.groupby(task_groupby_cols, sort=False)[self.error_col].transform(self._loo_min)
        denominator = pd.concat([e, loo_best], axis=1).max(axis=1).replace(0, pd.NA)
        frontier_advantage = ((loo_best - e) / denominator).fillna(0)
        frontier_advantage.name = FRONTIER_ADVANTAGE
        return frontier_advantage

    def compute_frontier_advantage(self, results_per_task: pd.DataFrame) -> pd.Series:
        """Equal-task-weighted mean frontier advantage per method (higher is better)."""
        task_groupby_cols = self._resolve_groupby_columns(results_per_task, task_only=True)
        seed_col = self.seed_column if self.seed_column in task_groupby_cols else None
        results_per_task = results_per_task.copy()
        results_per_task[FRONTIER_ADVANTAGE] = self.compute_frontier_advantage_per(results_per_task, task_groupby_cols)
        return compute_weighted_mean_by_task(
            df=results_per_task,
            value_col=FRONTIER_ADVANTAGE,
            task_col=self.task_groupby_columns,
            seed_col=seed_col,
            method_col=self.method_col,
            sort_asc=False,
        )

    def compute_loss_rescaled_per(self, results_per_task: pd.DataFrame, task_groupby_cols: list[str]) -> pd.Series:
        """``(error - best) / (worst - best)`` of each row within its task
        (:func:`bencheval.metrics.rescaled_loss_per_task`).
        """
        return rescaled_loss_per_task(results_per_task, task_groupby_cols, error=self.error_col)

    def compute_rank(self, results_per_task: pd.DataFrame) -> pd.Series:
        """The mean rank of each method over tasks, with a task's rank averaged over its seeds first; the lowest
        mean rank comes first.
        """
        if self.seed_column is not None and self.seed_column not in results_per_task.columns:
            seed_col = None
        else:
            seed_col = self.seed_column

        results_rank = compute_weighted_mean_by_task(
            df=results_per_task,
            value_col=RANK,
            task_col=self.task_groupby_columns,
            seed_col=seed_col,
            method_col=self.method_col,
            sort_asc=True,
        )
        results_rank.name = RANK
        return results_rank

    # TODO: Make faster, can be 100x faster if vectorized properly.
    def _bootstrap_weighted_task_means(
        self,
        tasks: list[str],
        data: pd.DataFrame,
        agg_column: str,
        num_round: int,
        seed: int = 0,
    ) -> pd.DataFrame:
        """Bootstrap the per-method, task-weighted mean of ``agg_column`` by resampling tasks.

        A resample is just a multiplicity vector over tasks, so every round is a column of one
        matrix product against the (method x task) table of values -- rather than a copy, a map and
        a groupby per round.

        A (method, task) pair absent from ``data`` contributes nothing, and a task absent from
        ``tasks`` is ignored, matching the weighting this replaces.
        """
        values = (
            data.pivot_table(index=self.method_col, columns=self.task_col, values=agg_column, aggfunc="sum")
            .reindex(columns=pd.Index(tasks))
            .fillna(0.0)
        )

        num_tasks = len(tasks)
        rng = np.random.default_rng(seed=seed)
        counts = np.empty((num_tasks, num_round))
        for round_idx in range(num_round):
            counts[:, round_idx] = np.bincount(rng.choice(num_tasks, size=num_tasks, replace=True), minlength=num_tasks)

        means = pd.DataFrame(values.to_numpy() @ counts / num_tasks, index=values.index).T
        means.columns.name = agg_column
        return means[means.median().sort_values(ascending=False).index]

    def _seed_col_if_present(self, df: pd.DataFrame) -> str | None:
        if self.seed_column is not None and self.seed_column in df.columns:
            return self.seed_column
        return None

    def _score_weighted_mean_by_task(
        self,
        df: pd.DataFrame,
        *,
        value_col: str,
        sort_asc: bool,
    ) -> pd.Series:
        """Returns a per-method Series of weighted means using the same equal-task weighting
        logic as other parts of BenchmarkEvaluator.
        """
        seed_col = self._seed_col_if_present(df)
        return compute_weighted_mean_by_task(
            df=df,
            value_col=value_col,
            task_col=self.task_groupby_columns,
            seed_col=seed_col,
            method_col=self.method_col,
            sort_asc=sort_asc,
        )

    def score_if_remove_method(
        self,
        metric: MetricSpec,
        results_per_task: pd.DataFrame,
        *,
        method_1: str,
        method_2: str,
    ) -> float:
        """Compute the scalar score for method_1 after removing method_2 and recomputing metric.
        Returns the resulting score (NOT delta).
        """
        # Keep your prior convention: if we remove method_1 itself, return baseline score on provided df.
        if method_1 == method_2:
            if not self._metric_subset_ok(metric, results_per_task):
                return float("nan")
            metric_values = metric.compute(self, results_per_task)
            return float(metric.score(self, results_per_task, metric_values, method_1))

        subset = results_per_task.loc[results_per_task[self.method_col] != method_2].copy()
        if not self._metric_subset_ok(metric, subset):
            return float("nan")
        metric_values = metric.compute(self, subset)
        return float(metric.score(self, subset, metric_values, method_1))

    def score_series_if_remove_each_method(
        self,
        metric: MetricSpec,
        results_per_task: pd.DataFrame,
        *,
        method_1: str,
    ) -> pd.Series:
        """For a fixed method_1, return a Series indexed by method_2 with values = resulting score
        for method_1 if method_2 were removed.
        """
        methods = results_per_task[self.method_col].dropna().astype(str).unique().tolist()

        scores: dict[str, float] = {}
        for method_2 in methods:
            # Never propose removing required methods (e.g., Elo calibration framework)
            if method_2 in metric.required_methods:
                continue
            scores[method_2] = self.score_if_remove_method(
                metric,
                results_per_task,
                method_1=method_1,
                method_2=method_2,
            )

        s = pd.Series(scores, name=f"{metric.name}_score_for_{method_1}_if_remove_method")
        # Sorting: for min-metrics ascending is "better"; for max-metrics descending is "better"
        return s.sort_values(ascending=(metric.direction == "min"))

    def greedy_remove_methods_optimize_score(
        self,
        metric: MetricSpec,
        results_per_task: pd.DataFrame,
        *,
        method_1: str,
        stop_at_score: float | None = None,
    ) -> pd.Series:
        """Iteratively remove method_2 that yields the best improvement for method_1
        according to metric.direction, recomputing the metric each iteration.

        Returns:
            pd.Series indexed by removed method_2 in removal order
            values = resulting score for method_1 at that iteration (NOT delta).
        """
        current = results_per_task
        removed_in_order: dict[str, float] = {}

        while True:
            # Compute current score for method_1 (and stop checks)
            if not self._metric_subset_ok(metric, current):
                break
            current_metric = metric.compute(self, current)
            cur_score = float(metric.score(self, current, current_metric, method_1))

            # Stop criteria
            if pd.isna(cur_score):
                break
            if stop_at_score is not None:
                if metric.direction == "min" and cur_score <= stop_at_score:
                    break
                if metric.direction == "max" and cur_score >= stop_at_score:
                    break

            remaining_methods = current[self.method_col].dropna().astype(str).unique().tolist()
            # Exclude method_1 and any required methods (e.g., calibration framework)
            candidates = [m for m in remaining_methods if m != method_1 and m not in metric.required_methods]
            if not candidates:
                break

            candidate_scores: dict[str, float] = {}
            for method_2 in candidates:
                subset = current.loc[current[self.method_col] != method_2].copy()
                if not self._metric_subset_ok(metric, subset):
                    if metric.invalid_subset_policy == "skip":
                        continue
                    candidate_scores[method_2] = float("nan")
                    continue
                subset_metric = metric.compute(self, subset)
                candidate_scores[method_2] = float(metric.score(self, subset, subset_metric, method_1))

            scores_s = pd.Series(candidate_scores).dropna()
            if scores_s.empty:
                break

            # Choose best candidate depending on direction
            best_method_2 = scores_s.idxmin() if metric.direction == "min" else scores_s.idxmax()

            best_score = float(scores_s.loc[best_method_2])
            removed_in_order[best_method_2] = best_score

            # Remove best_method_2 and continue
            current = current.loc[current[self.method_col] != best_method_2]

        return pd.Series(removed_in_order, name=f"{metric.name}_score_iter_for_{method_1}")

    def greedy_score_matrix(
        self,
        metric: MetricSpec,
        results_per_task: pd.DataFrame,
        *,
        methods_1: Iterable[str] | None = None,
        stop_at_score: float | None = None,
    ) -> pd.DataFrame:
        """Build a DataFrame:
        rows = method_2 (removed)
        cols = method_1
        cell = resulting score for method_1 at the iteration when method_2 was removed.
        """
        if methods_1 is None:
            methods_1 = results_per_task[self.method_col].dropna().astype(str).unique().tolist()

        col_series: dict[str, pd.Series] = {}
        for method_1 in methods_1:
            col_series[method_1] = self.greedy_remove_methods_optimize_score(
                metric,
                results_per_task,
                method_1=method_1,
                stop_at_score=stop_at_score,
            )

        return pd.DataFrame(col_series)

    # ----------------------------
    # MetricSpec factories
    # ----------------------------

    def metric_spec_error(self) -> MetricSpec:
        """Lower is better. Score = weighted mean error (equal task weighting)."""

        def compute(self: BenchmarkEvaluator, df: pd.DataFrame) -> pd.Series:
            # row-aligned; no recomputation needed
            return df[self.error_col]

        def score(self: BenchmarkEvaluator, df: pd.DataFrame, values: pd.Series, method_1: str) -> float:
            groupby_columns = self._resolve_groupby_columns(df)
            tmp = df[groupby_columns].copy()
            tmp[self.error_col] = values.to_numpy()
            per_method = self._score_weighted_mean_by_task(tmp, value_col=self.error_col, sort_asc=True)
            return float(per_method.get(method_1, float("nan")))

        return MetricSpec(
            name=self.error_col,
            direction="min",
            alignment="row",
            compute=compute,
            score=score,
        )

    def metric_spec_rank(self) -> MetricSpec:
        """Lower is better. Score = weighted mean rank."""

        def compute(self: BenchmarkEvaluator, df: pd.DataFrame) -> pd.Series:
            task_groupby_cols = self._resolve_groupby_columns(df, task_only=True)
            return self.compare_rank_per(df=df, task_groupby_cols=task_groupby_cols)

        def score(self: BenchmarkEvaluator, df: pd.DataFrame, values: pd.Series, method_1: str) -> float:
            groupby_columns = self._resolve_groupby_columns(df)
            tmp = df[groupby_columns].copy()
            tmp[RANK] = values.to_numpy()
            per_method = self._score_weighted_mean_by_task(tmp, value_col=RANK, sort_asc=True)
            return float(per_method.get(method_1, float("nan")))

        return MetricSpec(
            name=RANK,
            direction="min",
            alignment="row",
            compute=compute,
            score=score,
        )

    def metric_spec_improvability(self) -> MetricSpec:
        """Lower is better (0 is ideal). Score = weighted mean improvability."""

        def compute(self: BenchmarkEvaluator, df: pd.DataFrame) -> pd.Series:
            task_groupby_cols = self._resolve_groupby_columns(df, task_only=True)
            return self.compute_improvability_per(results_per_task=df, task_groupby_cols=task_groupby_cols)

        def score(self: BenchmarkEvaluator, df: pd.DataFrame, values: pd.Series, method_1: str) -> float:
            groupby_columns = self._resolve_groupby_columns(df)
            tmp = df[groupby_columns].copy()
            tmp[IMPROVABILITY] = values.to_numpy()
            per_method = self._score_weighted_mean_by_task(tmp, value_col=IMPROVABILITY, sort_asc=True)
            return float(per_method.get(method_1, float("nan")))

        return MetricSpec(
            name=IMPROVABILITY,
            direction="min",
            alignment="row",
            compute=compute,
            score=score,
        )

    def metric_spec_elo(self, **elo_kwargs) -> MetricSpec:
        """Higher is better. Score = Elo value for method_1 computed on the subset."""
        calibration_framework = elo_kwargs.get("calibration_framework")
        required = frozenset([calibration_framework]) if calibration_framework else frozenset()

        def compute(self: BenchmarkEvaluator, df: pd.DataFrame) -> pd.Series:
            bars = self.compute_elo(
                results_per_task=df,
                include_quantiles=False,
                round_decimals=None,
                **elo_kwargs,
            )
            # method-aligned Series
            return bars["elo"]

        def score(self: BenchmarkEvaluator, df: pd.DataFrame, values: pd.Series, method_1: str) -> float:
            return float(values.get(method_1, float("nan")))

        return MetricSpec(
            name="elo",
            direction="max",
            alignment="method",
            compute=compute,
            score=score,
            required_methods=required,
            invalid_subset_policy="raise",
        )

    def _metric_subset_ok(self, metric: MetricSpec, df: pd.DataFrame) -> bool:
        """Return True if df satisfies metric.required_methods; otherwise obey policy."""
        if not metric.required_methods:
            return True
        present = set(df[self.method_col].dropna().astype(str).unique())
        missing = set(metric.required_methods) - present
        if not missing:
            return True
        if metric.invalid_subset_policy == "raise":
            raise ValueError(
                f"Metric {metric.name!r} requires methods {sorted(metric.required_methods)}, "
                f"but subset is missing {sorted(missing)}.",
            )
        if metric.invalid_subset_policy == "nan":
            return False
        # "skip"
        return False
