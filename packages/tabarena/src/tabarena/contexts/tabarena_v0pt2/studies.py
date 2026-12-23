"""Studies: the results of a plan that departs from the arena, read next to those of the leaderboard.

A study is a plan with other settings of a method, another budget policy or other seeds. Its results are stored
under its name (:func:`tabarena.store.layout.study_arena`) and are in no leaderboard. The functions here put the
entries of a study next to the leaderboard entries of the same methods. :data:`STUDY_PLANS` are the studies the arena
names: what each changes and the tasks it runs on, so a plan needs the name alone. One of them, ``smoke``, is the
end-to-end check of the benchmark itself: every task of a release on a small sample of its train rows and of its
test rows and under a short budget, so that every item of every method finishes, on the default machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from tabarena.contexts.tabarena_v0pt2.tuning import COLUMNS
from tabarena.pipeline import DefaultValidation, StratifiedSubsample
from tabarena.run import BudgetPolicy, SampledTest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from data_foundry.task import TaskSpec

    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.splits import SplitSet
    from tabarena.store import ResultStore

SMOKE_ROWS = 10_000
"""The train rows of an item of the ``smoke`` study, at most, and as many test rows at most."""
SMOKE_CELLS = 1_000_000
"""The cells of a side of an item of the ``smoke`` study, at most: its rows times the feature columns of the task."""
SMOKE_MIN_ROWS = 1_000
"""The rows the cells bound of the ``smoke`` study leaves a side, however wide the task is."""
STUDY_COLUMNS = (*COLUMNS, "study", "seed_replicate")
"""The columns of :func:`study_entries`: the entry columns, the study (empty on the leaderboard), the seed replicate."""
ENTRY = ["method", "base_method", "dataset"]
SPLIT = ["repeat", "outer_fold"]


def _every_task(spec: TaskSpec) -> bool:
    return True


def _temporal(spec: TaskSpec) -> bool:
    return spec.info.column_roles.time is not None


def _temporal_with_gap(spec: TaskSpec) -> bool:
    return _temporal(spec) and spec.info.column_roles.gap is not None


def _temporal_with_entities(spec: TaskSpec) -> bool:
    return _temporal(spec) and spec.info.column_roles.entity is not None


@dataclass(frozen=True)
class StudyPlan:
    """A study the arena names."""

    name: str
    question: str
    """What the study answers, in one sentence."""
    study: dict[str, Any]
    """A pipeline element name to the element that replaces the method's, or to ``None`` for a stage switched
    off. An element replaces the method's whole: a method with a validation of its own gets the one named here."""
    on: Callable[[TaskSpec], bool]
    """Whether the study runs on a task. A task on which the change changes nothing is left out."""
    budget: BudgetPolicy | None = None
    """The budget policy of the study; the arena's when ``None``."""
    splits: str | None = None
    """The splits of the arena the study runs on when a plan names none; the config's when ``None``."""
    configs: int | None = None
    """The configs per method when a plan names no count; the arena's count when ``None``."""
    test_sample: SampledTest | None = None
    """The test rows an item predicts and scores; the whole test side when ``None``, as on the leaderboard. A study
    that reads its results against the leaderboard keeps the whole side."""


STUDY_PLANS: dict[str, StudyPlan] = {
    found.name: found
    for found in (
        StudyPlan(
            "temporal-forward-windows",
            "Do forward windows, which never fit on rows newer than the validated ones, select and stop a model "
            "better than blocked folds?",
            {"validation": DefaultValidation(temporal="forward")},
            _temporal,
        ),
        StudyPlan(
            "temporal-gap",
            "What does repeating the outer gap around each validation block change?",
            {"validation": DefaultValidation(gap=True)},
            _temporal_with_gap,
        ),
        StudyPlan(
            "temporal-entities-together",
            "What does keeping the entities of a validation block out of its fit rows change?",
            {"validation": DefaultValidation(keep_entities_apart=False)},
            _temporal_with_entities,
        ),
        StudyPlan(
            "smoke",
            "Does every stage run end to end on every task of the release, from the plan to a leaderboard?",
            {
                "validation": DefaultValidation(folds=3),
                "sampler": StratifiedSubsample(max_rows=SMOKE_ROWS, max_cells=SMOKE_CELLS, min_rows=SMOKE_MIN_ROWS),
            },
            _every_task,
            budget=BudgetPolicy(
                a=0.0,
                b=1.0,
                fit_min_s=1_800.0,
                fit_max_s=1_800.0,
                predict="fit",
                system_multiple=1.0,
                large_above_cells=None,
            ),
            splits="lite",
            configs=1,
            test_sample=SampledTest(max_rows=SMOKE_ROWS, max_cells=SMOKE_CELLS, min_rows=SMOKE_MIN_ROWS),
        ),
    )
}
"""The three ablations of the default validation on temporal tasks, each read against the leaderboard with
:func:`against_leaderboard`, and ``smoke``, the check of the run path: the first split of every task, the default
config, at most :data:`SMOKE_ROWS` train rows and :data:`SMOKE_CELLS` train cells (and :data:`SMOKE_MIN_ROWS`
rows of a task that wide), three inner folds, and 30 minutes for a fit and for the fit of a system. The sample
is drawn with the seed every method shares on a split, so every method of a smoke run fits the same rows, and a
method's own sampler is replaced. It is drawn within the rows Data Foundry drew, which the feature steps are fitted
on as on the leaderboard. The cells bound is there for the wide tasks: a method that cannot stop early
pays for every column of its rows, and a text step multiplies the columns. The 30 minutes cover the slow case
of a small sample, the 25 inner fits (5 folds, 5 repeats) of a small train side. The test side is sampled
with the same bounds (:class:`~tabarena.run.SampledTest`), without a label, by the same seed, so every method
predicts the same rows and a prediction costs little on every task: its limit is the 30 minutes of a fit, and
every task runs on the default machine tier. The run therefore says nothing about the limits of the leaderboard:
whether a method predicts the whole test side of a large task in time and in memory shows in a pilot under the
arena's budget. The limits are set so that no item of a registry method fails; a smoke run with a failed item
has found something to fix, in the method, the run path or the study.
:meth:`TabArenaV0pt2Context.of_study` gives the context that reads the results of a study as a leaderboard of
its own."""


def study_entries(
    context: TabArenaV0pt2Context,
    store: ResultStore,
    name: str,
    methods: Sequence[str],
    *,
    splits: str | SplitSet | None = None,
    seed_replicates: Sequence[int] = (0,),
    workers: int = 1,
) -> pd.DataFrame:
    """The entries of some methods under a study, and their leaderboard entries (:meth:`TabArenaV0pt2Context.study`).

    Raises:
        ValueError: The study scored other test rows of a split than the leaderboard, or its methods than each other
            (a study with a sample of the test side). Its errors are no difference to the leaderboard's:
            :meth:`TabArenaV0pt2Context.of_study` reads such a study as a leaderboard of its own.
    """
    from tabarena.contexts.tabarena_v0pt2.evaluation import first_apart, scored_other_rows

    datasets = set(context.cells(splits).dataset)
    apart = scored_other_rows(store.of_study(name), methods, datasets=datasets, leaderboard=store.of_study(""))
    if apart:
        raise ValueError(
            f"The study {name} is not read next to the leaderboard, the two scored other test rows:\n  "
            + first_apart(apart)
        )
    sides = ((store.of_study(""), "", (0,)), (store.of_study(name), name, tuple(seed_replicates)))
    frames = []
    for method in methods:
        for side, study, replicates in sides:
            for replicate in replicates:
                try:
                    found = context.entries(side, method, splits=splits, workers=workers, seed_replicate=replicate)
                except FileNotFoundError:  # this side has no upload of the method
                    break
                frames.append(found.assign(study=study, seed_replicate=replicate))
    frames = [frame for frame in frames if len(frame)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(STUDY_COLUMNS))


def _errors(entries: pd.DataFrame, by: str | pd.Series) -> pd.DataFrame:
    """The error of every finished entry on every split, one column per value of ``by``."""
    done = entries[entries.status == "ok"]
    done = done.assign(metric_error=done.metric_error.astype(float))
    by = by if isinstance(by, str) else by.loc[done.index]
    return done.pivot_table(index=[*ENTRY, *SPLIT], columns=by, values="metric_error", aggfunc="mean")


def against_leaderboard(entries: pd.DataFrame) -> pd.DataFrame:
    """Per entry and dataset: the error on the leaderboard and under the study, on the splits both have.

    Args:
        entries: :func:`study_entries` of one study.

    Returns:
        ``method`` (the entry), ``base_method``, ``dataset``, ``n_splits``, ``error_leaderboard``, ``error_study`` and
        ``difference``. The errors are means over the splits with a finished entry on both sides, and the
        study's also over its seed replicates. ``difference`` is the study's error minus the leaderboard's: below
        zero, the study has the lower error. An entry without such a split has no row.
    """
    columns = [*ENTRY, "n_splits", "error_leaderboard", "error_study", "difference"]
    per_split = _errors(entries, entries.study.eq("").map({True: "leaderboard", False: "study"}).rename("side"))
    if not {"leaderboard", "study"} <= set(per_split.columns):
        return pd.DataFrame(columns=columns)
    both = per_split.dropna(subset=["leaderboard", "study"])
    out = both.groupby(level=ENTRY).agg(
        n_splits=("leaderboard", "size"), error_leaderboard=("leaderboard", "mean"), error_study=("study", "mean")
    )
    out["difference"] = out.error_study - out.error_leaderboard
    return out.reset_index()[columns]


def seed_spread(entries: pd.DataFrame) -> pd.DataFrame:
    """Per entry and dataset: how far the error moves with the seed.

    The rows of the leaderboard are seed replicate 0 and count as one replicate next to those of the study, so the
    table is for a study that changes the seeds and nothing else.

    Args:
        entries: :func:`study_entries` of a seed study.

    Returns:
        ``method`` (the entry), ``base_method``, ``dataset``, ``n_replicates``, ``error_mean`` and ``error_std``.
        The error of a replicate is its mean over the splits on which every replicate has a finished entry; the
        table gives the mean and the sample standard deviation of that error over the replicates. Rows that
        hold one replicate give an empty table.
    """
    columns = [*ENTRY, "n_replicates", "error_mean", "error_std"]
    per_split = _errors(entries, "seed_replicate")
    if per_split.shape[1] < 2:
        return pd.DataFrame(columns=columns)
    of_replicate = per_split.dropna().groupby(level=ENTRY).mean()
    out = pd.DataFrame(
        {
            "n_replicates": per_split.shape[1],
            "error_mean": of_replicate.mean(axis=1),
            "error_std": of_replicate.std(axis=1, ddof=1),
        }
    )
    return out.reset_index()[columns]


def post_effect(results: pd.DataFrame) -> pd.DataFrame:
    """Per method and dataset: the test error of a method's raw output and of what the pipeline made of it.

    Calibration and the decision rule turn the raw output into the final prediction, and a record scores
    both, so the table needs no run of its own.

    Args:
        results: :meth:`tabarena.store.RecordSource.results` of one or more methods.

    Returns:
        ``method``, ``dataset``, ``n_records``, ``n_changed`` (the records whose two errors differ),
        ``error_raw``, ``error_final`` (means over the records) and ``difference``, the final error minus the
        raw one: below zero, calibration and the decision rule lowered the test error.
    """
    columns = ["method", "dataset", "n_records", "n_changed", "error_raw", "error_final", "difference"]
    scored = results.dropna(subset=["metric_error", "metric_error_raw"])
    if scored.empty:
        return pd.DataFrame(columns=columns)
    scored = scored.assign(changed=scored.metric_error != scored.metric_error_raw)
    out = scored.groupby(["method", "dataset"], as_index=False).agg(
        n_records=("metric_error", "size"),
        n_changed=("changed", "sum"),
        error_raw=("metric_error_raw", "mean"),
        error_final=("metric_error", "mean"),
    )
    out["difference"] = out.error_final - out.error_raw
    return out[columns]
