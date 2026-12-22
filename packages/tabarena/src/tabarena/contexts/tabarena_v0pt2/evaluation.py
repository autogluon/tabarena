"""From the entries of methods to a leaderboard: which methods are in, what stands in for a cell without a
result, and the views of the leaderboard.

A method is ``complete`` when every planned item finished, ``complete_with_exclusions`` when every failure it has
left was signed off as unfixable in its triage worklist, and ``incomplete`` otherwise. An incomplete method is on
no leaderboard and in nobody's Elo. A cell of an entry without a result, in a method that is not incomplete, takes the
value of a reference entry. Imputation happens here and nowhere earlier, so the reference and the thresholds are
settings of an evaluation and change without a rerun.

A release can hold a dataset that the release a method ran on did not: an added one, or one that was built
again. Such a dataset does not make the method incomplete. The method is partial: it keeps its place with the
datasets it has, takes no imputed value on the others, and is in the Elo of no headline entry.

The times and costs of an entry (:mod:`tabarena.contexts.tabarena_v0pt2.tuning`) are stated per 1,000 rows here,
from the stored seconds and the row counts of the split (:data:`PER_1K`): a measure of the fit per 1,000 rows a fit
gets by default, one of the prediction per 1,000 predicted rows, and an end-to-end one per 1,000 rows of both.
Nothing is divided while a run is timed. An entry that fitted fewer rows through a sampler of its own keeps the
task's count and has the sampler among its tags. The time to deploy is the train time of the leaderboard; the machine
time of an entry stays with its entries and is on no leaderboard.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from data_foundry.task import TaskSpec

    from tabarena.run import Budget
    from tabarena.store import ResultStore

CELL = ["dataset", "fold"]
UNSUPPORTED = "unsupported_input"
"""The triage class of a cell outside a method's declared limits."""
VIEWS = ("headline", "common_support", "eligible")
ROWS = {"train": "n_train", "test": "n_test", "all": "n_rows"}
"""Per side of a measure, the column of the cells with its row count; ``n_rows`` is the train and test rows."""
MEASURES = {
    "time_to_deploy_s": "train",
    "time_infer_s": "test",
    "time_end_to_end_s": "all",
    "time_features_fit_s": "train",
    "time_model_fit_s": "train",
    "time_model_fit_sequential_s": "train",
    "time_final_fit_s": "train",
    "time_post_s": "train",
    "time_features_predict_s": "test",
    "time_model_predict_s": "test",
    "cost_to_deploy_usd": "train",
    "cost_infer_usd": "test",
    "cost_end_to_end_usd": "all",
}
"""The times and costs of a result, by the side of a split whose rows a value per 1,000 rows is of."""
PER_1K = {name: (f"{name}_per_1k", ROWS[side]) for name, side in MEASURES.items()}
"""Per time or cost column of a result: the column of its value per 1,000 rows, and the row count it is divided
by. The end-to-end values are taken per cell, so their median over datasets is the median of the cells' totals
and no sum of two medians."""
OWN_FIT_SIDE = (
    "time_to_deploy_s",
    "time_features_fit_s",
    "time_model_fit_s",
    "time_model_fit_sequential_s",
    "time_post_s",
    "cost_to_deploy_usd",
)
"""The columns of a result that a cell keeps from its own entry when its value is imputed: a failed run is
charged what it used."""


@dataclass(frozen=True)
class EvaluationSettings:
    """The settings of an evaluation. Every number is a working value."""

    reference: tuple[str, ...] = ("RandomForest (default)",)
    """The entries whose value stands in for a cell without a result: the first one that has the cell."""
    max_imputed_share: float | None = None
    """A share such as 0.05 keeps an entry with a larger share of imputed cells out of the headline. ``None``, the
    current choice, sets no limit: every entry whose cells all have a value is in the headline."""
    max_failed_share_of_dataset: float | None = None
    """A share such as 1/3 imputes the whole dataset of an entry that failed on a larger share of its splits.
    ``None``, the current choice, imputes only the splits that failed."""
    anchor_elo: int = 1000
    """The Elo of the first reference entry on every leaderboard that holds it."""


def signed_off(entry: dict[str, Any]) -> bool:
    """Whether a triage entry closes its failures as unfixable: that status, a class, and a name."""
    return str(entry.get("status") or "") == "unfixable" and bool(entry.get("class")) and bool(entry.get("decided_by"))


@dataclass(frozen=True)
class MethodState:
    """Where a method stands against its plan.

    Attributes:
        method: The method.
        state: ``complete``, ``complete_with_exclusions`` or ``incomplete``.
        planned: The planned items: one per config and outer split.
        missing: Planned items without a record, on the datasets that are not in ``lacks``.
        open: Failed items whose signature has no signed-off entry: untriaged, or fixed and not run again.
        excluded: The failed items that are signed off: ``dataset``, ``repeat``, ``fold``, ``config``,
            ``signature`` and the triage ``class``.
        stale: Planned items among ``missing`` whose record does not count for the release: it is of another
            dataset build, or it was scored under another scorer and not rescored.
        lacks: The datasets of the plan in a build that no release the upload ran on holds: the release of the
            state added them or built them again. Their planned items are not among ``missing``, and their
            cells take no imputed value.
        over_limit: Planned items among ``missing`` whose record finished with a fit or predict clock past the
            deadline of the arena's budget for its task. Such a record ran under another budget, so it is no
            record of its planned item.
    """

    method: str
    state: Literal["complete", "complete_with_exclusions", "incomplete"]
    planned: int
    missing: int
    open: int
    excluded: pd.DataFrame = field(repr=False)
    stale: int = 0
    lacks: tuple[str, ...] = ()
    over_limit: int = 0

    @property
    def partial(self) -> bool:
        """Whether the method is evaluated without datasets that the release of its upload does not hold."""
        return self.state != "incomplete" and bool(self.lacks)

    @property
    def why(self) -> str:
        """The reason of the state, as one clause."""
        if self.state == "incomplete":
            parts = [f"{self.missing:,} planned items have no record"] if self.missing else []
            if self.stale and parts:
                parts[0] += f" for the release ({self.stale:,} have one of another dataset build or scorer)"
            if self.over_limit and parts:
                parts[0] += f" within the time limits of the arena ({self.over_limit:,} have one that ran past them)"
            parts += [f"{self.open:,} failures have no signed-off triage entry"] if self.open else []
            return " and ".join(parts)
        done = "every planned item finished"
        if self.state == "complete_with_exclusions":
            done = f"{len(self.excluded):,} failures are signed off as unfixable"
        if not self.lacks:
            return done
        datasets = "dataset is" if len(self.lacks) == 1 else "datasets are"
        return f"{done}, and {len(self.lacks):,} {datasets} not in the release its upload ran on"


def method_state(
    store: ResultStore,
    method: str,
    planned: pd.DataFrame,
    *,
    upload: str | None = None,
    specs: Mapping[str, TaskSpec] | None = None,
    builds_of: Callable[[str], Mapping[str, str]] | None = None,
    seed_replicate: int = 0,
    limits: Mapping[str, Budget] | None = None,
) -> MethodState:
    """The state of a method: its governing records against the planned items and its triage worklist.

    Args:
        store: The result store of the arena.
        method: The method.
        planned: The planned items: ``dataset``, ``repeat``, ``fold`` and ``config``.
        upload: An upload id; the live upload when ``None``.
        specs: The task spec of every dataset of the release the state is for, by name. With them a record of
            another dataset build, or one scored under another scorer and not rescored, is no record of its
            planned item (:func:`tabarena.store.for_release`).
        builds_of: The fit key of every dataset of a release, by name, for a release by name. With it and
            ``specs``, a planned dataset whose build none of the releases the upload ran on holds does not count
            against the method (:attr:`MethodState.lacks`), as long as one planned item has a record. A method
            that ran on the release of ``specs`` lacks nothing: every missing item counts.
        seed_replicate: The seed replicate whose records are held against the plan; 0 on the leaderboard.
        limits: The budget the arena gives the method on every dataset, by name. With them a finished record
            whose fit or predict clock is past the deadline of that budget is no record of its planned item
            (:attr:`MethodState.over_limit`): an item of the arena is stopped there, so the record ran under
            another budget.
    """
    key = ["dataset", "repeat", "fold", "config"]
    stale, left, lacks, beyond = 0, None, (), None
    try:
        records = store.records(method, upload=upload, governs=True, seed_replicate=seed_replicate)
        decided = {entry["signature"]: entry for entry in store.triage(method, upload=upload) if signed_off(entry)}
    except FileNotFoundError:  # the arena has no upload of the method
        records, decided = pd.DataFrame(columns=[*key, "status", "signature"]), {}
    ran_on = sorted(set(records.release.dropna())) if "release" in records else []
    if specs is not None and len(records):
        from tabarena.store import for_release

        current = for_release(store, method, records, specs)
        records = current.kept
        left = pd.MultiIndex.from_frame(current.stale[key])
    if limits is not None and len(records):
        late = _over_limit(records, limits)
        beyond, records = pd.MultiIndex.from_frame(records[late][key]), records[~late]
    held = planned[key].merge(records[[*key, "status", "signature"]], on=key, how="left")
    absent = held.status.isna()
    if specs is not None and builds_of is not None and ran_on and not absent.all():
        known = [builds_of(release) for release in ran_on]
        lacks = tuple(
            sorted(
                dataset
                for dataset in held[absent].dataset.unique()
                if dataset in specs and all(builds.get(dataset) != specs[dataset].fit_key for builds in known)
            )
        )
    absent &= ~held.dataset.isin(lacks)
    if left is not None:
        stale = int((pd.MultiIndex.from_frame(held[key]).isin(left) & absent).sum())
    over_limit = 0 if beyond is None else int((pd.MultiIndex.from_frame(held[key]).isin(beyond) & absent).sum())
    failed = held[held.status == "failed"]
    closed = failed.signature.isin(decided)
    excluded = failed[closed].assign(**{"class": [decided[s]["class"] for s in failed[closed].signature]})
    missing, still_open = int(absent.sum()), int((~closed).sum())
    if missing or still_open:
        state = "incomplete"
    else:
        state = "complete_with_exclusions" if len(excluded) else "complete"
    columns = [*key, "signature", "class"]
    excluded = excluded[columns].reset_index(drop=True)
    return MethodState(
        method, state, len(planned), missing, still_open, excluded, stale=stale, lacks=lacks, over_limit=over_limit
    )


def _over_limit(records: pd.DataFrame, limits: Mapping[str, Budget]) -> pd.Series:
    """The finished records whose fit or predict clock is past the deadline of the budget of their dataset."""
    from tabarena.run.budget import deadline

    fit = records.dataset.map({name: deadline(budget.fit_s) for name, budget in limits.items()})
    predict = records.dataset.map({name: deadline(budget.predict_s) for name, budget in limits.items()})
    # a dataset without a budget, and a clock without a limit, hold nothing against a record
    late = (records.fit_s > fit.astype(float)) | (records.predict_s > predict.astype(float))
    return (records.status == "ok") & late.fillna(False)


def impute(entries: pd.DataFrame, cells: pd.DataFrame, settings: EvaluationSettings) -> pd.DataFrame:
    """Every entry on every cell: its own result, or a reference value where it has none.

    The values come from :func:`bencheval.imputation.impute` under the policy of the settings. A cell without a
    result takes the error and the predict time of the first reference entry that has one there. It never scores
    better than the splits of its dataset that ran: it takes the worse of the reference value and the entry's own
    mean on that dataset. An entry that failed on more than the allowed share of a dataset's splits has every
    split of the dataset imputed.

    The time to deploy of a cell and the other values of :data:`OWN_FIT_SIDE` are the entry's own wherever it has
    them, because a failed run is charged the seconds it used. Only a cell without one takes the reference's.
    The end-to-end time and cost of a cell are then its time and cost to deploy plus those to infer.

    Args:
        entries: Entries as :meth:`TabArenaV0pt2Context.entries` gives them, of methods that are not incomplete.
        cells: The cells of the evaluation: ``dataset`` and ``fold`` (the split's position).
        settings: The settings of the evaluation.

    Returns:
        One row per entry and cell with ``method``, ``base_method``, ``dataset``, ``fold``, ``metric_error``, the
        times and costs of :data:`MEASURES`, ``imputed`` and ``impute_method`` (the reference that stood in;
        empty for an own result). ``metric_error`` is missing where no reference has the cell either.
    """
    from bencheval.imputation import (
        ImputationPolicy,
        impute as fill,
    )
    from bencheval.schema import ResultsSchema

    columns = ["method", "base_method", *CELL, "metric_error", *MEASURES, "imputed"]
    entries = entries.assign(**{name: np.nan for name in MEASURES if name not in entries})  # a measure not taken
    if entries.empty:
        return pd.DataFrame(columns=[*columns, "impute_method"])
    schema = ResultsSchema(method="method", task="dataset", seed="fold")
    known = set(entries.loc[entries.status == "ok", "method"])
    policy = ImputationPolicy(
        reference=tuple(name for name in settings.reference if name in known),
        never_better_than_own=True,
        whole_task_above=settings.max_failed_share_of_dataset,
    )
    narrow = entries[[*columns[:-1], "status"]]
    filled = fill(narrow, policy, schema, splits=cells[CELL].drop_duplicates(), keep=["base_method"])
    at = pd.MultiIndex.from_frame(filled[schema.key])
    for name in OWN_FIT_SIDE:
        own = narrow.set_index(schema.key)[name].reindex(at).to_numpy(dtype="float64")
        filled[name] = np.where(np.isnan(own), filled[name], own)
    filled["time_end_to_end_s"] = filled.time_to_deploy_s + filled.time_infer_s
    filled["cost_end_to_end_usd"] = filled.cost_to_deploy_usd + filled.cost_infer_usd
    return filled[[*columns, "impute_method"]]


@dataclass
class Evaluation:
    """The entries of some methods, imputed, with what decides the views.

    Attributes:
        results: One row per entry and cell (:func:`impute`), of the methods that are not incomplete, with the
            values per 1,000 rows (:data:`PER_1K`) when the cells state the rows of a split. A partial method has
            no row on a dataset it lacks.
        entries: One row per entry: ``method``, ``base_method``, ``kind`` (``model`` or ``system``), ``tags``
            (the elements of its runs that are not the default ones, as one text), ``state``, ``cells``,
            ``imputed`` (cells), ``imputed_share``, ``unimputable`` (cells no reference has), ``partial`` (its
            method lacks datasets of the release) and ``headline``.
        states: The state of every method, incomplete ones included.
        settings: The settings of the evaluation.
    """

    results: pd.DataFrame
    entries: pd.DataFrame
    states: dict[str, MethodState]
    settings: EvaluationSettings = field(default_factory=EvaluationSettings)
    unsupported: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["base_method", "dataset"]))
    """The datasets on which a method has a cell outside its declared limits."""

    def view(
        self,
        name: str = "headline",
        *,
        methods: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        entries: Iterable[str] | None = None,
        eligible_for: Sequence[str] = (),
    ) -> pd.DataFrame:
        """The rows of one view of the leaderboard: one per entry and cell, as :func:`impute` gives them.

        ``headline`` holds the entries of complete methods and of those with few enough imputed cells, on every
        cell. ``common_support`` holds every evaluated entry on the datasets where none of them has an imputed
        cell. ``eligible`` holds the headline entries and those of ``eligible_for`` on the datasets inside the
        declared limits of ``eligible_for``. An entry with a cell that no reference could fill is in no view
        that holds the cell.

        The entries of a partial method are not in the headline, which holds every cell. They are in the
        common support, which leaves out the datasets one of its methods lacks, and :meth:`leaderboard` gives
        them a row next to the headline. The ``eligible`` view of a partial method leaves out what it lacks.

        Args:
            name: ``headline``, ``common_support`` or ``eligible``.
            methods: The methods in view; every evaluated method when ``None``.
            kinds: The kinds of entry in view, ``model`` or ``system``: the pool of the leaderboard. A config-system
                is a system. Every kind when ``None``.
            entries: The entries in view by name, such as those of an entrant pool; every entry when ``None``.
            eligible_for: The methods whose limits decide the datasets of the ``eligible`` view.

        Raises:
            ValueError: An unknown view, an ``eligible`` view without a method, or an evaluation in which
                every method is incomplete.
        """
        if not any(state.state != "incomplete" for state in self.states.values()):
            why = "; ".join(f"{name}: {state.why}" for name, state in self.states.items())
            raise ValueError(
                f"no method is on the leaderboard, as every one is incomplete ({why or 'none was given'})."
            )
        entries = self._pool(methods, kinds, entries)
        results = self.results[self.results.method.isin(entries.method)]
        if name == "headline":
            rows = results[results.method.isin(entries[entries.headline].method)]
        elif name == "common_support":
            without = set(results[results.imputed].dataset) | self._lacked(entries.base_method.unique())
            rows = results[~results.dataset.isin(without)]
        elif name == "eligible":
            if not eligible_for:
                raise ValueError("the eligible view is of some methods: name them in eligible_for.")
            limited = self.unsupported[self.unsupported.base_method.isin(eligible_for)]
            shown = entries[entries.headline | entries.base_method.isin(eligible_for)].method
            outside = set(limited.dataset) | self._lacked(eligible_for)
            rows = results[~results.dataset.isin(outside) & results.method.isin(shown)]
        else:
            raise ValueError(f"the views are {VIEWS}, not {name!r}.")
        unscored = set(rows[rows.metric_error.isna()].method)
        return rows[~rows.method.isin(unscored)].reset_index(drop=True)

    def on(self, datasets: Iterable[str]) -> Evaluation:
        """The evaluation on some of its datasets, such as the classification tasks.

        The rows are those of the datasets, and every entry is described anew: its share of imputed cells, and
        with it whether it is in the headline, is the one on these datasets. A method that lacks a dataset of
        the release stays partial only when it lacks one of these.

        Raises:
            ValueError: None of the datasets is evaluated.
        """
        kept = set(datasets)
        if not kept & set(self.results.dataset):
            raise ValueError(f"none of the datasets {sorted(kept)} is evaluated.")
        results = self.results[self.results.dataset.isin(kept)].reset_index(drop=True)
        states = {
            name: dataclasses.replace(state, lacks=tuple(d for d in state.lacks if d in kept))
            for name, state in self.states.items()
        }
        entries = self.entries.set_index("method")
        return Evaluation(
            results=results,
            entries=_describe(results, states, entries.kind, entries.tags, self.settings),
            states=states,
            settings=self.settings,
            unsupported=self.unsupported[self.unsupported.dataset.isin(kept)].reset_index(drop=True),
        )

    def _pool(
        self, methods: Sequence[str] | None, kinds: Sequence[str] | None, names: Iterable[str] | None = None
    ) -> pd.DataFrame:
        """The entries of some methods and kinds, or with some names; ``None`` leaves a choice open."""
        entries = self.entries
        if methods is not None:
            entries = entries[entries.base_method.isin(methods)]
        if kinds is not None:
            entries = entries[entries.kind.isin(kinds)]
        if names is not None:
            entries = entries[entries.method.isin(set(names))]
        return entries

    def _lacked(self, methods: Iterable[str]) -> set[str]:
        """The datasets that one of ``methods`` is evaluated without."""
        states = [self.states[name] for name in methods if name in self.states]
        return {dataset for state in states if state.partial for dataset in state.lacks}

    def _leaderboard(self, rows: pd.DataFrame, options: dict[str, Any]) -> pd.DataFrame:
        """The leaderboard bencheval computes of some rows, with the Elo anchored to the first reference entry.

        The leaderboard has the times and costs of an entry (:data:`MEASURES`) and, when the rows state them, their
        values per 1,000 rows, each aggregated as bencheval does (the mean over the datasets, and the median
        as ``median_<column>``). A time or cost that a cell of ``rows`` lacks is not on the leaderboard, such as the
        cost when a record ran on a machine without a price. The leaderboard also has the ``kind`` and the ``tags``
        of the entry, ``imputed`` (the share of the entry's cells among ``rows`` that hold an imputed value)
        and ``normalized-error``: the entry's mean
        error on a dataset between the best and the median entry of the dataset, averaged over the datasets,
        as the leaderboards of TabArena-v0.1 and BeyondArena state it.
        """
        from bencheval.evaluator import BenchmarkEvaluator
        from bencheval.metrics import normalized_error_per_task

        if rows.empty:
            raise ValueError(
                "the view holds no entry: every evaluated entry has more imputed cells than the settings allow, "
                "or a cell that no reference could fill (the columns imputed_share and unimputable of entries)."
            )
        options = dict(options)
        elo = dict(options.pop("elo_kwargs", None) or {})
        anchor, first = elo.get("calibration_framework"), self.settings.reference[:1]
        if anchor is None and first and first[0] in set(rows.method):
            anchor = first[0]
            elo.update(calibration_framework=anchor, calibration_elo=self.settings.anchor_elo)
        times = [name for seconds, (per_1k, _) in PER_1K.items() for name in (seconds, per_1k) if name in rows]
        times = [name for name in times if rows[name].notna().all()]  # bencheval aggregates no column with a gap
        evaluator = BenchmarkEvaluator(
            method_col="method", task_col="dataset", seed_column="fold", columns_to_agg_extra=times
        )
        leaderboard = evaluator.leaderboard(rows[["method", *CELL, "metric_error", *times]], elo_kwargs=elo, **options)
        described = self.entries.set_index("method")
        on_dataset = rows.groupby(["method", "dataset"], as_index=False).metric_error.mean()
        on_dataset["normalized"] = normalized_error_per_task(on_dataset, "dataset").to_numpy()
        leaderboard = leaderboard.assign(
            kind=described.kind.reindex(leaderboard.index).to_numpy(),
            tags=described.tags.reindex(leaderboard.index).to_numpy(),
            partial=False,
            n_datasets=rows.dataset.nunique(),
            imputed=rows.groupby("method").imputed.mean().reindex(leaderboard.index).to_numpy(),
            **{
                "normalized-error": on_dataset.groupby("method").normalized.mean().reindex(leaderboard.index).to_numpy()
            },
        )
        leaderboard.attrs["elo_anchor"] = anchor
        return leaderboard

    def leaderboard(self, view: str = "headline", *, partial: bool = True, **options: Any) -> pd.DataFrame:
        """The leaderboard of one view, computed by bencheval.

        The Elo is anchored: the first reference entry of the settings has ``anchor_elo`` on every leaderboard that
        holds it, so the Elo of two leaderboards of one release are on one scale. ``attrs["elo_anchor"]`` names the
        entry, and is ``None`` for a leaderboard without it.

        The headline has the rows of partial methods next to its own. Such an entry lacks datasets, so the view
        does not hold it. Its row comes from a second leaderboard: the headline entries and the partial entries with
        the same datasets, on those datasets. The row has ``partial`` set and the ``n_datasets`` it was
        computed on. The rows of the headline entries are the ones of the view, so a partial method is in the
        Elo of no headline entry.

        Args:
            view: The view.
            partial: Whether the headline has the rows of partial methods.
            **options: ``methods``, ``kinds``, ``entries`` and ``eligible_for`` of :meth:`view`; every other one
                goes to bencheval's ``leaderboard``.

        Returns:
            bencheval's leaderboard with ``kind``, ``tags``, ``partial``, ``n_datasets``, ``imputed`` and
            ``normalized-error``.

        Raises:
            ValueError: The view holds no entry.
        """
        names = ("methods", "kinds", "entries", "eligible_for")
        chosen = {name: options.pop(name) for name in names if name in options}
        rows = self.view(view, **chosen)
        if view != "headline" or not partial:
            return self._leaderboard(rows, options)
        entries = self._pool(chosen.get("methods"), chosen.get("kinds"), chosen.get("entries"))
        entries = entries[
            entries.partial
            & _within(entries.imputed_share, self.settings.max_imputed_share)
            & (entries.unimputable == 0)
        ]
        own = self.results[self.results.method.isin(entries.method)]
        by_datasets: dict[frozenset[str], list[str]] = {}
        for method, held in own.groupby("method", sort=False):
            by_datasets.setdefault(frozenset(held.dataset), []).append(method)
        leaderboards = [self._leaderboard(rows, options)] if len(rows) or not by_datasets else []
        for datasets, methods in by_datasets.items():
            both = pd.concat([rows[rows.dataset.isin(datasets)], own[own.method.isin(methods)]], ignore_index=True)
            leaderboards.append(self._leaderboard(both, options).loc[methods].assign(partial=True))
        out = pd.concat(leaderboards) if len(leaderboards) > 1 else leaderboards[0]
        out.attrs = dict(leaderboards[0].attrs)
        return out


def _within(share: Any, limit: float | None) -> Any:
    """Whether an imputed share (a number or a column) is within the limit; every share is when there is none."""
    return True if limit is None else share <= limit


def _describe(
    results: pd.DataFrame,
    states: Mapping[str, MethodState],
    kinds: Mapping[str, str],
    tags: Mapping[str, str],
    settings: EvaluationSettings,
) -> pd.DataFrame:
    """One row per entry of some results: its cells, how many are imputed, and whether it is in the headline.

    An entry is partial when its method lacks a dataset; its rows are then on fewer datasets than the others.
    """
    rows = []
    for (method, base), held in results.groupby(["method", "base_method"], sort=False):
        share = float(held.imputed.mean())
        unimputable = int(held.metric_error.isna().sum())
        partial = states[base].partial
        rows.append(
            {
                "method": method,
                "base_method": base,
                "kind": kinds[method],
                "tags": tags[method],
                "state": "complete_with_exclusions" if held.imputed.any() else "complete",
                "cells": len(held),
                "imputed": int(held.imputed.sum()),
                "imputed_share": share,
                "unimputable": unimputable,
                "partial": partial,
                "headline": _within(share, settings.max_imputed_share) and unimputable == 0 and not partial,
            }
        )
    columns = [
        "method",
        "base_method",
        "kind",
        "tags",
        "state",
        "cells",
        "imputed",
        "imputed_share",
        "unimputable",
        "partial",
        "headline",
    ]
    return pd.DataFrame(rows, columns=columns)


def _test_label_hashes(store: ResultStore, method: str) -> pd.DataFrame | None:
    """Per split of a dataset build, the hash of the test labels the finished records of a method were scored on.

    ``None`` for a method without an upload.
    """
    try:
        rows = store.records(method, governs=True, status="ok")
    except FileNotFoundError:
        return None
    return rows[["dataset", "fit_key", "repeat", "fold", "test_labels_hash"]].dropna().drop_duplicates()


def scored_other_rows(
    store: ResultStore,
    methods: Sequence[str],
    *,
    datasets: Collection[str] | None = None,
    leaderboard: ResultStore | None = None,
) -> list[str]:
    """Where records that are read next to each other were scored on other test rows of the same split.

    Every finished record states the hash of the test labels it was scored on in its run. On the leaderboard that
    is the whole test side, so the hashes agree. In a study that samples its test side they agree when every
    method ran under the same sample: a rerun planned under another one, or two plans under one study name,
    would put errors of other rows next to each other. Records are held against each other when they are of
    one dataset build, whatever scorer their stored score is of, so a method that ran before a label was
    corrected is not held against one that ran after.

    Args:
        store: The store the methods are read from: the leaderboard, or a study.
        methods: The methods.
        datasets: The datasets to look at; every dataset when ``None``.
        leaderboard: The store of the leaderboard, for a study that is read against it: the records of the methods there
            are held against those of the study.

    Returns:
        One sentence per split with more than one hash; empty when the records agree. It names every method
        that differs from the most common hash of the split and every method with two hashes in one upload,
        and the first five of the methods that agree.
    """
    held: dict[tuple, dict[str, set[str]]] = {}
    for side, where in ((store, ""), (leaderboard, " on the leaderboard")):
        for method in methods if side is not None else ():
            rows = _test_label_hashes(side, method)
            if rows is None:
                continue
            if datasets is not None:
                rows = rows[rows.dataset.isin(list(datasets))]
            for *key, labels in rows.itertuples(index=False):
                held.setdefault(tuple(key), {}).setdefault(labels, set()).add(f"{method}{where}")
    out = []
    for (dataset, _, repeat, fold), by_hash in sorted(held.items()):
        if len(by_hash) > 1:
            most, *rest = sorted(by_hash.values(), key=lambda names: (-len(names), sorted(names)))
            others = sorted(set().union(*rest) - most)
            twice = sorted(name for name in most.union(*rest) if sum(name in names for names in by_hash.values()) > 1)
            said = []
            if others:
                said.append(f"{', '.join(others)} scored other test rows than {_named(sorted(most))}")
            if twice:  # one upload with records of two samples
                each = "each " if len(twice) > 1 else ""
                said.append(f"{', '.join(twice)}, {each}in records of its own, scored other test rows")
            out.append(f"{dataset} r{int(repeat)}_f{int(fold)}: {'; '.join(said)}.")
    return out


def first_apart(apart: Sequence[str], limit: int = 10) -> str:
    """The first sentences of :func:`scored_other_rows` as the lines of a refusal, and how many follow them."""
    more = [f"and {len(apart) - limit:,} more."] if len(apart) > limit else []
    return "\n  ".join([*apart[:limit], *more])


def _named(names: Sequence[str], limit: int = 5) -> str:
    """Some names as a part of a sentence: the first ``limit`` of them and how many more there are."""
    more = f" and {len(names) - limit:,} more" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


def evaluate(
    entries: pd.DataFrame,
    states: dict[str, MethodState],
    cells: pd.DataFrame,
    settings: EvaluationSettings | None = None,
) -> Evaluation:
    """Impute the entries of the methods that are not incomplete and decide which are in the headline.

    A partial method is evaluated on the datasets it has: its entries have no row on a dataset it lacks, and
    they are not in the headline.

    Args:
        entries: The entries of every method (:meth:`TabArenaV0pt2Context.entries`). Entries without a ``kind``
            are models, and entries without ``tags`` have none.
        states: The state of every method by name (:func:`method_state`).
        cells: The cells of the evaluation: ``dataset``, ``repeat``, ``outer_fold`` and ``fold`` (the position).
            With ``n_train`` and ``n_test`` (:meth:`TabArenaV0pt2Context.cells`) the results state the seconds
            per 1,000 rows.
        settings: The settings; the working values when ``None``.
    """
    from tabarena.contexts.tabarena_v0pt2.tuning import join_tags, split_tags

    settings = settings or EvaluationSettings()
    done = [name for name, state in states.items() if state.state != "incomplete"]
    entries = entries.assign(kind=entries.get("kind", "model"), tags=entries.get("tags", ""))
    kinds = entries.groupby("method", sort=False).kind.first()
    tags = entries.groupby("method", sort=False).tags.agg(lambda held: join_tags(split_tags(text) for text in held))
    results = impute(entries[entries.base_method.isin(done)], cells, settings)
    if {"n_train", "n_test"} <= set(cells.columns):
        counts = cells.drop_duplicates(CELL).set_index(CELL)
        counts = counts.assign(n_rows=counts.n_train + counts.n_test)
        at = pd.MultiIndex.from_frame(results[CELL])
        for seconds, (per_1k, count) in PER_1K.items():
            results[per_1k] = results[seconds].to_numpy() / counts[count].reindex(at).to_numpy() * 1000.0
    lacked = [(name, dataset) for name in done for dataset in states[name].lacks]
    if lacked:  # a partial method has no value on a dataset it lacks, and none is imputed
        at = pd.MultiIndex.from_frame(results[["base_method", "dataset"]])
        results = results[~at.isin(lacked)].reset_index(drop=True)
    described = _describe(results, states, kinds, tags, settings)
    position = cells.set_index(["dataset", "repeat", "outer_fold"]).fold
    limited = []
    for name in done:
        excluded = states[name].excluded
        outside = excluded[excluded["class"] == UNSUPPORTED]
        known = [
            key for key in zip(outside.dataset, outside.repeat, outside.fold, strict=True) if key in position.index
        ]
        limited += [{"base_method": name, "dataset": dataset} for dataset in sorted({key[0] for key in known})]
    return Evaluation(
        results=results,
        entries=described,
        states=dict(states),
        settings=settings,
        unsupported=pd.DataFrame(limited, columns=["base_method", "dataset"]),
    )
