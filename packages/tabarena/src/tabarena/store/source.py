"""One reader for old and new results: what fills the evaluation repository.

A :class:`PredictionSource` gives the results of some methods in the three shapes
:meth:`EvaluationRepository.from_raw <tabarena.repository.EvaluationRepository.from_raw>` takes: one result row
per config and split, the validation and test predictions with their labels per split, and the hyperparameters of
each config. :class:`RecordSource` reads them from the records of a :class:`~tabarena.store.ResultStore`; the
backend for TabArena-v0.1 and BeyondArena artifacts has the same three methods.

The repository keeps predictions and labels and drops the rows they belong to. A :class:`RecordSource` hands
those out next to it (:meth:`RecordSource.sides`), so a simulation can score with the task's own scorer.
"""

from __future__ import annotations

import copy
import dataclasses
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from tabarena.pipeline.element import class_of
from tabarena.pipeline.pipeline import NONE_REF
from tabarena.pipeline.post import pooled_oof

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from data_foundry.task import Predictions, Scores, SplitReference, TaskSpec

    from tabarena.pipeline import Pipeline
    from tabarena.pipeline.element import ElementRef
    from tabarena.repository import EvaluationRepository
    from tabarena.run.record import RunRecord
    from tabarena.store.result_store import ResultStore

DEADLINE_CAUSES = ("hard_kill_timeout", "predict_timeout", "graceful_time_limit")
"""The exit causes of a run that ended at a time limit."""

RESULT_COLUMNS = (
    "dataset",
    "fold",
    "framework",
    "metric_error",
    "metric_error_val",
    "metric",
    "problem_type",
    "time_train_s",
    "time_infer_s",
)
"""The columns of a result row that every source fills."""


class PredictionSource(Protocol):
    """The results of some methods, as the evaluation repository takes them."""

    def results(self) -> pd.DataFrame:
        """One row per config and split with at least :data:`RESULT_COLUMNS`."""
        ...

    def artifacts(self) -> Iterator[dict[str, dict[int, dict[str, Any]]]]:
        """Per config and split: ``{dataset: {split index: simulation artifact}}`` with the validation and test
        predictions of the config and the labels of both row sets.
        """
        ...

    def hyperparameters(self) -> dict[str, dict[str, Any]]:
        """Per config name: its model type and hyperparameters."""
        ...


def config_name(method: str, config: int, seed_replicate: int = 0) -> str:
    """The name of a config in results: the method and the position in its config list."""
    tail = "" if seed_replicate == 0 else f"_s{seed_replicate}"
    return f"{method}_c{config}{tail}"


def split_index(reference: SplitReference) -> int:
    """The position of a split among the outer splits of its task, ordered by repeat and fold."""
    splits = sorted((facts.repeat, facts.fold) for facts in reference.spec.split_facts)
    return splits.index((reference.repeat, reference.fold))


def _plain(pred: Predictions, problem_type: str) -> np.ndarray:
    """A prediction as the repository stores it: one column for a binary task, the positive class."""
    values = np.asarray(pred.values)
    return values[:, 1] if problem_type == "binary" and values.ndim == 2 else values


def _labels(reference: SplitReference, rows: pd.Index) -> np.ndarray:
    """The labels of rows as the repository stores them: the class position for a classification."""
    info = reference.spec.info
    labels = reference.rows.loc[rows, info.target]
    if info.classes is None:
        return labels.to_numpy()
    return pd.Index(list(info.classes)).get_indexer(labels.to_numpy()).astype(np.int64)


@dataclass
class SplitSide:
    """What the repository drops of one split: the rows its arrays belong to, and what scores them.

    Attributes:
        reference: The labels, role columns and scoring columns of the split.
        val_rows: The row positions of the validation predictions, in the order of the stored arrays.
        test_rows: The row positions of the test predictions, in the order of the stored arrays.
        sampled: Whether the records state a sample of the test side (the items of a study); ``test_rows`` are
            then scored as that sample, and as the whole test side otherwise.
        seed: The data seed of the split, the same for every config on it.
        post: Per config name, the calibrator and the decision rule of its pipeline as its record states them.
        parts: Per config name and row of ``val_rows``, the model that validated the row in the first repeat.
            Configs with the same inner folds share one array.
    """

    reference: SplitReference
    val_rows: np.ndarray
    test_rows: np.ndarray
    sampled: bool = False
    seed: int = 0
    post: dict[str, dict[str, ElementRef]] = field(default_factory=dict)
    parts: dict[str, np.ndarray] = field(default_factory=dict)


def charged_seconds(record: RunRecord) -> float:
    """The seconds a run used on the method's two clocks, fit and predict, with the stored seconds of cache hits.

    A run that ended at a time limit is charged the whole budget of the clock it was on. A failure that states
    no clocks (a launcher wrote it for an item it lost) is charged nothing.
    """
    return float(sum(charged_clocks(record).values()))


def charged_clocks(record: RunRecord) -> dict[str, float]:
    """The seconds of :func:`charged_seconds` per clock: ``fit`` and ``predict``."""
    failure, timing = record.failure, record.timing
    charged = {"fit": 0.0, "predict": 0.0}
    if timing is not None:
        charged = {"fit": timing.fit_s + timing.cached_fit_s, "predict": timing.predict_s + timing.cached_predict_s}
    if failure is not None:
        use = failure.budget_use or {}
        charged.update({clock: float(seconds) for clock, seconds in (use.get("charged") or {}).items()})
        if failure.exit_cause in DEADLINE_CAUSES:
            clock = "predict" if failure.exit_cause == "predict_timeout" or failure.stage == "predict" else "fit"
            limit = (use.get("budget") or {}).get(f"{clock}_s")
            if limit is not None:
                charged[clock] = max(float(limit), charged[clock])
    return {clock: float(seconds) for clock, seconds in charged.items()}


PHASES = (
    "open",
    "test_sample",
    "warmup",
    "sampler",
    "read",
    "fit",
    "read_test",
    "prepare_predict",
    "predict",
    "score",
    "save",
)
"""The phases of an item that nest in no other (:func:`tabarena.run.item.run_item`)."""
RECORD_TIMES = (
    "time_features_fit_s",
    "time_model_fit_s",
    "time_model_fit_sequential_s",
    "time_final_fit_s",
    "time_post_s",
    "time_features_predict_s",
    "time_model_predict_s",
    "time_machine_s",
)
"""The time measures of one record (:func:`record_times`)."""


def record_times(record: RunRecord) -> dict[str, float]:
    """The time measures of one record, in seconds; each is missing for a record without clocks.

    - ``time_features_fit_s``: the feature steps on the train rows, with the stored seconds of cache hits in
      place of the seconds it took to read them.
    - ``time_model_fit_s``: the ``model`` phase, wall clock: inner folds that fit at one time count once.
    - ``time_model_fit_sequential_s``: the fit seconds of the inner folds summed, as if they fit one after the
      other; the model phase for a fit without inner folds.
    - ``time_final_fit_s``: the fit the deployed predictor needs. The refit for a run that refit after its
      validation, and the whole model phase otherwise: the fold models of an ensemble of the inner folds are
      the final model, and a fit without validation is its own final fit. The model phase minus it is what
      the validation cost.
    - ``time_post_s``: the post-processing fitted after the model.
    - ``time_features_predict_s``: the feature steps on the test rows, as on the train rows.
    - ``time_model_predict_s``: the charged predict clock minus the feature steps on the test rows.
    - ``time_machine_s``: every phase of the item, the harness and the warm-up included. It is measured for
      the maintainers and is no measure of a method.
    """
    timing = record.timing
    if timing is None:
        return dict.fromkeys(RECORD_TIMES, float("nan"))
    parts = timing.parts
    model = float(parts.get("model", float("nan")))
    features_fit = timing.cached_fit_s + max(parts.get("features", 0.0) - parts.get("feature_cache_read", 0.0), 0.0)
    features_predict = timing.cached_predict_s + max(
        parts.get("features_test", 0.0) - parts.get("feature_cache_read_test", 0.0), 0.0
    )
    refit = record.method.refit and timing.refit_s is not None
    return {
        "time_features_fit_s": float(features_fit),
        "time_model_fit_s": model,
        "time_model_fit_sequential_s": float(sum(timing.child_fit_s)) if timing.child_fit_s else model,
        "time_final_fit_s": float(timing.refit_s) if refit else model,
        "time_post_s": float(parts.get("post", 0.0)),
        "time_features_predict_s": float(features_predict),
        "time_model_predict_s": max(timing.predict_s + timing.cached_predict_s - features_predict, 0.0),
        "time_machine_s": float(sum(parts.get(phase, 0.0) for phase in PHASES)),
    }


CACHED_SECONDS = ("cached_fit_cpu_s", "cached_fit_gpu_s", "cached_predict_cpu_s", "cached_predict_gpu_s")
"""The stored seconds of a record's feature-cache hits, by clock and by the kind of machine that computed them
(:func:`cached_seconds_by_machine`)."""


def cached_seconds_by_machine(record: RunRecord) -> dict[str, float]:
    """The stored seconds of a record's feature-cache hits (:data:`CACHED_SECONDS`), so each has the price of the
    machine that computed the entry and not of the one that read it.

    A step states the kind of machine its entries are computed on
    (:attr:`~tabarena.pipeline.elements.features.FeatureStep.computed_on`). A record written before
    ``Timing.cached_step_s`` holds one sum over its steps: it counts as a GPU's when one of its cached steps is
    computed on one, which holds nearly all of the seconds then.
    """
    out = dict.fromkeys(CACHED_SECONDS, 0.0)
    timing = record.timing
    if timing is None:
        return out
    refs = dict((record.pipeline["features"].params.get("steps") or ()) if "features" in record.pipeline else ())
    kinds = {name: getattr(class_of(ref["id"]), "computed_on", "cpu") for name, ref in refs.items()}
    if timing.cached_step_s:
        for name, seconds in timing.cached_step_s.items():
            for clock in ("fit", "predict"):
                out[f"cached_{clock}_{kinds.get(name, 'cpu')}_s"] += seconds.get(clock, 0.0)
        return out
    hits = [name for name, use in timing.feature_cache.items() if use == "hit"]
    kind = "gpu" if any(kinds.get(name) == "gpu" for name in hits) else "cpu"
    out[f"cached_fit_{kind}_s"], out[f"cached_predict_{kind}_s"] = timing.cached_fit_s, timing.cached_predict_s
    return out


RECORD_KEY = ("repeat", "fold", "config", "seed_replicate", "attempt")
"""What names a record within one dataset build of one upload."""
RESCORED_COLUMNS = ("metric", "score_fp", "test_error", "test_error_raw", "val_error")
"""The columns of a records table that a rescore replaces."""
STALE_COLUMNS = ("dataset", "fit_key", "repeat", "fold", "config", "seed_replicate", "why")


@dataclass(frozen=True)
class ReleaseRecords:
    """The records of one upload, held against a release.

    Attributes:
        kept: The records that count for the release, with the scores of a rescore where one was read.
        stale: The records that do not count: :data:`STALE_COLUMNS`. ``why`` is ``dataset`` (the release has no
            such dataset), ``build`` (another fit key) or ``scorer`` (scored under another scorer, and the
            store holds no rescore of the record).
        scores: Per rescored record, by dataset and :data:`RECORD_KEY`: its scores under the release's scorer.
    """

    kept: pd.DataFrame
    stale: pd.DataFrame
    scores: dict[tuple, Scores]


def for_release(
    store: ResultStore, method: str, records: pd.DataFrame, specs: Mapping[str, TaskSpec]
) -> ReleaseRecords:
    """Hold the records of one upload against a release.

    A record counts for a release when it is of the dataset build the release holds: the same fit key. Its
    stored scores count when they were computed under the release's scorer: the same score fingerprint.
    Scores of another scorer are replaced by the scores of a rescore, when the store holds one for the upload,
    and the record does not count without one. A failed record has no scores and counts with its build.

    Args:
        store: The result store of the arena.
        method: The method.
        records: Rows of :meth:`ResultStore.records` of one upload.
        specs: The task spec of every dataset of the release, by name.
    """
    from data_foundry.task import Scores

    kept, stale, fresh = [], [], {}
    for (dataset, fit_key), rows in records.groupby(["dataset", "fit_key"], sort=False):
        spec = specs.get(dataset)
        if spec is None or fit_key != spec.fit_key:
            stale.append(rows.assign(why="dataset" if spec is None else "build"))
            continue
        target = spec.fingerprints.score
        other = (rows.score_fp.notna() & (rows.score_fp != target)).to_numpy()
        if other.any():
            new = store.rescored(method, dataset, fit_key, target, upload=str(rows.upload.iloc[0]))
            lines = (
                {}
                if new is None
                else {tuple(int(line[c]) for c in RECORD_KEY): line for line in new.to_dict("records")}
            )
            rows, found = rows.copy(), np.zeros(len(rows), dtype=bool)
            for position in np.flatnonzero(other):
                key = tuple(int(rows[c].iloc[position]) for c in RECORD_KEY)
                line = lines.get(key)
                if line is None:
                    continue
                found[position] = True
                for column in RESCORED_COLUMNS:
                    rows.loc[rows.index[position], column] = line[column]
                fresh[(dataset, *key)] = Scores(
                    metric=line["metric"],
                    score_fp=line["score_fp"],
                    test_error=float(line["test_error"]),
                    test_error_raw=float(line["test_error_raw"]),
                    val_error=None if pd.isna(line["val_error"]) else float(line["val_error"]),
                    n_test_units=int(line["n_test_units"]),
                    test_labels_hash=None if pd.isna(line["test_labels_hash"]) else line["test_labels_hash"],
                )
            stale.append(rows[other & ~found].assign(why="scorer"))
            rows = rows[~(other & ~found)]
        kept.append(rows)
    held = pd.concat(kept).sort_index().reset_index(drop=True) if kept else records.iloc[:0]
    left = pd.concat(stale)[list(STALE_COLUMNS)] if stale else pd.DataFrame(columns=list(STALE_COLUMNS))
    return ReleaseRecords(held, left.reset_index(drop=True), fresh)


class RecordSource:
    """The governing, successful records of one method in a result store.

    One split of a task has one set of validated rows in the repository. A method whose configs validated other
    rows on a split has one array group per set there, and :meth:`in_group` gives the source of one group.

    A config whose prediction is a label, or that reports no validation, has a result row and no arrays: the
    simulation cannot tune or ensemble with it, and it enters as a baseline.

    With ``specs`` the source reads the results for a release (:func:`for_release`): a record of another
    dataset build is left out, and a record scored under another scorer has the scores of a rescore or is left
    out too. :attr:`stale` lists what was left out.

    With ``post`` every finished record is read as its run would have written it with these calibration and
    decision elements where its pipeline has none (:func:`tabarena.store.rescore.with_post`): its scores, the
    tuning and the ensembles of the simulation, and the tags of its entries follow from them.
    """

    def __init__(
        self,
        store: ResultStore,
        method: str,
        *,
        upload: str | None = None,
        specs: Mapping[str, TaskSpec] | None = None,
        release: str | None = None,
        post: Mapping[str, Any] | None = None,
        **where: Any,
    ):
        """The records of ``method`` in ``store``.

        Args:
            store: The result store of an arena.
            method: The method.
            upload: An upload id; the live upload when ``None``.
            specs: The task spec of every dataset of a release, by name: the release the results are read for.
                Every record counts as it is stored when ``None``.
            release: The release of ``specs``. A rescored record takes its labels and its scorer from the
                reference file of this release.
            post: Calibration and the decision rule, by place, that a finished record gets where its pipeline
                holds none; a record fitted with one keeps its own. ``None`` reads every record as it is stored.
            **where: Column values of the records to keep, such as ``dataset="credit_g"``.

        Raises:
            ValueError: ``specs`` is given without ``release``.
        """
        if specs is not None and release is None:
            raise ValueError("the specs of a release need its name: the reference files of a rescore are read by it.")
        self.store, self.method, self.upload = store, method, upload
        self.release, self.specs = release, specs
        self.post = {slot: element for slot, element in (post or {}).items() if element is not None}
        self._post_rows: dict[tuple[str, str], dict[tuple[int, ...], dict[str, Any]]] = {}
        governing = store.records(method, upload=upload, **{**where, "governs": True})
        self.stale = pd.DataFrame(columns=list(STALE_COLUMNS))
        self._scores: dict[tuple, Scores] = {}
        if specs is not None:
            held = for_release(store, method, governing, specs)
            governing, self.stale, self._scores = held.kept, held.stale, held.scores
        self._governing = governing
        self.rows = governing[governing.status == "ok"].reset_index(drop=True)
        self._references: dict[tuple, SplitReference] = {}
        self._records: list[RunRecord] | None = None
        self._sides: dict[tuple[str, int], SplitSide] | None = None

    def groups(self) -> pd.Series:
        """Per record, the array group it is in on its split: 0 for the rows the lowest config validated, then 1
        for the next other set of rows, and so on. A record without validation is in group 0.
        """
        rows = self.rows
        group = pd.Series(0, index=rows.index, dtype=np.int64)
        for _, split in rows.groupby(["dataset", "repeat", "fold"], sort=False):
            hashes = split.sort_values(["config", "seed_replicate"]).val_rows_hash.dropna().drop_duplicates()
            order = {value: position for position, value in enumerate(hashes)}
            group.loc[split.index] = split.val_rows_hash.map(order).fillna(0).astype(np.int64)
        return group

    def n_groups(self) -> int:
        """The array groups of the source: 1 unless configs validated other rows on some split."""
        return int(self.groups().max()) + 1 if len(self.rows) else 1

    def in_group(self, group: int) -> RecordSource:
        """The records of one array group, as a source of its own."""
        kept = copy.copy(self)
        kept.rows = self.rows[self.groups() == group].reset_index(drop=True)
        kept._records, kept._sides, kept._references = None, None, self._references
        kept._post_rows = self._post_rows
        return kept

    def records(self) -> list[RunRecord]:
        """The records, read once."""
        if self._records is None:
            self._records = [self._record(row) for row in self.rows.itertuples(index=False)]
        return self._records

    def _record(self, row: Any) -> RunRecord:
        """The governing record of a row, with the scores of a rescore where the release has another scorer and the
        elements of :attr:`post` added. A failed record has nothing to fit them on and states them too, so its tags
        are those of the finished ones.
        """
        from tabarena.store.rescore import with_added_refs

        record = self._stored(row)
        if not self.post:
            return record
        return self._with_post(record) if record.status == "ok" else with_added_refs(record, self.post)

    def _stored(self, row: Any) -> RunRecord:
        """The governing record of a row, with the scores of a rescore where the release has another scorer."""
        record = self.store.record(
            method=self.method,
            dataset=row.dataset,
            repeat=int(row.repeat),
            fold=int(row.fold),
            config=int(row.config),
            seed_replicate=int(row.seed_replicate),
            upload=self.upload,
            fit_key=row.fit_key,
        )
        scores = self._scores.get(self._score_key(record))
        return record if scores is None else record.model_copy(update={"scores": scores})

    def _with_post(self, record: RunRecord) -> RunRecord:
        """A finished record with the elements of :attr:`post` where its pipeline holds none.

        The scores come from the post-hoc file of the record's dataset build under the key of the elements
        (:mod:`tabarena.store.post_hoc`): the one the upload or the store's cache holds, or one fitted now for
        every finished governing record of the build and kept in the cache. A file of another scorer than the
        record's is fitted again.
        """
        from tabarena.store.post_hoc import from_row, record_key

        item = record.item
        build = (item.dataset, item.fit_key)
        rows = self._post_rows.get(build)
        row = None if rows is None else rows.get(record_key(record))
        if row is None or (record.scores is not None and row["score_fp"] != record.scores.score_fp):
            rows = self._post_rows[build] = self._fit_post(*build)
            row = rows[record_key(record)]
        return from_row(record, self.post, row)

    def _fit_post(self, dataset: str, fit_key: str) -> dict[tuple[int, ...], dict[str, Any]]:
        """The post-hoc rows of every finished governing record of one dataset build, by record key: read from the
        store when they are there under the record's scorer, else fitted and kept in the store's cache.
        """
        from tabarena.store.post_hoc import post_key, post_row, record_key, rows_by_key

        key = post_key(self.post)
        stored = self.store.post_hoc(self.method, dataset, fit_key, key, upload=self.upload)
        held = self.store.records(self.method, upload=self.upload, dataset=dataset, governs=True, status="ok")
        held = held[held.fit_key == fit_key]
        records = [self._stored(row) for row in held.itertuples(index=False)]
        if stored is not None:
            rows = rows_by_key(stored)
            current = all(
                record_key(record) in rows
                and (record.scores is None or rows[record_key(record)]["score_fp"] == record.scores.score_fp)
                for record in records
            )
            if current:
                return rows
        spec = (self.specs or {}).get(dataset)
        fresh = []
        for record in records:
            info = spec.info if spec is not None else self.reference(record).spec.info
            fresh.append(post_row(record, self.post, info, lambda record=record: self._arrays(record)))
        self.store.keep_post_hoc(self.method, dataset, fit_key, key, fresh, upload=self.upload)
        return rows_by_key(pd.DataFrame(fresh))

    def _arrays(self, record: RunRecord) -> tuple[Any, SplitReference]:
        return self.store.arrays(record), self.reference(record)

    @staticmethod
    def _score_key(record: RunRecord) -> tuple:
        item = record.item
        return (item.dataset, *(getattr(item, column) for column in RECORD_KEY))

    def reference(self, record: RunRecord) -> SplitReference:
        """The reference of a record's split, read once per split.

        A rescored record has the reference of the release the source reads for. Any other record has the one of
        the release it ran on, which holds the same rows for everything its scorer reads.
        """
        item = record.item
        key = (item.dataset, item.fit_key, item.repeat, item.fold)
        if key not in self._references:
            release = self.release if self._score_key(record) in self._scores else None
            self._references[key] = self.store.reference(record, release=release)
        return self._references[key]

    def split_of(self, record: RunRecord) -> int:
        """The split index of a record in results: the position of its split among the task's outer splits.

        A converted record of an old arena keeps the split index of its old result.
        """
        stated = record.method_reported.get("legacy_split_idx")
        return split_index(self.reference(record)) if stated is None else int(stated)

    def attempts(self, default: Pipeline | None = None) -> pd.DataFrame:
        """One row per governing record of the method, failed ones included: what a tuning run was charged.

        Args:
            default: The pipeline of a method that states nothing; the one of a model when ``None``.

        Returns:
            ``dataset``, ``repeat``, ``outer_fold``, ``config``, ``seed_replicate``, ``framework``, ``status``,
            ``exit_cause``, ``val_error``, ``test_error``, ``val_rows_hash``, ``charged_s``
            (:func:`charged_seconds`), ``fit_charged_s`` (its fit clock), ``predict_s`` (the predict clock of
            a run that finished), the time measures of :data:`RECORD_TIMES` (:func:`record_times`), the
            stored seconds of its cached features by machine (:data:`CACHED_SECONDS`), ``cpus`` and ``gpus`` of the machine (missing when the record states none) and ``tags``:
            the elements of the run that are not the ones of ``default``
            (:func:`tabarena.pipeline.departures`), ``refit`` when one refit predicted the test rows,
            ``gap dropped`` when the inner folds were cut without the gap of the task
            (:data:`tabarena.pipeline.GAP_DROPPED`), and ``sample bound`` when the sampler of the method gave
            fewer rows than Data Foundry drew (:data:`tabarena.pipeline.SAMPLE_BOUND`).
        """
        from tabarena.pipeline import DEFAULT_PIPELINE, GAP_DROPPED, SAMPLE_BOUND, departures

        default = DEFAULT_PIPELINE if default is None else default
        rows = []
        for row in self._governing.itertuples(index=False):
            record = self._record(row)
            timing, resources = record.timing, record.resources
            rows.append(
                {
                    "dataset": row.dataset,
                    "repeat": int(row.repeat),
                    "outer_fold": int(row.fold),
                    "config": int(row.config),
                    "seed_replicate": int(row.seed_replicate),
                    "framework": config_name(self.method, int(row.config), int(row.seed_replicate)),
                    "status": record.status,
                    "exit_cause": None if record.failure is None else record.failure.exit_cause,
                    "val_error": None if record.scores is None else record.scores.val_error,
                    "test_error": None if record.scores is None else record.scores.test_error,
                    "val_rows_hash": None if record.data is None else record.data.val_rows_hash,
                    "charged_s": charged_seconds(record),
                    "fit_charged_s": charged_clocks(record)["fit"],
                    "predict_s": None if timing is None else timing.predict_s + timing.cached_predict_s,
                    **record_times(record),
                    **cached_seconds_by_machine(record),
                    "cpus": None if resources is None else resources.cpus,
                    "gpus": None if resources is None else resources.gpus,
                    "tags": (
                        *departures(record.pipeline, default),
                        *(("refit",) if record.method.refit else ()),
                        *(("gap dropped",) if GAP_DROPPED in record.method.size_rules_fired else ()),
                        *(("sample bound",) if SAMPLE_BOUND in record.method.size_rules_fired else ()),
                    ),
                }
            )
        columns = [
            "dataset",
            "repeat",
            "outer_fold",
            "config",
            "seed_replicate",
            "framework",
            "status",
            "exit_cause",
            "val_error",
            "test_error",
            "val_rows_hash",
            "charged_s",
            "fit_charged_s",
            "predict_s",
            *RECORD_TIMES,
            *CACHED_SECONDS,
            "cpus",
            "gpus",
            "tags",
        ]
        frame = pd.DataFrame(rows, columns=columns)
        numbers = ("val_error", "test_error", "predict_s", *RECORD_TIMES, *CACHED_SECONDS, "cpus", "gpus")
        return frame.astype(dict.fromkeys(numbers, "float64"))

    def results(self) -> pd.DataFrame:
        """One row per record: :data:`RESULT_COLUMNS`, and the record's own key and facts under their names.

        The seconds include the stored seconds of feature-cache hits.
        """
        rows = []
        for record in self.records():
            item, scores, timing = record.item, record.scores, record.timing
            rows.append(
                {
                    "dataset": item.dataset,
                    "fold": self.split_of(record),
                    "framework": config_name(item.method, item.config, item.seed_replicate),
                    "metric_error": scores.test_error,
                    "metric_error_val": scores.val_error,
                    "metric": scores.metric,
                    "problem_type": record.data.problem_type,
                    "time_train_s": timing.fit_s + timing.cached_fit_s,
                    "time_infer_s": timing.predict_s + timing.cached_predict_s,
                    "method": item.method,
                    "config": item.config,
                    "repeat": item.repeat,
                    "outer_fold": item.fold,
                    "seed_replicate": item.seed_replicate,
                    "fit_key": item.fit_key,
                    "metric_error_raw": scores.test_error_raw,
                    "time_train_no_val_s": timing.fit_no_val_s,
                    "val_rows_hash": record.data.val_rows_hash,
                    "has_arrays": self._simulated(record),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _simulated(record: RunRecord) -> bool:
        return record.data.val_rows_hash is not None

    def artifacts(self) -> Iterator[dict[str, dict[int, dict[str, Any]]]]:
        """The simulation artifact of every record with validation predictions that are no labels.

        Raises:
            ValueError: Two configs of one split validated other rows; the repository holds one validation row set
                per split, and :meth:`in_group` gives the source of each.
        """
        validated: dict[tuple, str] = {}
        sides: dict[tuple[str, int], SplitSide] = {}
        folds: dict[tuple, np.ndarray] = {}
        for record in self.records():
            if not self._simulated(record):
                continue
            item, reference = record.item, self.reference(record)
            held = self.store.arrays(record)
            pooled = pooled_oof(held.validation)
            if pooled.kind == "label" or held.pred_test.kind == "label":
                continue
            split = (item.dataset, item.repeat, item.fold)
            if validated.setdefault(split, record.data.val_rows_hash) != record.data.val_rows_hash:
                raise ValueError(
                    f"the configs of {self.method} on {item.dataset} r{item.repeat}_f{item.fold} validated other "
                    "rows; read each array group as a source of its own (in_group)."
                )
            info, name = reference.spec.info, config_name(item.method, item.config, item.seed_replicate)
            side = sides.setdefault(
                (item.dataset, self.split_of(record)),
                SplitSide(
                    reference,
                    val_rows=pooled.index.to_numpy(),
                    test_rows=held.pred_test.index.to_numpy(),
                    sampled=record.data.test_sample is not None,
                    seed=record.seeds.data,
                ),
            )
            side.post[name] = {slot: record.pipeline.get(slot, NONE_REF) for slot in ("calibration", "decision")}
            if held.fit_rows is not None:
                shared = (*split, record.data.fold_of_hash)
                if shared not in folds or record.data.fold_of_hash is None:
                    at = held.fit_rows.get_indexer(pooled.index)
                    folds[shared] = np.asarray(held.validation.fold_of)[0][at].astype(np.int32)
                side.parts[name] = folds[shared]
            classes = None if info.classes is None else list(info.classes)
            artifact = {
                "pred_proba_dict_val": {name: _plain(pooled, info.problem_type)},
                "pred_proba_dict_test": {name: _plain(held.pred_test, info.problem_type)},
                "y_val": _labels(reference, pooled.index),
                "y_val_idx": pooled.index.to_numpy(),
                "y_test": _labels(reference, held.pred_test.index),
                "y_test_idx": held.pred_test.index.to_numpy(),
                "eval_metric": record.scores.metric,
                "problem_type": info.problem_type,
                "problem_type_transform": info.problem_type,
                "ordered_class_labels": classes,
                "ordered_class_labels_transformed": None if classes is None else list(range(len(classes))),
                "num_classes": None if classes is None else len(classes),
                "label": info.target,
            }
            yield {item.dataset: {self.split_of(record): artifact}}
        self._sides = sides

    def sides(self) -> dict[tuple[str, int], SplitSide]:
        """Per dataset and split index with arrays: the rows of the stored predictions and what scores them."""
        if self._sides is None:
            for _ in self.artifacts():
                pass
        return self._sides

    def hyperparameters(self) -> dict[str, dict[str, Any]]:
        """Per config name: the model type, AutoGluon's key and the config's hyperparameters."""
        out = {}
        for record in self.records():
            name = config_name(record.item.method, record.item.config, record.item.seed_replicate)
            method = record.method
            out.setdefault(
                name,
                {
                    "model_cls": None,
                    "model_type": method.model_type,
                    "ag_key": method.ag_key,
                    "name_prefix": record.item.method,
                    "hyperparameters": method.hyperparameters,
                },
            )
        return out


def sides_of(sources: Iterable[RecordSource]) -> dict[tuple[str, int], SplitSide]:
    """The split sides of some record sources as one table, for a repository that holds them all.

    Raises:
        ValueError: Two sources hold other rows for one split; they are of other array groups.
    """
    merged: dict[tuple[str, int], SplitSide] = {}
    for source in sources:
        for key, side in source.sides().items():
            if key not in merged:
                merged[key] = dataclasses.replace(side, post=dict(side.post), parts=dict(side.parts))
                continue
            held = merged[key]
            if not (np.array_equal(held.val_rows, side.val_rows) and np.array_equal(held.test_rows, side.test_rows)):
                raise ValueError(
                    f"two sources hold other rows for split {key[1]} of {key[0]}; they cannot share a repository."
                )
            held.post.update(side.post)
            held.parts.update(side.parts)
    return merged


def repository_of(
    sources: Iterable[PredictionSource], *, task_metadata: pd.DataFrame | None = None
) -> EvaluationRepository:
    """The evaluation repository of the results of some sources.

    A config with arrays becomes a config of the repository; a result row without arrays becomes a baseline.

    Raises:
        ValueError: Two sources give the same config on the same split, or validated other rows on a split.
    """
    from tabarena.repository import EvaluationRepository

    frames, artifacts, hyperparameters = [], [], {}
    held: dict[tuple, set[str]] = defaultdict(set)
    validated: dict[tuple, Any] = {}
    for source in sources:
        frames.append(source.results())
        hyperparameters.update(source.hyperparameters())
        for artifact in source.artifacts():
            for dataset, by_split in artifact.items():
                for split, content in by_split.items():
                    held[(dataset, split)].update(content["pred_proba_dict_test"])
                    rows = content.get("y_val_idx")
                    if rows is not None and not np.array_equal(validated.setdefault((dataset, split), rows), rows):
                        raise ValueError(
                            f"the configs of split {split} of {dataset} validated other rows; a repository holds "
                            "one array group."
                        )
            artifacts.append(artifact)
    results = pd.concat(frames, ignore_index=True)
    twice = results.duplicated(["dataset", "fold", "framework"])
    if twice.any():
        raise ValueError(f"two sources give {results[twice].framework.iloc[0]} on the same split.")
    if "tid" not in results:
        # The repository numbers its tasks. These results have no OpenML task id, so a dataset takes its position.
        position = {name: number for number, name in enumerate(sorted(results.dataset.unique()))}
        results["tid"] = results.dataset.map(position).astype(int)
    in_arrays = [
        name in held[(dataset, fold)]
        for dataset, fold, name in zip(results.dataset, results.fold, results.framework, strict=True)
    ]
    configs, baselines = results[in_arrays], results[[not flag for flag in in_arrays]]
    return EvaluationRepository.from_raw(
        df_configs=configs.reset_index(drop=True) if len(configs) else None,
        df_baselines=baselines.reset_index(drop=True) if len(baselines) else None,
        results_lst_simulation_artifacts=artifacts or None,
        task_metadata=task_metadata,
        configs_hyperparameters={name: hp for name, hp in hyperparameters.items() if name in set(configs.framework)}
        or None,
    )
