"""Score stored predictions again, without a refit.

A release can change what only the scorer reads: a scoring column, a weight, the metric's parameters. The fit key
of the task is then unchanged, and so is every stored prediction. Calibration and the decision rule are fitted
again, because a threshold can depend on a scoring column, and the test prediction is scored with the new scorer.

The same refit of the two elements scores a record with elements its run did not have (:func:`with_post`): the
leaderboard of TabArena-v0.2 applies its calibration and decision rule when it reads results, not in the run.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import pandas as pd

from tabarena.pipeline import Pipeline, pooled_oof, ref_of, validation_error
from tabarena.pipeline.pipeline import NONE_REF
from tabarena.pipeline.post import as_scored
from tabarena.run import arrays as run_arrays
from tabarena.run.sampled_test import positions_in
from tabarena.store import layout

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from data_foundry.task import Predictions, Scores, TaskInfo, TaskSpec, TrainData

    from tabarena.pipeline import FittedPost
    from tabarena.run.arrays import CoreArrays
    from tabarena.run.record import RunRecord
    from tabarena.store.result_store import ResultStore

SCORE_COLUMNS = ("metric", "score_fp", "test_error", "test_error_raw", "val_error", "n_test_units", "test_labels_hash")
KEY_COLUMNS = (
    "method",
    "method_version",
    "config",
    "dataset",
    "fit_key",
    "repeat",
    "fold",
    "seed_replicate",
    "attempt",
)


class NeedsRefitError(ValueError):
    """The fit of a record read the task scorer, so its predictions depend on what the scorer reads."""


class ScoredSplit(Protocol):
    """What scores test predictions: a :class:`~data_foundry.task.Split` or a :class:`~data_foundry.task.SplitReference`."""

    def positions(self, side: Literal["train", "test"]) -> np.ndarray: ...

    def score(
        self, final: Predictions, *, raw: Predictions | None = None, rows: np.ndarray | None = None
    ) -> Scores: ...


def final_prediction(record: RunRecord, held: CoreArrays, info: TaskInfo) -> Predictions:
    """The scored prediction of a record: the stored one, else the stored parameters applied to the raw output."""
    if held.pred_final is not None:
        return held.pred_final
    post = Pipeline.post_from_refs(record.pipeline).stored_post(record.predictions.post_params, info)
    return post.transform(held.pred_test)


def rescore(record: RunRecord, held: CoreArrays, split: ScoredSplit, train: TrainData) -> Scores:
    """The scores of a stored run under the scorer of ``split`` and ``train``.

    Args:
        record: The record of the run.
        held: Its arrays.
        split: The outer split, with the scorer to use: of the new release, or its reference file.
        train: The rows of the record's fit side with the same scorer bound to them; the features are not read.

    Returns:
        The test error of the final and of the raw prediction, and the validation error.

    Raises:
        NeedsRefitError: The fit used the task scorer for early stopping or model selection.
    """
    if record.method.fit_metric_used == "task":
        item = record.item
        raise NeedsRefitError(
            f"{item.method} c{item.config} on {item.dataset} stopped or selected with the task scorer; "
            "a change to what the scorer reads needs a refit."
        )
    return _scored(Pipeline.post_from_refs(record.pipeline), record, held, split, train)[0]


def _scored(
    pipeline: Pipeline, record: RunRecord, held: CoreArrays, split: ScoredSplit, train: TrainData
) -> tuple[Scores, FittedPost, float]:
    """The scores of a record's stored predictions with the calibration and the decision rule of ``pipeline``
    fitted again on its validation predictions, as its run fitted them, those fitted elements, and the seconds the
    fit of them took.
    """
    start = time.perf_counter()
    post = pipeline.fit_post(held.validation, train, seed=record.seeds.data)
    seconds = time.perf_counter() - start
    # the item of a study that samples its test side predicted those rows; any other record is of the whole side
    sampled = record.data is not None and record.data.test_sample is not None
    rows = positions_in(split.positions("test"), held.pred_test.index) if sampled else None
    scores = split.score(post.transform(held.pred_test), raw=as_scored(held.pred_test, train.info), rows=rows)
    if held.validation is None:
        return scores, post, seconds
    val_error = validation_error(post, pooled_oof(held.validation), train)
    return dataclasses.replace(scores, val_error=val_error), post, seconds


def with_post_seconds(record: RunRecord, seconds: float) -> RunRecord:
    """A record with ``seconds`` more of post-processing on its clocks, where a run counts them: in the ``post``
    phase, and with it on the fit clock. A record without clocks stays as it is.
    """
    timing = record.timing
    if timing is None or not seconds:
        return record
    parts = {**timing.parts, "post": timing.parts.get("post", 0.0) + seconds}
    return record.model_copy(
        update={"timing": timing.model_copy(update={"fit_s": timing.fit_s + seconds, "parts": parts})}
    )


def added_post(record: RunRecord, elements: Mapping[str, Any]) -> dict[str, Any]:
    """The elements of ``elements`` whose place in a record's pipeline holds none, by place.

    A record that was fitted with a calibrator or a decision rule keeps its own: an element is added where the run
    had none, never twice.
    """
    return {
        slot: element
        for slot, element in elements.items()
        if element is not None and record.pipeline.get(slot, NONE_REF) == NONE_REF
    }


def with_added_refs(record: RunRecord, elements: Mapping[str, Any]) -> RunRecord:
    """A record whose pipeline states the elements of :func:`added_post`, with nothing else changed."""
    added = {slot: ref_of(element) for slot, element in added_post(record, elements).items()}
    return record.model_copy(update={"pipeline": {**record.pipeline, **added}}) if added else record


def with_post(
    record: RunRecord,
    elements: Mapping[str, Any],
    *,
    held: CoreArrays | None = None,
    split: ScoredSplit | None = None,
    train: TrainData | None = None,
) -> RunRecord:
    """A finished record as its run would have written it with more post-processing elements.

    The elements go into the places of the record's pipeline that hold none (:func:`added_post`). Calibration and
    the decision rule of that pipeline are then fitted on the stored validation predictions with the record's data
    seed, each kept only where it lowers the error on validated rows it was not fitted on, as in the run
    (:func:`tabarena.pipeline.post.fit_post`), and the stored test prediction is scored with what was kept. The
    copy states the elements, their fitted states and its new scores; the raw test error stays the record's. The
    seconds the fit of the elements took are on its fit clock (:func:`with_post_seconds`), as in a run.

    Args:
        record: A finished record.
        elements: Calibration and the decision rule by place; ``None`` adds nothing there.
        held: The record's arrays. Without them only the pipeline changes, which is the record of a run with these
            elements when no element can be tried: a run without validation predictions, or a task the elements
            are not tried on (:func:`tabarena.pipeline.post.may_be_tried`).
        split: The outer split that scores the test prediction, with ``held``.
        train: The rows of the record's fit side with the scorer bound to them, with ``held``.

    Raises:
        ValueError: ``held`` is given without ``split`` and ``train``, or the record has not finished.
    """
    if record.status != "ok":
        raise ValueError(f"a record that has not finished ({record.status}) has no predictions to post-process.")
    added = added_post(record, elements)
    if not added:
        return record
    pipeline = {**record.pipeline, **{slot: ref_of(element) for slot, element in added.items()}}
    if held is None:
        return record.model_copy(update={"pipeline": pipeline})
    if split is None or train is None:
        raise ValueError("post-processing stored predictions again needs their split and their fit rows.")
    scores, post, seconds = _scored(Pipeline.post_from_refs(pipeline), record, held, split, train)
    predictions = record.predictions.model_copy(update={"post_params": post.params, "post_report": post.report})
    found = record.model_copy(update={"pipeline": pipeline, "scores": scores, "predictions": predictions})
    return with_post_seconds(found, seconds)


@dataclasses.dataclass(frozen=True)
class Rescored:
    """What a rescore of one upload wrote.

    Attributes:
        files: The keys written below the output folder, one per dataset build.
        records: The records that got new scores.
        needs_refit: The records whose fit read the task scorer: ``(dataset, config, repeat, fold)``.
        other_build: The datasets whose records are of another build than the release holds; they need a rerun.
    """

    files: tuple[str, ...]
    records: int
    needs_refit: tuple[tuple[str, int, int, int], ...]
    other_build: tuple[str, ...]


def rescore_upload(
    store: ResultStore,
    method: str,
    specs: Mapping[str, TaskSpec],
    release: str,
    out: str | Path,
    *,
    upload: str | None = None,
) -> Rescored:
    """Score the stored predictions of an upload again wherever a release changed what only the scorer reads.

    A dataset of the upload is rescored when its records are of the build the release holds and were scored
    under another score fingerprint. The labels, the scoring columns and the scorer come from the reference
    files of ``release`` in the store, so no container and no feature is read. A record whose fit read the task
    scorer is left out and named: its predictions depend on what the scorer reads.

    Args:
        store: The result store; it holds the reference files of ``release``.
        method: The method.
        specs: The task spec of every dataset of the release, by name.
        release: The release, as ``<line>@<version>``.
        out: A folder that stands for the bucket: the files go below ``rescored/`` in it.
        upload: An upload id; the live upload when ``None``.

    Raises:
        FileNotFoundError: The store holds no reference file of the release for a split to rescore.
        ValueError: A reference file of the release states another scorer than the release's spec.
    """
    rows = store.records(method, upload=upload, governs=True, status="ok")
    files, count, needs_refit, other_build = [], 0, [], []
    for (dataset, fit_key), held_rows in rows.groupby(["dataset", "fit_key"], sort=True):
        spec = specs.get(dataset)
        if spec is None:
            continue
        if fit_key != spec.fit_key:
            other_build.append(dataset)
            continue
        target = spec.fingerprints.score
        todo = held_rows[held_rows.score_fp != target]
        scored, references = [], {}
        for row in todo.itertuples(index=False):
            record = store.record(
                method=method,
                config=int(row.config),
                dataset=dataset,
                repeat=int(row.repeat),
                fold=int(row.fold),
                seed_replicate=int(row.seed_replicate),
                upload=upload,
                fit_key=fit_key,
            )
            split = (int(row.repeat), int(row.fold))
            if split not in references:
                references[split] = store.reference(record, release=release)
            reference = references[split]
            if reference.spec.fingerprints.score != target:
                raise ValueError(
                    f"the reference file of {dataset} r{split[0]}_f{split[1]} in {release} states another scorer "
                    "than the release's task spec."
                )
            held = store.arrays(record)
            train = reference.train_rows(None if held.fit_rows is None else held.fit_rows.to_numpy())
            try:
                scored.append((record, rescore(record, held, reference, train)))
            except NeedsRefitError:
                needs_refit.append((dataset, int(row.config), *split))
        if scored:
            ref = layout.UploadRef(store.arena, method, str(held_rows.upload.iloc[0]))
            key = layout.rescored_key(target, ref, dataset, fit_key)
            write_rescored(Path(out) / key, scored)
            files.append(key)
            count += len(scored)
    return Rescored(tuple(files), count, tuple(needs_refit), tuple(other_build))


def write_rescored(path: Path, scored: list[tuple[RunRecord, Scores]]) -> str:
    """Write the scores of a rescore as one file: the key of each record and its new scores, nothing else.

    Returns:
        The sha256 of the file.
    """
    rows: list[dict[str, Any]] = []
    for record, scores in scored:
        key = record.item.model_dump()
        rows.append({**{c: key[c] for c in KEY_COLUMNS}, **{c: getattr(scores, c) for c in SCORE_COLUMNS}})
    frame = pd.DataFrame(rows, columns=[*KEY_COLUMNS, *SCORE_COLUMNS])
    return run_arrays.write_frame(path, frame)
