"""Score stored predictions again, without a refit.

A release can change what only the scorer reads: a scoring column, a weight, the metric's parameters. The fit key
of the task is then unchanged, and so is every stored prediction. Calibration and the decision rule are fitted
again, because a threshold can depend on a scoring column, and the test prediction is scored with the new scorer.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import pandas as pd

from tabarena.pipeline import Pipeline, pooled_oof, validation_error
from tabarena.pipeline.post import as_scored
from tabarena.run import arrays as run_arrays
from tabarena.run.sampled_test import positions_in
from tabarena.store import layout

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from data_foundry.task import Predictions, Scores, TaskInfo, TaskSpec, TrainData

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
    post = Pipeline.post_from_refs(record.pipeline).fit_post(held.validation, train, seed=record.seeds.data)
    # the item of a study that samples its test side predicted those rows; any other record is of the whole side
    sampled = record.data is not None and record.data.test_sample is not None
    rows = positions_in(split.positions("test"), held.pred_test.index) if sampled else None
    scores = split.score(post.transform(held.pred_test), raw=as_scored(held.pred_test, train.info), rows=rows)
    if held.validation is None:
        return scores
    return dataclasses.replace(scores, val_error=validation_error(post, pooled_oof(held.validation), train))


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
