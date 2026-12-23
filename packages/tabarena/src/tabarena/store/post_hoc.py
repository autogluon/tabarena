"""Calibration and the decision rule added to stored results, fitted once and kept next to the records.

A leaderboard can apply post-processing elements when it reads results, where a run had none
(:func:`tabarena.store.rescore.with_post`). Fitting them is the costly part of a read, so the scores they give are
kept per dataset build in one file under a key of the elements (:func:`post_key`): :func:`tabarena.store.pack`
writes the file into an upload, and a read that finds no file for its elements fits them and keeps the file in
the store's cache (:meth:`tabarena.store.ResultStore.keep_post_hoc`). A later read of the same elements fits
nothing.

One row per finished governing record of the build: its key, its scores with the elements, whether an element was
fitted, the fitted states and report as JSON, and the seconds the fit took. A record whose run had an element keeps
its own in that place. The seconds are on the fit clock of the record that is read, as those of a run are. They are
measured once, when the file is written; a file without the column counts none until the method is packed again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tabarena.pipeline.element import ref_of

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    from data_foundry.task import SplitReference, TaskInfo

    from tabarena.run.arrays import CoreArrays
    from tabarena.run.record import RunRecord

KEY = ("repeat", "fold", "config", "seed_replicate", "attempt")
"""What names a record within one dataset build of one upload."""
COLUMNS = (
    *KEY,
    "metric",
    "score_fp",
    "test_error",
    "test_error_raw",
    "val_error",
    "n_test_units",
    "test_labels_hash",
    "fitted",
    "post_params",
    "post_report",
    "fit_s",
)
"""The columns of a post-hoc file."""


def post_key(elements: Mapping[str, Any]) -> str:
    """The key of some post-processing elements: a hash of the reference (id, version, parameters) of each.

    A place without an element is left out, so ``{"calibration": None, "decision": Threshold()}`` has the key of
    ``{"decision": Threshold()}``.
    """
    refs = {
        place: dataclasses.asdict(ref_of(element)) for place, element in sorted(elements.items()) if element is not None
    }
    return hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest()[:16]


def record_key(record: RunRecord) -> tuple[int, ...]:
    """The key of a record within its dataset build: :data:`KEY`."""
    item = record.item
    return tuple(int(getattr(item, column)) for column in KEY)


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} cannot be stored as JSON.")


def _post_seconds(record: RunRecord) -> float:
    return 0.0 if record.timing is None else float(record.timing.parts.get("post", 0.0))


def post_row(
    record: RunRecord,
    elements: Mapping[str, Any],
    info: TaskInfo,
    load: Callable[[], tuple[CoreArrays, SplitReference]],
) -> dict[str, Any]:
    """One row of a post-hoc file: a finished record with ``elements`` added where its pipeline holds none.

    Args:
        record: A finished governing record.
        elements: The elements by place.
        info: The task's info, which says whether an element can be tried on the task.
        load: Gives the record's arrays and the reference of its split; called only when an element is fitted.
    """
    from tabarena.pipeline.post import may_be_tried
    from tabarena.store.rescore import added_post, with_post

    added = added_post(record, elements)
    validated = record.data is not None and record.data.val_rows_hash is not None
    fitted = validated and any(may_be_tried(element, info) for element in added.values())
    seconds = 0.0
    if fitted:
        held, reference = load()
        train = reference.train_rows(None if held.fit_rows is None else held.fit_rows.to_numpy())
        before = _post_seconds(record)
        record = with_post(record, added, held=held, split=reference, train=train)
        seconds = _post_seconds(record) - before
    scores = record.scores
    return {
        **dict(zip(KEY, record_key(record), strict=True)),
        **{name: getattr(scores, name) for name in COLUMNS[len(KEY) : len(KEY) + 7]},
        "fitted": bool(fitted),
        "post_params": json.dumps(record.predictions.post_params, sort_keys=True, default=_plain) if fitted else "",
        "post_report": json.dumps(record.predictions.post_report, sort_keys=True, default=_plain) if fitted else "",
        "fit_s": seconds,
    }


def from_row(record: RunRecord, elements: Mapping[str, Any], row: Mapping[str, Any]) -> RunRecord:
    """A record as :func:`tabarena.store.rescore.with_post` gives it, from its row of a post-hoc file."""
    from data_foundry.task import Scores

    from tabarena.store.rescore import added_post, with_post, with_post_seconds

    added = added_post(record, elements)
    if not added or not row["fitted"]:
        return with_post(record, added)
    scores = Scores(
        metric=row["metric"],
        score_fp=row["score_fp"],
        test_error=float(row["test_error"]),
        test_error_raw=float(row["test_error_raw"]),
        val_error=None if pd.isna(row["val_error"]) else float(row["val_error"]),
        n_test_units=int(row["n_test_units"]),
        test_labels_hash=None if pd.isna(row["test_labels_hash"]) else row["test_labels_hash"],
    )
    predictions = record.predictions.model_copy(
        update={"post_params": json.loads(row["post_params"]), "post_report": json.loads(row["post_report"])}
    )
    pipeline = {**record.pipeline, **{place: ref_of(element) for place, element in added.items()}}
    found = record.model_copy(update={"pipeline": pipeline, "scores": scores, "predictions": predictions})
    seconds = row.get("fit_s")  # a file written before the column has none
    return with_post_seconds(found, 0.0 if pd.isna(seconds) else float(seconds))


def write_post_hoc(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    """Write the rows of one dataset build as a post-hoc file; returns its sha256."""
    from tabarena.run import arrays

    frame = pd.DataFrame(list(rows), columns=list(COLUMNS))
    frame = frame.astype(
        {"val_error": "float64", "test_error": "float64", "test_error_raw": "float64", "fit_s": "float64"}
    )
    return arrays.write_frame(path, frame)


def rows_by_key(frame: pd.DataFrame) -> dict[tuple[int, ...], dict[str, Any]]:
    """The rows of a post-hoc file by :func:`record_key`."""
    return {tuple(int(row[column]) for column in KEY): row for row in frame.to_dict("records")}
