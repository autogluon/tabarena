"""Hashes of a task's outer splits and of the data they index.

Results of two runs are comparable only when both fit and scored the same rows. These hashes state
which rows those are, in a form small enough to commit: one line per dataset and one per outer
split. :mod:`tabarena.contexts.golden` pins them for the arenas and compares a task as it loads on
this machine against the pinned values.

What is hashed, and why:

- ``train_hash`` and ``test_hash``: the row positions of one outer split, in the order the task
  hands them out. The order is part of the hash, since a model sees its training rows in that
  order and test predictions are stored in the order of the test rows.
- ``target_hash``: the target column over all rows, in dataset order. With the two index hashes it
  fixes the labels of every split, and it changes when rows are reordered or relabeled even if
  the indices stay the same.
- ``columns_hash``: the feature names in order, each with a coarse kind (number, category, ...),
  followed by the target name. It changes when a column is renamed, moved, added, dropped or
  read as another kind.

Feature values are not hashed. A hash of them would depend on how pandas represents missing values
and strings, which differs between versions without the data having changed.

All hashes are BLAKE2b with an 8-byte digest over a canonical byte encoding, so they do not depend
on the integer width or the container the task uses.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Iterable

    from tabarena.legacy.benchmark.task.wrapper import TaskWrapper

#: Key and value columns of the per-dataset table, in file order.
DATASET_COLUMNS = ["dataset", "n_rows", "n_features", "target_hash", "columns_hash"]
#: Key and value columns of the per-split table, in file order.
SPLIT_COLUMNS = ["dataset", "repeat", "fold", "n_train", "n_test", "train_hash", "test_hash"]

_UNIT_SEPARATOR = "\x1f"
_RECORD_SEPARATOR = "\x1e"


def _digest(*chunks: bytes) -> str:
    h = hashlib.blake2b(digest_size=8)
    for chunk in chunks:
        h.update(chunk)
    return h.hexdigest()


def hash_indices(indices: Iterable[int] | np.ndarray) -> str:
    """Hash of row positions in the given order, as little-endian 64-bit integers.

    The width is fixed here because the stored form of an index array varies: a task may hold
    ``int64`` and a result file the smallest integer type that fits.
    """
    array = np.asarray(indices)
    if array.ndim != 1:
        raise ValueError(f"Expected a one-dimensional index array, got shape {array.shape}.")
    if array.size and not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"Expected integer row positions, got dtype {array.dtype}.")
    return _digest(np.ascontiguousarray(array, dtype="<i8").tobytes())


def hash_task_keys(tasks: Iterable[tuple[str, int]]) -> str:
    """Hash of a set of ``(dataset, split)`` tasks, the same for any order they are given in."""
    lines = sorted(f"{dataset}{_UNIT_SEPARATOR}{int(split)}" for dataset, split in tasks)
    return _digest(_RECORD_SEPARATOR.join(lines).encode("utf-8"))


def hash_target(y: pd.Series, *, is_classification: bool) -> str:
    """Hash of the target column in row order.

    A regression target is hashed as little-endian ``float64``. A classification target is hashed
    as the sorted list of its labels written with ``str``, followed by each row's position in that
    list (``-1`` for a missing label), so the result is the same for a categorical column and for a
    plain column holding the same labels.
    """
    if not is_classification:
        return _digest(b"regression", np.ascontiguousarray(y.to_numpy(dtype="float64"), dtype="<f8").tobytes())
    codes, uniques = pd.factorize(y, use_na_sentinel=True)
    names = [str(label) for label in uniques]
    order = sorted(range(len(names)), key=names.__getitem__)
    rank = np.empty(len(names) + 1, dtype="<i4")
    rank[order] = np.arange(len(names), dtype="<i4")
    rank[-1] = -1  # ``factorize`` codes a missing label as -1, which indexes this last slot
    return _digest(
        b"classification",
        _UNIT_SEPARATOR.join(names[i] for i in order).encode("utf-8"),
        _RECORD_SEPARATOR.encode("utf-8"),
        np.ascontiguousarray(rank[codes], dtype="<i4").tobytes(),
    )


def column_kind(dtype: object) -> str:
    """The coarse kind of a column: ``bool``, ``number``, ``category``, ``datetime`` or ``other``.

    Coarse on purpose. Whether a loader hands out ``int64`` or ``float64``, or ``object`` or a string
    dtype, changes with library versions; whether a column is a number or a category does not.
    """
    if isinstance(dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_numeric_dtype(dtype):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return "other"


def hash_columns(X: pd.DataFrame, *, target_name: str) -> str:
    """Hash of the feature names in order with their :func:`column_kind`, followed by the target name."""
    fields = [f"{name}{_UNIT_SEPARATOR}{column_kind(dtype)}" for name, dtype in X.dtypes.items()]
    fields.append(f"target{_UNIT_SEPARATOR}{target_name}")
    return _digest(_RECORD_SEPARATOR.join(fields).encode("utf-8"))


def task_hashes(
    task: TaskWrapper, *, dataset: str, splits: Iterable[tuple[int, int]] | None = None
) -> tuple[dict, list[dict]]:
    """The hashes of one loaded task: its :data:`DATASET_COLUMNS` row and one :data:`SPLIT_COLUMNS` row per split.

    ``dataset`` is the name the rows are keyed by, the ``dataset`` of a results table. ``splits``
    are the ``(repeat, fold)`` pairs to hash, by default every one of
    :meth:`TaskWrapper.get_split_dimensions`. A task can define more repeats than an arena runs,
    so an arena passes its own. Splits are read through :meth:`TaskWrapper.get_split_indices`, the
    call the run path makes.
    """
    X, y = task.get_X_y()
    dataset_row = {
        "dataset": dataset,
        "n_rows": len(X),
        "n_features": X.shape[1],
        "target_hash": hash_target(y, is_classification=task.problem_type != "regression"),
        "columns_hash": hash_columns(X, target_name=task.label),
    }
    del X, y
    if splits is None:
        n_repeats, n_folds, n_samples = task.get_split_dimensions()
        if n_samples != 1:
            raise ValueError(f"Task {dataset!r} has {n_samples} samples per fold; only one is supported.")
        splits = [(repeat, fold) for repeat in range(n_repeats) for fold in range(n_folds)]
    split_rows = []
    for repeat, fold in splits:
        train_indices, test_indices = task.get_split_indices(fold=fold, repeat=repeat)
        split_rows.append(
            {
                "dataset": dataset,
                "repeat": repeat,
                "fold": fold,
                "n_train": len(train_indices),
                "n_test": len(test_indices),
                "train_hash": hash_indices(train_indices),
                "test_hash": hash_indices(test_indices),
            }
        )
    return dataset_row, split_rows
