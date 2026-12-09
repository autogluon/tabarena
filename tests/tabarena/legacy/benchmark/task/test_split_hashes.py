"""The hash definitions of :mod:`tabarena.legacy.benchmark.task.split_hashes`.

The expected values are derived here from the documented byte encoding with ``struct``, so a change
of the encoding fails these tests before it silently invalidates every pinned hash.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np
import pandas as pd
import pytest

from tabarena.legacy.benchmark.task import UserTask
from tabarena.legacy.benchmark.task.split_hashes import (
    DATASET_COLUMNS,
    SPLIT_COLUMNS,
    column_kind,
    hash_columns,
    hash_indices,
    hash_target,
    hash_task_keys,
    task_hashes,
)


def _blake(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def test_hash_indices_is_blake2b_of_little_endian_int64():
    assert hash_indices([3, 0, 2]) == _blake(struct.pack("<3q", 3, 0, 2)) == "f232eae88a4cdf71"


@pytest.mark.parametrize(
    "indices",
    [
        np.array([3, 0, 2], dtype="int8"),
        np.array([3, 0, 2], dtype="uint16"),
        np.array([3, 0, 2], dtype=">i8"),
        pd.Index([3, 0, 2]),
        pd.Series([3, 0, 2], dtype="int32"),
    ],
)
def test_hash_indices_ignores_width_byte_order_and_container(indices):
    assert hash_indices(indices) == hash_indices([3, 0, 2])


def test_hash_indices_depends_on_order_and_content():
    assert hash_indices([0, 2, 3]) != hash_indices([3, 0, 2])
    assert hash_indices([3, 0]) != hash_indices([3, 0, 2])
    assert hash_indices([]) == _blake(b"")


def test_hash_indices_rejects_what_is_not_a_list_of_positions():
    with pytest.raises(TypeError, match="integer row positions"):
        hash_indices(np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        hash_indices(np.zeros((2, 2), dtype=int))


def test_hash_target_regression_is_blake2b_of_little_endian_float64():
    expected = _blake(b"regression" + struct.pack("<2d", 0.5, -1.0))
    assert hash_target(pd.Series([0.5, -1.0]), is_classification=False) == expected
    assert hash_target(pd.Series([0.5, -1.0], dtype="float32"), is_classification=False) == expected
    assert hash_target(pd.Series([-1.0, 0.5]), is_classification=False) != expected


def test_hash_target_classification_is_sorted_labels_then_codes():
    expected = _blake(b"classification" + b"a\x1fb" + b"\x1e" + struct.pack("<3i", 1, 0, 1))
    assert hash_target(pd.Series(["b", "a", "b"]), is_classification=True) == expected


@pytest.mark.parametrize(
    "y",
    [
        pd.Series(["b", "a", "b"], dtype="category"),
        pd.Series(pd.Categorical(["b", "a", "b"], categories=["b", "zz", "a"])),
        pd.Series(["b", "a", "b"], dtype="string"),
    ],
)
def test_hash_target_classification_ignores_how_labels_are_stored(y):
    assert hash_target(y, is_classification=True) == hash_target(pd.Series(["b", "a", "b"]), is_classification=True)


def test_hash_target_classification_tells_targets_apart():
    base = hash_target(pd.Series(["b", "a", "b"]), is_classification=True)
    assert hash_target(pd.Series(["a", "b", "b"]), is_classification=True) != base  # row order
    assert hash_target(pd.Series(["c", "a", "c"]), is_classification=True) != base  # label names
    assert hash_target(pd.Series([1.0, 0.0, 1.0]), is_classification=True) != hash_target(
        pd.Series([1.0, 0.0, 1.0]), is_classification=False
    )


def test_hash_target_classification_codes_a_missing_label_as_minus_one():
    expected = _blake(b"classification" + b"b" + b"\x1e" + struct.pack("<3i", 0, -1, 0))
    assert hash_target(pd.Series(["b", None, "b"]), is_classification=True) == expected


@pytest.mark.parametrize(
    ("dtype", "kind"),
    [
        ("int64", "number"),
        ("float32", "number"),
        ("Int64", "number"),
        ("bool", "bool"),
        ("boolean", "bool"),
        ("category", "category"),
        ("object", "other"),
        ("string", "other"),
        ("datetime64[ns]", "datetime"),
    ],
)
def test_column_kind(dtype, kind):
    assert column_kind(pd.Series([1, 0]).astype(dtype).dtype) == kind


def test_hash_columns_is_names_and_kinds_in_order_then_the_target():
    X = pd.DataFrame({"x": [1.0], "c": pd.Categorical(["a"])})
    base = hash_columns(X, target_name="y")
    assert base == _blake(b"x\x1fnumber\x1ec\x1fcategory\x1etarget\x1fy")
    assert hash_columns(X.astype({"x": "int32"}), target_name="y") == base  # same kind
    assert hash_columns(X[["c", "x"]], target_name="y") != base  # order
    assert hash_columns(X.rename(columns={"x": "x2"}), target_name="y") != base  # name
    assert hash_columns(X.astype({"c": "object"}), target_name="y") != base  # kind
    assert hash_columns(X, target_name="z") != base  # target


def test_hash_task_keys_ignores_order():
    expected = _blake(b"a\x1f0\x1eb\x1f1")
    assert hash_task_keys([("b", 1), ("a", 0)]) == hash_task_keys([("a", 0), ("b", 1)]) == expected
    assert hash_task_keys([("a", 0)]) != expected


@pytest.fixture
def toy_task(tmp_path):
    dataset = pd.DataFrame(
        {
            "num": np.arange(12, dtype=float),
            "cat": pd.Categorical(["a", "b", "c"] * 4),
            "target": [0, 1] * 6,
        }
    )
    splits = {
        repeat: {fold: (list(range(fold, 12, 2)), list(range(1 - fold, 12, 2))[: 5 + repeat]) for fold in range(2)}
        for repeat in range(2)
    }
    task = UserTask(task_name="toy_split_hashes", task_cache_path=tmp_path)
    return task.create_task(dataset=dataset, target_feature="target", problem_type="classification", splits=splits)


def test_task_hashes_has_one_row_per_split(toy_task):
    dataset_row, split_rows = task_hashes(toy_task, dataset="toy")

    assert list(dataset_row) == DATASET_COLUMNS
    assert dataset_row["dataset"] == "toy"
    assert (dataset_row["n_rows"], dataset_row["n_features"]) == (12, 2)
    X, y = toy_task.get_X_y()
    assert dataset_row["target_hash"] == hash_target(y, is_classification=True)
    assert dataset_row["columns_hash"] == hash_columns(X, target_name="target")

    assert [list(row) for row in split_rows] == [SPLIT_COLUMNS] * 4
    assert [(row["repeat"], row["fold"]) for row in split_rows] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for row in split_rows:
        train, test = toy_task.get_split_indices(fold=row["fold"], repeat=row["repeat"])
        assert (row["n_train"], row["n_test"]) == (len(train), len(test)) == (6, 5 + row["repeat"])
        assert (row["train_hash"], row["test_hash"]) == (hash_indices(train), hash_indices(test))
    assert len({row["test_hash"] for row in split_rows}) == 4


def test_task_hashes_of_the_given_splits_only(toy_task):
    _, every = task_hashes(toy_task, dataset="toy")
    _, some = task_hashes(toy_task, dataset="toy", splits=[(1, 0)])
    assert some == [row for row in every if (row["repeat"], row["fold"]) == (1, 0)]
