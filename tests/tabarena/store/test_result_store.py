"""Records, arrays and the rows they belong to, read back from an upload."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from data_foundry.release import get_release
from data_foundry.task import SplitReference

from tabarena.pipeline import pooled_oof
from tabarena.store import VerificationError, layout, mismatches

from .helpers import RELEASE


def test_the_rows_of_a_record_carry_labels_and_predictions(hosted):
    store = hosted.store()
    record = store.record(method="ToySystem", config=0, dataset="toy_binary", repeat=0, fold=1)
    task = get_release(RELEASE).task("toy_binary")
    split = task.split(0, 1)

    test = store.rows(record, "test")
    assert test.index.name == "row" and np.array_equal(test.index, split.positions("test"))
    assert list(test.columns) == ["y", "pred_test.0", "pred_test.1", "pred_final.0", "pred_final.1"]
    assert test["y"].equals(task.frame(split.positions("test"))["y"])
    held = store.arrays(record)
    assert np.array_equal(test[["pred_test.0", "pred_test.1"]].to_numpy(), held.pred_test.values)
    assert np.array_equal(test["pred_final.1"].to_numpy(), held.pred_test.values[:, 1]), "the system has no post step"

    fit = store.rows(record, "fit")
    repeats = len(held.validation.oof)
    assert list(fit.columns) == ["y", "pooled.0", "pooled.1", *(f"fold{r}" for r in range(repeats)), "dropped"]
    assert np.array_equal(fit.index, split.positions("train")) and not fit.dropped.any()
    assert np.array_equal(fit[["pooled.0", "pooled.1"]].to_numpy(), pooled_oof(held.validation).values)
    assert sorted(fit.fold0.unique()) == list(range(fit.fold0.max() + 1)), "repeat 0: each row has its model"
    features = task.frame(test.index.to_numpy())
    assert list(features.columns) == ["a", "b", "c", "y"], "the same rows with their features, from the container"

    reg = store.rows(store.record(method="ToySystem", config=0, dataset="toy_reg", repeat=0, fold=0), "test")
    assert list(reg.columns) == ["y", "pred_test", "pred_final"]


def test_every_hash_of_a_record_is_held_against_the_rows_of_its_split(hosted):
    store = hosted.store()
    record = store.record(method="ToySystem", config=1, dataset="toy_binary", repeat=0, fold=0)
    store.verify(record)
    store.verify(record, against="container")
    held, reference = store.arrays(record), store.reference(record)
    assert mismatches(record, held, reference) == []

    other = store.reference(store.record(method="ToySystem", config=0, dataset="toy_binary", repeat=0, fold=1))
    found = mismatches(record, held, other)
    assert [line.split(":")[0] for line in found] == ["test rows", "test_labels_hash", "fit rows"]

    flipped = reference.rows.copy()
    flipped.loc[flipped.index[0], "y"] = 1 - flipped["y"].iloc[0]
    wrong = dataclasses.replace(reference, rows=flipped)
    side = "test_labels_hash" if reference.test[0] else "train_labels_hash"
    assert [line.split(":")[0] for line in mismatches(record, held, wrong)] == [side]

    stated = record.model_copy(
        update={"data": record.data.model_copy(update={"fold_of_hash": "0" * 16, "n_fit_rows": 1})}
    )
    assert [line.split(":")[0] for line in mismatches(stated, held, reference)] == ["n_fit_rows", "fold_of_hash"]

    key = layout.reference_key(RELEASE, "toy_binary", record.item.fit_key, 0, 0)
    wrong.write(hosted.root / key)
    with pytest.raises(VerificationError, match=r"ToySystem c1 on toy_binary r0_f0 against the reference:\n  t"):
        store.verify(record)


def test_a_reference_round_trips_and_scores_as_the_split_does(hosted, tmp_path):
    task = get_release(RELEASE).task("toy_multi")
    split = task.split(0, 2)
    reference = split.reference()
    reference.write(tmp_path / "ref.parquet")
    read = SplitReference.read(tmp_path / "ref.parquet")
    assert (read.spec, read.repeat, read.fold) == (task.spec, 0, 2)
    assert read.rows.equals(reference.rows) and (read.rows.dtypes == reference.rows.dtypes).all()
    assert np.array_equal(read.positions("test"), split.positions("test"))
    assert np.array_equal(read.positions("train"), split.positions("train"))
    assert list(read.rows.columns) == ["y"], "no feature is in a reference"

    train = split.train()
    data = read.train_rows(train.y.index.to_numpy())
    assert data.X.shape == (len(train), 0) and data.y.equals(train.y)
    with pytest.raises(ValueError, match="not rows of the train side"):
        read.train_rows(split.positions("test")[:3])

    from data_foundry.task import Predictions

    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(3), size=len(split.positions("test"))).astype(np.float32)
    pred = Predictions(proba, kind="proba", index=split.test().X.index)
    assert read.score(pred) == split.score(pred)
