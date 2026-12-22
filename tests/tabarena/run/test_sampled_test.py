"""A study predicts a sample of the test side: drawn from role keys alone, the same for every method."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from data_foundry.task import TestIndex

from tabarena.run import SampledTest, positions_in, read_arrays, run_item, sampled_rows

from .helpers import register_toy, toy_env, toy_item, toy_task


def _index(n: int, *, features: int = 4, unit: np.ndarray | None = None) -> TestIndex:
    """The test side of a task with ``features`` columns: every third row of the frame, as the toy tasks split."""
    keys = None if unit is None else pd.Series(unit)
    info = SimpleNamespace(features=[f"f{i}" for i in range(features)])
    return TestIndex(rows=pd.Index(np.arange(n) * 3), groups=keys, units=None, sampling_unit=keys, info=info)


def test_a_sample_is_drawn_by_its_seed_and_is_the_whole_side_when_that_fits():
    index = _index(500)
    sample = SampledTest(max_rows=100)
    rows = sample.positions(index, seed=7)

    assert len(rows) == 100 and np.array_equal(rows, np.unique(rows)), "ascending positions, each once"
    assert rows.min() >= 0 and rows.max() < 500
    assert np.array_equal(rows, sample.positions(index, seed=7)), "the same seed draws the same rows"
    assert not np.array_equal(rows, sample.positions(index, seed=8))
    assert SampledTest(max_rows=500).positions(index, seed=7) is None, "room for every row: the whole side"
    assert sampled_rows(None, index, seed=7) is None, "an item of the leaderboard names no sample"
    assert np.array_equal(sampled_rows(sample.to_dict(), index, seed=7), rows), "as an item and a record state it"


def test_the_cells_bound_gives_a_wide_task_fewer_rows_and_leaves_it_the_least():
    sample = SampledTest(max_rows=10_000, max_cells=1_000_000, min_rows=1_000)
    assert sample.size(50_000, 20) == 10_000
    assert sample.size(50_000, 400) == 2_500
    assert sample.size(50_000, 5_000) == 1_000, "however wide the task is"
    assert sample.size(600, 5_000) == 600, "and never more rows than the side has"
    assert len(sample.positions(_index(5_000, features=400), seed=0)) == 2_500
    for wrong in ({"max_rows": 0}, {"max_rows": 10, "min_rows": 0}, {"max_rows": 10, "max_cells": 0}):
        with pytest.raises(ValueError, match="are positive"):
            SampledTest(**wrong)


def test_the_unit_of_the_test_side_is_kept_whole():
    unit = np.repeat(np.arange(50), 10)  # 50 groups of 10 rows
    index = _index(500, unit=unit)
    rows = SampledTest(max_rows=95).positions(index, seed=3)

    taken = np.unique(unit[rows])
    assert len(rows) == 90 and len(taken) == 9, "nine whole groups fit 95 rows"
    assert np.array_equal(rows, np.flatnonzero(np.isin(unit, taken))), "every row of a drawn group is there"
    part = SampledTest(max_rows=4).positions(index, seed=3)
    assert len(part) == 4 and len(np.unique(unit[part])) == 1, "no group fits: part of one"


def test_stored_predictions_are_placed_in_their_test_side():
    whole = np.array([2, 5, 8, 11, 14])
    assert positions_in(whole, pd.Index(whole)) is None, "the whole side needs no positions"
    assert positions_in(whole, pd.Index([5, 14])).tolist() == [1, 4]


def test_an_item_with_a_test_sample_predicts_and_scores_those_rows_only(tmp_path):
    register_toy()
    task, env = toy_task(tmp_path, n=600), toy_env(tmp_path)
    sample = SampledTest(max_rows=50)
    split = task.split(0, 0)

    leaderboard = run_item(toy_item(task), env=env)
    item = toy_item(task, study_name="small", test_sample=sample.to_dict())
    record = run_item(item, env=toy_env(tmp_path / "study"))
    assert record.status == "ok", record.failure
    assert (leaderboard.data.n_test_rows, leaderboard.data.test_sample) == (200, None)
    assert (record.data.n_test_rows, record.data.test_sample) == (50, sample.to_dict())

    held = read_arrays(toy_env(tmp_path / "study").item_dir(item.method, item.key))
    rows = sample.positions(split.test_index(), seed=record.seeds.data)
    assert len(rows) == 50
    assert np.array_equal(held.pred_test.index, split.test_index().rows[rows]), "the rows the data seed draws"
    assert split.score(held.pred_test, rows=rows).test_error == record.scores.test_error
    assert record.data.test_labels_hash != leaderboard.data.test_labels_hash, (
        "the labels of the sample, not of the side"
    )
    with pytest.raises(ValueError, match="name exactly|rows"):
        split.score(held.pred_test)  # the predictions are no predictions of the whole side

    whole = toy_item(task, study_name="small", test_sample=SampledTest(max_rows=10_000).to_dict())
    same = run_item(whole, env=toy_env(tmp_path / "whole"))
    assert same.data.n_test_rows == 200 and same.scores.test_error == leaderboard.scores.test_error
