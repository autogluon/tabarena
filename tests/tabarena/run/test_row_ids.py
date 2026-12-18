"""A method sees its rows in a random order under ids, and the run gets everything back by its row positions."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
from data_foundry.task import Predictions

from tabarena.method import MethodEntry, MethodSettings, Validation, register_method
from tabarena.pipeline import SYSTEM_PIPELINE
from tabarena.run import read_arrays, run_item
from tabarena.run.row_ids import RowIds

from .helpers import ToySystem, toy_env, toy_item, toy_task


def test_the_ids_carry_no_order_and_every_answer_comes_back_by_row_position(tmp_path):
    train = toy_task(tmp_path, n=300).split(0, 0).train()
    ids = RowIds.draw(train.X.index, seed=7)
    handed = ids.hand(train)
    assert sorted(handed.X.index) == list(range(len(train)))
    assert not handed.X.index.equals(pd.RangeIndex(len(train)))
    assert not np.array_equal(ids.labels, np.sort(ids.labels)), "the rows come in another order"
    for part in (handed.y, handed.roles):
        assert part.index.equals(handed.X.index)
    np.testing.assert_array_equal(handed.y.to_numpy(), train.y.loc[ids.labels].to_numpy())
    assert handed.scorer.rows.index.isin(handed.X.index).all()
    # the handed scorer scores a prediction by id as the run's scorer scores it by position
    values = np.random.default_rng(0).uniform(size=(len(train), 2)).astype(np.float32)
    by_id = Predictions(values, kind="proba", index=handed.X.index)
    assert handed.scorer(by_id) == train.scorer(ids.back(by_id))
    assert ids.back(by_id).index.equals(train.X.index)
    # a validation report by handed position comes back on the run's axis
    fold_of = (np.arange(len(train)) % 3)[None, :]
    layer = Predictions(values[:100], kind="proba", index=handed.X.index[:100])
    back = ids.back_validation(Validation(oof=(layer,), fold_of=fold_of, kind="kfold", dropped=np.array([0, 5])))
    np.testing.assert_array_equal(back.fold_of[0, ids.order], fold_of[0])
    assert set(back.oof[0].index) == set(ids.labels[:100])
    np.testing.assert_array_equal(back.dropped, np.sort(ids.order[[0, 5]]))
    # the same seed draws the same ids, another seed others
    assert np.array_equal(RowIds.draw(train.X.index, seed=7).ids, ids.ids)
    assert not np.array_equal(RowIds.draw(train.X.index, seed=8).ids, ids.ids)


class SeeingToy(ToySystem):
    """Notes the index of every frame it is handed."""

    settings: ClassVar[MethodSettings] = MethodSettings(name="SeeingToy", pipeline=SYSTEM_PIPELINE, seed_param=None)
    seen: ClassVar[dict[str, pd.Index]] = {}

    def fit(self, train, *, ctx):
        self.seen["train"], self.seen["scorer"] = train.X.index, train.scorer.rows.index
        fitted = super().fit(train, ctx=ctx)
        predict = fitted.predict

        def noting(test):
            self.seen["test"] = test.X.index
            return predict(test)

        fitted.predict = noting
        return fitted


def test_a_run_hands_its_method_ids_and_stores_by_row_position(tmp_path):
    register_method(MethodEntry(name="SeeingToy", cls=SeeingToy, configs=({},)), replace=True)
    task = toy_task(tmp_path, n=600)
    item, env = toy_item(task, method="SeeingToy"), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok"
    split = task.split(0, 0)
    train_rows, test_rows = split.train().X.index, pd.Index(split.positions("test"))
    seen = SeeingToy.seen
    assert sorted(seen["train"]) == list(range(len(train_rows)))
    assert sorted(seen["test"]) == list(range(len(train_rows), len(train_rows) + len(test_rows)))
    assert not seen["train"].equals(train_rows) and set(seen["scorer"]) == set(seen["train"])
    arrays = read_arrays(env.item_dir(item.method, item.key))
    assert arrays.pred_test.index.equals(test_rows) and arrays.fit_rows.equals(train_rows)
    assert all(layer.index.isin(train_rows).all() for layer in arrays.validation.oof)
