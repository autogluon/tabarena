from __future__ import annotations

import numpy as np
import pandas as pd
from autogluon.core.models import AbstractModel

from tabarena.models._fallbacks import MAX_COLS, ColumnCapMixin


class _Records(AbstractModel):
    """A model that predicts the mean label and writes down the columns and the params its fit and predict see."""

    def _fit(self, X, y, **kwargs):
        X = self.preprocess(X, is_train=True)
        self.fit_columns, self.fit_params = list(X.columns), self._get_model_params()
        self.model = float(np.mean(y))

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X)
        self.predict_columns = list(X.columns)
        return np.full(len(X), self.model)


class _Capped(ColumnCapMixin, _Records):
    pass


def _data(n_rows: int = 200, n_cols: int = 12) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n_rows, n_cols)), columns=[f"c{j}" for j in range(n_cols)])
    y = pd.Series(X["c3"] * 3 + X["c7"] * 2 + X["c10"] + rng.normal(scale=0.1, size=n_rows))
    return X, y


def test_a_capped_fit_keeps_the_columns_of_the_highest_f_score_for_fit_and_predict(tmp_path):
    X, y = _data()
    model = _Capped(path=str(tmp_path), name="capped", problem_type="regression", hyperparameters={MAX_COLS: 3})

    model.fit(X=X, y=y)
    model.predict(X)

    assert model.fit_columns == ["c3", "c7", "c10"] == model.predict_columns
    assert MAX_COLS not in model.fit_params  # the library never gets the cap


def test_a_fit_without_the_cap_or_on_a_narrow_table_keeps_every_column(tmp_path):
    X, y = _data()
    for hyperparameters in ({}, {MAX_COLS: 20}):
        model = _Capped(path=str(tmp_path), name="plain", problem_type="regression", hyperparameters=hyperparameters)
        model.fit(X=X, y=y)
        model.predict(X)
        assert model.fit_columns == list(X.columns) == model.predict_columns


def test_the_memory_estimate_counts_the_kept_columns(tmp_path):
    X, y = _data(n_cols=40)
    capped = _Capped(path=str(tmp_path), name="c", problem_type="regression", hyperparameters={MAX_COLS: 4})
    plain = _Capped(path=str(tmp_path), name="p", problem_type="regression", hyperparameters={})
    for model in (capped, plain):
        model.initialize(X=X, y=y)

    assert capped.estimate_memory_usage(X=X) < plain.estimate_memory_usage(X=X)
