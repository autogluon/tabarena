from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest
from autogluon.core.models import AbstractModel

from tabarena.models._fallbacks import (
    CAPS,
    FLOORS,
    MAX_COLS,
    SEQUENTIAL_FOLDS,
    CapsMixin,
    ladder,
    row_cap,
)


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


class _Bounded(CapsMixin, _Records):
    cap_defaults = {"max_depth": 6}

    def _cap_value(self, name, value):
        if name == "pairs" and isinstance(value, str):
            return round(float(value[:-1]) * len(self._features))
        return super()._cap_value(name, value)


def _data(n_rows: int = 200, n_cols: int = 12) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n_rows, n_cols)), columns=[f"c{j}" for j in range(n_cols)])
    y = pd.Series(X["c3"] * 3 + X["c7"] * 2 + X["c10"] + rng.normal(scale=0.1, size=n_rows))
    return X, y


def test_the_column_cap_of_a_step_is_autogluons_and_the_library_never_gets_it(tmp_path):
    X, y = _data()
    model = _Records(path=str(tmp_path), name="capped", problem_type="regression", hyperparameters={MAX_COLS: 3})

    model.fit(X=X, y=y)
    model.predict(X)

    assert model.fit_columns == ["c3", "c7", "c10"] == model.predict_columns
    assert MAX_COLS not in model.fit_params


@pytest.mark.parametrize(
    ("module", "name", "autogluon_module"),
    [
        ("tabarena.models.tabm.model", "TabMModel", "autogluon.tabular.models.tabm.tabm_model"),
        ("tabarena.models.realmlp.model", "RealMLPModel", "autogluon.tabular.models.realmlp.realmlp_model"),
    ],
)
def test_a_gpu_model_has_autogluons_gpu_estimate_on_the_kept_columns_and_never_skips_a_fit_on_it(
    tmp_path, module, name, autogluon_module
):
    model_cls = getattr(pytest.importorskip(module), name)
    autogluon_cls = getattr(importlib.import_module(autogluon_module), name)
    X, y = _data(n_rows=1_000, n_cols=40)
    static = {"X": X, "problem_type": "regression", "num_classes": 1}
    assert model_cls.can_estimate_gpu_memory_usage_static()
    kept = autogluon_cls._estimate_gpu_memory_usage_static(X=X.iloc[:, :4], hyperparameters={})
    assert model_cls.estimate_gpu_memory_usage_static(**static, hyperparameters={MAX_COLS: 4}) == kept
    assert kept < autogluon_cls._estimate_gpu_memory_usage_static(X=X, hyperparameters={})
    model = model_cls(path=str(tmp_path), name="g", problem_type="regression")
    model.initialize(X=X, y=y)
    assert model.params_aux["max_gpu_memory_usage_ratio"] is None


def _fit_params(tmp_path, hyperparameters: dict) -> dict:
    X, y = _data()
    model = _Bounded(path=str(tmp_path), name="b", problem_type="regression", hyperparameters=hyperparameters)
    model.fit(X=X, y=y)
    return model.fit_params


def test_a_cap_lowers_a_hyperparameter_above_it_and_leaves_one_below(tmp_path):
    assert _fit_params(tmp_path, {"max_depth": 10, CAPS: {"max_depth": 7}})["max_depth"] == 7
    assert _fit_params(tmp_path, {"max_depth": 4, CAPS: {"max_depth": 7}})["max_depth"] == 4
    assert _fit_params(tmp_path, {"min_child": 1, FLOORS: {"min_child": 5}})["min_child"] == 5
    assert CAPS not in _fit_params(tmp_path, {CAPS: {"max_depth": 7}})  # the library never gets the caps


def test_a_cap_compares_a_hyperparameter_the_config_leaves_out_against_the_library_default(tmp_path):
    assert _fit_params(tmp_path, {CAPS: {"max_depth": 5}})["max_depth"] == 5  # default 6
    assert _fit_params(tmp_path, {CAPS: {"max_depth": 7}})["max_depth"] == 6  # the default is below the cap
    assert "width" not in _fit_params(tmp_path, {CAPS: {"width": 3}})  # no default known: nothing to cap
    assert _fit_params(tmp_path, {"mode": "sqrt", CAPS: {"mode": 0.5}})["mode"] == "sqrt"  # not a number
    assert _fit_params(tmp_path, {"limit": None, CAPS: {"limit": 3}})["limit"] == 3  # None means unbounded


def test_a_floor_keeps_an_unbounded_value_and_a_class_reads_its_own_form_of_a_value(tmp_path):
    assert _fit_params(tmp_path, {"limit": None, FLOORS: {"limit": 3}})["limit"] is None
    assert _fit_params(tmp_path, {"pairs": "2x", CAPS: {"pairs": 5}})["pairs"] == 5  # 2 x 12 columns
    assert _fit_params(tmp_path, {"pairs": "0.25x", CAPS: {"pairs": 5}})["pairs"] == 3


def test_a_ladder_step_is_every_step_before_it_with_its_own_keys_on_top():
    steps = ladder(
        {**SEQUENTIAL_FOLDS, MAX_COLS: 50_000, CAPS: {"max_depth": 7}},
        {CAPS: {"max_leaves": 255}, FLOORS: {"min_child_weight": 1}},
        {MAX_COLS: 25_000, **row_cap(250_000, 500_000_000)},
    )

    assert steps[0] == {**SEQUENTIAL_FOLDS, MAX_COLS: 50_000, CAPS: {"max_depth": 7}}
    assert steps[1] == {
        **SEQUENTIAL_FOLDS,
        MAX_COLS: 50_000,
        CAPS: {"max_depth": 7, "max_leaves": 255},
        FLOORS: {"min_child_weight": 1},
    }
    assert steps[2] == {**steps[1], MAX_COLS: 25_000, **row_cap(250_000, 500_000_000)}
