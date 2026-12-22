"""Numerical preprocessing 6 keeps the columns with missing values, and a config whose numerical preprocessing
leaves the network no input feature fits with the reference preprocessing.

The package's preprocessing 6 (``clipped_quantile``) empties every column with a missing training value, so on a
table with one in every numerical column and no categorical column its model has no input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("bin.tabm")

HP = {"max_epochs": 2, "k": 4, "d_block": 32, "n_bins": 8}


def _table(missing_columns: int, categorical: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)).astype("float32"), columns=list("abcd"))
    y = pd.Series(X["a"] + X["b"])
    for at, col in enumerate(X.columns[:missing_columns]):
        X.loc[at::9, col] = np.nan
    if categorical:
        X["e"] = pd.Categorical(rng.choice(["x", "y", "z"], size=300))
    return X, y


def _fit(tmp_path, X: pd.DataFrame, y: pd.Series, name: str, **hyperparameters):
    from tabarena.models.agentic_tabm.model import AgenticTabMModel

    hp = {**HP, **hyperparameters}
    model = AgenticTabMModel(path=str(tmp_path), name=name, problem_type="regression", hyperparameters=hp)
    model.fit(X=X.iloc[:200], y=y.iloc[:200], X_val=X.iloc[200:], y_val=y.iloc[200:], num_gpus=0, num_cpus=2)
    return model


def _parts(X: pd.DataFrame) -> dict[str, np.ndarray]:
    values = X.to_numpy(dtype=np.float32)
    return {"train": values[:200], "test": values[200:]}


def test_the_packages_preprocessing_6_empties_every_column_with_a_missing_value():
    from bin.tabm.hparams import resolve

    X, _ = _table(missing_columns=2)
    out, artifacts = resolve("numerical_preprocess_idx", 6, "regression")(_parts(X), {"seed": 0})
    assert artifacts["keep_mask"].tolist() == [False, False, True, True]
    assert out["train"].shape[1] == 2


def test_preprocessing_6_keeps_the_columns_with_missing_values():
    from bin.tabm.hparams import resolve

    from tabarena.models.agentic_tabm._internal.engine import clipped_quantile

    X, _ = _table(missing_columns=2)
    parts = _parts(X)
    out, artifacts = clipped_quantile(parts, {"seed": 0})
    assert artifacts["keep_mask"].all()
    assert np.isfinite(out["train"]).all()
    assert len(np.unique(out["train"][:, 0])) > 100, "the finite values of a column with missing ones are kept"
    # a missing value goes where the reference preprocessing puts it
    assert (out["train"][np.isnan(parts["train"][:, 0]), 0] == 0).all()
    # the columns without missing values come out as the package makes them
    package, _ = resolve("numerical_preprocess_idx", 6, "regression")(parts, {"seed": 0})
    for part in parts:
        np.testing.assert_array_equal(out[part][:, 2:], package[part])


def test_preprocessing_6_matches_the_package_on_a_table_without_missing_values():
    from bin.tabm.hparams import resolve

    from tabarena.models.agentic_tabm._internal.engine import clipped_quantile

    X, _ = _table(missing_columns=0)
    X.iloc[:, 1] = np.round(X.iloc[:, 1])  # ties at the percentiles
    out, _ = clipped_quantile(_parts(X), {"seed": 3})
    package, _ = resolve("numerical_preprocess_idx", 6, "regression")(_parts(X), {"seed": 3})
    for part in out:
        np.testing.assert_array_equal(out[part], package[part])


def test_a_fit_on_columns_with_missing_values_keeps_preprocessing_6(tmp_path):
    X, y = _table(missing_columns=4)
    model = _fit(tmp_path, X, y, "m", numerical_preprocess_idx=6)
    assert model.model.numerical_fallback_ is None
    assert model.model.indices["numerical_preprocess_idx"] == 6
    assert model.params_trained == {}
    assert np.isfinite(model.predict(X.iloc[200:])).all()


def test_a_fit_without_an_input_feature_uses_the_reference_preprocessing(tmp_path, monkeypatch):
    from tabarena.models.agentic_tabm._internal import engine

    monkeypatch.setitem(engine.NUMERICAL, 5, lambda x_num, config: (None, {}))
    X, y = _table(missing_columns=0)
    fallback = _fit(tmp_path, X, y, "fallback", numerical_preprocess_idx=5)
    assert fallback.model.numerical_fallback_ == 5
    assert fallback.params_trained == {"numerical_preprocess_idx": 0}

    reference = _fit(tmp_path, X, y, "reference", numerical_preprocess_idx=0)
    assert reference.model.numerical_fallback_ is None
    assert reference.params_trained == {}
    np.testing.assert_allclose(fallback.predict(X.iloc[200:]), reference.predict(X.iloc[200:]), rtol=1e-5, atol=1e-6)


def test_a_fit_with_categorical_columns_left_keeps_its_preprocessing(tmp_path, monkeypatch):
    from tabarena.models.agentic_tabm._internal import engine

    monkeypatch.setitem(engine.NUMERICAL, 5, lambda x_num, config: (None, {}))
    X, y = _table(missing_columns=0, categorical=True)
    model = _fit(tmp_path, X, y, "m", numerical_preprocess_idx=5)
    assert model.model.numerical_fallback_ is None
    assert model.params_trained == {}
    assert np.isfinite(model.predict(X.iloc[200:])).all()
