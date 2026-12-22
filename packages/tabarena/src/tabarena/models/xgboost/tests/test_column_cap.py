from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")


def _wide(n: int = 300, cols: int = 60, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, cols)), columns=[f"c{i}" for i in range(cols)])
    y = X["c7"] + 0.5 * X["c41"] + 0.1 * rng.normal(size=n)  # two informative columns
    return X, y


def _model(cls, path, **hyperparameters):
    return cls(
        path=str(path), name="m", problem_type="regression", hyperparameters={"n_estimators": 20, **hyperparameters}
    )


def test_a_native_fit_is_autogluons_on_all_columns(tmp_path):
    from autogluon.tabular.models import XGBoostModel as AutoGluonXGBoostModel

    from tabarena.models.xgboost.model import XGBoostModel

    X, y = _wide()
    ours, stock = _model(XGBoostModel, tmp_path / "a"), _model(AutoGluonXGBoostModel, tmp_path / "b")
    ours.fit(X=X, y=y)
    stock.fit(X=X, y=y)
    assert ours._kept_features is None
    np.testing.assert_allclose(ours.predict(X), stock.predict(X))
    estimate = XGBoostModel._estimate_memory_usage_static(X=X, hyperparameters={}, num_classes=1)
    assert estimate == AutoGluonXGBoostModel._estimate_memory_usage_static(X=X, hyperparameters={}, num_classes=1)


def test_the_fallback_steps_fit_the_folds_in_sequence_then_cap_the_depth_and_the_columns():
    from tabarena.method.registry import build, fallback_steps

    assert build("XGBoost", 0).hyperparameters == {}
    assert build("XGBoost", 0).settings.parallel_folds
    assert fallback_steps("XGBoost") == 4
    assert build("XGBoost", 0, fallback=1).hyperparameters == {"ag.keep_top_features": 50_000}
    assert not build("XGBoost", 0, fallback=1).settings.parallel_folds
    assert build("XGBoost", 0, fallback=2).hyperparameters == {"ag.keep_top_features": 50_000, "caps": {"max_depth": 7}}
    capped = {"ag.keep_top_features": 25_000, "caps": {"max_depth": 7}}
    assert build("XGBoost", 0, fallback=3).hyperparameters == capped  # and fewer rows, by the sampler


def test_a_capped_fit_keeps_the_columns_of_the_highest_f_score(tmp_path):
    from tabarena.models.xgboost.model import XGBoostModel

    X, y = _wide()
    model = _model(XGBoostModel, tmp_path, **{"ag.keep_top_features": 10})
    model.fit(X=X, y=y)
    assert len(model._kept_features) == 10 and {"c7", "c41"} <= set(model._kept_features)
    assert model._kept_features == sorted(model._kept_features, key=list(X.columns).index)  # in their order
    assert model.params_aux["keep_top_features"] == 10  # AutoGluon's, not given to XGBoost
    assert "keep_top_features" not in model.model.get_params()
    X_test, _ = _wide(seed=1)
    shuffled = X_test[X_test.columns[::-1]]  # the query rows are read by name
    np.testing.assert_allclose(model.predict(shuffled), model.predict(X_test))


def test_the_memory_estimate_counts_the_kept_columns():
    from tabarena.models.xgboost.model import XGBoostModel

    X, _ = _wide(cols=60)
    kwargs = {"problem_type": "regression", "num_classes": 1}
    capped = XGBoostModel.estimate_memory_usage_static(X=X, hyperparameters={"ag.keep_top_features": 10}, **kwargs)
    assert capped == XGBoostModel.estimate_memory_usage_static(X=X.iloc[:, :10], hyperparameters={}, **kwargs)
    assert capped < XGBoostModel.estimate_memory_usage_static(X=X, hyperparameters={}, **kwargs)
