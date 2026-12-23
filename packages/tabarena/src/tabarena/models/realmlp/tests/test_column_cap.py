from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pytabkit")


def _wide(n: int = 300, cols: int = 60, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, cols)).astype("float32"), columns=[f"c{i}" for i in range(cols)])
    X.iloc[::7, 3] = np.nan  # a column the imputer fills and marks
    y = pd.Series(X["c7"].to_numpy() + 0.5 * X["c41"].to_numpy() + 0.1 * rng.normal(size=n))
    return X, y


def _model(path, **hyperparameters):
    from tabarena.models.realmlp.model import RealMLPModel

    return RealMLPModel(
        path=str(path), name="m", problem_type="regression", hyperparameters={"n_epochs": 2, **hyperparameters}
    )


def test_a_native_fit_takes_every_column(tmp_path):
    X, y = _wide()
    model = _model(tmp_path)
    model.fit(X=X, y=y, num_gpus=0)
    assert model._kept_features is None
    assert set(model._features_to_impute) == set(X.columns)


def test_the_fallback_steps_cap_the_columns():
    from tabarena.method.registry import build, fallback_steps

    assert "ag.keep_top_features" not in build("RealMLP", 0).hyperparameters
    assert fallback_steps("RealMLP") == 5
    assert build("RealMLP", 0, fallback=1).hyperparameters["ag.keep_top_features"] == 50_000
    assert build("RealMLP", 0, fallback=2).hyperparameters["ag.keep_top_features"] == 25_000


def test_the_fallback_steps_fit_one_model_on_a_holdout_before_the_row_caps():
    from tabarena.method.registry import build
    from tabarena.pipeline import Holdout

    validations = [type(build("RealMLP", 0, fallback=step).settings.pipeline.validation) for step in range(6)]
    assert validations[3:] == [Holdout] * 3 and Holdout not in validations[:3]
    samplers = [build("RealMLP", 0, fallback=step).settings.pipeline.sampler for step in range(6)]
    assert samplers[3] == samplers[0] != samplers[4]


def test_a_capped_fit_keeps_the_columns_of_the_highest_f_score(tmp_path):
    X, y = _wide()
    model = _model(tmp_path, **{"ag.keep_top_features": 10})
    model.fit(X=X, y=y, num_gpus=0)
    assert len(model._kept_features) == 10 and {"c7", "c41"} <= set(model._kept_features)
    assert set(model._features_to_impute) == set(model._kept_features)
    X_test, _ = _wide(n=50, seed=1)
    shuffled = X_test[X_test.columns[::-1]]  # the query rows are read by name
    np.testing.assert_allclose(model.predict(shuffled), model.predict(X_test))


def test_a_cap_above_the_columns_changes_nothing(tmp_path):
    X, y = _wide()
    model = _model(tmp_path, **{"ag.keep_top_features": 60})
    model.fit(X=X, y=y, num_gpus=0)
    assert model._kept_features is None


def test_the_memory_estimate_counts_the_kept_columns():
    from tabarena.models.realmlp.model import RealMLPModel

    X, _ = _wide(cols=60)
    kwargs = {"problem_type": "regression", "num_classes": 1}
    capped = RealMLPModel.estimate_memory_usage_static(X=X, hyperparameters={"ag.keep_top_features": 10}, **kwargs)
    assert capped == RealMLPModel.estimate_memory_usage_static(X=X.iloc[:, :10], hyperparameters={}, **kwargs)
    gpu = RealMLPModel.estimate_gpu_memory_usage_static(X=X, hyperparameters={"ag.keep_top_features": 10}, **kwargs)
    assert gpu == RealMLPModel.estimate_gpu_memory_usage_static(X=X.iloc[:, :10], hyperparameters={}, **kwargs)


def test_the_model_has_a_gpu_estimate_to_place_the_folds():
    from tabarena.models.realmlp.model import RealMLPModel

    assert RealMLPModel.can_estimate_gpu_memory_usage_static()
