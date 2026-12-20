"""TabM's preprocessing: near-constant columns are dropped, new data is clipped to the training range, and a
column cap of a fallback step can drop a bool feature, and the memory estimate places the folds on the GPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from autogluon.core.metrics import root_mean_squared_error

from tabarena.models.tabm._internal._tabm_internal import TabMImplementation


def _fit(X: pd.DataFrame, y: pd.Series) -> TabMImplementation:
    model = TabMImplementation(
        early_stopping_metric=root_mean_squared_error,
        problem_type="regression",
        device="cpu",
        verbosity=0,
        random_state=0,
        n_epochs=2,
        d_block=32,
        n_blocks=1,
        tabm_k=2,
    )
    model.fit(X_train=X.iloc[:80], y_train=y.iloc[:80], X_val=X.iloc[80:], y_val=y.iloc[80:], cat_col_names=[])
    return model


def test_values_outside_the_training_range_predict_like_the_nearest_training_extreme():
    rng = np.random.default_rng(0)
    # "age" is heavily tied at its minimum, like concrete_compressive_strength's Age (3 days).
    X = pd.DataFrame({"age": rng.choice([3.0, 3.0, 3.0, 7.0, 28.0, 90.0], 100), "x": rng.normal(size=100)})
    y = pd.Series(X["age"] / 10 + X["x"])
    model = _fit(X, y)

    below = X.iloc[:5].assign(age=1.0)  # below the training minimum
    at_min = X.iloc[:5].assign(age=3.0)
    np.testing.assert_allclose(model.predict(below), model.predict(at_min))


def test_a_column_cap_that_drops_a_bool_feature_fits_on_the_kept_columns(tmp_path):
    from autogluon.core.metrics import get_metric
    from autogluon.features.generators import AutoMLPipelineFeatureGenerator

    from tabarena.models.tabm.model import TabMModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=300), "flag": rng.choice(["yes", "no"], 300)})
    y = pd.Series((X["x"] > 0).astype(int))
    generator = AutoMLPipelineFeatureGenerator(verbosity=0)
    X = generator.fit_transform(X)
    model = TabMModel(
        path=str(tmp_path) + "/",
        name="TabM",
        problem_type="binary",
        eval_metric=get_metric("roc_auc", "binary"),
        hyperparameters={"ag.keep_top_features": 1, "n_epochs": 1, "d_block": 32, "n_blocks": 1, "tabm_k": 2},
    )
    model.fit(
        X=X.iloc[:200],
        y=y.iloc[:200],
        X_val=X.iloc[200:],
        y_val=y.iloc[200:],
        feature_metadata=generator.feature_metadata,
        num_cpus=1,
        num_gpus=0,
    )

    assert model._features_bool == []
    assert model.predict_proba(X.iloc[:5]).shape == (5,)
    assert model._feature_metadata.get_features() == ["x"]  # the metadata names the kept columns only


def test_the_gpu_estimate_that_places_the_folds_is_autogluons_on_the_kept_columns(tmp_path):
    from autogluon.tabular.models.tabm.tabm_model import TabMModel as AutoGluonTabMModel

    from tabarena.models.tabm.model import TabMModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1_000, 50)), columns=[f"x{i}" for i in range(50)])
    kwargs = {"X": X, "hyperparameters": {"ag.keep_top_features": 10}, "problem_type": "regression", "num_classes": 1}
    assert TabMModel.can_estimate_gpu_memory_usage_static()
    gpu = TabMModel.estimate_gpu_memory_usage_static(**kwargs)
    assert gpu == AutoGluonTabMModel._estimate_gpu_memory_usage_static(X=X.iloc[:, :10], hyperparameters={})
    assert gpu == TabMModel.estimate_gpu_memory_usage_static(**{**kwargs, "X": X.iloc[:, :10], "hyperparameters": {}})
    model = TabMModel(path=str(tmp_path) + "/", name="TabM", problem_type="regression")
    assert model._get_default_auxiliary_params()["max_gpu_memory_usage_ratio"] is None  # it never skips a fit
