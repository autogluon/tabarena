from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.models.thinkcat.model import ThinkcatSmallModel

pytest.importorskip("thinkcat")


def _toy_frame(n_rows: int = 48, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "num_a": rng.normal(size=n_rows),
            "num_b": rng.uniform(-3.0, 3.0, size=n_rows),
            "cat_c": pd.Categorical(rng.choice(["a", "b", "c"], size=n_rows)),
        }
    )


def test_thinkcat_small_binary_inductive_and_pickle(tmp_path):
    X = _toy_frame(48, seed=1)
    y = pd.Series((X["num_a"] + 0.5 * X["num_b"] > 0).astype(int))
    X_tr, X_te = X.iloc[:36], X.iloc[36:]
    y_tr = y.iloc[:36]

    model = ThinkcatSmallModel(
        path=str(tmp_path),
        name="thinkcat_bin",
        problem_type="binary",
        hyperparameters={"n_estimators": 2, "use_kv_cache": False, "device": "cpu"},
    )
    model.fit(X=X_tr, y=y_tr, num_cpus=2, num_gpus=0)
    p_batch = model.predict_proba(X_te)
    p_single = model.predict_proba(X_te.iloc[[0]])
    assert p_batch.shape == (len(X_te),)
    assert np.isfinite(p_batch).all()
    assert np.allclose(p_batch[0], p_single[0], atol=1e-4)

    saved = model.save()
    reloaded = ThinkcatSmallModel.load(saved)
    assert np.allclose(reloaded.predict_proba(X_te), p_batch, atol=1e-4)


def test_thinkcat_small_regression_smoke(tmp_path):
    X = _toy_frame(48, seed=2)
    y = pd.Series(2.0 * X["num_a"] - X["num_b"] + 0.1)
    X_tr, X_te = X.iloc[:36], X.iloc[36:]
    y_tr = y.iloc[:36]

    model = ThinkcatSmallModel(
        path=str(tmp_path),
        name="thinkcat_reg",
        problem_type="regression",
        hyperparameters={"n_estimators": 2, "use_kv_cache": False, "device": "cpu"},
    )
    model.fit(X=X_tr, y=y_tr, num_cpus=2, num_gpus=0)
    preds = model.predict(X_te)
    assert preds.shape == (len(X_te),)
    assert np.isfinite(preds).all()
