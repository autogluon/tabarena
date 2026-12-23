"""The wrapper's ``time_limit`` handling (the library checks the budget; ``BoostICLModel._fit``), on the CPU.

Run: ``pytest packages/tabarena/src/tabarena/models/boosticl/tests``. About a minute on 8 threads.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("boosticl")

from autogluon.core.utils.exceptions import TimeLimitExceeded

from tabarena.models.boosticl.model import BoostICLModel


def _data(n: int, d: int, classes: int = 2, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, d)).astype(np.float32), columns=[f"f{i}" for i in range(d)])
    z = X.f0 + 0.5 * X.f1**2 - X.f2 + rng.normal(scale=0.5, size=n)
    y = pd.Series(np.digitize(z, np.quantile(z, np.linspace(0, 1, classes + 1)[1:-1])))
    return X, y


def _fit(tmp_path, X, y, time_limit, problem_type="binary", X_val=None, y_val=None):
    metric = "roc_auc" if problem_type == "binary" else "log_loss"
    m = BoostICLModel(path=str(tmp_path / "m"), name="t", problem_type=problem_type, eval_metric=metric)
    t0 = time.time()
    m.fit(X=X, y=y, X_val=X_val, y_val=y_val, time_limit=time_limit, num_gpus=0, num_cpus=8)
    return m, time.time() - t0


@pytest.mark.parametrize("time_limit", [None, 3600])
def test_budget_that_fits_runs_the_one_configuration(tmp_path, time_limit):
    X, y = _data(3000, 10)
    m, _ = _fit(tmp_path, X, y, time_limit)
    assert 1 <= m.model.rounds_ <= 768
    assert m.model.network_ is not None  # the head is on
    assert m.predict_proba(X).shape == (3000,)


@pytest.mark.parametrize("time_limit", [1e-6, 0.5])
def test_budget_below_estimate_raises(tmp_path, time_limit):
    X, y = _data(3000, 10)
    with pytest.raises(TimeLimitExceeded):
        _fit(tmp_path, X, y, time_limit)


def test_validation_rows_stop_the_rounds_and_set_the_refit(tmp_path):
    X, y = _data(3000, 10)
    Xv, yv = _data(600, 10, seed=1)
    m, _ = _fit(tmp_path, X, y, 3600, X_val=Xv, y_val=yv)
    assert m.model.holdout_rows_ == 0  # all training rows are fitted
    assert 1 <= m.model.rounds_ < 768
    assert m.params_trained["rounds_binary"] == round(m.model.rounds_)
    assert m.params_trained["early_stopping"] is False


def test_large_binary_keeps_the_head(tmp_path):
    X, y = _data(60_000, 20)
    m, _ = _fit(tmp_path, X, y, 3600)
    assert m.model.network_ is not None
    p = m.predict_proba(X.iloc[:1000])
    assert np.isfinite(p).all()
    assert ((p > 0) & (p < 1)).all()


def test_multiclass(tmp_path):
    X, y = _data(20_000, 10, classes=4)
    with pytest.raises(TimeLimitExceeded):
        _fit(tmp_path, X, y, 2.0, problem_type="multiclass")
    m, _ = _fit(tmp_path, X, y, 600, problem_type="multiclass")
    p = m.predict_proba(X.iloc[:100])
    assert p.shape == (100, 4)
    assert np.allclose(p.sum(1), 1)
