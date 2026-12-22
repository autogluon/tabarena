"""The wrapper's ``time_limit`` planning (``BoostICLModel._fit``), on the CPU.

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


def _fit(tmp_path, X, y, time_limit, problem_type="binary"):
    metric = "roc_auc" if problem_type == "binary" else "log_loss"
    m = BoostICLModel(path=str(tmp_path / "m"), name="t", problem_type=problem_type, eval_metric=metric)
    t0 = time.time()
    m.fit(X=X, y=y, time_limit=time_limit, num_gpus=0, num_cpus=8)
    return m, time.time() - t0


@pytest.mark.parametrize("time_limit", [None, 3600, 5])
def test_budget_that_fits_leaves_rounds_unchanged(tmp_path, time_limit):
    X, y = _data(3000, 10)
    m, _ = _fit(tmp_path, X, y, time_limit)
    assert m.model.rounds_binary == "auto"
    assert m.predict_proba(X).shape == (3000,)


@pytest.mark.parametrize("time_limit", [1e-6, 0.5])
def test_budget_below_estimate_raises(tmp_path, time_limit):
    X, y = _data(3000, 10)
    with pytest.raises(TimeLimitExceeded):
        _fit(tmp_path, X, y, time_limit)


def test_large_binary_cuts_rounds_within_budget(tmp_path):
    # Above 100,000 rows: 768 planned rounds, CPU estimate 0.5 + 768 * 0.03 = 23.5 s against 15 s.
    X, y = _data(150_000, 20)
    m, elapsed = _fit(tmp_path, X, y, 15)
    rounds = m.model.rounds_binary
    assert isinstance(rounds, int)
    assert 48 <= rounds < 768
    p = m.predict_proba(X.iloc[:1000])
    assert np.isfinite(p).all()
    assert ((p > 0) & (p < 1)).all()
    assert elapsed < 1.5 * 15


def test_multiclass_is_not_cut(tmp_path):
    X, y = _data(20_000, 10, classes=4)
    with pytest.raises(TimeLimitExceeded):
        _fit(tmp_path, X, y, 2.0, problem_type="multiclass")
    m, _ = _fit(tmp_path, X, y, 600, problem_type="multiclass")
    assert m.predict_proba(X.iloc[:100]).shape == (100, 4)
