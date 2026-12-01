"""A fake tabpfn-client for the tests of the Prior Labs systems: nothing is sent, every call is recorded.

The system test folders load the fixtures through their ``conftest.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

tabpfn_client = pytest.importorskip("tabpfn_client")

from tabpfn_client.estimator import TabPFNModelSelection

from tabarena.systems._backends import prior_labs


class FakeEstimator(TabPFNModelSelection):
    """Built through the client's own ``create_default_for_version``; records what the wrapper passes.

    ``created`` holds every estimator built since the fixture started, ``failures`` the exceptions the next fits
    raise, in order.
    """

    created: list[FakeEstimator] = []
    failures: list[BaseException] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model_path = kwargs.get("model_path")
        self.fit_calls: list[tuple[pd.DataFrame, pd.Series]] = []
        self.predict_calls: list[pd.DataFrame] = []
        self._last_meta = {}
        FakeEstimator.created.append(self)

    def fit(self, X, y):
        self.fit_calls.append((X.copy(), y.copy()))
        if FakeEstimator.failures:
            raise FakeEstimator.failures.pop(0)
        self.classes_ = np.array(sorted(pd.unique(y)))
        self.model_id_ = "fit-1"
        self.fit_timings_ = {"elapsed_s": 2.0, "queue_wait_s": 0.5, "train_set_transform_s": 0.4, "fit_s": 0.0}
        return self

    def _predicted(self, X):
        self.predict_calls.append(X.copy())
        self._last_meta = {"package_version": "0.0.0", "n_estimators": 8}

    def predict_proba(self, X):
        self._predicted(X)
        return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))

    def predict(self, X):
        self._predicted(X)
        return np.zeros(len(X))

    def get_timings(self):
        return {
            "fit": getattr(self, "fit_timings_", None),
            "predict": {"predict_s": 0.3} if self.predict_calls else None,
        }


@pytest.fixture
def fake_client(monkeypatch) -> list[str]:
    """The fake estimators in place of the client's, no pauses between retries, and a key; returns the keys set."""
    FakeEstimator.created, FakeEstimator.failures = [], []
    tokens: list[str] = []
    monkeypatch.setattr(tabpfn_client, "TabPFNClassifier", FakeEstimator)
    monkeypatch.setattr(tabpfn_client, "TabPFNRegressor", FakeEstimator)
    monkeypatch.setattr(tabpfn_client, "set_access_token", tokens.append)
    monkeypatch.setattr(prior_labs.time, "sleep", lambda _s: None)
    monkeypatch.setenv("TABPFN_TOKEN", "test-key")
    return tokens


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Training features and target and test features: a numeric, a category and an integer (time) column."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"a": rng.normal(size=40), "b": pd.Categorical(rng.choice(["x", "y"], size=40)), "t": np.arange(40)},
    )
    y = pd.Series(np.where(X["a"] > 0, "pos", "neg"), name="label")
    return X.iloc[:30], y.iloc[:30], X.iloc[30:]
