"""What every Prior Labs system shares (``prior_labs.py``): the key, the upload, the retries and the metadata.

Run through a minimal subclass against the fake client of ``fake_client.py``, so nothing is sent.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

tabpfn_client = pytest.importorskip("tabpfn_client")

from autogluon.core.metrics import get_metric
from tabpfn_client.errors import RetryableServerError, StreamedServerError

from tabarena.systems._backends import prior_labs
from tabarena.systems._backends.prior_labs import PriorLabsAPISystemModel
from tabarena.systems._backends.tests.fake_client import FakeEstimator


class _System(PriorLabsAPISystemModel):
    api_name: ClassVar[str] = "Test-System"

    def _make_estimator(self, estimator_cls, X, *, eval_metric, validation_metadata, time_limit, random_state):
        self._task_inputs = {"random_state": random_state}
        return estimator_cls.create_default_for_version("v4", **self._task_inputs)


def _model(problem_type: str = "binary", metric: str = "roc_auc"):
    return _System(
        problem_type=problem_type,
        eval_metric=get_metric(metric, problem_type=problem_type),
        fit_kwargs={"time_limit": 60},
        validation_metadata={"target_name": "label"},
    )


def test_fit_uploads_the_training_rows_and_predicts_the_test_rows(fake_client, frames):
    X, y, X_test = frames
    model = _model()
    out = model.fit_custom(X, y.rename("y"), X_test, split_seed=3)

    assert out["probabilities"].shape == (len(X_test), 2)
    assert fake_client == ["test-key"]  # the key from the environment, never a cached token
    (est,) = FakeEstimator.created
    ((fit_X, fit_y),), (pred_X,) = est.fit_calls, est.predict_calls
    assert "label" not in fit_X.columns
    assert "label" not in pred_X.columns
    assert (fit_y.name, list(fit_y)) == ("label", list(y))  # the target under its real name
    meta = model.get_metadata()
    assert (meta["model_path"], meta["api_model_id"], meta["api_task_inputs"]) == (
        "v4_default",
        "fit-1",
        {"random_state": 3},
    )
    assert meta["api_server_info"] == {"package_version": "0.0.0", "n_estimators": 8}
    assert meta["api_version"] == "0.0.0"
    assert (meta["api_fit_s"], meta["api_predict_s"]) == (0.0, 0.3)


def test_regression_uses_the_regressor(fake_client, monkeypatch, frames):
    X, _, X_test = frames
    regressors = []

    class _Regressor(FakeEstimator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            regressors.append(self)

    monkeypatch.setattr(tabpfn_client, "TabPFNRegressor", _Regressor)
    y = pd.Series(np.arange(len(X), dtype=float), name="label")
    out = _model("regression", "rmse").fit_custom(X, y, X_test, split_seed=0)

    assert len(regressors) == 1
    assert out["probabilities"] is None
    assert len(out["predictions"]) == len(X_test)


def test_object_integer_labels_are_converted(fake_client, frames):
    """The client takes no ``object`` labels other than strings, so integers held as objects become integers."""
    X, y, X_test = frames
    labels = pd.Series((y == "pos").astype(int).astype(object), name="label")
    _model().fit_custom(X, labels, X_test, split_seed=0)
    ((_, fit_y),) = FakeEstimator.created[0].fit_calls
    assert fit_y.dtype == np.int64


def test_a_large_prediction_is_one_client_call(fake_client, frames):
    """Splitting a test set over the API's per-request limits is the client's (tabpfn-client 0.11.2 and later)."""
    X, y, X_test = frames
    model = _model()
    model.fit_custom(X, y, X_test, split_seed=0)
    assert [len(c) for c in FakeEstimator.created[0].predict_calls] == [len(X_test)]
    assert [c["rows"] for c in model.get_metadata()["api_calls"]] == [len(X), len(X_test)]


def test_the_real_client_splits_large_test_sets_by_whole_groups():
    """The pinned client's split: no group is cut, every row is sent once."""
    from tabpfn_client.estimator import _test_set_chunks

    X = pd.DataFrame({"g": [0, 1, 0, 2, 1, 2, 2, 0, 1, 3]})
    chunks = _test_set_chunks(X, 4, "g", split=True)
    groups = [set(X["g"].iloc[c]) for c in chunks]
    assert sum(len(g) for g in groups) == X["g"].nunique()
    assert sorted(np.concatenate(chunks)) == list(range(len(X)))
    assert _test_set_chunks(X, len(X), "g", split=True) is None


def test_transient_errors_are_retried_up_to_the_bound(fake_client, frames):
    X, y, X_test = frames
    FakeEstimator.failures = [RetryableServerError("503"), RetryableServerError("503")]
    model = _model()
    model.fit_custom(X, y, X_test, split_seed=0)
    fit_call, _ = model.get_metadata()["api_calls"]
    assert (fit_call["attempts"], fit_call["failure"]) == (3, "RetryableServerError: 503")

    attempts = prior_labs._MAX_ATTEMPTS
    FakeEstimator.created, FakeEstimator.failures = [], [RetryableServerError("503")] * (attempts + 1)
    with pytest.raises(RuntimeError, match=f"Test-System fit failed after {attempts} attempts"):
        _model().fit_custom(X, y, X_test, split_seed=0)
    assert len(FakeEstimator.created[0].fit_calls) == attempts


def test_rate_limits_and_server_errors_are_retried_too(fake_client, frames):
    """The client's sync paths raise a plain RuntimeError for HTTP 429 / 500, and a StreamedServerError mid-stream."""
    X, y, X_test = frames
    FakeEstimator.failures = [
        RuntimeError("Fail to call fit: [HTTP 429] Too many requests."),
        StreamedServerError("server failed", status_code=500),
    ]
    model = _model()
    model.fit_custom(X, y, X_test, split_seed=0)
    assert model.get_metadata()["api_calls"][0]["attempts"] == 3


def test_other_errors_fail_at_once(fake_client, frames):
    X, y, X_test = frames
    FakeEstimator.failures = [RuntimeError("HTTP 403: forbidden")]
    with pytest.raises(RuntimeError, match="HTTP 403"):
        _model().fit_custom(X, y, X_test, split_seed=0)
    assert len(FakeEstimator.created[0].fit_calls) == 1


def test_missing_key_fails_before_any_request(fake_client, monkeypatch, frames):
    X, y, X_test = frames
    monkeypatch.delenv("TABPFN_TOKEN")
    with pytest.raises(RuntimeError, match="Test-System needs its API key in the TABPFN_TOKEN"):
        _model().fit_custom(X, y, X_test, split_seed=0)
    assert FakeEstimator.created == []
    assert fake_client == []
