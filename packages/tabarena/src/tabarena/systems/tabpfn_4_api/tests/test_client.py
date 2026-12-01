"""The TabPFN-4 (E2E) wrapper against a fake client: arguments, row blocks, retries and metadata (nothing is sent)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

tabpfn_client = pytest.importorskip("tabpfn_client")

from autogluon.core.metrics import get_metric
from tabpfn_client.constants import ModelVersion
from tabpfn_client.errors import RetryableServerError
from tabpfn_client.estimator import TabPFNModelSelection

from tabarena.systems.tabpfn_4_api import system as v4
from tabarena.systems.tabpfn_4_api.system import TabPFN4APISystemModel


class _FakeEstimator(TabPFNModelSelection):
    """Built through the client's own ``create_default_for_version``; records what the wrapper passes.

    ``failures`` holds the exceptions the next fits raise, in order.
    """

    created: list[_FakeEstimator] = []
    failures: list[BaseException] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model_path = kwargs.get("model_path")
        self.random_state = kwargs.get("random_state")
        self.fit_calls: list[tuple[pd.DataFrame, pd.Series]] = []
        self.predict_calls: list[pd.DataFrame] = []
        self._last_meta = {}
        _FakeEstimator.created.append(self)

    def fit(self, X, y):
        self.fit_calls.append((X.copy(), y.copy()))
        if _FakeEstimator.failures:
            raise _FakeEstimator.failures.pop(0)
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


def _limit(test_rows: int = 10**6) -> SimpleNamespace:
    return SimpleNamespace(test_set_max_rows=test_rows, predict_row_pairs_budget=10**12, test_set_max_cells=10**9)


@pytest.fixture
def fake_client(monkeypatch):
    _FakeEstimator.created, _FakeEstimator.failures = [], []
    tokens = []
    monkeypatch.setattr(tabpfn_client, "TabPFNClassifier", _FakeEstimator)
    monkeypatch.setattr(tabpfn_client, "TabPFNRegressor", _FakeEstimator)
    monkeypatch.setattr(tabpfn_client, "set_access_token", tokens.append)
    monkeypatch.setattr(v4.time, "sleep", lambda _s: None)
    monkeypatch.setattr(v4, "_model_limit", lambda _path: _limit())
    monkeypatch.setenv("TABPFN_TOKEN", "test-key")
    return tokens


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=40), "b": pd.Categorical(rng.choice(["x", "y"], size=40))})
    y = pd.Series(np.where(X["a"] > 0, "pos", "neg"), name="label")
    return X.iloc[:30], y.iloc[:30], X.iloc[30:]


def _model(problem_type: str = "binary", metric: str = "roc_auc", **validation_metadata):
    return TabPFN4APISystemModel(
        problem_type=problem_type,
        eval_metric=get_metric(metric, problem_type=problem_type),
        fit_kwargs={"time_limit": 60},
        validation_metadata={"target_name": "label", **validation_metadata},
    )


def test_fit_selects_v4_and_sends_the_task_inputs(fake_client, frames):
    X, y, X_test = frames
    X, X_test = X.assign(g=np.arange(len(X)) // 3, t=np.arange(len(X))), X_test.assign(g=0, t=0)
    model = _model(group_on="g", time_on="t", group_time_on="t")
    out = model.fit_custom(X, y.rename("y"), X_test, split_seed=3)

    assert out["probabilities"].shape == (len(X_test), 2)
    assert fake_client == ["test-key"]  # the key from the environment, never a cached token
    (est,) = _FakeEstimator.created
    # The group column and the category column's position; no time column, metric or time limit (refused for v4).
    assert est.kwargs == {
        "model_path": "v4_default",
        "random_state": 3,
        "ignore_pretraining_limits": True,
        "group_col": "g",
        "categorical_features_indices": [1],
    }
    ((fit_X, fit_y),), (pred_X,) = est.fit_calls, est.predict_calls
    assert {"g", "t"} <= set(fit_X.columns)  # the columns themselves stay in X
    assert "label" not in fit_X.columns
    assert "label" not in pred_X.columns
    assert (fit_y.name, list(fit_y)) == ("label", list(y))  # the target under its real name
    meta = model.get_metadata()
    assert (meta["model_path"], meta["api_model_id"]) == ("v4_default", "fit-1")
    assert meta["api_task_inputs"] == {k: v for k, v in est.kwargs.items() if k != "model_path"}
    assert meta["api_server_info"] == {"package_version": "0.0.0", "n_estimators": 8}
    assert (meta["api_fit_s"], meta["api_predict_s"]) == (0.0, 0.3)


def test_categorical_positions_leave_out_the_group_columns(fake_client, frames):
    X, y, X_test = frames
    _model(group_on=["b"]).fit_custom(X, y, X_test, split_seed=0)
    assert _FakeEstimator.created[0].kwargs["categorical_features_indices"] is None
    assert _FakeEstimator.created[0].kwargs["group_col"] == ["b"]

    _FakeEstimator.created = []
    _model().fit_custom(X.astype({"b": str}), y, X_test.astype({"b": str}), split_seed=0)
    assert (
        _FakeEstimator.created[0].kwargs["categorical_features_indices"],
        _FakeEstimator.created[0].kwargs["group_col"],
    ) == (None, None)


def test_the_real_client_sends_v4_without_thinking():
    """The arguments the wrapper passes, through the pinned client's own config builder and model checks."""
    from tabpfn_client.estimator import _validate_model_options

    inputs = {
        "random_state": 3,
        "ignore_pretraining_limits": True,
        "group_col": "g",
        "categorical_features_indices": [1],
    }
    for cls in (tabpfn_client.TabPFNClassifier, tabpfn_client.TabPFNRegressor):
        est = cls.create_default_for_version(ModelVersion.V4, **inputs)
        config = est._get_tabpfn_config()
        assert config.model_path == "v4_default"
        assert {k: getattr(config, k) for k in inputs} == inputs
        assert (config.n_estimators, config.softmax_temperature, config.fit_mode, config.presets) == (None,) * 4
        assert not est.thinking_mode
        assert est.thinking_effort is None
        _validate_model_options(config.model_path, thinking=False)


def test_the_real_client_refuses_time_columns_without_thinking():
    """The refusal the wrapper's docstring cites; when a client takes them, the wrapper can send them."""
    from tabpfn_client.estimator import _validate_group_columns

    X = pd.DataFrame({"g": [0, 1], "t": [0, 1]})
    _validate_group_columns(X, enabled=False, group_col="g", time_col=None, group_time_col=None)
    for refused in ({"time_col": "t", "group_time_col": None}, {"time_col": None, "group_time_col": "t"}):
        with pytest.raises(ValueError, match="only supported in thinking mode"):
            _validate_group_columns(X, enabled=False, group_col="g" if refused["group_time_col"] else None, **refused)


def test_regression_uses_the_regressor(fake_client, monkeypatch, frames):
    X, _, X_test = frames
    regressors = []

    class _Regressor(_FakeEstimator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            regressors.append(self)

    monkeypatch.setattr(tabpfn_client, "TabPFNRegressor", _Regressor)
    y = pd.Series(np.arange(len(X), dtype=float), name="label")
    out = _model("regression", "rmse").fit_custom(X, y, X_test, split_seed=0)

    assert len(regressors) == 1
    assert regressors[0].kwargs["model_path"] == "v4_default"
    assert out["probabilities"] is None
    assert len(out["predictions"]) == len(X_test)


def test_row_blocks_follow_the_v4_limits(monkeypatch):
    """``_model_limit`` returns the caps the server lists for v4, not the most permissive ones of any model."""
    from tabpfn_client.client import ServiceClient

    v35, v4_limit = _limit(test_rows=500), _limit(test_rows=7)
    settings = SimpleNamespace(
        default_model_version=ModelVersion.V3_5,
        max_model_limit=v35,
        model_limits={ModelVersion.V3_5: v35, ModelVersion.V4: v4_limit},
    )
    monkeypatch.setattr(ServiceClient, "get_settings", staticmethod(lambda: settings))
    assert v4._model_limit("v4_default") is v4_limit


def test_large_predictions_are_sent_in_row_blocks(fake_client, monkeypatch, frames):
    X, y, X_test = frames
    monkeypatch.setattr(v4, "_model_limit", lambda _path: _limit(test_rows=4))
    model = _model()
    out = model.fit_custom(X, y, X_test, split_seed=0)

    assert [len(block) for block in _FakeEstimator.created[0].predict_calls] == [4, 4, 2]
    assert out["probabilities"].shape == (len(X_test), 2)
    assert [c["rows"] for c in model.get_metadata()["api_calls"]] == [len(X), 4, 4, 2]


def test_transient_errors_are_retried_up_to_the_bound(fake_client, frames):
    X, y, X_test = frames
    _FakeEstimator.failures = [RetryableServerError("503"), RetryableServerError("503")]
    model = _model()
    model.fit_custom(X, y, X_test, split_seed=0)
    fit_call, _ = model.get_metadata()["api_calls"]
    assert (fit_call["attempts"], fit_call["failure"]) == (3, "RetryableServerError: 503")

    _FakeEstimator.created, _FakeEstimator.failures = [], [RetryableServerError("503")] * (v4._MAX_ATTEMPTS + 1)
    with pytest.raises(RuntimeError, match=f"fit failed after {v4._MAX_ATTEMPTS} attempts"):
        _model().fit_custom(X, y, X_test, split_seed=0)
    assert len(_FakeEstimator.created[0].fit_calls) == v4._MAX_ATTEMPTS


def test_other_errors_fail_at_once(fake_client, frames):
    X, y, X_test = frames
    _FakeEstimator.failures = [RuntimeError("HTTP 403: forbidden")]
    with pytest.raises(RuntimeError, match="HTTP 403"):
        _model().fit_custom(X, y, X_test, split_seed=0)
    assert len(_FakeEstimator.created[0].fit_calls) == 1


def test_missing_key_fails_before_any_request(fake_client, monkeypatch, frames):
    X, y, X_test = frames
    monkeypatch.delenv("TABPFN_TOKEN")
    with pytest.raises(RuntimeError, match="TABPFN_TOKEN"):
        _model().fit_custom(X, y, X_test, split_seed=0)
    assert _FakeEstimator.created == []
    assert fake_client == []


def test_rate_limits_and_server_errors_are_retried_too(fake_client, frames):
    """The client's sync paths raise a plain RuntimeError for HTTP 429 / 500, and a StreamedServerError mid-stream."""
    from tabpfn_client.errors import StreamedServerError

    X, y, X_test = frames
    _FakeEstimator.failures = [
        RuntimeError("Fail to call fit: [HTTP 429] Too many requests."),
        StreamedServerError("server failed", status_code=500),
    ]
    model = _model()
    model.fit_custom(X, y, X_test, split_seed=0)
    assert model.get_metadata()["api_calls"][0]["attempts"] == 3


def test_row_blocks_keep_whole_groups_and_the_row_order(fake_client, monkeypatch, frames):
    """With a group column a block never cuts a group, and the predictions come back in the rows' order."""
    X, y, X_test = frames
    X_test = X_test.assign(g=[0, 1, 0, 2, 1, 2, 2, 0, 1, 3])
    X = X.assign(g=np.arange(len(X)) % 4)
    monkeypatch.setattr(v4, "_model_limit", lambda _path: _limit(test_rows=4))
    model = _model(group_on="g")
    out = model.fit_custom(X, y, X_test, split_seed=0)

    calls = _FakeEstimator.created[0].predict_calls
    assert [len(c) for c in calls] == [3, 3, 4]  # groups of 3, 3, 3 and 1 packed into blocks of at most 4
    groups = [set(call["g"]) for call in calls]
    assert sum(len(g) for g in groups) == len(set().union(*groups))  # no group is split across calls
    assert out["probabilities"].shape == (len(X_test), 2)
