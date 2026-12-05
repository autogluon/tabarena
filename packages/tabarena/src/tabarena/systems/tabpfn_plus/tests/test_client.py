"""The TabPFN-Plus wrapper against a fake client: the version and the task inputs it sends (nothing is sent).

The upload, the retries and the metadata are ``_backends/prior_labs.py``'s, tested in ``_backends/tests``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

tabpfn_client = pytest.importorskip("tabpfn_client")

from autogluon.core.metrics import get_metric
from tabpfn_client.constants import ModelVersion

from tabarena.systems._backends.tests.fake_client import FakeEstimator
from tabarena.systems.tabpfn_plus.system import TabPFNPlusSystemModel


def _model(problem_type: str = "binary", metric: str = "roc_auc", **validation_metadata):
    return TabPFNPlusSystemModel(
        model_version="v4",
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
    (est,) = FakeEstimator.created
    # The group column and the category column's position; no time column, metric or time limit (refused for v4).
    assert est.kwargs == {
        "model_path": "v4_default",
        "random_state": 3,
        "ignore_pretraining_limits": True,
        "group_col": "g",
        "categorical_features_indices": [1],
    }
    ((fit_X, _),) = est.fit_calls
    assert {"g", "t"} <= set(fit_X.columns)  # the columns themselves stay in X
    assert model.get_metadata()["api_task_inputs"] == {k: v for k, v in est.kwargs.items() if k != "model_path"}
    assert model.api_name == "TabPFN-4-Plus"


def test_categorical_positions_leave_out_the_group_columns(fake_client, frames):
    X, y, X_test = frames
    _model(group_on=["b"]).fit_custom(X, y, X_test, split_seed=0)
    assert FakeEstimator.created[0].kwargs["categorical_features_indices"] is None
    assert FakeEstimator.created[0].kwargs["group_col"] == ["b"]

    FakeEstimator.created = []
    _model().fit_custom(X.astype({"b": str}), y, X_test.astype({"b": str}), split_seed=0)
    assert (
        FakeEstimator.created[0].kwargs["categorical_features_indices"],
        FakeEstimator.created[0].kwargs["group_col"],
    ) == (None, None)


def test_the_real_client_sends_v4_without_thinking():
    """The arguments the wrapper passes, through the pinned client's own config builder and model checks."""
    from tabpfn_client.estimator import _validate_fit_mode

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
        _validate_fit_mode(config.fit_mode, thinking=False)


def test_the_real_client_refuses_time_columns_without_thinking():
    """The refusal the wrapper's docstring cites; when a client takes them, the wrapper can send them."""
    from tabpfn_client.estimator import _validate_group_columns

    X = pd.DataFrame({"g": [0, 1], "t": [0, 1]})
    _validate_group_columns(X, enabled=False, group_col="g", time_col=None, group_time_col=None)
    for refused in ({"time_col": "t", "group_time_col": None}, {"time_col": None, "group_time_col": "t"}):
        with pytest.raises(ValueError, match="only supported in thinking mode"):
            _validate_group_columns(X, enabled=False, group_col="g" if refused["group_time_col"] else None, **refused)


def test_the_registry_entry_runs_v4():
    from tabarena.systems.tabpfn_plus.info import tabpfn_4_plus_info

    generator = tabpfn_4_plus_info.config_generator
    assert generator.manual_configs == [{"model_version": "v4"}]
    assert [e.name for e in generator.generate_all_system_experiments(num_random_configs=0)] == ["TabPFN-4-Plus_c1"]
