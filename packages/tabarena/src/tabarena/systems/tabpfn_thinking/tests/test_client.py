"""The TabPFN thinking wrapper against a fake client: the version, the thinking arguments and the time cap.

The upload, the retries and the metadata are ``_backends/prior_labs.py``'s, tested in ``_backends/tests``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

tabpfn_client = pytest.importorskip("tabpfn_client")

from autogluon.core.metrics import get_metric
from tabpfn_client.constants import ModelVersion

from tabarena.systems._backends.tests.fake_client import FakeEstimator
from tabarena.systems.tabpfn_thinking import system as thinking
from tabarena.systems.tabpfn_thinking.info import tabpfn_3_5_thinking_info, tabpfn_4_thinking_info
from tabarena.systems.tabpfn_thinking.system import TabPFNThinkingSystemModel


@pytest.fixture
def caps(fake_client, monkeypatch):
    """The API's time caps, as ``{(effort, model_path): seconds}``; empty means the server names none."""
    caps = {}
    monkeypatch.setattr(thinking, "_timeout_cap", lambda effort, path: caps.get((effort, path)))
    return caps


def _model(effort: str = "xhigh", time_limit: float = 3600, **validation_metadata):
    return TabPFNThinkingSystemModel(
        model_version="v4",
        effort=effort,
        problem_type="binary",
        eval_metric=get_metric("roc_auc", problem_type="binary"),
        fit_kwargs={"time_limit": time_limit},
        validation_metadata={"target_name": "label", **validation_metadata},
    )


def test_fit_pins_the_version_and_sends_the_thinking_inputs(caps, frames):
    X, y, X_test = frames
    model = _model(time_on="t")
    model.fit_custom(X, y, X_test, split_seed=5)

    (est,) = FakeEstimator.created
    assert est.kwargs == {
        "model_path": "v4_default",  # never the server's thinking default, which a deploy can change
        "thinking_effort": "xhigh",
        "thinking_timeout_s": 3600.0,
        "thinking_metric": "roc_auc",
        "random_state": 5,
        "time_col": "t",
    }
    meta = model.get_metadata()
    assert (meta["model_path"], meta["api_version"]) == ("v4_default", "0.0.0")
    assert meta["api_task_inputs"] == {k: v for k, v in est.kwargs.items() if k != "model_path"}


def test_the_time_limit_is_capped_at_the_api_maximum_for_the_effort(caps, frames):
    X, y, X_test = frames
    caps[("max", "v4_default")] = 57600.0
    _model("max", time_limit=8 * 3600).fit_custom(X, y, X_test, split_seed=0)
    caps[("xhigh", "v4_default")] = 14400.0
    _model("xhigh", time_limit=8 * 3600).fit_custom(X, y, X_test, split_seed=0)
    assert [e.kwargs["thinking_timeout_s"] for e in FakeEstimator.created] == [28800.0, 14400.0]


def test_the_cap_is_read_for_the_version_sent(monkeypatch):
    """``_timeout_cap`` looks up the version in ``model_path``, not the server's thinking default."""
    from tabpfn_client.client import ServiceClient

    def limits(xhigh):
        return SimpleNamespace(max_timeout_secs={"xhigh": xhigh})

    settings = SimpleNamespace(
        thinking_default_model_version=ModelVersion.V3_5,
        thinking_model_limits={ModelVersion.V3_5: limits(100.0), ModelVersion.V4: limits(200.0)},
        thinking_max_timeout_secs=999.0,
    )
    monkeypatch.setattr(ServiceClient, "get_settings", staticmethod(lambda: settings))
    assert thinking._timeout_cap("xhigh", "v4_default") == 200.0
    assert thinking._timeout_cap("max", "v4_default") == 999.0


@pytest.mark.parametrize(
    ("info", "version", "names"),
    [
        (tabpfn_3_5_thinking_info, "v3.5", ["TabPFN-3.5-Thinking_c1", "TabPFN-3.5-Thinking_c2"]),
        (tabpfn_4_thinking_info, "v4", ["TabPFN-4-Thinking_c1", "TabPFN-4-Thinking_c2"]),
    ],
)
def test_each_version_is_one_entry_at_two_efforts(info, version, names):
    """The config names stay those of the hosted results (``_c1`` xhigh, ``_c2`` max)."""
    generator = info.config_generator
    assert generator.manual_configs == [
        {"model_version": version, "effort": "xhigh"},
        {"model_version": version, "effort": "max"},
    ]
    assert [e.name for e in generator.generate_all_system_experiments(num_random_configs=0)] == names


def test_v3_5_pins_its_model_and_names_itself(caps, frames):
    X, y, X_test = frames
    model = TabPFNThinkingSystemModel(
        model_version="v3.5",
        problem_type="regression",
        eval_metric=get_metric("rmse", problem_type="regression"),
        fit_kwargs={"time_limit": 60},
        validation_metadata={"target_name": "label"},
    )
    model.fit_custom(X, pd.Series(np.arange(len(X), dtype=float), name="label"), X_test, split_seed=0)
    (est,) = FakeEstimator.created
    assert (est.kwargs["model_path"], est.kwargs["thinking_metric"]) == ("v3.5_default", "root_mean_squared_error")
    assert model.api_name == "TabPFN-3.5-Thinking"


def test_the_real_client_runs_v4_in_thinking_mode():
    """The pinned client takes v4 with thinking (0.11.1 refused it) and sends the thinking config."""
    from tabpfn_client.estimator import _build_thinking_config, _resolve_thinking_mode, _validate_fit_mode

    est = tabpfn_client.TabPFNClassifier.create_default_for_version(
        ModelVersion.V4, thinking_effort="xhigh", thinking_metric="roc_auc", random_state=0
    )
    assert est._get_tabpfn_config().model_path == "v4_default"
    assert _resolve_thinking_mode(est.thinking_mode, est.thinking_effort)
    _validate_fit_mode(est.fit_mode, thinking=True)
    X = pd.DataFrame({"a": [0.0, 1.0], "t": [0, 1]})
    config = _build_thinking_config(X, enabled=True, effort="xhigh", metric="roc_auc", time_col="t")
    assert (config.effort, config.metric, config.time_col) == ("xhigh", "roc_auc", "t")
