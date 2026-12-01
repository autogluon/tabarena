from __future__ import annotations

import numpy as np
import pandas as pd

from tabarena.systems import discover_systems
from tabarena.systems.zitra_tab import (
    ZitraTabSystemModel,
    gen_zitra_tab,
    zitra_tab_info,
    zitra_tab_method_metadata,
)


def test_zitra_tab_system_registered_and_metadata_valid():
    registry = discover_systems()
    assert "Zitra-Tab-3.5" in registry
    info = registry["Zitra-Tab-3.5"]
    assert info is zitra_tab_info
    assert info.system_cls is ZitraTabSystemModel
    assert info.config_generator is gen_zitra_tab
    assert zitra_tab_method_metadata.is_system is True
    assert zitra_tab_method_metadata.commercial_use is True
    assert zitra_tab_method_metadata.fits_at_predict is True
    assert info.prefetch_weights is not None
    assert any(spec.startswith("zitra-tab @") for spec in info.pip_extra)


def test_zitra_tab_system_fit_predict_smoke(monkeypatch):
    """Verify ExternalSystemModel contract, group/time extraction, and cleanup without loading GPU weights."""
    import sys
    import types

    calls: list[dict] = []

    class _FakeZitraTab:
        def __init__(self, task: str, **kwargs):
            self.task = task
            self.kwargs = kwargs
            self.last_point_pred = None
            self.failed_experts: list[str] = []

        @classmethod
        def from_pretrained(cls, repo_id, *, task="regression", **kwargs):
            calls.append({"repo_id": repo_id, "task": task, **kwargs})
            return cls(task=task, **kwargs)

        def fit(self, X, y, *, groups=None, timestamps=None):
            self.groups = groups
            self.timestamps = timestamps
            self.n_classes = len(np.unique(y)) if self.task == "classification" else 0
            return self

        def predict_proba(self, X):
            return np.full((len(X), self.n_classes), 1.0 / self.n_classes, dtype=np.float64)

        def predict_quantiles(self, X):
            self.last_point_pred = np.zeros(len(X), dtype=np.float64)
            return np.zeros((len(X), 109), dtype=np.float64)

    fake_mod = types.ModuleType("zitra_tab")
    fake_mod.ZitraTab = _FakeZitraTab
    fake_mod.TAIL_DENSE_Q_GRID = np.linspace(0.01, 0.99, 109)
    fake_mod.quantile_expected_value = lambda q, g: np.zeros(len(q), dtype=np.float64)
    monkeypatch.setitem(sys.modules, "zitra_tab", fake_mod)

    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "grp": ["g0", "g0", "g1", "g1"]})
    y = pd.Series(["no", "yes", "no", "yes"])
    meta = types.SimpleNamespace(group_on="grp", time_on=None)

    model = ZitraTabSystemModel(problem_type="binary", eval_metric="roc_auc", device="cpu")
    model._fit_system(
        X,
        y,
        target_name="target",
        problem_type="binary",
        eval_metric="roc_auc",
        validation_metadata=meta,
        num_cpus=2,
        num_gpus=0,
        memory_limit=8.0,
        time_limit=120.0,
        random_state=7,
    )
    proba = model._predict_proba(X)
    assert list(proba.columns) == ["no", "yes"]
    assert proba.shape == (4, 2)
    assert calls[-1]["local_files_only"] is True
    assert calls[-1]["seed"] == 7

    # Repeated call on identical X object reuses cached predictions; new object recomputes cleanly.
    n_before = len(calls)
    _ = model._predict(X)
    assert len(calls) == n_before
    _ = model._predict(X.copy())
    assert len(calls) == n_before + 1

    model.cleanup()
    assert model._x_tr is None and model._last_x_ref is None
