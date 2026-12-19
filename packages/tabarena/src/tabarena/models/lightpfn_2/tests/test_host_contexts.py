"""The fallback steps of LightPFN-2: the encoded contexts in host memory, then a capped context."""

from __future__ import annotations

import numpy as np
import pytest

lightpfn = pytest.importorskip("lightpfn", minversion="2.0.1")
import torch

from tabarena.models.lightpfn_2.model import HOST_CONTEXTS, LightPFN2Model, offload_contexts
from tabarena.models.lightpfn_2.tests.test_model import _fit, weights  # noqa: F401


def test_a_fit_keeps_its_contexts_where_the_library_leaves_them_and_the_steps_move_them_first():
    assert LightPFN2Model.fallbacks == (
        {HOST_CONTEXTS: True},
        {HOST_CONTEXTS: True, "max_context": 200_000},
    )
    model = LightPFN2Model(path="unused", name="defaults", problem_type="binary", hyperparameters={})
    model._set_default_params()
    assert model.params[HOST_CONTEXTS] is False


@pytest.mark.parametrize(("problem_type", "n_classes"), [("multiclass", 12), ("regression", 0)])
def test_host_contexts_reach_every_estimator_and_change_no_prediction(tmp_path, weights, problem_type, n_classes):  # noqa: F811
    task = "regressor" if problem_type == "regression" else "classifier"
    hps = {"checkpoint": str(weights / task), "n_estimators": 2, "cache_context": True}
    native, query = _fit(tmp_path, "native", problem_type, n_classes, **hps)
    hosted, _ = _fit(tmp_path, "hosted", problem_type, n_classes, **hps, **{HOST_CONTEXTS: True})

    engine = getattr(hosted.model, "regressor_", hosted.model)
    nodes = engine._hier_estimators() if hasattr(engine, "_hier_estimators") else []
    assert (len(nodes) > 0) == (problem_type == "multiclass"), "12 classes fit class hierarchies"
    assert offload_contexts(hosted.model) == len([e for e in [engine, *nodes] if e.members_])
    for estimator in [engine, *nodes]:
        assert all(member[-1].dec_k.device.type == "cpu" for member in estimator.members_)
        assert not getattr(estimator, "_host_memo", {})
    expected = native.predict_proba(query)
    np.testing.assert_allclose(hosted.predict_proba(query), expected, atol=1e-6)
    restored = LightPFN2Model.load(hosted.save())
    restored.set_device("cpu")
    np.testing.assert_allclose(restored.predict_proba(query), expected, atol=1e-6)


def test_shared_statistics_stay_shared_on_the_host():
    class Context:
        def __init__(self, stats):
            self.stats = stats
            self.dec_k = torch.zeros(1)

    class Estimator:
        def __init__(self):
            shared = torch.zeros(2)
            self.members_ = [("f", Context({"sorted": shared})), ("f", Context({"sorted": shared}))]
            self._host_memo = {"left": "over"}
            self.calls = []

        def _offload_contexts(self, keep, shared_ids=None):
            self.calls.append((keep, shared_ids))

    estimator = Estimator()
    assert offload_contexts(estimator) == 1
    ((keep, shared),) = estimator.calls
    assert keep == 0 and shared == {id(estimator.members_[0][1].stats["sorted"])}
    assert estimator._host_memo == {}
