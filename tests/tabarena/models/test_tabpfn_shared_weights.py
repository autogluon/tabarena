"""The TabPFN wrappers share a network only between fits with the same inference settings.

tabpfn resolves the inference settings in the call that builds the network, and a fit that shares takes over
everything this call set on the estimator. The checkpoint is replaced by a stand-in, so nothing is downloaded.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from tabarena.models import _weights as registry
from tabarena.models.tabpfn_3.model import TabPFN3Model
from tabarena.models.tabpfn_3_5.model import TabPFN35FastModel, TabPFN35Model
from tabarena.models.tabpfnv2_5.model import RealTabPFNv25Model, TabPFNv26Model

pytest.importorskip("tabpfn")

MODELS = [RealTabPFNv25Model, TabPFNv26Model, TabPFN3Model, TabPFN35Model, TabPFN35FastModel]
X = pd.DataFrame({"a": np.arange(8.0), "b": np.arange(8.0)[::-1]})
Y = pd.Series([0, 1] * 4)


@pytest.fixture
def builds(monkeypatch):
    """The build step of tabpfn on a stand-in checkpoint; the list holds the networks it loaded."""
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor, base
    from tabpfn.inference_config import InferenceConfig

    loaded = []

    def load(*, which, **kwargs):
        loaded.append(torch.nn.Linear(2, 2))
        task_type = "multiclass" if which == "classifier" else "regression"
        return [loaded[-1]], [None], None, InferenceConfig.get_default(task_type=task_type, model_version="v2")

    def fit(self, X, y):
        self._initialize_model_variables()
        return self

    monkeypatch.setattr(base, "initialize_tabpfn_model", load)
    for estimator in (TabPFNClassifier, TabPFNRegressor):
        monkeypatch.setattr(estimator, "fit", fit)
    registry.release()
    yield loaded
    registry.release()


def _fit(model_cls, tmp_path, problem_type, inference_config=None, **hyperparameters):
    from autogluon.core.models.abstract import shared_weights

    if model_cls in (RealTabPFNv25Model, TabPFNv26Model):
        hyperparameters |= {f"inference_config/{k}": v for k, v in (inference_config or {}).items()}
        hyperparameters["zip_model_path"] = [str(tmp_path / "clf.ckpt"), str(tmp_path / "reg.ckpt")]
    else:
        hyperparameters |= {"inference_config": inference_config} if inference_config else {}
        hyperparameters["checkpoint_per_problem_type"] = {problem_type: str(tmp_path / "model.ckpt")}
    model = model_cls(path=str(tmp_path), name="m", problem_type=problem_type, hyperparameters=hyperparameters)
    model.initialize(X=X, y=Y)
    shared_weights.fit(model, lambda: model._fit(X=X, y=Y, num_gpus=0), device="cpu")
    return model.model


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
@pytest.mark.parametrize("model_cls", MODELS)
def test_a_second_configuration_keeps_its_own_inference_settings(builds, tmp_path, model_cls, problem_type):
    settings = [{"FINGERPRINT_FEATURE": True}, {"FINGERPRINT_FEATURE": False}]
    fitted = [_fit(model_cls, tmp_path, problem_type, inference_config=s) for s in settings]
    assert [e.inference_config_.FINGERPRINT_FEATURE for e in fitted] == [True, False]
    assert len(builds) == 2


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
@pytest.mark.parametrize("model_cls", MODELS)
def test_equal_settings_share_one_network(builds, tmp_path, model_cls, problem_type):
    """The ensemble size may differ: the warm-up fits one estimator and has to warm the network of the timed fit."""
    fitted = [_fit(model_cls, tmp_path, problem_type, softmax_temperature=0.7, n_estimators=n) for n in (1, 4)]
    assert len(builds) == 1
    assert fitted[0].models_[0] is fitted[1].models_[0]


@pytest.mark.parametrize("name", ["TabPFNClassifier", "TabPFNRegressor"])
@pytest.mark.parametrize("model_cls", MODELS)
def test_every_argument_the_build_reads_is_declared(builds, model_cls, name):
    """An argument that a later tabpfn reads in its build has to join the declaration."""
    import tabpfn

    read = set()

    class Recording(getattr(tabpfn, name)):
        def __getattribute__(self, attribute):
            read.add(attribute)
            return super().__getattribute__(attribute)

    estimator = Recording(model_path="model.ckpt", device="cpu")
    arguments = set(estimator.get_params(deep=False))
    read.clear()
    # Unwrapped: with sharing installed by an earlier fit, AutoGluon's wrapper reads every argument itself.
    inspect.unwrap(type(estimator)._initialize_model_variables)(estimator)
    spec = model_cls.shared_weights
    # The device is part of every key; `_mutates_network` covers `fit_mode`.
    elsewhere = {"device", "fit_mode", "n_estimators"}
    assert "model_path" in read
    assert (read & arguments) - elsewhere <= {*spec.key, *(r for r in spec.disabled_by if isinstance(r, str))}
