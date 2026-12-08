from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

lightpfn = pytest.importorskip("lightpfn", minversion="2.0.1")
import torch
from lightpfn import Config, LightPFN, save_model
from lightpfn.precision import shared_fp16_view

from tabarena.models.lightpfn_2.hpo import gen_lightpfn_2
from tabarena.models.lightpfn_2.model import LightPFN2Model, prefetch_weights


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """Use deterministic tiny weights through the estimators' checkpoint argument."""
    root = tmp_path_factory.mktemp("lightpfn2_weights")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        for task, head in (("classifier", "classification"), ("regressor", "quantiles")):
            config = Config(
                col_dim=16,
                col_heads=2,
                col_blocks=1,
                n_inducing=3,
                row_blocks=1,
                row_heads=2,
                n_cls=2,
                icl_blocks=2,
                icl_heads=2,
                decoder_heads=2,
                label_slots=10,
                n_thinking=2,
                n_freq=2,
                n_ecdf_freq=1,
                row_mode="summary",
                cat_adapter=True,
                head=head,
            )
            save_model(LightPFN(config).eval(), root / task)
    return root


def _data(problem_type, n_classes):
    rng = np.random.default_rng(16)
    X = pd.DataFrame(rng.normal(size=(48, 3)), columns=list("abc"))
    X["cat"] = pd.Categorical(["x", "y", "z"] * 16)
    X.loc[0, "a"] = np.nan
    y = rng.normal(size=len(X)) if problem_type == "regression" else np.arange(len(X)) % n_classes
    query = X.iloc[:5].copy()
    query["cat"] = pd.Categorical(["unseen", "x", None, "y", "z"])
    return X, pd.Series(y), query


def _fit(tmp_path, name, problem_type, n_classes, **hyperparameters):
    X, y, query = _data(problem_type, n_classes)
    model = LightPFN2Model(
        path=str(tmp_path / name), name=name, problem_type=problem_type, hyperparameters=hyperparameters
    )
    model.fit(X=X, y=y, num_gpus=0, num_cpus=2)
    return model, query


@pytest.mark.parametrize(("problem_type", "n_classes"), [("binary", 2), ("multiclass", 3), ("regression", 0)])
def test_contexts_share_weights_and_survive_save_load(tmp_path, weights, problem_type, n_classes):
    task = "regressor" if problem_type == "regression" else "classifier"
    hps = {"checkpoint": str(weights / task), "n_estimators": 2}
    threads = torch.get_num_threads()
    rng = torch.random.get_rng_state()
    cached, query = _fit(tmp_path, "refit", problem_type, n_classes, cache_context=True, **hps)
    fold, _ = _fit(tmp_path, "fold", problem_type, n_classes, cache_context=False, **hps)
    assert torch.equal(torch.random.get_rng_state(), rng)
    cached_engine = getattr(cached.model, "regressor_", cached.model)
    fold_engine = getattr(fold.model, "regressor_", fold.model)
    assert cached.model.model_ is fold.model.model_
    assert cached_engine.members_ and not fold_engine.members_
    assert cached.model._tabarena_context_inputs["_uncached_data"] is None
    assert isinstance(fold.model._tabarena_context_inputs["_uncached_data"][0], torch.Tensor)
    assert cached.get_device() == fold.get_device() == "cpu"

    expected = cached.predict_proba(query)
    assert np.isfinite(expected).all()
    assert expected.shape == ((len(query), n_classes) if problem_type == "multiclass" else (len(query),))
    for model in (cached, fold):
        np.testing.assert_allclose(model.predict_proba(query), expected, atol=1e-6)
        path = Path(model.save())
        assert (path / "model_tensors.pt").is_file()
        restored = LightPFN2Model.load(str(path))
        restored.set_device("cpu")
        np.testing.assert_allclose(restored.predict_proba(query), expected, atol=1e-6)
    assert fold_engine._uncached_data is None and not fold_engine.members_
    if problem_type == "multiclass":
        assert cached.model.multiclass == "decomp"
        assert cached.model.decomp_["X"] is cached.model.decomp_["y"] is None
        assert all(isinstance(tensor, torch.Tensor) for tensor in cached.model._tabarena_decomp_data)
    assert torch.get_num_threads() == threads


def test_class_hierarchies_share_weights_and_clear_derived_views(tmp_path, weights):
    hps = {"checkpoint": str(weights / "classifier"), "n_estimators": 1}
    cached, query = _fit(tmp_path, "hierarchy", "multiclass", 12, cache_context=True, **hps)
    fold, _ = _fit(tmp_path, "fold", "multiclass", 12, cache_context=False, **hps)
    assert cached.model.hier_["fitted"] and not fold.model.hier_["fitted"]
    assert not fold.model._hier_estimators()
    children = cached.model._hier_estimators()
    net = cached.model.net_
    assert children and all(child.net_ is net for child in children)
    half = shared_fp16_view(net)
    size = len(pickle.dumps(cached.__getstate__()))
    for child in children:
        child._fp16_source = net
        child._fp16_net = half
    assert len(pickle.dumps(cached.__getstate__())) == size
    assert all("_fp16_net" not in vars(child) and "_fp16_source" not in vars(child) for child in children)

    expected = cached.predict_proba(query)
    assert expected.shape == (len(query), 12) and np.isfinite(expected).all()
    np.testing.assert_allclose(expected.sum(axis=1), 1.0, atol=1e-6)
    for model in (cached, fold):
        restored = LightPFN2Model.load(model.save())
        restored.set_device("cpu")
        np.testing.assert_allclose(restored.predict_proba(query), expected, atol=1e-6)
        np.testing.assert_allclose(restored.predict_proba(query.iloc[[1]])[0], expected[1], atol=1e-6)


def test_class_columns_include_absent_fold_class(tmp_path, weights):
    X, _, query = _data("multiclass", 3)
    y = pd.Series(np.resize([0, 2, 3], len(X)))
    model = LightPFN2Model(
        path=str(tmp_path),
        name="missing_class",
        problem_type="multiclass",
        hyperparameters={"checkpoint": str(weights / "classifier"), "n_estimators": 1, "multiclass": "native"},
    )
    model.fit(X=X, y=y, num_classes=4, num_cpus=2, num_gpus=0)
    proba = model.predict_proba(query)
    assert proba.shape == (len(query), 4)
    np.testing.assert_array_equal(proba[:, 1], 0)
    np.testing.assert_allclose(proba[:, [0, 2, 3]], model.model.predict_proba(query), atol=1e-6)


def test_registry_and_refit_config(tmp_path):
    from tabarena.models import (
        LightPFN2Model as ExportedModel,
        get_model_registry,
    )
    from tabarena.website.website_format import get_model_family

    registry = get_model_registry()
    assert registry["LightPFN-2"].model_cls is ExportedModel is LightPFN2Model
    assert registry["LightPFN"].model_cls is not LightPFN2Model
    assert get_model_family("LIGHTPFN2") == get_model_family("LIGHTPFN")
    (config,) = gen_lightpfn_2.manual_configs
    fold = ExportedModel(path=str(tmp_path), name="fold", hyperparameters=config)
    refit = fold.convert_to_refit_full_template()
    assert fold.get_params()["hyperparameters"]["cache_context"] is False
    assert refit.get_params()["hyperparameters"]["cache_context"] is True


def test_prefetch_uses_both_pinned_subfolders(monkeypatch, tmp_path):
    def snapshot(repo_id, *, revision, allow_patterns):
        assert repo_id == "ueuegio/LightPFN"
        assert revision == "9bada8372358f06ff6db9a4e283f59c6928929ba"
        assert set(allow_patterns) == {
            "classifier/config.json",
            "classifier/model.safetensors",
            "regressor/config.json",
            "regressor/model.safetensors",
        }
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    assert prefetch_weights() == str(tmp_path)


@pytest.mark.network
@pytest.mark.parametrize(("problem_type", "n_classes"), [("multiclass", 3), ("regression", 0)])
def test_released_weights(tmp_path, monkeypatch, problem_type, n_classes):
    monkeypatch.setenv("LIGHTPFN_WEIGHTS_DIR", str(tmp_path / "unused"))
    model, query = _fit(tmp_path, "released", problem_type, n_classes, n_estimators=1)
    assert model.model.repo_id == "ueuegio/LightPFN"
    assert model.model.revision == "9bada8372358f06ff6db9a4e283f59c6928929ba"
    assert model.model.max_context == "auto" and model.model.max_features == 500
    assert np.isfinite(model.predict_proba(query)).all()


@pytest.mark.parametrize(
    ("problem_type", "num_gpus", "expected"),
    [("binary", 1, (True, False)), ("regression", 1, (False, True)), (None, None, (True, True)), ("binary", 0, None)],
)
def test_warmup_compiles_kernels_with_pinned_weights(monkeypatch, problem_type, num_gpus, expected):
    calls = []
    monkeypatch.setattr("tabarena.models.warmup.warmup_torch", lambda **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(lightpfn, "warmup", lambda device, **kwargs: calls.append((device, kwargs)))
    LightPFN2Model.warmup(problem_type=problem_type, num_gpus=num_gpus, hyperparameters={"n_estimators": 4})
    if expected is None:
        assert calls == []
        return
    ((device, kwargs),) = calls
    weights = {"repo_id": "ueuegio/LightPFN", "revision": "9bada8372358f06ff6db9a4e283f59c6928929ba"}
    assert device == "cuda"
    assert (kwargs["classification"], kwargs["regression"]) == expected
    assert kwargs["n_estimators"] == 4
    assert kwargs["classifier_kwargs"] == kwargs["regressor_kwargs"] == weights
