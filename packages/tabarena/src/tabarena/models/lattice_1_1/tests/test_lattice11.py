from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize("model_name", ["Lattice11Model", "Lattice11TinyModel"])
@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_cache_and_reload_predictions(tmp_path, model_name, problem_type):
    """Fold and refit paths agree, and each survives AutoGluon serialization."""
    pytest.importorskip("lattice_v11.v1_1")
    import torch

    from tabarena.models.lattice_1_1 import model as lattice_model
    from tabarena.models.lattice_1_1.hpo import default_config

    model_cls = getattr(lattice_model, model_name)
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    x["cat"] = pd.Categorical(rng.choice(["a", "b", "c"], size=len(x)))
    query = x.iloc[60:].copy()
    train = x.iloc[:60].copy()
    target = pd.Series((train.a > 0).astype(int) if problem_type == "binary" else train.a + train.b)
    predictions = {}
    for cache in (False, True):
        model = model_cls(
            path=str(tmp_path / str(cache)),
            name="model",
            problem_type=problem_type,
            hyperparameters=default_config()["ag.refit_hyperparameters"] if cache else {"kv_cache": False},
        )
        rng_state = torch.get_rng_state()
        model.fit(X=train, y=target, num_cpus=2, num_gpus=0)
        assert torch.equal(torch.get_rng_state(), rng_state)
        assert model.model.model_size == ("tiny" if model_name == "Lattice11TinyModel" else "small")
        members = 4 if model_name == "Lattice11TinyModel" else 8
        assert model.model.n_estimators == members
        assert model.model.ensemble_.indices.size(0) == members
        before = model.predict_proba(query)
        np.testing.assert_allclose(model.predict_proba(query.iloc[:1]), before[:1], rtol=1e-5, atol=1e-5)
        if problem_type == "regression":
            # Lattice 1.1.0 computes the point prediction from the aggregated quantile grid.
            grid = model.model.predict(model.preprocess(query), output_type="raw_quantiles")
            np.testing.assert_allclose(before, grid.mean(axis=1), rtol=1e-5, atol=1e-5)
        model.save()
        restored = model_cls.load(path=model.path)
        np.testing.assert_allclose(restored.predict_proba(query), before, rtol=1e-5, atol=1e-5)
        if cache:
            assert restored.model.kv_cache_device == "cpu"
            assert restored.model.cache_.device.type == "cpu"
        predictions[cache] = before
    np.testing.assert_allclose(predictions[True], predictions[False], rtol=1e-4, atol=1e-4)


def test_shared_network_keeps_each_ensemble_seed(tmp_path):
    pytest.importorskip("lattice_v11.v1_1")
    from tabarena.models.lattice_1_1.model import Lattice11TinyModel

    x = pd.DataFrame(np.random.default_rng(42).normal(size=(60, 4)))
    y = pd.Series(np.arange(len(x)) % 3)
    network = None
    for seed in (0, 7):
        model = Lattice11TinyModel(
            path=str(tmp_path / str(seed)),
            name="model",
            problem_type="multiclass",
            hyperparameters={"random_state": seed},
        )
        model.fit(X=x, y=y, num_cpus=2, num_gpus=0)
        if network is None:
            network = model.model.model_
        else:
            assert model.model.model_ is network
        assert model.model.ensemble_.seed == seed
