from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.models.tabldm_v2 import model as model_module
from tabarena.models.tabldm_v2.model import (
    CKPT_DIR_ENV,
    CLASSIFIER_CKPT_ENV,
    REGRESSOR_CKPT_ENV,
    TabLDMv2Model,
    _checkpoint_path,
)


def test_missing_checkpoint_fails_with_instruction(monkeypatch):
    monkeypatch.delenv(CLASSIFIER_CKPT_ENV, raising=False)
    monkeypatch.delenv(CKPT_DIR_ENV, raising=False)
    monkeypatch.setattr(model_module, "_HF_REPO", None)
    with pytest.raises(RuntimeError, match=CLASSIFIER_CKPT_ENV):
        _checkpoint_path(classification=True)


def test_env_checkpoint_must_exist(monkeypatch, tmp_path):
    monkeypatch.setenv(REGRESSOR_CKPT_ENV, str(tmp_path / "nope.ckpt"))
    with pytest.raises(FileNotFoundError):
        _checkpoint_path(classification=False)


def test_checkpoint_dir_picks_one_file_per_task(monkeypatch, tmp_path):
    (tmp_path / "clf_v2.ckpt").touch()
    (tmp_path / "reg_v2.ckpt").touch()
    monkeypatch.delenv(CLASSIFIER_CKPT_ENV, raising=False)
    monkeypatch.delenv(REGRESSOR_CKPT_ENV, raising=False)
    monkeypatch.setenv(CKPT_DIR_ENV, str(tmp_path))
    assert _checkpoint_path(classification=True).name == "clf_v2.ckpt"
    assert _checkpoint_path(classification=False).name == "reg_v2.ckpt"


def test_checkpoint_dir_rejects_ambiguity(monkeypatch, tmp_path):
    (tmp_path / "clf_v2_a.ckpt").touch()
    (tmp_path / "clf_v2_b.ckpt").touch()
    monkeypatch.delenv(CLASSIFIER_CKPT_ENV, raising=False)
    monkeypatch.setenv(CKPT_DIR_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="exactly one"):
        _checkpoint_path(classification=True)


def test_default_params_are_inductive():
    """The binary (conf_reuse) and default multiclass (prior matching) arms read the query rows."""
    model = TabLDMv2Model(path=".", name="m", problem_type="multiclass")
    model._set_default_params()
    assert model._get_model_params() == {
        "enhance": "multiclass",
        "enhance_options": {"multiclass": "multiview"},
    }


def _tiny_checkpoint(path, *, classification: bool) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tabldm.v2")
    from tabldm.v2._model.moe import build_model

    config = {
        "num_classes": 10 if classification else 0,
        "num_quantiles": 0 if classification else 999,
        "cell_channels": 16,
        "num_embedding_layers": 1,
        "num_embedding_heads": 2,
        "num_inducing_points": 8,
        "group_size": 3,
        "num_frequencies": 8,
        "num_readout_tokens": 4,
        "icl_channels": 64,
        "num_icl_layers": 2,
        "num_icl_heads": 4,
    }
    network = build_model(config, device="cpu")
    torch.save({"config": config, "state_dict": network.state_dict()}, path)


@pytest.mark.parametrize("problem_type", ["binary", "multiclass", "regression"])
def test_fit_predict_with_random_checkpoint(monkeypatch, tmp_path, problem_type):
    """Wiring only: a random-init network says nothing about accuracy."""
    classification = problem_type != "regression"
    ckpt = tmp_path / "tiny.ckpt"
    _tiny_checkpoint(ckpt, classification=classification)
    monkeypatch.setenv(CLASSIFIER_CKPT_ENV if classification else REGRESSOR_CKPT_ENV, str(ckpt))

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(80, 3), columns=list("abc"))
    X["cat"] = pd.Categorical(rng.choice(list("xyz"), 80))
    X.loc[2, "a"] = np.nan
    n_classes = {"binary": 2, "multiclass": 3, "regression": 0}[problem_type]
    y = pd.Series(rng.randint(0, n_classes, 80) if classification else rng.randn(80))

    model = TabLDMv2Model(
        path=str(tmp_path / "ag"),
        name="tabldm_v2",
        problem_type=problem_type,
        eval_metric="log_loss" if classification else "rmse",
        hyperparameters={"n_estimators": 1},
    )
    model.fit(X=X, y=y, num_gpus=0, num_cpus=1)
    pred = model.predict_proba(X.iloc[:10]) if classification else model.predict(X.iloc[:10])
    assert np.isfinite(np.asarray(pred)).all()
    assert len(pred) == 10
