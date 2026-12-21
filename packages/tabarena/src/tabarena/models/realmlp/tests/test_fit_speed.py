"""What decides the time of a RealMLP fit: the default batch grows with the rows and the learning rate with the
batch, and on the GPU pytabkit's Adam runs fused.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pytabkit")

from tabarena.models.realmlp.hpo import generate_single_config_realmlp
from tabarena.models.realmlp.model import RealMLPModel, fused_adam


@pytest.mark.parametrize(
    ("n_rows", "batch_size"),
    [(500, 256), (76_799, 256), (76_800, 512), (153_600, 1_024), (307_200, 2_048), (614_400, 4_096), (10**7, 4_096)],
)
def test_the_batch_doubles_for_as_long_as_an_epoch_keeps_150_steps(n_rows, batch_size):
    assert RealMLPModel._auto_batch_size(n_rows) == batch_size
    assert batch_size == 256 or n_rows // batch_size >= RealMLPModel.auto_batch_min_steps


def test_the_learning_rate_grows_with_the_batch_auto_picks():
    resolve = RealMLPModel._set_batch_size
    assert resolve(hyp={"batch_size": "auto"}, n_rows=1_000, default_lr=0.04) == {"batch_size": 256}
    assert resolve(hyp={"batch_size": "auto"}, n_rows=200_000, default_lr=0.04) == {"batch_size": 1_024, "lr": 0.16}
    # the rate a config names is the one that is scaled
    assert resolve(hyp={"batch_size": "auto", "lr": 0.1}, n_rows=200_000, default_lr=0.04)["lr"] == pytest.approx(0.4)


def test_a_config_that_names_a_batch_size_keeps_it_and_its_learning_rate():
    resolve = RealMLPModel._set_batch_size
    assert resolve(hyp={"batch_size": 256}, n_rows=10**6, default_lr=0.04) == {"batch_size": 256}
    assert resolve(hyp={"batch_size": 2_048, "lr": 0.1}, n_rows=1_000, default_lr=0.04) == {
        "batch_size": 2_048,
        "lr": 0.1,
    }


def _model(path, problem_type: str = "regression", **hyperparameters) -> RealMLPModel:
    return RealMLPModel(
        path=str(path), name="m", problem_type=problem_type, hyperparameters={"n_epochs": 1, **hyperparameters}
    )


def test_the_scaled_rate_starts_from_the_librarys_for_the_problem_type(tmp_path):
    assert _model(tmp_path)._library_lr("td") == 0.2
    assert _model(tmp_path, problem_type="binary")._library_lr("td") == 0.04
    assert _model(tmp_path)._library_lr("td_s") == 0.07


def test_a_default_fit_gets_the_auto_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(RealMLPModel, "auto_batch_min_steps", 1)  # 256 train rows: one doubling
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(640, 3)).astype("float32"), columns=["a", "b", "c"])
    y = pd.Series(X["a"] + X["b"])

    model = _model(tmp_path)
    model.fit(X=X.iloc[:512], y=y.iloc[:512], X_val=X.iloc[512:], y_val=y.iloc[512:], num_gpus=0)
    assert model.model.batch_size == 512
    assert model.model.lr == pytest.approx(0.2 * 2)

    named_batch = _model(tmp_path / "all", batch_size=256)
    named_batch.fit(X=X, y=y, num_gpus=0)
    assert named_batch.model.batch_size == 256
    assert named_batch.model.lr is None  # the library's own


def test_the_search_space_leaves_the_batch_to_the_default():
    rng = np.random.default_rng(0)
    configs = [generate_single_config_realmlp(rng) for _ in range(20)]
    assert all("batch_size" not in config for config in configs)


def test_the_host_memory_estimate_resolves_the_auto_batch():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1_000, 5)).astype("float32"), columns=list("abcde"))
    static = {"X": X, "problem_type": "regression", "num_classes": 1}
    default = RealMLPModel.estimate_memory_usage_static(**static, hyperparameters={})
    assert default == RealMLPModel.estimate_memory_usage_static(**static, hyperparameters={"batch_size": "auto"})
    assert default == RealMLPModel.estimate_memory_usage_static(**static, hyperparameters={"batch_size": 256})


def test_the_fused_block_builds_pytabkits_adam_fused_and_restores_it():
    import torch
    from pytabkit.models.optim import optimizers

    own = optimizers.optim
    with fused_adam(enabled=True):
        params = [torch.nn.Parameter(torch.zeros(3))]
        assert optimizers.optim.Adam(params).defaults["fused"] is True
        assert optimizers.optim.SGD is torch.optim.SGD
    assert optimizers.optim is own
    with fused_adam(enabled=False):
        assert optimizers.optim is own
