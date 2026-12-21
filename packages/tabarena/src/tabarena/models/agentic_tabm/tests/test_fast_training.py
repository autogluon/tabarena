"""The engine's faster training: its optimizers make the package's updates, and the shared batches of the train
modules run with every stage the search space draws.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("bin.tabm")

import torch


def _net() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))


def _train(model: torch.nn.Module, optimizer: torch.optim.Optimizer, steps: int = 20) -> list[torch.Tensor]:
    rng = torch.Generator().manual_seed(1)
    for _ in range(steps):
        x = torch.randn(32, 6, generator=rng)
        optimizer.zero_grad()
        model(x).pow(2).mean().backward()
        optimizer.step()
    return [p.detach().clone() for p in model.parameters()]


@pytest.mark.parametrize("index", [0, 1])
def test_the_engines_optimizer_makes_the_packages_updates(index):
    from bin.tabm.hparams import resolve

    from tabarena.models.agentic_tabm._internal.engine import OPTIMIZERS

    params = {"lr": 3e-3, "weight_decay": 1e-2}
    package, engine = _net(), _net()
    expected = _train(package, resolve("optimizer_idx", index, "regression")(package, params))
    found = _train(engine, OPTIMIZERS[index](engine, params))
    for a, b in zip(expected, found, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_shared_batches_draw_one_index_for_all_heads_and_restore_the_modules():
    from bin.tabm.modules.train import sam, train

    from tabarena.models.agentic_tabm._internal.engine import shared_training_batches

    own = train._iter_batches, train._batch_tensors, sam._iter_batches
    with shared_training_batches(k=4):
        (batch,) = train._iter_batches(10, 4, 16, torch.device("cpu"))
        assert batch.shape == (10,)
        tensors = type(
            "T", (), {"x_num": {"train": torch.randn(10, 3)}, "x_cat": None, "y": {"train": torch.arange(10.0)}}
        )
        x_num, x_cat, y = train._batch_tensors(tensors, batch)
        assert x_num.shape == (10, 3)
        assert x_cat is None
        assert y.shape == (10, 4)
        assert torch.equal(y[:, 0], y[:, 3])
        assert sam._iter_batches is train._iter_batches
    assert (train._iter_batches, train._batch_tensors, sam._iter_batches) == own


#: Every stage index of the search space that touches the training batches, each once with the reference TabM.
STAGES = [("train_idx", i) for i in range(9)] + [("model_idx", i) for i in range(15)]
STAGES += [("num_embedding_idx", i) for i in range(9)] + [("cat_embedding_idx", i) for i in range(5)]


@pytest.mark.parametrize(("key", "index"), STAGES)
def test_every_stage_trains_on_shared_batches(tmp_path, key, index):
    from tabarena.models.agentic_tabm.model import AgenticTabMModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)).astype("float32"), columns=list("abcd"))
    X["e"] = pd.Categorical(rng.choice(["x", "y", "z"], size=300))
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))
    hyperparameters = {"share_training_batches": True, "max_epochs": 2, "k": 4, "d_block": 32, key: index}
    model = AgenticTabMModel(path=str(tmp_path), name="m", problem_type="binary", hyperparameters=hyperparameters)
    model.fit(X=X.iloc[:200], y=y.iloc[:200], X_val=X.iloc[200:], y_val=y.iloc[200:], num_gpus=0, num_cpus=2)
    assert model.model.share_training_batches
    assert np.isfinite(model.predict_proba(X.iloc[200:])).all()


@pytest.mark.parametrize(
    ("problem_type", "hyperparameters"),
    [
        ("binary", {}),
        ("binary", {"inference_idx_clf": 2}),
        ("regression", {"inference_idx_reg": 4}),
        ("regression", {"inference_idx_reg": 6}),
    ],
)
def test_the_out_of_fold_prediction_from_the_fit_equals_a_new_one(tmp_path, problem_type, hyperparameters):
    import pickle

    from tabarena.models.agentic_tabm.model import AgenticTabMModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)).astype("float32"), columns=list("abcd"))
    X.iloc[::7, 0] = np.nan
    X["e"] = pd.Categorical(rng.choice(["x", "y", "z"], size=300))
    signal = X["b"] + X["c"]
    y = pd.Series((signal > 0).astype(int) if problem_type == "binary" else signal)
    hp = {"max_epochs": 2, "k": 4, "d_block": 32, **hyperparameters}
    model = AgenticTabMModel(path=str(tmp_path), name="m", problem_type=problem_type, hyperparameters=hp)
    model.fit(X=X.iloc[:200], y=y.iloc[:200], X_val=X.iloc[200:], y_val=y.iloc[200:], num_gpus=0, num_cpus=2)
    predict = model.predict_proba if problem_type == "binary" else model.predict

    assert model.model.val_predictions_ is not None
    assert pickle.loads(pickle.dumps(model.model)).val_predictions_ is None
    from_fit = predict(X.iloc[200:])
    assert model.model.val_predictions_ is None, "the fit's predictions serve one prediction"
    np.testing.assert_allclose(from_fit, predict(X.iloc[200:]), rtol=1e-5, atol=1e-6)


def test_a_fit_compiles_its_train_loop_on_the_gpu_from_5m_cells_on_at_most_2500_columns():
    from tabarena.models.agentic_tabm._internal.engine import AgenticTabMImplementation

    def implementation(device: str) -> AgenticTabMImplementation:
        impl = AgenticTabMImplementation.__new__(AgenticTabMImplementation)
        impl.device_ = torch.device(device)
        return impl

    assert implementation("cuda")._compiles(n_rows=50_000, n_cols=100)
    assert not implementation("cuda")._compiles(n_rows=49_999, n_cols=100)
    assert implementation("cuda")._compiles(n_rows=2_000, n_cols=2_500)
    assert not implementation("cuda")._compiles(n_rows=20_000, n_cols=2_501), "the compiler takes too long"
    assert not implementation("cpu")._compiles(n_rows=10**6, n_cols=100)


def test_the_compiled_block_leaves_the_forward_as_it_found_it_when_off():
    from tabarena.models.agentic_tabm._internal.engine import compiled_forward

    model = _net()
    with compiled_forward(model, enabled=False):
        assert "forward" not in model.__dict__


def test_a_fit_keeps_1000_columns_unless_its_config_names_a_cap(tmp_path):
    from tabarena.models.agentic_tabm.model import AgenticTabMModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 1_050)).astype("float32"), columns=[f"c{i}" for i in range(1_050)])
    y = pd.Series(X["c0"] + X["c1"])
    hp = {"max_epochs": 1, "k": 2, "d_block": 16, "n_bins": 4}
    model = AgenticTabMModel(path=str(tmp_path), name="m", problem_type="regression", hyperparameters=hp)
    model.fit(X=X.iloc[:200], y=y.iloc[:200], X_val=X.iloc[200:], y_val=y.iloc[200:], num_gpus=0, num_cpus=2)
    assert len(model.model.num_cols_) == 1_000
    assert {"c0", "c1"} <= set(model.model.num_cols_)

    static = {"X": X, "problem_type": "regression", "num_classes": 1}
    capped = AgenticTabMModel.estimate_memory_usage_static(**static, hyperparameters={})
    named = AgenticTabMModel.estimate_memory_usage_static(**static, hyperparameters={"ag.keep_top_features": 1_050})
    narrow = AgenticTabMModel.estimate_memory_usage_static(**{**static, "X": X.iloc[:, :1_000]}, hyperparameters={})
    assert capped == narrow < named
