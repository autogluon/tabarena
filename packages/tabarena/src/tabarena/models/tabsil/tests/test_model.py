"""Inductive predictions, the two prediction paths and save/load for the TabSil wrapper, with the pinned weights.

A test row's prediction may depend only on the training rows and that row: predicted alone, inside
the full test set, in batches of other sizes, in another order or after an identical copy of itself, it
gets the same prediction up to floating-point rounding. Both prediction paths are checked: with a train
context (``predict`` runs the test rows only, the refit model's setting) and without one (the training and
test rows run through the network together, the fold models' setting). The chunked forward the network
takes on large tables is checked the same way by lowering its chunk size. The fits run on the CPU, and the
device tests on the GPU as well when one is available.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tabsil")

import torch

from tabarena.models.tabsil.hpo import default_config
from tabarena.models.tabsil.model import TabSilModel

#: Four members: the regression members turn the target power transform off, off, on, on, so both
#: kinds are covered, and the CPU fits stay at a few seconds.
_HYPERPARAMETERS = {"n_estimators": 4}
_ATOL = 1e-5
_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
#: Every CPU this process may use: the CPU forwards of the inductive checks dominate the run time.
_NUM_CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def _table(n_rows: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n_rows, 5)), columns=[f"num{i}" for i in range(5)])
    X.loc[rng.random(n_rows) < 0.1, "num1"] = np.nan
    X["cat"] = pd.Categorical(rng.choice(["a", "b", "c", "d"], size=n_rows))
    return X


def _target(X: pd.DataFrame, problem_type: str) -> pd.Series:
    signal = X["num0"].to_numpy() + 0.5 * (X["cat"] == "b").to_numpy()
    if problem_type == "regression":
        return pd.Series(3.0 * signal + 10.0)
    if problem_type == "binary":
        return pd.Series((signal > 0).astype(int))
    return pd.Series(np.digitize(signal, [-0.5, 0.5]).astype(int))


def _fit(tmp_path, problem_type: str, *, device: str = "cpu", **hyperparameters) -> tuple[TabSilModel, pd.DataFrame]:
    X = _table(260)
    y = _target(X, problem_type)
    model = TabSilModel(
        path=str(tmp_path),
        name="tabsil",
        problem_type=problem_type,
        eval_metric="root_mean_squared_error" if problem_type == "regression" else "log_loss",
        # ``ag_args_fit`` pins the device: a ``num_gpus=0`` passed to ``fit`` alone still fits on a GPU when one is
        # visible, so a "cpu" case would test the CUDA path.
        hyperparameters={**_HYPERPARAMETERS, "ag_args_fit": {"num_gpus": int(device == "cuda")}, **hyperparameters},
    )
    model.fit(X=X.iloc[:200], y=y.iloc[:200], num_gpus=int(device == "cuda"), num_cpus=_NUM_CPUS)
    assert model.model.device.type == device
    return model, X.iloc[200:].reset_index(drop=True)


def _predict(model: TabSilModel, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(X), dtype=np.float64)


def _assert_inductive(model: TabSilModel, X_test: pd.DataFrame) -> None:
    reference = _predict(model, X_test)
    probes = range(8)
    alone = np.stack([_predict(model, X_test.iloc[[i]])[0] for i in probes])
    np.testing.assert_allclose(alone, reference[list(probes)], atol=_ATOL, err_msg="alone vs. full")
    for batch_size in (3, 7, 25):
        batched = np.concatenate(
            [_predict(model, X_test.iloc[i : i + batch_size]) for i in range(0, len(X_test), batch_size)]
        )
        np.testing.assert_allclose(batched, reference, atol=_ATOL, err_msg=f"batches of {batch_size}")
    reversed_rows = _predict(model, X_test.iloc[::-1])[::-1]
    np.testing.assert_allclose(reversed_rows, reference, atol=_ATOL, err_msg="reversed order")
    twin = _predict(model, pd.concat([X_test.iloc[[0]], X_test]).reset_index(drop=True))
    np.testing.assert_allclose(twin[0], twin[1], atol=_ATOL, err_msg="duplicate rows")
    np.testing.assert_allclose(twin[1:], reference, atol=_ATOL, err_msg="after a duplicate")


def test_the_default_config_keeps_the_train_context_for_the_refit_model_only():
    config = default_config()
    assert config["train_context"] is False
    assert config["ag.refit_hyperparameters"] == {"train_context": True}


@pytest.mark.parametrize("train_context", [True, False])
@pytest.mark.parametrize("problem_type", ["binary", "multiclass", "regression"])
def test_predictions_are_inductive(tmp_path, problem_type, train_context):
    model, X_test = _fit(tmp_path, problem_type, train_context=train_context)
    assert (model.model.contexts_ is not None) == train_context
    _assert_inductive(model, X_test)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("problem_type", ["multiclass", "regression"])
def test_the_train_context_predicts_like_the_joint_forward(tmp_path, problem_type, device):
    """``fit`` with a train context and ``predict`` on the test rows alone give the joint forward's values."""
    with_context, X_test = _fit(tmp_path / "context", problem_type, device=device, train_context=True)
    joint, _ = _fit(tmp_path / "joint", problem_type, device=device, train_context=False)
    assert with_context.model.contexts_ is not None
    assert joint.model.contexts_ is None
    # bfloat16 autocast on CUDA: the training rows are computed in other shapes than in the joint forward.
    tolerance = {"atol": 1e-4} if device == "cpu" else {"atol": 2e-2, "rtol": 1e-2}
    np.testing.assert_allclose(_predict(with_context, X_test), _predict(joint, X_test), **tolerance)


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_chunked_forward_is_inductive(tmp_path, monkeypatch, problem_type):
    """Above ``inference_chunk_cells`` the network computes its stages in row chunks; force that here."""
    from tabsil.models.column_row_transformer import ColumnRowTransformer

    model, X_test = _fit(tmp_path, problem_type, train_context=False)
    unchunked = _predict(model, X_test)
    monkeypatch.setattr(ColumnRowTransformer, "inference_chunk_cells", 64 * 8)
    np.testing.assert_allclose(_predict(model, X_test), unchunked, atol=1e-4, err_msg="chunked vs. unchunked")
    _assert_inductive(model, X_test)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("train_context", [True, False])
@pytest.mark.parametrize("problem_type", ["multiclass", "regression"])
def test_save_and_load_keep_the_predictions(tmp_path, problem_type, train_context, device):
    model, X_test = _fit(tmp_path, problem_type, device=device, train_context=train_context)
    expected = _predict(model, X_test)
    path = model.save()
    loaded = TabSilModel.load(path)
    assert (loaded.model.contexts_ is not None) == train_context
    np.testing.assert_allclose(_predict(loaded, X_test), expected, atol=1e-6 if device == "cpu" else 1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(("fit_device", "other"), [("cuda", "cpu"), ("cpu", "cuda")])
@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_set_device_moves_the_train_context(tmp_path, problem_type, fit_device, other):
    """A fit moved to the other device takes its train context along and predicts about what it predicted before.

    The CUDA forward runs under bfloat16 autocast, the CPU forward in float32, hence the tolerance. Moving back
    restores the predictions exactly.
    """
    model, X_test = _fit(tmp_path, problem_type, device=fit_device, train_context=True)
    before = _predict(model, X_test)
    model.set_device(other)
    tensors = [t for _, _, context in model.model.contexts_ for t in context.tensors()]
    assert tensors and all(t.device.type == other for t in tensors)
    np.testing.assert_allclose(_predict(model, X_test), before, atol=2e-2, rtol=1e-2)
    model.set_device(fit_device)
    np.testing.assert_allclose(_predict(model, X_test), before, atol=1e-6)


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_float32_training_rows_keep_the_predictions(tmp_path, monkeypatch, problem_type):
    """``_compact_training_rows`` stores the members' training rows in float32 without changing a prediction."""
    model, X_test = _fit(tmp_path / "compact", problem_type, train_context=False)
    assert all(x.dtype == np.float32 for x in model.model.X_trains_)
    monkeypatch.setattr(TabSilModel, "_compact_training_rows", lambda self: None)
    full, _ = _fit(tmp_path / "full", problem_type, train_context=False)
    assert all(x.dtype == np.float64 for x in full.model.X_trains_)
    np.testing.assert_array_equal(_predict(model, X_test), _predict(full, X_test))


@pytest.mark.parametrize("problem_type", ["multiclass", "regression"])
def test_training_rows_above_the_cap_are_subsampled(tmp_path, problem_type):
    """Above ``max_train_rows`` the context is a subset of that size that keeps every class."""
    capped, _ = _fit(tmp_path / "capped", problem_type, max_train_rows=120, train_context=False)
    assert all(len(y) == 120 for y in capped.model.y_trains_)
    if problem_type != "regression":
        assert len(capped.model.classes_) == 3
    uncapped, _ = _fit(tmp_path / "uncapped", problem_type, max_train_rows=200, train_context=False)
    assert all(len(y) == 200 for y in uncapped.model.y_trains_)


def test_a_class_missing_from_the_fold_gets_its_column(tmp_path):
    """AutoGluon's labels are 0..K-1 over the whole task; a fold without label 1 still returns K columns."""
    X = _table(200)
    y = pd.Series(np.where(X["num0"] > 0, 2, 0))
    model = TabSilModel(
        path=str(tmp_path),
        name="tabsil",
        problem_type="multiclass",
        eval_metric="log_loss",
        hyperparameters=_HYPERPARAMETERS,
    )
    model.fit(X=X.iloc[:150], y=y.iloc[:150], num_gpus=0, num_classes=3)
    proba = _predict(model, X.iloc[150:])
    assert proba.shape == (50, 3)
    # AutoGluon's probability post-processing leaves a floor of about 1e-7 on every column.
    np.testing.assert_allclose(proba[:, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_an_infinite_value_counts_as_missing(tmp_path):
    """One infinite training value would otherwise turn the column's outlier bounds into NaN."""
    X = _table(260)
    y = _target(X, "binary")
    with_inf, with_nan = X.copy(), X.copy()
    with_inf.loc[[3, 210], "num0"] = [np.inf, -np.inf]
    with_nan.loc[[3, 210], "num0"] = np.nan
    predictions = []
    for i, frame in enumerate((with_inf, with_nan)):
        model = TabSilModel(
            path=str(tmp_path / str(i)),
            name="tabsil",
            problem_type="binary",
            eval_metric="log_loss",
            hyperparameters=_HYPERPARAMETERS,
        )
        model.fit(X=frame.iloc[:200], y=y.iloc[:200], num_gpus=0)
        assert all(np.isfinite(prep.lower[0]) for prep in model.model.preprocessors_)
        predictions.append(_predict(model, frame.iloc[200:]))
    np.testing.assert_allclose(predictions[0], predictions[1], atol=1e-6)
