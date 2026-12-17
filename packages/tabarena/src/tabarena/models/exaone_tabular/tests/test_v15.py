"""Checks specific to the EXAONE Tabular 1.5 and Fast wrappers."""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tabarena.models.exaone_tabular import model_v15
from tabarena.models.exaone_tabular.hpo import gen_exaone_tabular_v15, gen_exaone_tabular_v15_fast
from tabarena.models.exaone_tabular.model_v15 import EXAONETabularV15FastModel, EXAONETabularV15Model

MODELS = pytest.mark.parametrize(
    ("model_cls", "config"),
    [
        (EXAONETabularV15Model, gen_exaone_tabular_v15.manual_configs[0]),
        (EXAONETabularV15FastModel, gen_exaone_tabular_v15_fast.manual_configs[0]),
    ],
    ids=["base", "fast"],
)


def test_class_settings_are_independent():
    base = EXAONETabularV15Model.get_class_settings()
    fast = EXAONETabularV15FastModel.get_class_settings()
    assert base is not fast


@MODELS
def test_cache_only_on_refit(model_cls, config, tmp_path):
    assert config == {"ag.refit_hyperparameters": {"keep_context": True}}
    X = pd.DataFrame({"x": np.arange(10)})
    y = pd.Series(np.arange(10) % 2)
    fold = model_cls(path=str(tmp_path), name="fold", problem_type="binary", hyperparameters=config)
    refit = fold.convert_to_refit_full_template()
    for model, keep_context in ((fold, False), (refit, True)):
        model.initialize(X=X, y=y)
        hp = model.params
        assert hp["keep_context"] is keep_context
        assert hp["adaptive_ensemble"] is False
        assert all(hp[key] == value for key, value in model_cls.default_ensemble.items())
        assert hp["column_cap"] == 500


@MODELS
@pytest.mark.parametrize("problem_type", ["binary", "multiclass", "regression"])
def test_fold_and_refit_on_identical_rows(model_cls, config, problem_type, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("EXAONE Tabular 1.5 requires CUDA.")
    pytest.importorskip("exaonetabular")
    from tabarena.utils.synthetic_data import make_synthetic_frames

    X, y, test = make_synthetic_frames(problem_type, seed=17)
    fold = model_cls(path=str(tmp_path), name="fold", problem_type=problem_type, hyperparameters=config)
    refit = fold.convert_to_refit_full_template()
    predictions = []
    for model, keep_context in ((fold, False), (refit, True)):
        model.fit(X=X, y=y, num_cpus=1, num_gpus=1)
        predictor = model.model._predictor
        assert predictor.config.keep_context is keep_context
        assert predictor.config.adaptive_ensemble is False
        assert predictor.members == model_cls.default_ensemble["n_members"]
        groups = predictor.groups if model_cls.preset == "base" else (predictor,)
        assert len(groups) == model_cls.default_ensemble["n_groups"]
        predictions.append(model.predict_proba(test))
    scale = y.std() if problem_type == "regression" else 1.0
    np.testing.assert_allclose(*predictions, rtol=0, atol=0.003 * scale)


def test_nullable_features(tmp_path):
    model = EXAONETabularV15Model(path=str(tmp_path), problem_type="binary", name="m")
    frame = pd.DataFrame(
        {
            "a": pd.array([1, None], dtype="Int64"),
            "b": pd.array([2.5, None], dtype="Float64"),
            "c": pd.array([True, None], dtype="boolean"),
            "d": pd.Categorical(["x", "y"]),
        }
    )
    original = frame.copy()
    for train in (True, False):
        converted = model._preprocess(frame, is_train=train)
        assert converted.dtypes.tolist()[:2] == [np.dtype("float64")] * 2
        assert isinstance(converted["c"].dtype, pd.CategoricalDtype)
        pd.testing.assert_frame_equal(converted.isna(), frame.isna())
        pd.testing.assert_series_equal(converted["d"], frame["d"])
    pd.testing.assert_frame_equal(original, frame)


@pytest.mark.parametrize("binary", [True, False])
def test_absent_class_alignment(binary, tmp_path, monkeypatch):
    model = EXAONETabularV15Model(
        path=str(tmp_path),
        problem_type="binary" if binary else "multiclass",
        name="m",
    )
    model.num_classes = 2 if binary else 3
    model.model = SimpleNamespace(
        classes_=np.array([0]) if binary else np.array([0, 2]),
        predict_proba=lambda x: np.ones((len(x), 1)) if binary else np.tile([0.25, 0.75], (len(x), 1)),
    )
    monkeypatch.setattr(model, "preprocess", lambda x: x)
    out = model._predict_proba(pd.DataFrame({"x": [1, 2]}))
    np.testing.assert_array_equal(out, [0.0, 0.0] if binary else [[0.25, 0.0, 0.75]] * 2)


@MODELS
def test_restore_rejects_checkpoint_change(model_cls, config, tmp_path, monkeypatch):
    pytest.importorskip("exaonetabular._estimator")
    monkeypatch.setattr(
        "tabarena.models.prefetch.resolve_hf_file", lambda *a, **kw: str(tmp_path / "weights.safetensors")
    )
    model = model_cls(path=str(tmp_path), name="m", problem_type="binary", hyperparameters=config)
    model.checkpoint_digest = "b" * 64
    model.model = {}
    model._prepared = None
    with pytest.raises(ValueError, match="checkpoint differs"):
        model.prepare_for_inference()


@MODELS
def test_predict_after_moving_cache(model_cls, config, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("EXAONE Tabular 1.5 requires CUDA.")
    from autogluon.core.models.abstract import shared_weights

    from tabarena.models import _weights as registry
    from tabarena.utils.synthetic_data import make_synthetic_frames

    X, y, test = make_synthetic_frames("binary", n_rows=64, n_features=5, n_categorical=1, seed=0)
    model = model_cls(path=str(tmp_path), name="m", problem_type="binary", hyperparameters=config)
    model.fit(X=X, y=y, num_cpus=1, num_gpus=1)
    expected = model.predict_proba(test)
    saved = pickle.dumps(model)
    assert shared_weights.attached(model)
    for method in ("predict", "predict_proba"):
        registry.release()
        restored = pickle.loads(saved)
        assert not shared_weights.attached(restored)
        stale = str(tmp_path / "old-cache" / "missing.safetensors")
        restored._shared_state.arguments["path"] = stale
        output = getattr(restored, method)(test)
        assert restored._shared_state.arguments["path"] != stale
        assert shared_weights.attached(restored)
        np.testing.assert_allclose(output, model.predict(test) if method == "predict" else expected)
        assert not shared_weights.attached(pickle.loads(pickle.dumps(restored)))


@MODELS
@pytest.mark.parametrize("problem_type", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("fp32", [False, True], ids=["fp16", "fp32"])
def test_batch_independence(model_cls, config, problem_type, fp32, monkeypatch):
    """Check other rows at the same shape and isolate FP16 rounding by repeating in FP32."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("EXAONE Tabular 1.5 requires CUDA.")
    estimator = pytest.importorskip("exaonetabular._estimator")._Estimator
    from tabarena.tools.audit_transduction import audit_transduction

    if fp32:
        original = estimator._configuration

        def high_precision(self):
            return replace(original(self), high_precision=True)

        monkeypatch.setattr(estimator, "_configuration", high_precision)

    result = audit_transduction(
        model_cls,
        problem_type=problem_type,
        hyperparameters=model_cls.cheap_hyperparameters,
        num_gpus=1,
    )
    diffs = result["max_abs_diff"]
    for key in ("repeat", "content", "twin", "order"):
        assert diffs[key] <= 1e-5, result
    for key in ("alone", "batch", "size"):
        assert diffs[key] <= (1e-5 if fp32 else 0.003), result


@pytest.mark.parametrize(
    ("model_cls", "suffix"), [(EXAONETabularV15Model, "default"), (EXAONETabularV15FastModel, "fast")]
)
def test_prefetch_pinned_checkpoints(model_cls, suffix, tmp_path, monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    (declaration,) = model_cls.hub_weights
    assert declaration["repo"] == "LG-AI-Research/EXAONE-Tabular"
    assert declaration["refs"] == ()
    expected = {
        "classification": f"v1.5/exaone-tabular-classifier-v1.5_{suffix}.safetensors",
        "regression": f"v1.5/exaone-tabular-regressor-v1.5_{suffix}.safetensors",
    }
    assert set(declaration["files"]) == set(expected.values())
    downloads = []

    def download(*, repo_id, filename, revision, local_files_only=False, **kwargs):
        assert repo_id == declaration["repo"]
        assert revision == declaration["commit"]
        path = tmp_path / filename
        if not local_files_only:
            downloads.append(filename)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(filename.encode())
        elif not path.exists():
            raise LocalEntryNotFoundError("Not cached")
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    paths = {}
    for task, filename in expected.items():
        pin = model_v15._CHECKPOINTS[model_cls.preset][task]
        assert pin[0] == filename
        digest = hashlib.sha256(filename.encode()).hexdigest()
        monkeypatch.setitem(model_v15._CHECKPOINTS[model_cls.preset], task, (filename, digest))
        paths[task] = str((tmp_path / filename).resolve())

    assert model_cls.prefetch_weights() == paths
    assert model_cls.prefetch_weights() == paths
    assert sorted(downloads) == sorted(expected.values())
    (tmp_path / expected["regression"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        model_cls.prefetch_weights()


def test_restore_respects_fit_only_policy(tmp_path, monkeypatch):
    pytest.importorskip("exaonetabular._estimator")
    from autogluon.common.utils.pretrained_weights import PretrainedWeightsUnavailableError
    from huggingface_hub.errors import LocalEntryNotFoundError

    def miss(*, local_files_only, **kwargs):
        assert local_files_only
        raise LocalEntryNotFoundError("Not cached")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", miss)
    monkeypatch.setenv("AG_FETCH_PRETRAINED_WEIGHTS", "fit_only")
    model = EXAONETabularV15Model(path=str(tmp_path), name="m", problem_type="binary")
    with pytest.raises(PretrainedWeightsUnavailableError, match="downloading is not allowed"):
        model._build_estimator(restoring=True)
