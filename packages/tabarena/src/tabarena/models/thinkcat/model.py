from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabarena.models._fallbacks import MAX_COLS, ladder

if TYPE_CHECKING:
    import pandas as pd

#: Hugging Face repository hosting the public Thinkcat checkpoints.
HF_REPO_ID = "Thinkcat-Labs/Thinkcat"
#: Immutable 40-character Hub commit that tag ``v1.0.0`` points to (pinned so offline Hub caches match).
HF_REVISION = "4c3453c7486e9428a4e7a8ab4f9db71c59a2a890"

#: Fallback step that disables the persistent KV cache on refit as well (same predictions, minimal host RAM).
_UNCACHED_STEP: dict = {"use_kv_cache": False, "ag.refit_hyperparameters": {"use_kv_cache": False}}


class ThinkcatSmallModel(AbstractTorchModel):
    """Thinkcat-Small: synthetic-pretrained in-context tabular foundation model (27.8M cls / 28.8M reg).

    Codebase: https://github.com/Thinkcat-Labs/Thinkcat
    Weights: https://huggingface.co/Thinkcat-Labs/Thinkcat (tag ``v1.0.0``)
    License: code under Apache-2.0; weights under Thinkcat Non-Commercial Model License v1.0.

    Thinkcat accepts mixed numerical, categorical, datetime, and missing values natively.
    Classification handles ``> 10`` classes internally via error-correcting output codes (ECOC), so
    no ``max_classes`` cap is needed. Regression predicts 999 quantiles and outputs the calibrated
    predictive mean by default.

    ``_fit`` performs zero gradient updates (encoding the training table as in-context memory) and
    does not use ``X_val`` / ``y_val`` or ``time_limit``. Predictions are strictly inductive: each
    query row attends only to the training context, never to other query rows. The default TabArena
    config runs bagged fold models with ``use_kv_cache=False`` (predicted once and discarded) and
    enables ``use_kv_cache=True`` on the refit model via ``ag.refit_hyperparameters``.
    """

    hub_weights = (
        {
            "repo": HF_REPO_ID,
            "commit": HF_REVISION,
            "files": (
                "config.json",
                "small/classifier.safetensors",
                "small/regressor.safetensors",
            ),
            "refs": (),
        },
    )
    ag_key = "TA-THINKCAT-SMALL"
    ag_name = "TA-Thinkcat-Small"
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types: ClassVar[list[str]] = [BINARY, MULTICLASS, REGRESSION]
    default_num_gpus = 1
    minimum_num_gpus = 0
    default_resources_physical_cores_only = True
    _default_auxiliary_params_extra: ClassVar[dict] = {
        "valid_raw_types": ["int", "float", "category"],
        "max_classes": None,
    }
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "torch",
        "torch.nn.attention",
        "safetensors.torch",
        "huggingface_hub",
        "thinkcat",
        "thinkcat.v1_0.checkpoints",
        "thinkcat.v1_0.config",
        "thinkcat.v1_0.estimators",
        "thinkcat.v1_0.model",
        "thinkcat.v1_0.runtime",
        "thinkcat.v1_0.processing",
        "thinkcat.v1_0.processing.transforms",
        "thinkcat.v1_0.processing.ensemble",
        "thinkcat.v1_0.processing.ecoc",
    )
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="thinkcat.v1_0.checkpoints:load_pretrained_model",
        key=("task", "size", "revision"),
        disabled_by=("checkpoint_path",),
    )
    pin_tensors_on_load: ClassVar[bool] = True
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}
    size: ClassVar[str] = "small"

    #: Fallback steps on OOM or timeout, least reduction first.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        _UNCACHED_STEP,
        *ladder(
            {"mode": "fast"},
            {MAX_COLS: 1_000},
            {"max_context": 100_000},
            {"max_context": 50_000, MAX_COLS: 500},
        ),
    )

    def _set_default_params(self) -> None:
        self._set_default_param_value("mode", "default")
        self._set_default_param_value("max_context", 200_000)
        self._set_default_param_value("use_kv_cache", True)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val=None,
        y_val=None,
        time_limit=None,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ) -> None:
        import thinkcat.v1_0.checkpoints as tc_checkpoints
        import torch
        from thinkcat import ThinkcatClassifier, ThinkcatRegressor

        from tabarena.models.warmup import configure_cuda_allocator

        configure_cuda_allocator(pinned_cache=False)
        params = {
            k: v for k, v in self._get_model_params().items() if not k.startswith("ag.") and not k.startswith("_")
        }
        requested_device = params.pop("device", "auto")
        if requested_device == "cpu":
            device = "cpu"
        else:
            device = self._resolve_fit_device(
                num_gpus=num_gpus,
                gpu_device="cuda" if requested_device in (None, "auto") else str(requested_device),
            )
        task = "regression" if self.problem_type == REGRESSION else "classification"
        revision = params.pop("revision", HF_REVISION)
        repo_id = params.pop("repo_id", HF_REPO_ID)
        checkpoint_path = params.pop("checkpoint_path", None)

        # When n_estimators is set explicitly (e.g. cheap_hyperparameters warmup), drop mode to avoid conflict.
        if params.get("n_estimators") is not None:
            params["mode"] = None

        self.device = device
        self._inference_threads = num_cpus
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(num_cpus)
            network = tc_checkpoints.load_pretrained_model(
                task,
                size=self.size,
                device=device,
                checkpoint_path=checkpoint_path,
                repo_id=repo_id,
                revision=revision,
            )
            estimator_cls = ThinkcatRegressor if task == "regression" else ThinkcatClassifier
            self.model = estimator_cls(
                size=self.size,
                device=device,
                repo_id=repo_id,
                revision=revision,
                model=network,
                **params,
            )
            self.model.fit(self.preprocess(X, is_train=True), np.asarray(y))
        finally:
            torch.set_num_threads(previous_threads)

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        import torch

        self._restore_kv_cache_flags()
        X = self.preprocess(X, **kwargs)
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self._inference_threads)
            if self.problem_type == REGRESSION:
                return self.model.predict(X)
            proba = self.model.predict_proba(X)
        finally:
            torch.set_num_threads(previous_threads)

        # Place predicted class columns at their exact indices among AutoGluon's num_classes
        # (a fold's training split may omit a rare class).
        if proba.shape[1] < self.num_classes:
            full = np.zeros((len(proba), self.num_classes), dtype=proba.dtype)
            full[:, np.asarray(self.model.classes_, dtype=int)] = proba
            proba = full
        return self._convert_proba_to_unified_form(proba)

    def _restore_kv_cache_flags(self) -> None:
        """Restore ``InferenceCache`` replay flags after AutoGluon's shared-weight graph copy.

        ``InferenceCache`` subclasses ``dict`` with instance attributes ``is_recording`` and
        ``is_replaying``; copying its dict entries without copying ``__dict__`` resets
        ``is_replaying`` to ``False`` on reloaded pickles.
        """
        for member in getattr(self.model, "_members_", None) or ():
            cache = getattr(member, "kv_cache", None)
            if cache is not None and len(cache) > 0:
                cache.is_recording = False
                cache.is_replaying = True
                ecoc_cache = cache.get("ecoc.model_cache")
                if ecoc_cache is not None and len(ecoc_cache) > 0:
                    ecoc_cache.is_recording = False
                    ecoc_cache.is_replaying = True

    def prepare_for_inference(self) -> None:
        super().prepare_for_inference()
        self._restore_kv_cache_flags()

    def get_device(self) -> str:
        dev = getattr(self.model, "_device_", None)
        if dev is not None:
            return str(dev)
        net = getattr(self.model, "_model_", None)
        if net is not None:
            param = next(net.parameters(), None)
            if param is not None:
                return str(param.device)
        return "cpu"

    def _set_device(self, device: str) -> None:
        import torch

        target = torch.device(device)
        net = getattr(self.model, "_model_", None)
        if net is not None:
            net.to(target)
            self.model._models_by_device_ = {str(target): net}
        for m in getattr(self.model, "_members_", None) or []:
            if m.kv_cache is not None and not getattr(m, "kv_offloaded", False):
                m.kv_cache = m.kv_cache.to(target)
        self.model._device_ = target
        self.model._devices_ = [target]

    def set_device(self, device: str) -> None:
        # Leave host-offloaded KV caches on CPU so predict() streams them per member without VRAM spikes.
        members = getattr(self.model, "_members_", None) or []
        saved_caches = []
        for m in members:
            if getattr(m, "kv_offloaded", False):
                saved_caches.append((m, m.kv_cache))
                m.kv_cache = None
        try:
            super().set_device(device)
        finally:
            for m, cache in saved_caches:
                m.kv_cache = cache
            self._restore_kv_cache_flags()

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def warmup(cls, *, num_gpus: float | None = None, **kwargs) -> None:
        from tabarena.models.warmup import configure_cuda_allocator, warmup_torch

        configure_cuda_allocator(pinned_cache=False)
        warmup_torch(cuda=None if num_gpus is None else num_gpus > 0)

    @classmethod
    def prefetch_weights(cls) -> str:
        """Download pinned classification and regression checkpoints into the Hugging Face cache."""
        from huggingface_hub import snapshot_download

        return snapshot_download(
            HF_REPO_ID,
            revision=HF_REVISION,
            allow_patterns=[
                "config.json",
                f"{cls.size}/classifier.safetensors",
                f"{cls.size}/regressor.safetensors",
            ],
        )
