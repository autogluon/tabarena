from __future__ import annotations

import hashlib
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.core.models.abstract import SharedWeights, shared_weights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd


_HF_REPO = "LG-AI-Research/EXAONE-Tabular"
_HF_REVISION = "cc9242c2aaec27ebe0aea5cf6016260bd4e976a3"
_CHECKPOINTS = {
    "base": {
        "classification": (
            "v1.5/exaone-tabular-classifier-v1.5_default.safetensors",
            "c99ca987325408e6723c004b808772861b804fe68ab74b356eb1959b365305ea",
        ),
        "regression": (
            "v1.5/exaone-tabular-regressor-v1.5_default.safetensors",
            "cd15ab02de48ec26d33ba4ed50b970b01f95dd7ad3c90f755a093dc0ef7f7834",
        ),
    },
    "fast": {
        "classification": (
            "v1.5/exaone-tabular-classifier-v1.5_fast.safetensors",
            "3021e2b234eea5e58ae7c75ff7af76bbb142d6a041654b390a80c8bba981060e",
        ),
        "regression": (
            "v1.5/exaone-tabular-regressor-v1.5_fast.safetensors",
            "69735c81f5fbb2f8ef021c3261a8ab03318deb923a6d085a3e8813af3f5c3800",
        ),
    },
}


def _hub_weights(preset: str) -> tuple[dict, ...]:
    # Every lookup uses the commit directly. The v1.0 model owns the mirror's main ref.
    files = tuple(filename for filename, _ in _CHECKPOINTS[preset].values())
    return ({"repo": _HF_REPO, "commit": _HF_REVISION, "files": files, "refs": ()},)


class EXAONETabularV15Model(AbstractTorchModel):
    """EXAONE Tabular 1.5, a CUDA in-context model with a fixed ensemble.

    LG AI Research, Eo et al., "EXAONE Tabular 1.0: Technical Report" (original architecture).
    Code: https://github.com/LGAI-Research/EXAONE-Tabular (BSD-3-Clause-LG AI Research).
    Weights: EXAONE AI Model License Agreement 1.2 - NC.
    """

    ag_key = "TA-EXAONE-TABULAR-1.5"
    ag_name = "TA-EXAONE-Tabular-1.5"
    ag_priority = 65
    seed_name = "random_state"
    default_num_gpus = 1
    minimum_num_gpus = 1
    default_resources_physical_cores_only = True
    class_settings_per_subclass = True
    pin_tensors_on_load = True
    _supported_problem_types = ["binary", "multiclass", "regression"]
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    preset = "base"
    hub_weights = _hub_weights(preset)
    default_ensemble: ClassVar[dict] = {"n_members": 32, "n_groups": 2}
    cheap_hyperparameters: ClassVar[dict] = {
        "n_members": 4,
        "n_groups": 1,
        "adaptive_ensemble": False,
        "keep_context": False,
    }
    warmup_modules = ("tabarena.models.exaone_tabular._internal.estimators",)
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=(
            "tabarena.models.exaone_tabular._internal.estimators:ArenaClassifier._load_network",
            "tabarena.models.exaone_tabular._internal.estimators:ArenaRegressor._load_network",
        ),
        key=("path", "task", "high_precision", "device", "expected_digest"),
        disabled_by=("max_vram_bytes",),
    )

    @classmethod
    def _checkpoint(cls, task: str, *, allow_download: bool = True) -> tuple[str, str]:
        """Resolve the pinned file from the local Hub cache first."""
        from tabarena.models.prefetch import resolve_hf_file

        filename, digest = _CHECKPOINTS[cls.preset][task]
        path = resolve_hf_file(_HF_REPO, filename, revision=_HF_REVISION, allow_download=allow_download)
        return path, digest

    @classmethod
    def prefetch_weights(cls) -> dict[str, str]:
        """Cache and verify both task checkpoints before dispatching this preset."""
        paths = {}
        for task in _CHECKPOINTS[cls.preset]:
            path, expected = cls._checkpoint(task)
            with Path(path).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Unexpected SHA-256 digest for the {cls.preset} {task} checkpoint.")
            paths[task] = path
        return paths

    @classmethod
    def warmup(cls, *, problem_type=None, num_gpus=None, **kwargs) -> None:
        """Compile task-specific Triton kernels on synthetic inputs before the dummy fit."""
        from tabarena.models.warmup import configure_cuda_allocator

        configure_cuda_allocator(pinned_cache=True)
        if problem_type in cls._supported_problem_types and num_gpus:
            from exaonetabular._inference.warmup import warmup_kernels

            warmup_kernels(regression=problem_type == "regression")

    def _set_default_params(self):
        for name, value in self.default_ensemble.items():
            self._set_default_param_value(name, value)
        self._set_default_param_value("adaptive_ensemble", False)
        self._set_default_param_value("keep_context", False)
        self._set_default_param_value("column_cap", 500)

    @classmethod
    def _class_tags(cls) -> dict:
        return {"pickles_pretrained_weights": False}

    def _preprocess(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Convert pandas nullable numbers and booleans to supported column types."""
        import pandas as pd

        X = super()._preprocess(X, **kwargs)
        types = {}
        for column, dtype in X.dtypes.items():
            if isinstance(dtype, pd.api.extensions.ExtensionDtype):
                if pd.api.types.is_bool_dtype(dtype):
                    types[column] = "category"
                elif pd.api.types.is_numeric_dtype(dtype):
                    types[column] = "float64"
        return X.astype(types, copy=False) if types else X

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def _estimate_memory_usage_static(cls, *, X, **kwargs) -> int:
        from exaonetabular.ag_model import EXAONETabularModel

        return EXAONETabularModel._estimate_memory_usage_static(X=X)

    def _build_estimator(self, *, restoring: bool):
        from autogluon.common.utils.pretrained_weights import PretrainedWeightsUnavailableError, fetch_allowed

        from tabarena.models.exaone_tabular._internal.estimators import ArenaClassifier, ArenaRegressor
        from tabarena.models.prefetch import WeightsUnavailableError

        regression = self.problem_type == "regression"
        estimator = ArenaRegressor if regression else ArenaClassifier
        task = "regression" if regression else "classification"
        stage = "load" if restoring else "fit"
        try:
            path, expected = self._checkpoint(
                task, allow_download=fetch_allowed(self.aux_params.fetch_pretrained_weights, stage=stage)
            )
        except WeightsUnavailableError as err:
            raise PretrainedWeightsUnavailableError(str(err)) from err
        if restoring and expected != self.checkpoint_digest:
            raise ValueError("The checkpoint differs from the one used to fit the saved context.")
        # Context is saved separately from the network. Re-enter the loader scope
        # so a fresh process can reuse the shared network when restoring a model.
        scope = nullcontext()
        if restoring:
            shared_weights.install(self.shared_weights)
            scope = shared_weights.scope(self, stage="load")
        with scope as loading:
            model = estimator.from_pretrained(
                path,
                preset=self.preset,
                device=self.device,
                warmup=not restoring,
                expected_digest=expected,
                seed=int(self.random_seed or 0),
                ensemble_count=self.params["n_members"],
                n_groups=self.params["n_groups"],
                adaptive_ensemble=self.params["adaptive_ensemble"],
                keep_context=self.params["keep_context"],
                column_cap=self.params["column_cap"],
            )
        self.checkpoint_digest = model._predictor.bundle.info.digest
        if restoring:
            # A different host can have a different Hub cache and CUDA device.
            # Record the loader call that actually supplied this bundle.
            self._shared_state = None
            entry = shared_weights.peek(loading.key) if loading.key is not None else None
            if entry is not None and entry.value.result is model._predictor.bundle:
                self._shared_state = shared_weights.SharedState(
                    key=loading.key,
                    loader=loading.loader.text,
                    arguments=entry.value.arguments,
                    present_before_fit=loading.present_before,
                    device=loading.device,
                    component_ids=[id(part) for part in entry.value.components()],
                )
        return model

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus=1, num_gpus=0, **kwargs):
        """Condition on this fold only. In-context fitting has no validation or timed training loop."""
        import torch
        from exaonetabular._inference.ag_model import _restore_torch_threads

        from tabarena.models.warmup import configure_cuda_allocator

        configure_cuda_allocator(pinned_cache=True)
        if not num_gpus:
            raise ValueError("EXAONE Tabular 1.5 requires a CUDA GPU.")
        self.device = self._resolve_fit_device(num_gpus, gpu_device=f"cuda:{torch.cuda.current_device()}")
        self._prepared = None
        with _restore_torch_threads():
            torch.set_num_threads(max(1, int(num_cpus or 1)))
            self.model = self._build_estimator(restoring=False)
            self.model.fit(self.preprocess(X, y=y), np.asarray(y))

    def __getstate__(self) -> dict:
        # The runtime uses a WeightBundle instead of an nn.Module. Export the
        # context first, then let AutoGluon detach the registry's loader payload.
        state = self.__dict__.copy()
        state["_prepared"] = None
        model = state["model"]
        if model is None:
            return state
        context = model["context"] if isinstance(model, Mapping) else model._predictor.export_state()
        state["model"] = {"context": context, "payload": None}
        if self._shared_state is None or not shared_weights.attached(self):
            return state
        parts = shared_weights.components(self)
        if not parts or id(parts[0]) != self._shared_state.component_ids[0]:
            # The registry evicted or replaced the original entry.
            state["_shared_state"] = None
            return state
        view = SimpleNamespace(
            model={"payload": parts[0]}, shared_weights=self.shared_weights, _shared_state=self._shared_state
        )
        state = shared_weights.getstate(view, state)
        state["model"]["context"] = context
        return state

    def prepare_for_inference(self) -> None:
        """Load only the network. Restoring the training context stays inside prediction."""
        if isinstance(self.model, Mapping) and self._prepared is None:
            self._prepared = self._build_estimator(restoring=True)
            parts = shared_weights.components(self)
            self.model["payload"] = parts[0] if parts else None

    # Resolve the pinned file locally before AbstractTorchModel can replay the
    # original host's loader arguments. Both prediction entry points do this.
    def predict(self, X, **kwargs):
        self.prepare_for_inference()
        return super().predict(X, **kwargs)

    def predict_proba(self, X, **kwargs):
        self.prepare_for_inference()
        return super().predict_proba(X, **kwargs)

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        if isinstance(self.model, Mapping):
            self.prepare_for_inference()
            self._prepared._predictor.import_state(self.model["context"])
            self.model, self._prepared = self._prepared, None
        X = self.preprocess(X, **kwargs)
        if self.problem_type == "regression":
            return self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        # A fold can lack a rare class. Place each column at the corresponding AutoGluon code.
        classes = self.model.classes_.astype(np.intp, copy=False)
        count = self.num_classes or len(classes)
        if not np.array_equal(classes, np.arange(count)):
            aligned = np.zeros((len(X), count), dtype=probabilities.dtype)
            aligned[:, classes] = probabilities
            probabilities = aligned
        return self._convert_proba_to_unified_form(probabilities)

    def get_device(self) -> str:
        return self.device

    def set_device(self, device: str) -> None:
        self._set_device(str(device))

    def _set_device(self, device: str) -> None:
        if self.device == device:
            return
        if self.model is not None:
            state = self.__getstate__()
            self.model = state["model"]
            self._shared_state = state["_shared_state"]
        self.device = device
        self._prepared = None


class EXAONETabularV15FastModel(EXAONETabularV15Model):
    """EXAONE Tabular 1.5 Fast uses one robust-scaled member for both folds and refit."""

    ag_key = "TA-EXAONE-TABULAR-1.5-FAST"
    ag_name = "TA-EXAONE-Tabular-1.5-Fast"
    preset = "fast"
    hub_weights = _hub_weights(preset)
    default_ensemble: ClassVar[dict] = {"n_members": 1, "n_groups": 1}
    cheap_hyperparameters: ClassVar[dict] = {**default_ensemble, "adaptive_ensemble": False, "keep_context": False}
