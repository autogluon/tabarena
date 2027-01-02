from __future__ import annotations

import os
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

_REVISIONS = {"default": "c5e091638476696c72d1939ba1a9bf0663482a09", "tiny": "8ca5713576284cfe6676cb3d5d2ea21845dff19e"}
_REPO_IDS = {"default": "hachure-ai/Lattice", "tiny": "hachure-ai/Lattice-tiny"}
_CLASSIFIER = "v1.1/cls.ckpt"
_REGRESSOR = "v1.1/reg.ckpt"
_CHECKPOINT_FILES = (_CLASSIFIER, _REGRESSOR)
# The two released classifiers both declare max_classes=10. Above this limit
# Lattice uses hierarchical prediction without KV.
_NATIVE_CLASSES = 10


@cache
def _release_snapshot(repo_id: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, revision=revision, allow_patterns=list(_CHECKPOINT_FILES)))


@cache
def _checkpoint(size: str, filename: str, weights_dir: Path | None) -> Path:
    """Resolve the released checkpoint path for this variant."""
    directory = _release_snapshot(_REPO_IDS[size], _REVISIONS[size]) if weights_dir is None else weights_dir / size
    return directory / filename


class Lattice11Model(AbstractTorchModel):
    """Lattice 1.1, a frozen in-context model for classification and regression.

    Fit prepares the training context and can build its KV cache. There is no
    task-specific training loop to stop at ``time_limit``. The runner handles
    timeouts. The inner folds predict once, so only the refit configuration asks
    for KV. The released classifiers' hierarchical path does not support KV.

    Small uses eight members. Tiny uses the first four of the same recipe.

    Paper: Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems
    Authors: Si-Yang Liu et al. (https://arxiv.org/abs/2612.02229)
    Codebase and usage: https://github.com/hachure-ai/Lattice
    License: Apache-2.0 project code with third-party notices. CC-BY-NC-4.0 weights.

    ``LATTICE_WEIGHTS_DIR`` can point to an offline copy with ``default/v1.1/`` and
    ``tiny/v1.1/`` directories. The Hub route is pinned to the released checkpoint commits.
    """

    #: Read by commit only. The mirror reserves the main ref for Lattice 1.0.
    hub_weights = (
        {"repo": _REPO_IDS["default"], "commit": _REVISIONS["default"], "files": _CHECKPOINT_FILES, "refs": ()},
    )
    ag_key = "TA-LATTICE-1.1"
    ag_name = "TA-Lattice-1.1"
    class_settings_per_subclass = True
    ag_priority = 65
    seed_name = "random_state"
    model_size: ClassVar[str] = "default"
    default_n_estimators: ClassVar[int] = 8
    warmup_modules: ClassVar[tuple[str, ...]] = ("lattice_v11.v1_1", "huggingface_hub")
    cheap_hyperparameters: ClassVar[dict] = {"kv_cache": False}
    # The versioned loader sets only model_. Each fold keeps its own seed and context.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=("lattice_v11.v1_1:LatticeClassifier._load_model", "lattice_v11.v1_1:LatticeRegressor._load_model"),
        key=("model_path", "model_size"),
        disabled_by=("kv_cache",),
    )
    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 0
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }

    @classmethod
    def _checkpoint_path(cls, filename: str) -> Path:
        weights_dir = os.environ.get("LATTICE_WEIGHTS_DIR")
        root = Path(weights_dir).expanduser().resolve() if weights_dir else None
        return _checkpoint(cls.model_size, filename, root)

    @classmethod
    def prefetch_weights(cls) -> list[Path]:
        """Stage the two released checkpoints for this variant."""
        return [cls._checkpoint_path(filename) for filename in _CHECKPOINT_FILES]

    def _set_default_params(self):
        self._set_default_param_value("n_estimators", self.default_n_estimators)
        self._set_default_param_value("kv_cache", False)

    @contextmanager
    def _torch_threads(self):
        import torch

        original = torch.get_num_threads()
        try:
            if original != self._num_cpus:
                torch.set_num_threads(self._num_cpus)
            yield
        finally:
            if torch.get_num_threads() != original:
                torch.set_num_threads(original)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        time_limit: float | None = None,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ) -> None:
        import torch
        from lattice_v11.v1_1 import LatticeClassifier, LatticeRegressor

        if os.environ.get("LATTICE_KV_CACHE") == "1":
            raise ValueError("Unset LATTICE_KV_CACHE so the TabArena fold and refit configs control caching")

        self._num_cpus = num_cpus
        self.device = self._resolve_fit_device(num_gpus=num_gpus)
        regression = self.problem_type == "regression"
        estimator_cls = LatticeRegressor if regression else LatticeClassifier
        params = self._get_model_params()
        if not regression and y.nunique() > _NATIVE_CLASSES:
            params["kv_cache"] = False
        params.update(
            device=self.device,
            model_size="small" if self.model_size == "default" else self.model_size,
            model_path=self._checkpoint_path(_REGRESSOR if regression else _CLASSIFIER),
        )
        train = self.preprocess(X, y=y, is_train=True)
        estimator = estimator_cls(**params)
        # Network initialization draws random weights before loading the checkpoint.
        devices = [] if self.device == "cpu" else [self.device]
        with self._torch_threads(), torch.random.fork_rng(devices=devices):
            self.model = estimator.fit(train, y)

    def _predict_proba(self, X: pd.DataFrame, **kwargs):
        import numpy as np

        X = self.preprocess(X, **kwargs)
        with self._torch_threads():
            if self.problem_type == "regression":
                return self.model.predict(X)
            proba = self.model.predict_proba(X)
        # Inner folds can be missing a class. Place the estimator's columns back
        # in AutoGluon's encoded class order, including zeroes for absent classes.
        ordered = np.zeros((len(X), self.num_classes), dtype=proba.dtype)
        ordered[:, np.asarray(self.model.classes_, dtype=int)] = proba
        return self._convert_proba_to_unified_form(ordered)

    def get_device(self) -> str:
        return str(self.model.device_)

    def _set_device(self, device: str) -> None:
        self.model.set_inference_device(self.to_torch_device(device))

    def prepare_for_inference(self) -> None:
        """Restore the shared network's device. Prediction stages the training context."""
        super().prepare_for_inference()
        model = getattr(self, "model", None)
        if self._shared_state is None or model is None:
            return
        model.set_inference_device(model.device_)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


class Lattice11TinyModel(Lattice11Model):
    """Lattice 1.1 Tiny with four ensemble members."""

    #: Read by commit only. The mirror reserves the main ref for Lattice 1.0.
    hub_weights = ({"repo": _REPO_IDS["tiny"], "commit": _REVISIONS["tiny"], "files": _CHECKPOINT_FILES, "refs": ()},)
    ag_key = "TA-LATTICE-1.1-TINY"
    ag_name = "TA-Lattice-1.1-tiny"
    model_size = "tiny"
    default_n_estimators = 4
