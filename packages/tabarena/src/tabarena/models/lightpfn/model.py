from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabarena.utils.wrapper_utils import import_many_class_classifier

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


def _require_lightpfn_151():
    from lightpfn import __version__

    if __version__ != "1.5.1":
        raise ImportError("LightPFN requires lightpfn==1.5.1. Install tabarena[lightpfn] in a separate environment.")


def _context_storage(value, *, tensors: bool):
    """Keep uncached fold inputs in AutoGluon's tensor sidecar; NumPy views are temporary."""
    import torch

    if isinstance(value, np.ndarray):
        return torch.from_numpy(value) if tensors else value
    if isinstance(value, torch.Tensor):
        return value if tensors else value.cpu().numpy()
    if isinstance(value, (tuple, list)):
        return type(value)(_context_storage(v, tensors=tensors) for v in value)
    return value


def _check_released_classifier(estimator, params):
    """Fail rather than silently benchmarking root-level legacy weights from a partial cache."""
    if all(params.get(name) is None for name in ("model", "checkpoint", "repo_id", "revision")):
        if not estimator.net_.cfg.cat_adapter:
            raise ValueError("LightPFN 1.5 classifier weights require cat_adapter=True; check the HF cache.")


class _LightPFNOutputCodeEstimator:
    """The base estimator of the ``ManyClassClassifier`` output coding: one ``LightPFNClassifier`` per code row.

    ``ManyClassClassifier`` validates the frame into a NumPy array, while LightPFN reads the category dtype of
    its columns. This estimator keeps the training frame's columns and dtypes and rebuilds the frame around
    every array it is given; clones share them.
    """

    def __init__(self, *, params: Mapping, columns: pd.Index, dtypes: pd.Series):
        self._params = dict(params)
        self._columns = columns
        self._dtypes = dtypes

    def __sklearn_clone__(self) -> _LightPFNOutputCodeEstimator:
        return _LightPFNOutputCodeEstimator(params=self._params, columns=self._columns, dtypes=self._dtypes)

    def _frame(self, X) -> pd.DataFrame:
        return pd.DataFrame(X, columns=self._columns).astype(self._dtypes)

    def fit(self, X, y) -> _LightPFNOutputCodeEstimator:
        from lightpfn import LightPFNClassifier

        self._estimator = LightPFNClassifier(**self._params).fit(self._frame(X), np.asarray(y))
        _check_released_classifier(self._estimator, self._params)
        self.classes_ = self._estimator.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self._estimator.predict_proba(self._frame(X))


class LightPFNModel(AbstractTorchModel):
    """LightPFN is a small tabular foundation model for classification (2 to 10 classes) and regression, pretrained
    only on synthetic data (structural causal graph and rule priors) and designed to run on a CPU as well as on a GPU.
    Version 1.5 uses two networks of about 4.8M parameters each: a classifier with a categorical adapter, fine-tuned
    on wide synthetic tables, and a quantile regressor.

    Paper: LightPFN 1.5: Native categoricals, quantile regression, wide tables, and fast portable inference under 5
    million parameters (https://github.com/GioOtto/LightPFN/blob/v1.5.0/paper/LightPFN15_report.pdf), extending
    A Sling Against Giants: LightPFN, a 4.6M-parameter tabular in-context classifier designed to stay small
    Authors: Giorgio Ottoboni
    Codebase: https://github.com/GioOtto/LightPFN
    License: Apache-2.0 (code and weights)

    Classification uses four members, regression two (the second on log(y) for skewed positive targets, otherwise
    on -y) and predicts the mean of a 999-level quantile curve. The library reads the category dtype of the columns
    and handles unseen and missing levels. On supported CUDA/ROCm GPUs, precision="auto" uses fp16 from 2048 context cells
    per member and silently retries non-finite blocks in fp32; the CPU runs fp32.

    There is no training loop, internal validation split or tuning, so ``X_val``, ``y_val`` and ``time_limit`` are
    not used, as for the other in-context models. Thread counts and the CPU torch RNG state are restored after fit.
    The allocated ``num_gpus`` selects the device unless an explicit estimator ``device`` is given; an unavailable
    device raises. Explicit CUDA requires an allocated GPU. Both tasks encode the context only for the refit model by
    default: a fold model keeps its inputs and encodes them at its out-of-fold prediction; on a GPU, a small table
    (within the library's row and cell limits) encodes and predicts in one pass.
    Contexts and uncached fold inputs are torch tensors, which AutoGluon saves beside ``model.pkl``. Output coding
    keeps its NumPy training arrays in ``model.pkl``.

    The checkpoint's classification head is ten classes wide. Above ``many_class_threshold`` (an
    ``ag_args_fit`` parameter, ten by default) the fit wraps a :class:`_LightPFNOutputCodeEstimator` in the
    ``ManyClassClassifier`` of tabpfn-extensions, which codes the labels over that many symbols and fits one
    LightPFN estimator per code row.
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``). It repeats the pin of
    #: the library version in ``pip_extra`` (``lightpfn/pretrained.json``); after a library bump that moves the pin, certify's
    #: ``pinned_files`` gate fails and prints the new line.
    hub_weights = (
        {
            "repo": "ueuegio/LightPFN",
            "commit": "00a2536cfd76dbac121e63b1da99b580c2be67c3",
            "files": (
                "classifier/config.json",
                "classifier/model.safetensors",
                "regressor/config.json",
                "regressor/model.safetensors",
            ),
        },
    )
    ag_key = "TA-LIGHTPFN"
    ag_name = "TA-LightPFN"
    ag_priority = 65
    seed_name = "random_state"
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "lightpfn",
        "lightpfn.sklearn",
        "lightpfn.regressor",
        "lightpfn.checkpoint",
        "lightpfn.model.lightpfn",
        "safetensors.torch",
        "tabpfn_extensions.many_class",
    )
    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 0  # the library runs on the CPU as well
    #: No ``max_classes`` cap: above ``many_class_threshold`` (the head's width) the fit output-codes the labels.
    _default_auxiliary_params_extra = {
        "valid_raw_types": ["int", "float", "category"],
        "max_classes": None,
        "many_class_threshold": 10,
    }
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
    }
    #: Each task loads a frozen network through its own backend initializer. A user-supplied model stays private.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=(
            "lightpfn.sklearn:LightPFNClassifier._initialize_backend",
            "lightpfn.regressor:LightPFNRegressor._initialize_backend",
        ),
        key=("checkpoint", "repo_id", "revision", "fold", "cache_dir", "local_files_only"),
        disabled_by=("model",),
    )
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}
    _use_many_class: bool = False

    def fit(self, **kwargs):
        # AutoGluon's resource preprocessing can replace an explicit zero with
        # this class's GPU preference. Keep CPU requests authoritative.
        self._fit_num_gpus_requested = kwargs.get("num_gpus")
        try:
            return super().fit(**kwargs)
        finally:
            self.__dict__.pop("_fit_num_gpus_requested", None)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        import os
        from pathlib import Path

        import torch
        from lightpfn import LightPFNClassifier, LightPFNRegressor
        from lightpfn.device import resolve_device

        _require_lightpfn_151()
        if getattr(self, "_fit_num_gpus_requested", None) == 0:
            num_gpus = 0
        self.__dict__.pop("_uncached_context", None)  # legacy saved wrappers
        params = self._get_model_params()
        self.__dict__.pop("_cuda_precision", None)
        local = os.environ.get("LIGHTPFN_WEIGHTS_DIR")
        if local and all(params.get(name) is None for name in ("checkpoint", "model", "repo_id", "revision")):
            # Include an offline weight override in SharedWeights' checkpoint key.
            task = "regressor" if self.problem_type == REGRESSION else "classifier"
            params["checkpoint"] = str(Path(local) / task)
        requested = params.get("device")
        device = (
            resolve_device(requested)
            if requested not in (None, "auto")
            else self._resolve_fit_device(num_gpus=num_gpus)
        )
        if str(device).startswith("cuda") and num_gpus <= 0:
            raise ValueError("An explicit CUDA device requires num_gpus > 0.")
        self.device = device
        self._inference_threads = num_cpus
        previous_threads = torch.get_num_threads()
        previous_rng = torch.random.get_rng_state()
        try:
            # the library's n_threads would set the process-wide thread count; set it here and restore it
            torch.set_num_threads(num_cpus)
            params.update(device=device, n_threads=None)
            X = self.preprocess(X)
            many_class_threshold = self.params_aux.get("many_class_threshold", 10)
            self._use_many_class = (
                self.problem_type in [BINARY, MULTICLASS]
                and self.num_classes is not None
                and self.num_classes > many_class_threshold
            )
            if self.problem_type == REGRESSION:
                self.model = LightPFNRegressor(**params).fit(X, y)
                engine = self.model.regressor_
                self.model._tabarena_uncached_context = _context_storage(engine._uncached_data, tensors=True)
                engine._uncached_data = None
            elif self._use_many_class:
                ManyClassClassifier = import_many_class_classifier()

                logger.log(
                    20,
                    f"\tLightPFN: {self.num_classes} classes exceed the checkpoint's {many_class_threshold}-class "
                    "head, fitting ManyClassClassifier (output coding) around it.",
                )
                base = _LightPFNOutputCodeEstimator(params=params, columns=X.columns, dtypes=X.dtypes)
                self.model = ManyClassClassifier(
                    estimator=base, alphabet_size=many_class_threshold, random_state=params.get(self.seed_name, 0)
                ).fit(X, y)
            else:
                self.model = LightPFNClassifier(**params)
                self.model.fit(X, y)
                _check_released_classifier(self.model, params)
                self.model._tabarena_uncached_context = _context_storage(self.model._uncached_data, tensors=True)
                self.model._uncached_data = None
            if not self._use_many_class and str(device).startswith("cuda"):
                from lightpfn.precision import _FP16_VIEWS, shared_fp16_view
                from lightpfn.sklearn import _fast_fp16

                # Developer fix: lightpfn 1.5.1 builds the shared fp16 projection view
                # (`precision.shared_fp16_view`, cached per network in `_FP16_VIEWS`) lazily at the
                # first fp16 fit or predict, and the warm-up's dummy fit stays below the fp16
                # threshold. Build it here so the warm-up primes it before the first timed fold.
                # This reads private internals (`_FP16_VIEWS`, `_fast_fp16`, `fit_net_`,
                # `precision_`). Upstream ask (autogluon/tabarena#719): build the view in the
                # SharedWeights loader (`_initialize_backend`) or offer a public prepare call;
                # remove this block then.
                engine = getattr(self.model, "regressor_", self.model)
                if params.get("precision", "auto") != "fp32" and _fast_fp16(device):
                    net = engine.model if self.problem_type == REGRESSION else engine.fit_net_
                    if engine.precision_ == "fp32" and net not in _FP16_VIEWS:
                        shared_fp16_view(net)
        finally:
            torch.random.set_rng_state(previous_rng)
            torch.set_num_threads(previous_threads)

    def _predict_proba(self, X, **kwargs):
        import torch

        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self._inference_threads)
            # Tensor sidecars of old saved wrappers use the wrapper attribute's
            # path. Migrate after loading has restored those paths, on first use.
            legacy = self.__dict__.pop("_uncached_context", None)
            if legacy is not None and getattr(self.model, "_tabarena_uncached_context", None) is None:
                self.model._tabarena_uncached_context = legacy
            context = getattr(self.model, "_tabarena_uncached_context", None)
            engine = getattr(self.model, "regressor_", self.model)
            if context is not None:
                engine._uncached_data = _context_storage(context, tensors=False)
            if self.problem_type != REGRESSION:
                proba = self.model.predict_proba(self.preprocess(X, **kwargs))
                ordered = np.zeros((len(X), self.num_classes), dtype=proba.dtype)
                ordered[:, np.asarray(self.model.classes_, dtype=int)] = proba
                return self._convert_proba_to_unified_form(ordered)
            return super()._predict_proba(X, **kwargs)
        finally:
            if getattr(self.model, "_tabarena_uncached_context", None) is not None:
                getattr(self.model, "regressor_", self.model)._uncached_data = None
            torch.set_num_threads(previous_threads)

    def _clear_fp16_views(self):
        """Detach derived views before AutoGluon traverses or moves the estimator's graph."""
        if self.model is not None and not self._use_many_class:
            self.model.__dict__.pop("_fp16_net", None)
            self.model.__dict__.pop("_fp16_source", None)
            engine = getattr(self.model, "regressor_", None)
            if engine is not None:
                engine.__dict__.pop("_fp16_net", None)

    def __getstate__(self):
        # AutoGluon bypasses the estimator's pickle protocol for shared weights.
        self._clear_fp16_views()
        return super().__getstate__()

    def set_device(self, device: str):
        # A derived fp16 module shares leaves with the frozen source. It must not be moved
        # as an owned module while AutoGluon swaps the source's shared registry entry.
        device = str(device)
        engine = getattr(self.model, "regressor_", self.model)
        if getattr(engine, "precision_", None) == "fp16":
            self._cuda_precision = "fp16"
        self._clear_fp16_views()
        super().set_device(device)
        if not self._use_many_class and self.model is not None:
            # The shared path moves tensors generically. The library also converts CPU
            # context caches to fp32; its network is already on this device after the swap.
            self.model.to(device)
            if device.startswith("cuda") and getattr(self, "_cuda_precision", None) == "fp16":
                getattr(self.model, "regressor_", self.model).precision_ = "fp16"

    def _set_default_params(self):
        self._set_default_param_value("n_estimators", 2 if self.problem_type == REGRESSION else 4)

    def get_device(self) -> str:
        if self._use_many_class:
            # Output coding keeps no fitted network: every code row is fit at predict time on this device.
            return self.model.estimator._params["device"]
        return self.model.device_

    def _set_device(self, device: str):
        if self._use_many_class:
            self.model.estimator._params["device"] = device
        else:
            self.model.to(device)

    def _ag_params(self) -> set[str]:
        return super()._ag_params() | {"many_class_threshold"}

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


def prefetch_weights() -> str:
    """Fetch both networks at the immutable Hugging Face revision pinned in the installed package."""
    import os
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from lightpfn.checkpoint import pretrained_spec, validate_pretrained_pin

    _require_lightpfn_151()
    local = os.environ.get("LIGHTPFN_WEIGHTS_DIR")
    if local:
        for task in ("classifier", "regressor"):
            for filename in ("config.json", "model.safetensors"):
                if not (Path(local) / task / filename).is_file():
                    raise FileNotFoundError(Path(local) / task / filename)
        return str(Path(local))
    spec = pretrained_spec()
    revision = validate_pretrained_pin()
    return snapshot_download(
        spec["repo_id"],
        revision=revision,
        allow_patterns=[
            f"{task}/{filename}"
            for task in ("classifier", "regressor")
            for filename in ("config.json", "model.safetensors")
        ],
    )
