from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.core.constants import REGRESSION
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabarena.models._fallbacks import ladder

if TYPE_CHECKING:
    import pandas as pd


def _released_weights() -> tuple[str, str]:
    from lightpfn import __version__
    from lightpfn.checkpoint import pretrained_spec, validate_pretrained_pin

    if __version__ != "2.0.1":
        raise ImportError("LightPFN-2 requires lightpfn==2.0.1. Install tabarena[lightpfn_2].")
    return pretrained_spec()["repo_id"], validate_pretrained_pin()


#: The wrapper's own hyperparameter, not the library's: a cached fit moves its encoded contexts to host memory.
HOST_CONTEXTS = "host_contexts"


def offload_contexts(model) -> int:
    """Move the encoded training contexts of a fitted estimator to host memory, with those of its class hierarchies.

    Statistics that members share stay shared. Prediction then streams each member's context to the device the
    estimator was fitted on, as it does after the library's own offload when that device runs short.

    Returns:
        The number of estimators whose contexts moved.
    """
    import torch

    engine = getattr(model, "regressor_", model)
    estimators = [engine, *(engine._hier_estimators() if hasattr(engine, "_hier_estimators") else ())]
    moved = 0
    for estimator in estimators:
        members = getattr(estimator, "members_", None) or []
        if not members:
            continue
        shared = {
            id(tensor) for member in members for tensor in member[-1].stats.values() if isinstance(tensor, torch.Tensor)
        }
        estimator._offload_contexts(0, shared_ids=shared or None)
        # The memo maps each moved tensor to its copy; it would keep the device tensors alive.
        estimator._host_memo = {}
        moved += 1
    return moved


def _context_storage(value, *, tensors: bool):
    """Convert training arrays and row index plans to tensors for AutoGluon's sidecar."""
    import torch

    if isinstance(value, np.ndarray) and tensors:
        return torch.from_numpy(value)
    if isinstance(value, torch.Tensor) and not tensors:
        return value.cpu().numpy()
    if isinstance(value, tuple | list):
        return type(value)(_context_storage(item, tensors=tensors) for item in value)
    return value


class LightPFN2Model(AbstractTorchModel):
    """Synthetic-pretrained tabular foundation models for classification and quantile regression.

    Paper `LightPFN 2: Hub-and-Spoke In-Context Learning for Tables with Millions of Rows`
    (https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf) by Giorgio Ottoboni.
    Code and weights are Apache-2.0 (https://github.com/GioOtto/LightPFN).

    The estimators handle categoricals and missing values natively. The classifier uses the library's
    multiclass decomposition and class hierarchies. Regression returns the predictive mean.
    The library prepares a training context with frozen weights and exposes no validation or fit time
    limit, so the wrapper has no use for ``X_val``, ``y_val`` or ``time_limit``. The benchmark config
    encodes contexts at out-of-fold prediction for fold models and at fit for the refit model.

    A cached fit keeps the encoded contexts where the library leaves them, mostly on the GPU, and they load back
    there with the model. Above 10 classes the classifier fits 3 class hierarchies whose nodes hold contexts of
    their own (about 7 times the bytes per training row at 11 classes), which can fill the card when the model
    loads for prediction. ``host_contexts=True`` moves every context to host memory at the end of the fit
    (:func:`offload_contexts`), and prediction streams them to the GPU one estimator at a time; the predictions
    are the same. A fit runs without it; it is the first fallback step, the second also caps the context at the
    library's flat 200,000 rows (``fallbacks``).
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``). It repeats the pin of
    #: the library version in ``pip_extra`` (``lightpfn/pretrained.json``); after a library bump that moves the pin,
    #: certify's ``pinned_files`` gate fails and prints the new line. ``refs`` is empty: every read of the library
    #: names the commit, and LightPFN reads another commit of the repository under its branch name.
    hub_weights = (
        {
            "repo": "ueuegio/LightPFN",
            "commit": "9bada8372358f06ff6db9a4e283f59c6928929ba",
            "files": (
                "classifier/config.json",
                "classifier/model.safetensors",
                "regressor/config.json",
                "regressor/model.safetensors",
            ),
            "refs": (),
        },
    )
    ag_key = "TA-LIGHTPFN-2"
    ag_name = "TA-LightPFN-2"
    ag_priority = 65
    seed_name = "random_state"
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "lightpfn.sklearn",
        "lightpfn.regressor",
        "lightpfn.checkpoint",
        "lightpfn.multiclass",
        "safetensors.torch",
    )
    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 0
    _default_auxiliary_params_extra = {"valid_raw_types": ["int", "float", "category"], "max_classes": None}
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=(
            "lightpfn.sklearn:LightPFNClassifier._initialize_backend",
            "lightpfn.regressor:LightPFNRegressor._initialize_backend",
        ),
        key=("checkpoint", "repo_id", "revision", "fold", "cache_dir", "local_files_only"),
        disabled_by=("model",),
    )
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}
    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the least
    #: reduction first: the contexts in host memory (no reduction), then also at most 200,000 context rows, the
    #: library's flat size that its automatic size raises to up to 500,000 rows on a large card.
    fallbacks: ClassVar[tuple[dict, ...]] = ladder(
        {HOST_CONTEXTS: True},
        {"max_context": 200_000},
    )
    # The dummy fit builds the shared networks and their fp16 view; the Triton kernels compile in `warmup`.
    warmup_dummy_fit_kwargs: ClassVar[dict] = {"n_rows": 25_000}

    @classmethod
    def warmup(
        cls,
        *,
        problem_type: str | None = None,
        num_gpus: float | None = None,
        hyperparameters: dict | None = None,
        **kwargs,
    ) -> None:
        """Compile the library's Triton kernels with ``lightpfn.warmup`` before the timed fits.

        The CUDA kernels specialize on compile-time flags (estimator views, row permutations, categorical
        columns, cached or one-pass contexts) and on coarse shape classes (narrow or wide tables, short or
        long contexts), so a single dummy fit leaves variants that would compile inside a timed fit on a
        fresh node. ``lightpfn.warmup`` fits and predicts synthetic tables from a fixed seed that cover the
        variants the default configuration reaches, and leaves the global NumPy and PyTorch random states unchanged.
        """
        from tabarena.models.warmup import warmup_torch

        cuda = None if num_gpus is None else num_gpus > 0
        warmup_torch(cuda=cuda)
        if cuda is False:
            return
        import torch

        if not torch.cuda.is_available():
            return
        from lightpfn import warmup

        repo_id, revision = _released_weights()
        weights = {"repo_id": repo_id, "revision": revision}
        warmup(
            "cuda",
            classification=problem_type != REGRESSION,
            regression=problem_type in (None, REGRESSION),
            n_estimators=int((hyperparameters or {}).get("n_estimators", 8)),
            classifier_kwargs=weights,
            regressor_kwargs=weights,
        )

    def fit(self, **kwargs):
        # Keep an explicit CPU allocation when AutoGluon applies the GPU resource preference.
        self._fit_num_gpus_requested = kwargs.get("num_gpus")
        try:
            return super().fit(**kwargs)
        finally:
            self.__dict__.pop("_fit_num_gpus_requested", None)

    def _set_default_params(self):
        self._set_default_param_value("n_estimators", 8)
        self._set_default_param_value(HOST_CONTEXTS, False)

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs):
        import torch
        from lightpfn.device import resolve_device
        from lightpfn.regressor import LightPFNRegressor
        from lightpfn.sklearn import LightPFNClassifier

        repo_id, revision = _released_weights()
        if getattr(self, "_fit_num_gpus_requested", None) == 0:
            num_gpus = 0
        params = self._get_model_params()
        host_contexts = bool(params.pop(HOST_CONTEXTS, False))
        if all(params.get(name) is None for name in ("model", "checkpoint", "repo_id", "revision")):
            # Pass the package pin explicitly so its environment-based checkpoint override is bypassed.
            params.update(repo_id=repo_id, revision=revision)
        requested = params.get("device")
        device = (
            self._resolve_fit_device(num_gpus=num_gpus) if requested in (None, "auto") else resolve_device(requested)
        )
        if str(device).startswith("cuda") and num_gpus <= 0:
            raise ValueError("An explicit CUDA device requires num_gpus > 0.")
        if str(device).startswith("vulkan"):
            raise ValueError("LightPFN-2 benchmarking requires a PyTorch CPU or CUDA/ROCm device.")
        self.device = device
        self._inference_threads = num_cpus
        self.__dict__.pop("_cuda_precision", None)

        previous_threads = torch.get_num_threads()
        previous_rng = torch.random.get_rng_state()
        try:
            torch.set_num_threads(num_cpus)
            params.update(device=device, n_threads=None)
            estimator = LightPFNRegressor if self.problem_type == REGRESSION else LightPFNClassifier
            self.model = estimator(**params).fit(self.preprocess(X), np.asarray(y))
            engine = getattr(self.model, "regressor_", self.model)
            self.model._tabarena_context_inputs = {}
            input_names = (
                ("_uncached_data", "_uncached_y", "_row_sets")
                if self.problem_type == REGRESSION
                else ("_uncached_data",)
            )
            for name in input_names:
                self.model._tabarena_context_inputs[name] = _context_storage(getattr(engine, name), tensors=True)
                setattr(engine, name, None)
            decomp = getattr(engine, "decomp_", None)
            if decomp is not None and decomp["X"] is not None:
                # The refit classifier keeps a training table for its auxiliary binary members.
                self.model._tabarena_decomp_data = _context_storage((decomp["X"], decomp["y"]), tensors=True)
                decomp["X"] = decomp["y"] = None
            if host_contexts and offload_contexts(self.model) and torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            torch.random.set_rng_state(previous_rng)
            torch.set_num_threads(previous_threads)

    def _predict_proba(self, X, **kwargs):
        import torch

        engine = getattr(self.model, "regressor_", self.model)
        stored_inputs = self.model._tabarena_context_inputs
        inputs = {name: _context_storage(value, tensors=False) for name, value in stored_inputs.items()}
        decomp_data = getattr(self.model, "_tabarena_decomp_data", None)
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self._inference_threads)
            for name, value in inputs.items():
                setattr(engine, name, value)
            if decomp_data is not None:
                engine.decomp_["X"], engine.decomp_["y"] = _context_storage(decomp_data, tensors=False)
            if self.problem_type == REGRESSION:
                return super()._predict_proba(X, **kwargs)
            proba = self.model.predict_proba(self.preprocess(X, **kwargs))
            ordered = np.zeros((len(X), self.num_classes), dtype=proba.dtype)
            ordered[:, self.model.classes_.astype(int)] = proba
            return self._convert_proba_to_unified_form(ordered)
        finally:
            for name, value in inputs.items():
                current = getattr(engine, name)
                if current is not value:  # CUDA OOM recovery can replace the fitted input plan.
                    stored_inputs[name] = _context_storage(current, tensors=True)
                setattr(engine, name, None)
            if decomp_data is not None:
                engine.decomp_["X"] = engine.decomp_["y"] = None
            torch.set_num_threads(previous_threads)

    def _clear_fp16_views(self):
        """Detach derived projections before AutoGluon traverses the estimator's graph."""
        if self.model is None:
            return
        if self.problem_type == REGRESSION:
            self.model.regressor_.__dict__.pop("_fp16_net", None)
        else:
            # Also clears every node of a fitted class hierarchy.
            self.model._clear_fp16_net()

    def __getstate__(self):
        # Developer fix for LightPFN 2.0.x. AutoGluon's shared-weight pickle bypasses the
        # estimators' pickle hooks. Clear their lazy fp16 views before locating the shared
        # network. A public method to discard these views would remove the private calls.
        self._clear_fp16_views()
        return super().__getstate__()

    def get_device(self) -> str:
        return self.model.device_

    def set_device(self, device: str):
        device = str(device)
        engine = getattr(self.model, "regressor_", self.model)
        already_on_device = device == engine.fit_device_ == self.model.device_
        normalize_cpu_precision = device == "cpu" and engine.precision_ == "fp16"
        if engine.precision_ == "fp16":
            self._cuda_precision = "fp16"
        self._clear_fp16_views()
        super().set_device(device)
        if self._shared_state is not None and (not already_on_device or normalize_cpu_precision):
            # On a device change the library updates context precision and aliases. On a same-device
            # reload, leave host-offloaded parts in place so prediction can stream them as before.
            self._set_device(device)
        if device.startswith("cuda") and getattr(self, "_cuda_precision", None) == "fp16":
            engine.precision_ = "fp16"

    def _set_device(self, device: str):
        self.model.to(device)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


def prefetch_weights() -> str:
    """Fetch both released networks at the immutable revision pinned in the package."""
    from huggingface_hub import snapshot_download

    repo_id, revision = _released_weights()
    return snapshot_download(
        repo_id,
        revision=revision,
        allow_patterns=[
            f"{task}/{filename}"
            for task in ("classifier", "regressor")
            for filename in ("config.json", "model.safetensors")
        ],
    )
