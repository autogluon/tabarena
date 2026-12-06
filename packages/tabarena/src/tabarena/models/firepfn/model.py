from __future__ import annotations

import copy
import functools
import logging
from typing import TYPE_CHECKING, ClassVar

from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

logger = logging.getLogger(__name__)

HF_REPO_ID = "LUHAI/FirePFN"
HF_FILENAME = "fire-pfn.ckpt"
#: Hub commit of the released checkpoint, the revision ``firepfn==0.0.1a0`` pins in ``firepfn.loading``.
#: ``fire-pfn.ckpt`` is unchanged since its upload in 64989b6 (2026-11-24); later commits touch the model card.
HF_REVISION = "30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6"

#: Hyperparameters of the authors' DataFrame encoding (``firepfn.encoding.make_dataframe_classifier``);
#: every other hyperparameter goes to ``FirePFNClassifier``.
_ENCODING_PARAMS = ("target_encode_min_levels", "id_guard")


@functools.cache
def prefetch_weights() -> str:
    """Download the pinned checkpoint into the Hugging Face cache and return its local path (once per process)."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, revision=HF_REVISION)


def _drop_library_network_cache() -> None:
    """Empty ``firepfn.classifier._model_cache``, so the next fit's network comes through ``load_model``.

    Developer fix (firepfn 0.0.1a0): ``FirePFNClassifier._load_model`` keeps the network in a module-level
    dict per process and calls ``firepfn.loading.load_model`` only on a miss, so from the second fit in a
    process the shared-weights loader never runs, the fit records no shared network and its pickle carries
    the whole network. With the dict empty every fit calls the loader, which the shared-weights registry
    serves from memory. The library could take a prebuilt network (``FirePFNClassifier(model=...)``) or
    drop the dict in favour of the caller's cache.
    """
    from firepfn import classifier

    classifier._model_cache.clear()


class FirePFNModel(AbstractTorchModel):
    """FirePFN, a tabular foundation model for in-context classification.

    A frozen Kumo-Tabular encoder (NVIDIA) embeds every row, a backbone of bidirectional Mamba-3,
    gated linear attention and Gated DeltaNet blocks mixes the context rows, and the query rows read
    the context through a cross-attention. Its cost is linear in the context rows. It predicts up to
    ten classes natively and more through a balanced class tree. The checkpoint was trained on
    synthetic tables of the TabICLv2 prior only.

    The wrapper runs the authors' recipe (``firepfn.eval.tabarena`` in the release): the DataFrame is
    encoded by ``firepfn.encoding.make_dataframe_classifier`` (ordinal codes for categorical columns;
    on binary tasks, out-of-fold target encoding of categorical columns with more than 500 levels,
    except date-like and entity-ID-like ones), then ``FirePFNClassifier`` with the package defaults:
    two ensemble members, at most 200 features selected by ANOVA F-score, at most 100,000 context rows
    (a stratified subset of larger training sets), bf16 autocast. Every step is fit on the training
    rows; the test rows only pass through the fitted transforms, and each query row reads the cached
    context on its own.

    ``fit`` encodes the context once per ensemble member and keeps that cache as torch tensors on the
    GPU, which AutoGluon writes to ``model_tensors.pt`` beside ``model.pkl``. The network is shared
    through ``shared_weights`` and kept out of the pickle. The library has no time-budget hook, so
    ``time_limit`` is not used; a fit is one forward pass over the context per ensemble member (and per
    class-tree node above ten classes), bounded by ``max_context_rows``. A time budget for
    ``FirePFNClassifier.fit`` is the upstream ask.

    Importing the network patches three things for the whole process: ``torch.nn.LayerNorm.forward``
    (row-chunked for tensors of more than 2**31 elements without grad, where torch 2.9 is wrong),
    mamba_ssm's fused ``_layer_norm_fwd`` (int32 row indexing) and the autotuners of five fla kernels
    (the unused ``NB`` key is bucketed to powers of two, so fewer context sizes trigger a new autotune).
    The results are unchanged up to chunking; the fla autotune runs inside the timed fit.

    The Mamba-3 and flash-linear-attention kernels are Triton kernels, so the model needs a CUDA GPU.

    Paper: FirePFN: Fast In-Context Representation Encoding for Scaling Tabular PFNs
    Authors: Felix Koch, Sasa Mladenovic, Marius Lindauer, Benjamin Tischler, Marcel Wever
    Codebase: https://github.com/LUH-AI/FirePFN
    License: BSD-3-Clause (code and FirePFN weights); the frozen Kumo-Tabular encoder inside the
        checkpoint is under OpenMDW-1.1
    """

    ag_key = "TA-FIREPFN"
    ag_name = "TA-FirePFN"
    ag_priority = 65
    seed_name = "random_state"

    _supported_problem_types = ["binary", "multiclass"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    gpu_required = True
    _default_auxiliary_params_extra = {
        # The library handles more than ten classes itself (balanced class tree).
        "max_classes": None,
    }
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
    }

    warmup_modules: ClassVar[tuple[str, ...]] = (
        "firepfn",
        "firepfn.classifier",
        "firepfn.class_tree",
        "firepfn.encoding",
        "firepfn.ensemble",
        "firepfn.loading",
        "firepfn.many_class",
        "firepfn.preprocessing",
        "firepfn.model",
        "firepfn.model.hydra2",
        "firepfn.model.deltanet",
        "firepfn.model.linear_attention",
        "firepfn.model.fla_autotune",
        "fla",
        "mamba_ssm",
        "sklearn.model_selection",
    )
    #: ``firepfn.loading.load_model(path, device)`` builds the network and returns ``(network, config)``;
    #: ``FirePFNClassifier._load_model`` calls it and ``fit`` never writes into the network. A module function,
    #: because the method sets no attribute (it returns the tuple, which ``fit`` stores), so a method loader
    #: would record nothing to keep out of the pickle.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(loader="firepfn.loading:load_model", key=("path",))
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}
    #: Category columns without categories in the training rows, dropped at fit and at predict.
    _empty_category_columns: tuple[str, ...] = ()

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        try:
            import firepfn  # noqa: F401
        except ImportError as err:
            logger.log(40, "\tFailed to import firepfn! Install it with the `firepfn` extra of tabarena.")
            raise err

        import torch
        from firepfn import FirePFNClassifier
        from firepfn.encoding import make_dataframe_classifier

        from tabarena.models.warmup import configure_cuda_allocator

        configure_cuda_allocator()  # the authors' evaluation runs with expandable segments too
        device = self._resolve_fit_device(num_gpus=num_gpus)
        if device == "cpu":
            raise AssertionError("FirePFN needs a CUDA GPU (Triton kernels); the fit was given no GPU.")
        self.device = device

        params = self._get_model_params()
        encoding = {name: params.pop(name) for name in _ENCODING_PARAMS if name in params}
        if params.get("model_path") is None:
            params["model_path"] = prefetch_weights()
        params["device"] = device

        estimator = make_dataframe_classifier(
            FirePFNClassifier(**params),
            target_encode_min_levels=encoding.get("target_encode_min_levels", 500),
            skip_id_like=encoding.get("id_guard", True),
        )
        _drop_library_network_cache()
        X = self.preprocess(X, is_train=True)
        # The library's CPU work (feature selection, normalization, target encoding) runs in numpy and
        # torch; keep torch on the CPUs this fit was given.
        num_threads = torch.get_num_threads()
        torch.set_num_threads(max(1, int(num_cpus)))
        try:
            self.model = estimator.fit(X, y)
        finally:
            torch.set_num_threads(num_threads)

    def _set_default_params(self):
        # The package defaults of firepfn 0.0.1a0, stated here so a run records them.
        default_params = {
            "n_estimators": 2,
            "max_features": 200,
            "feature_selection": "f_classif_sub",
            "max_context_rows": 100_000,
            "softmax_temperature": 1.0,
            "many_class_strategy": "tree",
            "precision": "bf16",
            "target_encode_min_levels": 500,
            "id_guard": True,
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _preprocess(self, X: pd.DataFrame, is_train: bool = False, **kwargs) -> pd.DataFrame:
        import numpy as np
        import pandas as pd

        X = super()._preprocess(X, **kwargs)
        # Developer fix (firepfn 0.0.1a0): the library's ordinal encoder indexes an empty level array for a
        # category column without categories (`encoding._OrdinalEncoder.transform`, IndexError), which BeyondArena's
        # audiology_diagnosis reaches. In the training rows such a column holds only missing values, so dropping it
        # loses nothing. The columns are chosen once, at fit: the model-specific category generator keeps levels
        # unseen in training, so the same column can carry categories at predict and must still be dropped.
        # Upstream fix: https://github.com/LUH-AI/FirePFN/pull/5; drop this block once a release includes it.
        if is_train:
            self._empty_category_columns = tuple(
                c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype) and len(X[c].cat.categories) == 0
            )
        empty = [c for c in self._empty_category_columns if c in X.columns]
        if empty:
            X = X.drop(columns=empty)
        numeric = X.select_dtypes(include="number")
        if numeric.empty or not np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
            return X
        # FirePFN imputes NaN in the network; an infinite cell would break the column statistics of the
        # preprocessing, so it becomes a missing one.
        X = X.copy()
        X[numeric.columns] = numeric.replace([np.inf, -np.inf], np.nan)
        return X

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        import numpy as np

        X = self.preprocess(X, **kwargs)
        proba = self.model.predict_proba(X)
        # A fold can lack a class, and above ``max_context_rows`` the context subsample can drop a class with a
        # single row; the network then predicts only the classes its context holds. Map its columns through the
        # encoders' label encodings back to AutoGluon's ``0..K-1`` labels and place them there.
        labels = np.asarray(self._estimator().classes_)
        for layer in reversed(self._layers()[:-1]):
            if getattr(layer, "label_encoder_", None) is not None:
                labels = np.asarray(layer.label_encoder_.classes_)[labels.astype(int)]
        ordered = np.zeros((len(X), self.num_classes), dtype=np.float32)
        ordered[:, labels.astype(int)] = proba
        return self._convert_proba_to_unified_form(ordered)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def _estimate_memory_usage_static(cls, *, X: pd.DataFrame, **kwargs) -> int:
        """Host memory: the frame and its encoded copies plus the loaded checkpoint (the cache lives on the GPU)."""
        return int(4 * get_approximate_df_mem_usage(X).sum() + 2e9)

    # --- device ----------------------------------------------------------------------------------

    def _layers(self) -> list:
        """The DataFrame encoders from the outside in, then the ``FirePFNClassifier`` they wrap."""
        from firepfn import FirePFNClassifier

        layers = [self.model]
        while not isinstance(layers[-1], FirePFNClassifier):
            layers.append(layers[-1].estimator_)
        return layers

    def _estimator(self):
        """The ``FirePFNClassifier`` inside the DataFrame encoders."""
        return self._layers()[-1]

    def get_device(self) -> str:
        return str(self._estimator().device_)

    def _device_for_save(self) -> str | None:
        """Save the model where it is: it runs on a CUDA GPU only, so a copy of its cache to the CPU and back
        on every save would buy nothing.
        """
        return None

    def _set_device(self, device: str):
        import torch

        device = str(self.to_torch_device(device))
        estimator = self._estimator()
        estimator.device_ = device
        # An unshared fit holds the library's per-process network; a copy keeps every other fitted model on it.
        if next(estimator.model_.parameters()).device != torch.device(device):
            estimator.model_ = copy.deepcopy(estimator.model_).to(device)

        def move(obj):
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            if isinstance(obj, dict):
                return {key: move(value) for key, value in obj.items()}
            if isinstance(obj, list):
                return [move(value) for value in obj]
            if isinstance(obj, tuple):
                return tuple(move(value) for value in obj)
            return obj

        if estimator.state_ is not None:
            estimator.state_ = move(estimator.state_)
        nodes = [estimator.tree_] if estimator.tree_ is not None else []
        while nodes:
            node = nodes.pop()
            node.state = move(node.state)
            nodes.extend(node.children)
