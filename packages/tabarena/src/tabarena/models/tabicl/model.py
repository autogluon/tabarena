from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular import __version__
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

#: The Hub repository of the TabICL checkpoints and the commit TabArena-v0.2 runs read. The library downloads a
#: checkpoint by its file name from the branch ``main``; a run with a mirror resolves that name to this commit.
_HF_REPO = "jingang/TabICL"
_HF_COMMIT = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"


class TabICLModelBase(AbstractTorchModel):
    """TabICL is a foundation model for tabular data using in-context learning
    that is scalable to larger datasets than TabPFNv2. It is pretrained purely on synthetic data.
    TabICL currently only supports classification tasks.

    TabICL is one of the top performing methods overall on TabArena-v0.1: https://tabarena.ai

    Paper: TabICL: A Tabular Foundation Model for In-Context Learning on Large Data
    Authors: Jingang Qu, David Holzmüller, Gaël Varoquaux, Marine Le Morvan
    Codebase: https://github.com/soda-inria/tabicl
    License: BSD-3-Clause
    """

    ag_key = "NOTSET"
    warmup_modules: ClassVar[tuple[str, ...]] = ("tabicl",)
    ag_name = "NOTSET"
    ag_priority = 65
    seed_name = "random_state"

    default_classification_model: str | None = None
    default_regression_model: str | None = None
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    minimum_num_gpus = 1
    #: TabICL builds its network inside ``_load_model``, which ``fit`` calls. The first fit of a
    #: checkpoint in the process builds it; every later estimator of that checkpoint and device
    #: reuses it. A key-value cache writes the training context into the network, so that
    #: configuration builds its own.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=("tabicl:TabICLClassifier._load_model", "tabicl:TabICLRegressor._load_model"),
        key=("checkpoint_version", "model_path"),
        disabled_by=("kv_cache",),
    )
    #: TabICL v1.1 and v2 are registered separately; each owns its ``share_weights`` class setting.
    class_settings_per_subclass = True
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}

    def get_model_cls(self):
        if self.problem_type in ["binary", "multiclass"]:
            from tabicl import TabICLClassifier

            model_cls = TabICLClassifier
        else:
            from tabicl import TabICLRegressor

            model_cls = TabICLRegressor
        return model_cls

    def get_checkpoint_version(self, hyperparameter: dict) -> str:
        clf_checkpoint = self.default_classification_model
        reg_checkpoint = self.default_regression_model

        # Resolve HPO
        if "checkpoint_version" in hyperparameter:
            if isinstance(hyperparameter["checkpoint_version"], str):
                clf_checkpoint = hyperparameter["checkpoint_version"]
                reg_checkpoint = hyperparameter["checkpoint_version"]
            elif isinstance(hyperparameter["checkpoint_version"], tuple):
                clf_checkpoint = hyperparameter["checkpoint_version"][0]
                reg_checkpoint = hyperparameter["checkpoint_version"][1]
            else:
                raise ValueError(
                    "checkpoint_version hyperparameter must be either a string or a tuple of two strings (clf, reg).",
                )

        if self.problem_type in ["binary", "multiclass"]:
            return clf_checkpoint

        return reg_checkpoint

    # TODO: is this still correct for TabICLv2?
    @staticmethod
    def _get_batch_size(n_cells: int):
        if n_cells <= 4_000_000:
            return 8
        if n_cells <= 6_000_000:
            return 4
        if n_cells <= 500_000_000:
            return 2
        return 1

    @staticmethod
    def _get_n_estimators_override(n_rows: int) -> int | None:
        # Avoid OOM and time issues
        if n_rows >= 700_000:
            return 1
        return None

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        try:
            import tabicl  # noqa: F401
        except ImportError as err:
            logger.log(
                40,
                f"\tFailed to import tabicl! To use the TabICL model, "
                f"do: `pip install autogluon.tabular[tabicl]=={__version__}`.",
            )
            raise err

        from torch.cuda import is_available

        device = "cuda" if num_gpus != 0 else "cpu"
        if (device == "cuda") and (not is_available()):
            # FIXME: warn instead and switch to CPU.
            raise AssertionError(
                "Fit specified to use GPU, but CUDA is not available on this machine. "
                "Please switch to CPU usage instead.",
            )

        model_cls = self.get_model_cls()
        hyp = self._get_model_params()
        hyp["batch_size"] = hyp.get(
            "batch_size",
            self._get_batch_size(X.shape[0] * X.shape[1]),
        )
        hyp["checkpoint_version"] = self.get_checkpoint_version(hyperparameter=hyp)

        n_estimators_override = self._get_n_estimators_override(n_rows=X.shape[0])
        if n_estimators_override is not None:
            hyp["n_estimators"] = n_estimators_override

        # Unique per-instance offload dir inside the OS tempdir (node-local on
        # clusters). tabicl removes the offloaded files itself;
        # the empty dir is left to the OS tempdir reaper.
        disk_offload_dir = tempfile.mkdtemp(prefix="tabicl_")

        self.model = model_cls(
            **hyp,
            device=device,
            n_jobs=num_cpus,
            disk_offload_dir=disk_offload_dir,
            verbose=X.shape[0] > 250_000,
            inference_config=dict(COL_CONFIG=dict(cpu_safety_factor=0.75)),
        )
        X = self.preprocess(X, y=y)
        self.model = self.model.fit(
            X=X,
            y=y,
        )

    # TODO: move memory estimate to specific models below.
    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X: pd.DataFrame,
        hyperparameters: dict | None = None,
        **kwargs,
    ) -> int:
        """Heuristic memory estimate that is very primitive.
        Can be vastly improved.
        """
        if hyperparameters is None:
            hyperparameters = {}

        dataset_size_mem_est = 3 * get_approximate_df_mem_usage(X).sum()  # roughly 3x DataFrame memory size
        baseline_overhead_mem_est = 1e9  # 1 GB generic overhead

        n_rows = X.shape[0]
        n_features = X.shape[1]
        batch_size = hyperparameters.get(
            "batch_size",
            cls._get_batch_size(X.shape[0] * X.shape[1]),
        )
        embedding_dim = 128
        bytes_per_float = 4
        model_mem_estimate = 2 * batch_size * embedding_dim * bytes_per_float * (4 + n_rows) * n_features

        model_mem_estimate *= 1.3  # add 30% buffer

        # TODO: Observed memory spikes above expected values on large datasets, increasing mem estimate to compensate
        model_mem_estimate *= 2.0  # Note: 1.5 is not large enough, still gets OOM

        return model_mem_estimate + dataset_size_mem_est + baseline_overhead_mem_est

    @classmethod
    def _get_default_ag_args_ensemble(cls, **kwargs) -> dict:
        """Set fold_fitting_strategy to sequential_local,
        as parallel folding crashes if model weights aren't pre-downloaded.
        """
        default_ag_args_ensemble = super()._get_default_ag_args_ensemble(**kwargs)
        extra_ag_args_ensemble = {
            "fold_fitting_strategy": "sequential_local",
            "refit_folds": True,  # Better to refit the model for faster inference and similar quality as the bag.
            "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
        }
        default_ag_args_ensemble.update(extra_ag_args_ensemble)
        return default_ag_args_ensemble

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @staticmethod
    def checkpoint_search_space() -> list[str | tuple[str, str]]:
        raise NotImplementedError("This method must be implemented in the subclass.")

    @classmethod
    def prefetch_weights(cls) -> list[Path]:
        """Download this variant's checkpoints and return their paths in the Hugging Face cache.

        Self-describing: iterates ``cls.checkpoint_search_space()`` (so the v1 and v2 wrappers each
        warm their own checkpoints) and loads every checkpoint it names, the classifier and, for a
        ``(classifier, regressor)`` entry, the regressor too, which downloads a missing file. The
        paths let the node staging and the SkyPilot seeding copy exactly these files, so an offline
        worker also finds the regressor checkpoint.
        """
        from tabicl import TabICLClassifier, TabICLRegressor

        paths: list[Path] = []
        for entry in cls.checkpoint_search_space():
            clf_checkpoint, reg_checkpoint = entry if isinstance(entry, tuple) else (entry, None)
            classifier = TabICLClassifier(checkpoint_version=clf_checkpoint)
            classifier._load_model()
            paths.append(Path(classifier.model_path_))
            if reg_checkpoint is not None:
                regressor = TabICLRegressor(checkpoint_version=reg_checkpoint)
                regressor._load_model()
                paths.append(Path(regressor.model_path_))
        return paths

    def get_device(self) -> str:
        return self.model.device_.type

    # TODO: Better to have an official TabICL method for this
    def _set_device(self, device: str):
        device = self.to_torch_device(device)
        self.model.device_ = device
        self.model.device = self.model.device_.type
        self.model.model_ = self.model.model_.to(self.model.device_)
        self.model.inference_config_.COL_CONFIG.device = self.model.device_
        self.model.inference_config_.ROW_CONFIG.device = self.model.device_
        self.model.inference_config_.ICL_CONFIG.device = self.model.device_


class TabICLModel(TabICLModelBase):
    """TabICLv1.1 model as used on TabArena."""

    ag_key = "TA-TABICL"
    ag_name = "TA-TabICL"

    default_classification_model: str | None = "tabicl-classifier-v1.1-20250506.ckpt"
    _supported_problem_types = ["binary", "multiclass"]
    #: The Hub commit a TabArena-v0.2 run reads the checkpoints from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": _HF_REPO,
            "commit": _HF_COMMIT,
            "files": ("tabicl-classifier-v1.1-20250506.ckpt", "tabicl-classifier-v1-20250208.ckpt"),
        },
    )

    @staticmethod
    def checkpoint_search_space() -> list[str]:
        return [
            "tabicl-classifier-v1.1-20250506.ckpt",
            "tabicl-classifier-v1-20250208.ckpt",
        ]

    def _set_default_params(self):
        default_params = {
            "n_estimators": 32,  # default of TabICLv1
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)


class TabICLv2Model(TabICLModelBase):
    """TabICLv2 model as used on TabArena."""

    ag_key = "TA-TABICLv2"
    ag_name = "TA-TabICLv2"

    default_classification_model: str | None = "tabicl-classifier-v2-20260212.ckpt"
    default_regression_model: str | None = "tabicl-regressor-v2-20260212.ckpt"
    _supported_problem_types = ["binary", "multiclass", "regression"]
    #: The Hub commit a TabArena-v0.2 run reads the checkpoints from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": _HF_REPO,
            "commit": _HF_COMMIT,
            "files": ("tabicl-classifier-v2-20260212.ckpt", "tabicl-regressor-v2-20260212.ckpt"),
        },
    )

    # TODO: search over v1 checkpoints too?
    @staticmethod
    def checkpoint_search_space() -> list[tuple[str, str]]:
        return [
            (
                "tabicl-classifier-v2-20260212.ckpt",
                "tabicl-regressor-v2-20260212.ckpt",
            ),
        ]

    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X: pd.DataFrame,
        hyperparameters: dict | None = None,
        **kwargs,
    ) -> int:
        """Memory estimate for v2 and large data is not supported yet.
        We ignore it for now, moreover as we refit_folds=True, there is no benefit yet.

        Problems are: GPU memory est, how to handle off-loading logic, ...
        """
        dataset_size_mem_est = 3 * get_approximate_df_mem_usage(X).sum()
        baseline_overhead_mem_est = 1e9  # 1 GB generic overhead
        return dataset_size_mem_est + baseline_overhead_mem_est
