from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.core.models.abstract import SharedWeights
from autogluon.features.generators import LabelEncoderFeatureGenerator
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabarena.models._tabpfn_checkpoints import checkpoint_dir, declare_weights
from tabarena.utils.wrapper_utils import import_many_class_classifier

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

logger = logging.getLogger(__name__)

_HAS_LOGGED_TABPFN_LICENSE: bool = False


def _mutates_network(params: Mapping[str, Any]) -> bool:
    """Whether tabpfn writes into or casts the network under these estimator parameters.

    ``fit_mode="fit_with_cache"`` writes the train-set representation into the module, and a
    ``torch.dtype`` ``inference_precision`` makes the per-device model cache cast the module in
    place; such a fit builds its own network.
    """
    if params.get("fit_mode", "fit_preprocessors") != "fit_preprocessors":
        return True
    return not isinstance(params.get("inference_precision", "auto"), str)


class TabPFNModel(AbstractTorchModel):
    """TabPFN-2.5 is a tabular foundation model that is developed and maintained by PriorLabs: https://priorlabs.ai/.

    This class is an abstract template for various TabPFN versions as subclasses.

    Paper: Accurate predictions on small data with a tabular foundation model
    Authors: Noah Hollmann, Samuel Müller, Lennart Purucker, Arjun Krishnakumar, Max Körfer, Shi Bin Hoo, Robin Tibor Schirrmeister & Frank Hutter
    Codebase: https://github.com/PriorLabs/TabPFN
    License: https://github.com/PriorLabs/TabPFN/blob/main/LICENSE
    """

    ag_key = "NOTSET"
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "tabpfn",
        "tabpfn.model_loading",
        "tabpfn.finetuning.finetuned_classifier",
        "tabpfn.finetuning.finetuned_regressor",
        "tabpfn_extensions.many_class",
    )
    ag_name = "NOTSET"
    ag_priority = 105
    seed_name = "random_state"
    _supported_problem_types = ["binary", "multiclass", "regression"]

    fixed_random_state: int | None = None
    """If not None, this fixes the random state to a static value to avoid that the
    validation score is misleading for the refit model."""

    custom_model_dir: str | None = None
    default_classification_model: str | None = "NOTSET"
    default_regression_model: str | None = "NOTSET"
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    minimum_num_gpus = 1
    #: The v2 checkpoints' classification head is ten classes wide. Above ``many_class_threshold`` the fit
    #: wraps the estimator in the ``ManyClassClassifier`` of tabpfn-extensions (output coding over that many
    #: symbols, one estimator per code row), so there is no ``max_classes`` cap.
    _default_auxiliary_params_extra = {"max_classes": None, "many_class_threshold": 10}
    #: tabpfn builds its network inside ``_initialize_model_variables``, which ``fit`` calls; one
    #: build per checkpoint, inference settings and device per process. The settings are in the key
    #: because the same call resolves them (``inference_config_``, ``softmax_temperature_``, ...) and
    #: a sharing fit takes over everything the call set. ``n_estimators`` is not: tabpfn reads it there
    #: only to compare several checkpoints. A fit whose configuration writes into the network (a
    #: differentiable input, another fit mode, a forced dtype) builds its own, and so does one with
    #: ``presets``, which the key cannot name because tabpfn before 10.3 has no such argument.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=(
            "tabpfn.classifier:TabPFNClassifier._initialize_model_variables",
            "tabpfn.regressor:TabPFNRegressor._initialize_model_variables",
        ),
        key=(
            "model_path",
            "inference_config",
            "inference_precision",
            "softmax_temperature",
            "average_before_softmax",
        ),
        disabled_by=("differentiable_input", "presets", _mutates_network),
    )
    #: The TabPFN versions are registered separately; each owns its ``share_weights`` class setting.
    class_settings_per_subclass = True
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._feature_generator = None
        self._cat_features = None
        self._cat_indices = None

    def _preprocess(self, X: pd.DataFrame, is_train=False, **kwargs) -> pd.DataFrame:
        X = super()._preprocess(X, **kwargs)

        if is_train:
            self._cat_indices = []

            # X will be the training data.
            self._feature_generator = LabelEncoderFeatureGenerator(verbosity=0)
            self._feature_generator.fit(X=X)

        # This converts categorical features to numeric via stateful label encoding.
        if self._feature_generator.features_in:
            X = X.copy()
            X[self._feature_generator.features_in] = self._feature_generator.transform(
                X=X,
            )

            if is_train:
                # Detect/set cat features and indices
                if self._cat_features is None:
                    self._cat_features = self._feature_generator.features_in[:]
                self._cat_indices = [X.columns.get_loc(col) for col in self._cat_features]

        return X

    # FIXME: Crashes during model download if bagging with parallel fit.
    #  Consider adopting same download logic as TabPFNMix which doesn't crash during model download.
    # FIXME: Maybe support child_oof somehow with using only one model and being smart about inference time?
    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        num_cpus: int = 1,
        num_gpus: int = 0,
        time_limit: float | None = None,
        **kwargs,
    ):
        time.time()

        from torch.cuda import is_available

        is_classification = self.problem_type in ["binary", "multiclass"]

        device = "cuda" if num_gpus != 0 else "cpu"
        if (device == "cuda") and (not is_available()):
            # FIXME: warn instead and switch to CPU.
            raise AssertionError(
                "Fit specified to use GPU, but CUDA is not available on this machine. "
                "Please switch to CPU usage instead.",
            )

        X = self.preprocess(X, y=y, is_train=True)

        hps = self._get_model_params()
        hps["device"] = device
        hps["n_jobs"] = num_cpus
        hps["categorical_features_indices"] = self._cat_indices

        # Resolve preprocessing
        if "preprocessing/scaling" in hps:
            hps["inference_config/PREPROCESS_TRANSFORMS"] = [
                {
                    "name": scaler,
                    "global_transformer_name": hps.pop("preprocessing/global", None),
                    "categorical_name": hps.pop(
                        "preprocessing/categoricals",
                        "numeric",
                    ),
                    "append_original": hps.pop("preprocessing/append_original", True),
                }
                for scaler in hps["preprocessing/scaling"]
            ]
        for k in [
            "preprocessing/scaling",
            "preprocessing/categoricals",
            "preprocessing/append_original",
            "preprocessing/global",
        ]:
            hps.pop(k, None)

        # Remove task specific HPs
        if is_classification:
            hps.pop("inference_config/REGRESSION_Y_PREPROCESS_TRANSFORMS", None)
        else:
            hps.pop("balance_probabilities", None)

        # Resolve model_path
        if self.custom_model_dir is not None:
            model_dir = Path(self.custom_model_dir)
        else:
            model_dir = checkpoint_dir()
        clf_path, reg_path = hps.pop(
            "zip_model_path",
            [self.default_classification_model, self.default_regression_model],
        )
        model_path = clf_path if is_classification else reg_path
        if model_path is not None:
            hps["model_path"] = model_dir / model_path

        # Resolve inference_config
        inference_config = {
            _k: v for k, v in hps.items() if k.startswith("inference_config/") and (_k := k.split("/")[-1])
        }
        if inference_config:
            hps["inference_config"] = inference_config
        for k in list(hps.keys()):
            if k.startswith("inference_config/"):
                del hps[k]

        # Resolve finetuning config
        finetuning_config = {
            _k: v for k, v in hps.items() if k.startswith("finetuning_config/") and (_k := k.split("/")[-1])
        }
        for k in list(hps.keys()):
            if k.startswith("finetuning_config/"):
                del hps[k]

        # Resolve many_class config
        many_class_config = {
            _k: v for k, v in hps.items() if k.startswith("many_class/") and (_k := k.split("/", 1)[1])
        }
        for k in list(hps.keys()):
            if k.startswith("many_class/"):
                del hps[k]

        use_finetuning = hps.pop("use_finetuning", False)

        hps = self._adjust_hyperparameters_for_large_data(X=X, hps=hps, is_classification=is_classification)

        if not use_finetuning:
            from tabpfn import TabPFNClassifier, TabPFNRegressor

            if self.fixed_random_state is not None:
                hps[self.seed_name] = self.fixed_random_state

            # Use ICL, fit preprocessing only
            model_base = TabPFNClassifier if is_classification else TabPFNRegressor
            self.model = model_base(**hps)

            # Wrap with ManyClassClassifier for datasets with more classes than the head
            many_class_threshold = self.params_aux.get("many_class_threshold", 10)
            if is_classification and self.num_classes is not None and self.num_classes > many_class_threshold:
                ManyClassClassifier = import_many_class_classifier()

                self.model = ManyClassClassifier(
                    estimator=self.model,
                    alphabet_size=many_class_threshold,
                    random_state=hps.get(self.seed_name, 0),
                    **many_class_config,
                )

            self.model = self.model.fit(
                X=X,
                y=y,
            )
        else:
            raise NotImplementedError(
                "Finetuning is not supported anymore for now due to other changes!.",
            )
            # TODO:
            #   Future Work for better performance:
            #   - set n_finetune_ctx_plus_query_samples and finetune_ctx_query_split_ratio
            #       and n_inference_subsample_samples automatically based on dataset size and VRAM
            #   - add adaptive early stopping
            #   - think more about n_estimators_*
            #   - custom logic for creating splits if not provided
            #   - think about refitting or using all data for finetuning during CV?
            #   - tune over finetuning HPs?
            #   - support custom eval metrics and callbacks?
            from tabpfn.finetuning.finetuned_classifier import FinetunedTabPFNClassifier
            from tabpfn.finetuning.finetuned_regressor import FinetunedTabPFNRegressor

            metric_map = {
                "roc_auc": "roc_auc",
                "log_loss": "log_loss",
                "rmse": "mse",
            }
            from tabarena.legacy.benchmark.task.metrics import normalize_eval_metric

            eval_metric = metric_map.get(normalize_eval_metric(self.stopping_metric.name))
            model_base = FinetunedTabPFNClassifier if is_classification else FinetunedTabPFNRegressor
            # Large default number to avoid stopping on it.
            epochs = finetuning_config.pop("epochs", 10_000)

            kwargs_name = "extra_classifier_kwargs" if is_classification else "extra_regressor_kwargs"
            finetuning_config[kwargs_name] = hps

            if X_val is not None:
                X_val = self.preprocess(X=X_val, is_train=False)

            self.model = model_base(
                epochs=epochs,
                time_limit=time_limit,
                device=device,
                random_state=hps["random_state"],
                eval_metric=eval_metric,
                **finetuning_config,
            )
            self.model = self.model.fit(
                X=X,
                y=y,
                X_val=X_val,
                y_val=y_val,
                output_dir=Path(self.path) / "tmp_model",
            )

    def _set_default_params(self):
        default_params = {
            "ignore_pretraining_limits": True,  # to ignore warnings and size limits
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _ag_params(self) -> set[str]:
        return super()._ag_params() | {"many_class_threshold"}

    def _get_base_tabpfn_model(self):
        """Unwrap ManyClassClassifier to get the underlying TabPFN estimator."""
        try:
            ManyClassClassifier = import_many_class_classifier()
        except ImportError:
            return self.model
        if isinstance(self.model, ManyClassClassifier):
            return self.model.estimator
        return self.model

    def get_device(self) -> str:
        base = self._get_base_tabpfn_model()
        if hasattr(base, "devices_"):
            return base.devices_[0].type
        # When wrapped in ManyClassClassifier, the base estimator is not fitted
        # and devices_ is not available. Fall back to the constructor device param.
        return base.device

    def _set_device(self, device: str):
        self._get_base_tabpfn_model().to(device)

    @classmethod
    def _get_default_ag_args_ensemble(cls, **kwargs) -> dict:
        """Set fold_fitting_strategy to sequential_local,
        as parallel folding crashes if model weights aren't pre-downloaded.
        """
        default_ag_args_ensemble = super()._get_default_ag_args_ensemble(**kwargs)
        extra_ag_args_ensemble = {
            # FIXME: Find a work-around to avoid crash if parallel and weights are not downloaded
            "fold_fitting_strategy": "sequential_local",
            "refit_folds": default_ag_args_ensemble.pop("refit_folds", True),
            "vary_seed_across_folds": default_ag_args_ensemble.pop("vary_seed_across_folds", False),
        }
        default_ag_args_ensemble.update(extra_ag_args_ensemble)
        return default_ag_args_ensemble

    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X: pd.DataFrame,
        hyperparameters: dict | None = None,
        **kwargs,
    ) -> int:
        """Host-memory estimate: a 10 GB baseline plus five copies of the training frame.

        tabpfn batches its inference to the memory it finds (``memory_saving_mode="auto"``) and its 2.5
        checkpoints sub-sample the features per estimator, so GPU activations are not proportional to
        rows x columns; TabPFN-v2's activation formula used here before refused a 96k x 1799 BeyondArena
        table that the model fits. Same frame term as the TabPFN-3.5 and LimiX-2 wrappers.
        """
        return int(10 * 1e9 + 5 * get_approximate_df_mem_usage(X).sum())

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @staticmethod
    def extra_checkpoints_for_tuning(problem_type: str) -> list[str]:
        raise NotImplementedError("This method must be implemented in the subclass.")

    def _adjust_hyperparameters_for_large_data(self, *, X: pd.DataFrame, hps: dict, is_classification: bool) -> dict:
        """By default no adjustments, but can be overridden by subclasses."""
        return hps


class RealTabPFNv25Model(TabPFNModel):
    """RealTabPFN-v2.5 version: https://priorlabs.ai/technical-reports/tabpfn-2-5-model-report.

    We name this model RealTabPFN-v2.5 as its default checkpoints were trained on
    real-world datasets, following the naming conventions of Prior Labs.
    The extra checkpoints include models trained on only synthetic datasets as well.

    Datasets with more than ten classes run through the ``ManyClassClassifier`` output coding of the
    base class, as TabPFN-2.6 does; only the row cap remains. Tables wider than the 2000 features the
    checkpoint was trained for run as well (``ignore_pretraining_limits`` is set): tabpfn sub-samples the
    features per estimator.
    """

    #: The Hub commit a TabArena-v0.2 run reads the checkpoints from (``tabarena.method.weights``).
    hub_weights = declare_weights("Prior-Labs/tabpfn_2_5", "tabpfn-v2.5-*.ckpt")
    ag_key = "TA-REALTABPFN-V2.5"
    ag_name = "TA-RealTabPFN-v2.5"

    default_classification_model: str | None = "tabpfn-v2.5-classifier-v2.5_default.ckpt"
    default_regression_model: str | None = "tabpfn-v2.5-regressor-v2.5_default.ckpt"
    _default_auxiliary_params_extra = {
        "max_rows": 100_000,
    }

    @staticmethod
    def extra_checkpoints_for_tuning(problem_type: str) -> list[str]:
        """The list of checkpoints to use for hyperparameter tuning."""
        if problem_type == "classification":
            return [
                "tabpfn-v2.5-classifier-v2.5_default-2.ckpt",
                "tabpfn-v2.5-classifier-v2.5_large-features-L.ckpt",
                "tabpfn-v2.5-classifier-v2.5_large-features-XL.ckpt",
                "tabpfn-v2.5-classifier-v2.5_large-samples.ckpt",
                "tabpfn-v2.5-classifier-v2.5_real-large-features.ckpt",
                "tabpfn-v2.5-classifier-v2.5_real-large-samples-and-features.ckpt",
                "tabpfn-v2.5-classifier-v2.5_real.ckpt",
                "tabpfn-v2.5-classifier-v2.5_variant.ckpt",
            ]

        return [
            "tabpfn-v2.5-regressor-v2.5_low-skew.ckpt",
            "tabpfn-v2.5-regressor-v2.5_quantiles.ckpt",
            "tabpfn-v2.5-regressor-v2.5_real-variant.ckpt",
            "tabpfn-v2.5-regressor-v2.5_real.ckpt",
            "tabpfn-v2.5-regressor-v2.5_small-samples.ckpt",
            "tabpfn-v2.5-regressor-v2.5_variant.ckpt",
        ]


class TabPFNv26Model(TabPFNModel):
    """TabPFN-2.6 version."""

    hub_weights = declare_weights(
        "Prior-Labs/tabpfn_2_6", "tabpfn-v2.6-classifier-v2.6_default.ckpt", "tabpfn-v2.6-regressor-v2.6_default.ckpt"
    )
    ag_key = "TA-TABPFN-2.6"
    ag_name = "TA-TabPFN-2.6"

    fixed_random_state: int = 0
    """We found that the validation score is misleading for TabPFN, when one uses a
    different random state for the refit model than for models fit during CV.
    This is because TabPFN's random state determines the preprocessing of TabPFN
    """

    default_classification_model: str | None = "tabpfn-v2.6-classifier-v2.6_default.ckpt"
    default_regression_model: str | None = "tabpfn-v2.6-regressor-v2.6_default.ckpt"

    _max_batch_size_resolved: int | None = None
    """Prediction chunk size resolved during `_fit` for large data, or None to use the
    declared `ag.max_batch_size`. Runtime state rather than a `params_aux` entry, since
    `params_aux` is resolved configuration and is immutable after construction."""
    _default_auxiliary_params_extra = {
        "max_rows": 100_000,
    }

    @staticmethod
    def extra_checkpoints_for_tuning(problem_type: str) -> list[str]:
        """The list of checkpoints to use for hyperparameter tuning."""
        raise NotImplementedError(
            "We did not benchmark more checkpoints or tuning.",
        )

    # We do not put a limit on number of classes or features anymore for
    # the sake of the benchmark.
    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X: pd.DataFrame,
        hyperparameters: dict | None = None,
        **kwargs,
    ) -> int:
        """Memory estimate for 2.6 and large data is not supported yet.
        We ignore it for now, moreover as we refit_folds=True, there is no benefit yet.

        """
        dataset_size_mem_est = 3 * get_approximate_df_mem_usage(X).sum()
        baseline_overhead_mem_est = 1e9  # 1 GB generic overhead
        return dataset_size_mem_est + baseline_overhead_mem_est

    def _get_max_batch_size(self) -> int | None:
        if self._max_batch_size_resolved is not None:
            return self._max_batch_size_resolved
        return super()._get_max_batch_size()

    #: Per-estimator feature cap applied on wide, large data (the checkpoint ships 500-680).
    large_data_max_features_per_estimator: int = 300

    def _adjust_hyperparameters_for_large_data(self, *, X: pd.DataFrame, hps: dict, is_classification: bool) -> dict:
        """Trade some feature coverage for memory on data that is both large and wide.

        Caps every preprocessor's ``max_features_per_estimator`` and shrinks the prediction
        chunk size. The cap is applied to the transforms *the checkpoint itself ships*: a v2.6
        checkpoint embeds its own ``InferenceConfig``, and tabpfn passes a dict override through
        ``InferenceConfig.override_with_user_input_and_resolve_auto``, so every field we do not
        name keeps the checkpoint's value.
        """
        if (X.shape[0] > 70_000) and (X.shape[1] > 300):
            print("Adjust max_batch_size and max_features_per_estimator for large data.")
            self._max_batch_size_resolved = 8192
            inference_config = hps.get("inference_config") or {}
            hps["inference_config"] = {
                **inference_config,
                "PREPROCESS_TRANSFORMS": self._capped_preprocess_transforms(
                    model_path=hps.get("model_path"),
                    is_classification=is_classification,
                ),
            }

        return hps

    def _capped_preprocess_transforms(self, *, model_path, is_classification: bool) -> list:
        """The checkpoint's own preprocessor transforms, with the feature cap lowered.

        Reads them via ``get_inference_config()``, which loads the checkpoint without fit data
        for exactly this purpose. Do not rebuild the config from ``tabpfn.inference_config``
        factories: the v2.6 factories were removed once v2.6 checkpoints started embedding
        their config, so reconstructing it both breaks on import and discards whatever the
        checkpoint actually shipped.
        """
        import dataclasses

        from tabpfn import TabPFNClassifier, TabPFNRegressor

        model_cls = TabPFNClassifier if is_classification else TabPFNRegressor
        probe_kwargs = {"device": "cpu"}  # config only; keep the probe off the GPU
        if model_path is not None:
            probe_kwargs["model_path"] = model_path
        transforms = model_cls(**probe_kwargs).get_inference_config().PREPROCESS_TRANSFORMS
        return [
            dataclasses.replace(transform, max_features_per_estimator=self.large_data_max_features_per_estimator)
            for transform in transforms
        ]


def prefetch_weights() -> list[Path]:
    """Download the v2.5 and v2.6 checkpoints missing from the tabpfn cache; return the paths of all of them.

    Only the files the two wrappers can load: each class's ``default_*_model`` and, for RealTabPFN-v2.5,
    the named variants its ``extra_checkpoints_for_tuning`` may pick (TabPFN-v2.6 has none). Each file is
    fetched on its own, so a missing license token or a failed download raises instead of being logged
    and skipped, and the returned paths let the node staging and the SkyPilot seeding copy the files
    without enumerating the cache.
    """
    from tabpfn.model_loading import ModelVersion, download_model

    cache_dir = checkpoint_dir()
    names_by_version = {
        ModelVersion.V2_5: [
            RealTabPFNv25Model.default_classification_model,
            RealTabPFNv25Model.default_regression_model,
            *RealTabPFNv25Model.extra_checkpoints_for_tuning("classification"),
            *RealTabPFNv25Model.extra_checkpoints_for_tuning("regression"),
        ],
        ModelVersion.V2_6: [TabPFNv26Model.default_classification_model, TabPFNv26Model.default_regression_model],
    }
    paths: list[Path] = []
    for version, names in names_by_version.items():
        for name in names:
            which = "classifier" if "classifier" in name else "regressor"
            path = cache_dir / name
            if not path.exists():
                result = download_model(to=path, version=version, which=which, model_name=name)
                if result != "ok":
                    raise RuntimeError(f"Could not download the TabPFN checkpoint {name}: {result}")
            paths.append(path)
    return paths
