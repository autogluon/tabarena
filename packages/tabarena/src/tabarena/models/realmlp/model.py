from __future__ import annotations

import copy
import logging
import time
from contextlib import contextmanager
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
from autogluon.core.constants import BINARY, MULTICLASS
from autogluon.tabular import __version__
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel
from sklearn.impute import SimpleImputer

from tabarena.models._fallbacks import SEQUENTIAL_FOLDS, row_cap
from tabarena.utils.wrapper_utils import univariate_top_columns

logger = logging.getLogger(__name__)

#: The hyperparameter that caps the columns; the wrapper reads it and RealMLP never sees it.
MAX_COLS = "max_cols"


@contextmanager
def set_logger_level(logger_name: str, level: int):
    _logger = logging.getLogger(logger_name)
    old_level = _logger.level
    _logger.setLevel(level)
    try:
        yield
    finally:
        _logger.setLevel(old_level)


# pip install pytabkit
class RealMLPModel(AbstractTorchModel):
    """RealMLP is an improved multilayer perception (MLP) model
    through a bag of tricks and better default hyperparameters.

    RealMLP is the top performing method overall on TabArena-v0.1: https://tabarena.ai

    Paper: Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data
    Authors: David Holzmüller, Léo Grinsztajn, Ingo Steinwart
    Codebase: https://github.com/dholzmueller/pytabkit
    License: Apache-2.0

    A fit runs on all columns. The hyperparameter ``max_cols`` caps them: above ``max_cols`` columns the fit keeps
    the ``max_cols`` columns of the highest univariate F-score against the labels, on the train rows it is given
    (each bag fold its own), and the query rows get the same columns. The cap is a reduction, so only the fallback
    steps set it (:attr:`fallbacks`, the attempts after one that failed on memory or time).
    """

    ag_key = "TA-REALMLP"
    warmup_modules: ClassVar[tuple[str, ...]] = ("pytabkit",)
    #: Knobs that make the warm-up's dummy fit cheap: the model is built, preprocesses and predicts
    #: without training, which leaves the timed fit's training and inference times unchanged.
    cheap_hyperparameters: ClassVar[dict] = {"n_epochs": 0}
    ag_name = "TA-RealMLP"
    ag_priority = 75
    _default_ag_args_ensemble_extra: ClassVar[dict] = {"vary_seed_across_folds": True}  # trained: a seed per fold model
    seed_name = "random_state"
    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset. Step 1 fits the folds one after the other (one copy of the data on the card and the host).
    #: gse40279_methylation_age, 656 rows x 473,035 columns, ran past its 4 h fit limit. On 656 rows (CPU, 96
    #: cores) pytabkit's conversion of the table grows with the square of the columns (19 s at 80,000, 73 s at
    #: 160,000, about 11 min at 473,035), and an epoch of RealMLP's training about linearly (about 10 s at
    #: 160,000). At 50,000 columns the conversion takes about 7 s and the 256 epochs a fraction of the limit;
    #: 25,000 columns halve the training. Steps 3 and 4 keep that cap and fit on a stratified sample of at most
    #: 250,000 rows and 500M cells, then 100,000 rows and 200M cells, for numerai_v5_2_1m (1M x 2,377).
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {**SEQUENTIAL_FOLDS, MAX_COLS: 50_000},
        {**SEQUENTIAL_FOLDS, MAX_COLS: 25_000},
        {**SEQUENTIAL_FOLDS, MAX_COLS: 25_000, **row_cap(250_000, 500_000_000)},
        {**SEQUENTIAL_FOLDS, MAX_COLS: 25_000, **row_cap(100_000, 200_000_000)},
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._imputer = None
        self._features_to_impute = None
        self._features_to_keep = None
        self._indicator_columns = None
        self._features_bool = None
        self._bool_to_cat = None
        self._cat_col_names = None
        self._category_mapping = None
        self._keep_cols = None

    def get_model_cls(self, default_hyperparameters: Literal["td", "td_s"] = "td"):
        from pytabkit import (
            RealMLP_TD_Classifier,
            RealMLP_TD_Regressor,
            RealMLP_TD_S_Classifier,
            RealMLP_TD_S_Regressor,
        )

        assert default_hyperparameters in ["td", "td_s"]
        if self.problem_type in ["binary", "multiclass"]:
            model_cls = RealMLP_TD_Classifier if default_hyperparameters == "td" else RealMLP_TD_S_Classifier
        elif default_hyperparameters == "td":
            model_cls = RealMLP_TD_Regressor
        else:
            model_cls = RealMLP_TD_S_Regressor
        return model_cls

    def get_device(self) -> str:
        return self.model.device

    def _set_device(self, device: str):
        self.model.to(device)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        time_limit: float | None = None,
        num_cpus: int = 1,
        num_gpus: float = 0,
        verbosity: int = 2,
        **kwargs,
    ):
        start_time = time.time()

        try:
            import pytabkit  # noqa: F401
            import torch
        except ImportError as err:
            logger.log(
                40,
                f"\tFailed to import pytabkit/torch! To use the ReaLMLP model, "
                f"do: `pip install autogluon.tabular[realmlp]=={__version__}`.",
            )
            raise err

        if verbosity == 0:
            _lightning_log_level = logging.ERROR
        elif verbosity <= 2:
            _lightning_log_level = logging.WARNING
        else:
            _lightning_log_level = logging.INFO

        # FIXME: code assume we only see one GPU in the fit process.
        device = "cpu" if num_gpus == 0 else "cuda:0"
        if (device == "cuda:0") and (not torch.cuda.is_available()):
            raise AssertionError(
                "Fit specified to use GPU, but CUDA is not available on this machine. "
                "Please switch to CPU usage instead.",
            )

        hyp = self._get_model_params()
        max_cols = hyp.pop(MAX_COLS, None)
        self._keep_cols = None
        if max_cols is not None and X.shape[1] > max_cols:
            self._keep_cols = univariate_top_columns(
                X, y.to_numpy(), max_cols, classification=self.problem_type in (BINARY, MULTICLASS)
            )
            logger.log(20, f"\tRealMLP keeps {max_cols} of {X.shape[1]} columns by univariate F-score")

        default_hyperparameters = hyp.pop("default_hyperparameters", "td")

        model_cls = self.get_model_cls(default_hyperparameters=default_hyperparameters)

        metric_map = {
            "roc_auc": "1-auc_ovr_alt",
            "accuracy": "class_error",
            "balanced_accuracy": "1-balanced_accuracy",
            "log_loss": "cross_entropy",
            "rmse": "rmse",
            "root_mean_squared_error": "rmse",
            "r2": "rmse",
            "mae": "mae",
            "mean_absolute_error": "mae",
        }

        val_metric_name = metric_map.get(self.stopping_metric.name)

        init_kwargs = {}

        if val_metric_name is not None:
            init_kwargs["val_metric_name"] = val_metric_name

        # TODO: Make this smarter? Maybe use `eval_metric.needs_pred`
        if hyp["use_ls"] is not None and isinstance(hyp["use_ls"], str) and hyp["use_ls"] == "auto":
            if val_metric_name is None or val_metric_name in [
                "cross_entropy",
                "1-auc_ovr_alt",
            ]:
                hyp["use_ls"] = False
            else:
                hyp["use_ls"] = None

        if X_val is None:
            hyp["use_early_stopping"] = False
            hyp["val_fraction"] = 0

        bool_to_cat = hyp.pop("bool_to_cat", True)
        impute_bool = hyp.pop("impute_bool", True)
        name_categories = hyp.pop("name_categories", True)

        n_features = len(X.columns) if self._keep_cols is None else len(self._keep_cols)
        hyp = self._set_predict_batch_size(hyp=hyp, n_features=n_features)
        self._hp_override_large_features(hyp=hyp, n_features=n_features)
        self.model = model_cls(
            n_threads=num_cpus,
            device=device,
            **init_kwargs,
            **hyp,
        )

        X = self.preprocess(
            X,
            y=y,
            is_train=True,
            bool_to_cat=bool_to_cat,
            impute_bool=impute_bool,
        )

        # FIXME: In rare cases can cause exceptions if name_categories=False, unknown why
        extra_fit_kwargs = {}
        if name_categories:
            extra_fit_kwargs["cat_col_names"] = self._cat_col_names

        if X_val is not None:
            X_val = self.preprocess(X_val)

        with set_logger_level("lightning.pytorch", _lightning_log_level):
            self.model = self.model.fit(
                X=X,
                y=y,
                X_val=X_val,
                y_val=y_val,
                time_to_fit_in_seconds=time_limit - (time.time() - start_time) if time_limit is not None else None,
                **extra_fit_kwargs,
            )

    @staticmethod
    def _set_predict_batch_size(*, hyp: dict, n_features: int):
        if (
            "predict_batch_size" in hyp
            and isinstance(hyp["predict_batch_size"], str)
            and hyp["predict_batch_size"] == "auto"
        ):
            # simple heuristic to avoid OOM during inference time
            # note: this isn't fool-proof, and ignores the actual memory availability of the machine.
            # note: this is based on an assumption of 32 GB of memory available on the instance
            # default is 1024
            hyp["predict_batch_size"] = max(min(int(8192 * 200 / n_features), 8192), 64)
        return hyp

    @staticmethod
    def _hp_override_large_features(*, hyp: dict, n_features: int):
        # Avoid OOM for large feature sizes by overriding to smaller model size, as recommended by the author.
        # note: this is based on an assumption of 32 GB of memory available on the instance
        if n_features > 8192:
            hyp["plr_hidden_2"] = min(hyp.get("plr_hidden_2", 16), 16)
        return hyp

    def _predict_proba(self, X, **kwargs) -> np.ndarray:
        with set_logger_level("lightning.pytorch", logging.WARNING):
            return super()._predict_proba(X=X, kwargs=kwargs)

    # TODO: Move missing indicator + mean fill to a generic preprocess flag available to all models
    # FIXME: bool_to_cat is a hack: Maybe move to abstract model?
    def _preprocess(
        self,
        X: pd.DataFrame,
        y: pd.Series = None,
        is_train: bool = False,
        bool_to_cat: bool = False,
        impute_bool: bool = True,
        **kwargs,
    ) -> pd.DataFrame:
        """Imputes missing values via the mean and adds indicator columns for numerical features.
        Converts indicator columns to categorical features to avoid them being treated as numerical by RealMLP.
        With a column cap, only the kept columns go on.
        """
        if getattr(self, "_keep_cols", None) is not None:
            X = X[self._keep_cols]
        X = super()._preprocess(X, y=y, **kwargs)

        # FIXME: is copy needed?
        X = X.copy(deep=True)
        if is_train:
            self._bool_to_cat = bool_to_cat
            self._features_bool = self._feature_metadata.get_features(
                required_special_types=["bool"],
            )
            if impute_bool:  # Technically this should do nothing useful because bools will never have NaN
                self._features_to_impute = self._feature_metadata.get_features(
                    valid_raw_types=["int", "float"],
                )
                self._features_to_keep = self._feature_metadata.get_features(
                    invalid_raw_types=["int", "float"],
                )
            else:
                self._features_to_impute = self._feature_metadata.get_features(
                    valid_raw_types=["int", "float"],
                    invalid_special_types=["bool"],
                )
                imputed = set(self._features_to_impute)
                self._features_to_keep = [f for f in self._feature_metadata.get_features() if f not in imputed]
            if self._keep_cols is not None:  # the feature metadata names every input column
                kept = set(X.columns)
                self._features_bool = [f for f in self._features_bool if f in kept]
                self._features_to_impute = [f for f in self._features_to_impute if f in kept]
                self._features_to_keep = [f for f in self._features_to_keep if f in kept]
            if self._features_to_impute:
                self._imputer = SimpleImputer(strategy="mean", add_indicator=True)
                self._imputer.fit(X=X[self._features_to_impute])
                imputed = set(self._features_to_impute)
                self._indicator_columns = [c for c in self._imputer.get_feature_names_out() if c not in imputed]
        if self._imputer is not None:
            X_impute = self._imputer.transform(X=X[self._features_to_impute])
            X_impute = pd.DataFrame(
                X_impute,
                index=X.index,
                columns=self._imputer.get_feature_names_out(),
            )
            if self._indicator_columns:
                # FIXME: Use CategoryFeatureGenerator? Or tell the model which is category
                # TODO: Add to features_bool?
                X_impute[self._indicator_columns] = X_impute[self._indicator_columns].astype("category")
            X = pd.concat([X[self._features_to_keep], X_impute], axis=1)
        if self._bool_to_cat and self._features_bool:
            # FIXME: Use CategoryFeatureGenerator? Or tell the model which is category
            X[self._features_bool] = X[self._features_bool].astype("category")

        if is_train:
            self._cat_col_names = X.select_dtypes(include="category").columns.tolist()

        # Avoid bad dtype for cat categories in later ordinal encoding.
        # Maps unseen categories to a new high integer.
        if self._cat_col_names is not None:
            if self._category_mapping is None:
                self._category_mapping = {}
                for col in self._cat_col_names:
                    cats = X[col].cat.categories
                    self._category_mapping[col] = {cat: code for code, cat in enumerate(cats)}

            if self._category_mapping is not None:
                for col in self._cat_col_names:
                    mapping = self._category_mapping[col]
                    unseen_code = len(mapping)
                    nan_mask = X[col].isna()
                    X[col] = X[col].astype(object)
                    X[col] = X[col].map(mapping).fillna(unseen_code).astype(int).astype("category")
                    X.loc[nan_mask, col] = np.nan

        return X

    def _set_default_params(self):
        default_params = {
            # Don't use early stopping by default, seems to work well without
            "use_early_stopping": False,
            "early_stopping_additive_patience": 40,
            "early_stopping_multiplicative_patience": 3,
            # verdict: use_ls="auto" is much better than None.
            "use_ls": "auto",
            # verdict: no impact, but makes more sense to be False.
            "impute_bool": False,
            # verdict: name_categories=True avoids random exceptions being raised in rare cases
            "name_categories": True,
            # verdict: bool_to_cat=True is equivalent to False in terms of quality, but can be slightly faster in training time
            #  and slightly slower in inference time
            "bool_to_cat": True,
            # verdict: "td" is better than "td_s"
            "default_hyperparameters": "td",  # options ["td", "td_s"]
            "predict_batch_size": "auto",  # if auto, uses AutoGluon's heuristic to set a value between 8192 and 64.
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _get_default_stopping_metric(self):
        return self.eval_metric

    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X: pd.DataFrame,
        hyperparameters: dict | None = None,
        num_classes: int = 1,
        overhead_for_large_data: float = 1.5,
        **kwargs,
    ) -> int:
        """RealMLP memory estimation logic."""
        from pytabkit.models.alg_interfaces.nn_interfaces import NNAlgInterface
        from pytabkit.models.data.data import DictDataset, TensorInfo
        from pytabkit.models.sklearn.default_params import DefaultParams

        hyperparameters = dict(hyperparameters or {})
        max_cols = hyperparameters.pop(MAX_COLS, None)
        if max_cols is not None and X.shape[1] > max_cols:
            X = X.iloc[:, :max_cols]
        if num_classes is None:
            num_classes = 1
        params = copy.copy(
            DefaultParams.RealMLP_TD_CLASS if num_classes > 1 else DefaultParams.RealMLP_TD_REG,
        )
        params.update(hyperparameters)
        params = RealMLPModel._set_predict_batch_size(hyp=params, n_features=X.shape[1])
        params = RealMLPModel._hp_override_large_features(hyp=params, n_features=X.shape[1])

        n_samples = X.shape[0]
        n_numerical = X.select_dtypes(include=["int", "float"]).shape[1]
        cat_sizes = X.select_dtypes(include=["category", "object"]).nunique(dropna=False).add(1).astype(int).tolist()

        ds = DictDataset(
            tensors=None,
            tensor_infos=dict(
                x_cont=TensorInfo(feat_shape=[n_numerical]),
                x_cat=TensorInfo(cat_sizes=cat_sizes),
                y=TensorInfo(cat_sizes=[num_classes]),
            ),
            device="cpu",
            n_samples=n_samples,
        )

        alg_interface = NNAlgInterface(**params)
        res = alg_interface.get_required_resources(
            ds,
            n_cv=1,
            n_refit=0,
            n_splits=1,
            split_seeds=[0],
            n_train=n_samples,
        )

        est = int(res.gpu_ram_gb * 1e9)

        if n_samples > 50_000:
            # Default overhead that somehow exists for large data as it seems
            est += 12 * 1e9
        if X.shape[1] > 5_000:
            est /= 2.5  # Avoid features are not counted correctly.

        logger.log(
            40,
            f"Estimated memory usage for RealMLP: {est / 1e9:.2f} GB",
        )
        return est

    def _validate_fit_memory_usage(self, mem_error_threshold: float = 1, **kwargs):
        return super()._validate_fit_memory_usage(
            mem_error_threshold=mem_error_threshold,
            **kwargs,
        )

    def _more_tags(self) -> dict:
        # TODO: Need to add train params support, track best epoch
        #  How to mirror RealMLP learning rate scheduler while forcing stopping at a specific epoch?
        return {"can_refit_full": False}
