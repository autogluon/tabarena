from __future__ import annotations

import copy
import logging
import time
from contextlib import contextmanager
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
from autogluon.tabular import __version__
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel
from sklearn.impute import SimpleImputer

from tabarena.models._fallbacks import HOLDOUT, MAX_COLS, SEQUENTIAL_FOLDS, ladder, row_cap

logger = logging.getLogger(__name__)


@contextmanager
def set_logger_level(logger_name: str, level: int):
    _logger = logging.getLogger(logger_name)
    old_level = _logger.level
    _logger.setLevel(level)
    try:
        yield
    finally:
        _logger.setLevel(old_level)


@contextmanager
def fused_adam(enabled: bool):
    """Pytabkit's Adam with the update of each parameter group in one fused kernel.

    pytabkit gives every parameter a group of its own (its learning rate factors differ), and ``torch.optim.Adam``
    runs about ten small kernels per group and step. A fit on the GPU is bound by the time the host takes to launch
    kernels (10 to 20% GPU utilization on an RTX PRO 6000), so the fused update made a fit 13 to 18% faster. The
    arithmetic is the same. pytabkit builds its Adam inside the fit, so the block swaps the ``torch.optim``
    namespace its optimizers module reads and restores it after.
    """
    if not enabled:
        yield
        return
    import functools
    import types

    import torch
    from pytabkit.models.optim import optimizers

    own = optimizers.optim
    optimizers.optim = types.SimpleNamespace(
        **{**vars(torch.optim), "Adam": functools.partial(torch.optim.Adam, fused=True)}
    )
    try:
        yield
    finally:
        optimizers.optim = own


# pip install pytabkit
class RealMLPModel(AbstractTorchModel):
    """RealMLP is an improved multilayer perception (MLP) model
    through a bag of tricks and better default hyperparameters.

    RealMLP is the top performing method overall on TabArena-v0.1: https://tabarena.ai

    Paper: Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data
    Authors: David Holzmüller, Léo Grinsztajn, Ingo Steinwart
    Codebase: https://github.com/dholzmueller/pytabkit
    License: Apache-2.0

    A fit runs on all columns; the fallback steps cap them (``ag.keep_top_features``). The host memory estimate
    is pytabkit's estimate of the model's tensors; the GPU estimate, which places the folds of a bag on the card, is
    AutoGluon's plus the PLR embeddings of the config (:meth:`gpu_estimate`).

    The time of a fit is its number of training steps: on an RTX PRO 6000 a step took about 3 ms whatever the
    batch held, so a table of 1M rows trained for most of an hour at pytabkit's batch of 256. The default
    ``batch_size="auto"`` therefore grows the batch with the rows (:meth:`_auto_batch_size`) and the learning rate
    with the batch (:meth:`_set_batch_size`), and a fit on the GPU runs pytabkit's Adam fused (:func:`fused_adam`).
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
    #: The batch size of pytabkit's defaults, which its learning rates are tuned for.
    base_batch_size: ClassVar[int] = 256
    #: The training steps an epoch keeps at least when ``batch_size="auto"`` grows the batch with the rows.
    auto_batch_min_steps: ClassVar[int] = 150
    #: The largest batch ``batch_size="auto"`` picks.
    auto_batch_max: ClassVar[int] = 4096
    #: The train rows from which the folds of a bag fit in parallel (``MethodSettings.parallel_folds_min_rows``).
    #: On an RTX PRO 6000 a bag of 5 folds fit one after the other took a third to a half less time than the
    #: parallel folds up to 824 rows (hepatitis 8.0 s for 16.7 s, credit_g 8.5 s for 16.7 s), 16% to 18% less at
    #: 1,477 and 1,571 rows, and 27% to 47% more from 2,144 rows (jm1, 4,660 rows: 47.3 s for 32.2 s).
    parallel_folds_min_rows: ClassVar[int] = 2_000
    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset. Step 1 fits the folds one after the other (one copy of the data on the card and the host).
    #: gse40279_methylation_age, 656 rows x 473,035 columns, ran past its 4 h fit limit. On 656 rows (CPU, 96
    #: cores) pytabkit's conversion of the table grows with the square of the columns (19 s at 80,000, 73 s at
    #: 160,000, about 11 min at 473,035), and an epoch of RealMLP's training about linearly (about 10 s at
    #: 160,000). At 50,000 columns the conversion takes about 7 s and the 256 epochs a fraction of the limit;
    #: 25,000 columns halve the training. Step 3 keeps that cap and fits one model on a holdout of a fifth of the
    #: rows instead of the bag (:data:`~tabarena.models._fallbacks.HOLDOUT`), about a fifth of its time, for a fit
    #: that runs out of time on all of its rows. Steps 4 and 5 fit it on a stratified sample of at most 250,000 rows
    #: and 500M cells, then 100,000 rows and 200M cells, for numerai_v5_2_1m (1M x 2,377).
    fallbacks: ClassVar[tuple[dict, ...]] = ladder(
        {**SEQUENTIAL_FOLDS, MAX_COLS: 50_000},
        {MAX_COLS: 25_000},
        HOLDOUT,
        row_cap(250_000, 500_000_000),
        row_cap(100_000, 200_000_000),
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

        default_hyperparameters = hyp.pop("default_hyperparameters", "td")
        hyp = self._set_batch_size(hyp=hyp, n_rows=len(X), default_lr=self._library_lr(default_hyperparameters))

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

        n_features = min(X.shape[1], self.params_aux.get("keep_top_features") or X.shape[1])  # the columns kept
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

        with set_logger_level("lightning.pytorch", _lightning_log_level), fused_adam(device != "cpu"):
            self.model = self.model.fit(
                X=X,
                y=y,
                X_val=X_val,
                y_val=y_val,
                time_to_fit_in_seconds=time_limit - (time.time() - start_time) if time_limit is not None else None,
                **extra_fit_kwargs,
            )

    def _library_lr(self, default_hyperparameters: str) -> float:
        """The learning rate of pytabkit's defaults for this problem type."""
        from pytabkit.models.sklearn.default_params import DefaultParams

        kind = "CLASS" if self.problem_type in ["binary", "multiclass"] else "REG"
        prefix = "RealMLP_TD" if default_hyperparameters == "td" else "RealMLP_TD_S"
        return getattr(DefaultParams, f"{prefix}_{kind}")["lr"]

    @classmethod
    def _auto_batch_size(cls, n_rows: int) -> int:
        """The batch size ``"auto"`` stands for on ``n_rows`` train rows.

        The library's 256, doubled for as long as an epoch keeps :attr:`auto_batch_min_steps` steps, up to
        :attr:`auto_batch_max`: 256 below 76,800 rows, 1,024 from 153,600 and 4,096 from 614,400.
        """
        batch_size = cls.base_batch_size
        while batch_size < cls.auto_batch_max and n_rows // (2 * batch_size) >= cls.auto_batch_min_steps:
            batch_size *= 2
        return batch_size

    @classmethod
    def _set_batch_size(cls, *, hyp: dict, n_rows: int, default_lr: float) -> dict:
        """Resolve ``batch_size="auto"``, and scale the learning rate with the batch it picks.

        A larger batch at the library's learning rate lost accuracy (4 times the batch on 192,000 rows: 2.9% more
        test error); with the learning rate grown by the same factor it did not (0.4% more, 0.3% less on a second
        table), so the rate of the config, or the library's, is multiplied by the batch over 256. A config that
        names a batch size keeps it and its learning rate.
        """
        if not (isinstance(hyp.get("batch_size"), str) and hyp["batch_size"] == "auto"):
            return hyp
        batch_size = cls._auto_batch_size(n_rows)
        hyp["batch_size"] = batch_size
        if batch_size != cls.base_batch_size:
            lr = hyp.get("lr")
            hyp["lr"] = (default_lr if lr is None else lr) * batch_size / cls.base_batch_size
        return hyp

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
        """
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
            # "auto" grows the batch with the rows and the learning rate with the batch; a number is used as is
            "batch_size": "auto",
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

    #: GPU bytes per row of a batch and unit of the PLR embeddings, where a unit is one width of the second PLR
    #: layer (``plr_hidden_2``, plus a quarter of ``plr_hidden_1``) of one numerical column in one ensemble member.
    #: Prediction batches (the validation rows of every epoch) take :attr:`gpu_bytes_predict_row`, training batches
    #: :attr:`gpu_bytes_train_row`. Fitted on the peaks of tuned configs (``n_ens=8``, ``plr_hidden_2`` up to 64) on
    #: 11,000 to 512,000 rows and 42 to 11,084 columns, which held up to 71 GB where AutoGluon's estimate said at
    #: most 11 GB (``tests/test_gpu_estimate.py`` holds the peaks).
    gpu_bytes_predict_row: ClassVar[int] = 22
    gpu_bytes_train_row: ClassVar[int] = 52
    #: GPU bytes per weight of the first hidden layer, which reads the PLR embeddings of every numerical column:
    #: the weight, its gradient and Adam's two moments in float32.
    gpu_bytes_weight: ClassVar[int] = 16
    #: The factor on AutoGluon's part of the estimate: its terms were calibrated at pytabkit's batch of 256, and the
    #: default batch now grows with the rows (2,048 on 512,000 rows, where it was 3% under the peak).
    gpu_margin: ClassVar[float] = 1.15

    @classmethod
    def _estimate_gpu_memory_usage_static(
        cls, *, X: pd.DataFrame, hyperparameters: dict | None = None, **kwargs
    ) -> int:
        """The peak VRAM of a fit and its predictions (:meth:`gpu_estimate` on the shape of ``X``), which
        AutoGluon's fold scheduler reads to put no more folds of a bag on one card than fit there.
        """
        levels = X.select_dtypes(include=["category", "object"]).nunique()
        return cls.gpu_estimate(
            rows=len(X),
            numerical=X.shape[1] - len(levels),
            categorical=len(levels),
            categorical_width=int(sum(8 if n > 9 else int(n) for n in levels)),
            hyperparameters=hyperparameters,
        )

    @classmethod
    def gpu_estimate(
        cls,
        *,
        rows: int,
        numerical: int,
        categorical: int,
        categorical_width: int,
        hyperparameters: dict | None = None,
    ) -> int:
        """The peak VRAM of a fit on ``rows`` train rows of a bag, with ``numerical`` numerical columns and
        ``categorical`` categorical ones of ``categorical_width`` inputs together (a column's levels up to 9,
        one-hot, else an embedding of 8).

        AutoGluon's RealMLP estimate (a 1.65 GB base, then terms per row, per input column and per cell) covers the
        default config. A config with an ensemble (``n_ens``) and wide PLR embeddings holds far more per batch row,
        so the PLR term of :attr:`gpu_bytes_predict_row` and :attr:`gpu_bytes_train_row` comes on top, with the
        batch sizes of a fit on a fold of ``rows`` rows, and the first hidden layer's weights on those embeddings
        (:attr:`gpu_bytes_weight`). The prediction batch is at most a fifth of the rows, the validation rows of one
        fold of five.
        """
        p = {
            "n_ens": 1,
            "plr_hidden_1": 16,
            "plr_hidden_2": 4,
            "hidden_sizes": "rectangular",
            "hidden_width": 256,
            "batch_size": "auto",
            "predict_batch_size": "auto",
        }
        p.update({k: v for k, v in (hyperparameters or {}).items() if v is not None})
        n_features = numerical + categorical
        p = cls._hp_override_large_features(
            hyp=cls._set_predict_batch_size(hyp=p, n_features=n_features), n_features=n_features
        )
        fold_rows = rows * 7 // 8  # a fold of an 8-fold bag; fewer folds fit fewer rows and a batch no larger
        train_rows = cls._auto_batch_size(fold_rows) if p["batch_size"] == "auto" else int(p["batch_size"])
        predict_rows = min(int(p["predict_batch_size"]), rows // 5 + 1)
        units = int(p["n_ens"]) * numerical * (p["plr_hidden_2"] + p["plr_hidden_1"] / 4)
        plr = units * (cls.gpu_bytes_predict_row * predict_rows + cls.gpu_bytes_train_row * train_rows)
        first_layer = p["hidden_width"] if p["hidden_sizes"] == "rectangular" else p["hidden_sizes"][0]
        weights = cls.gpu_bytes_weight * int(p["n_ens"]) * numerical * p["plr_hidden_2"] * int(first_layer)
        width = numerical + categorical_width
        autogluon = 1.65e9 + 660 * rows + 0.05e6 * width + 28 * rows * width
        return int(cls.gpu_margin * autogluon + plr + weights)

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

        if hyperparameters is None:
            hyperparameters = {}
        if num_classes is None:
            num_classes = 1
        params = copy.copy(
            DefaultParams.RealMLP_TD_CLASS if num_classes > 1 else DefaultParams.RealMLP_TD_REG,
        )
        params.update(hyperparameters)
        params.setdefault("batch_size", "auto")
        params = cls._set_batch_size(hyp=params, n_rows=len(X), default_lr=params["lr"])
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
