from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabarena.models._weights import SharedWeightsClassSettings

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class CausiloModelBase(AbstractTorchModel):
    """Pretrained tabular classification and regression by Nums AI Inc.

    Paper: Causilo Technical Report (https://arxiv.org/abs/2609.22866)
    Authors: Minyong Cho, Minho Jeong, Dooho Lee, Jinmo Lee, Jaemin Yoo
    Code and documentation: https://github.com/nums-ai/causilo
    Code license: Apache-2.0. The weights have separate non-commercial licenses: the Causilo License v1.0
    for 1.0 (https://huggingface.co/nums-ai/causilo/blob/main/LICENSE) and the Nums AI Model License for
    1.5 (https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE).

    One causilo release serves both checkpoints; ``model_version`` picks the one a subclass fits. A
    label set wider than the checkpoint's ten-class head is fit through the library's own
    error-correcting output codes, so the wrapper declares no ``max_classes`` cap.

    ``_fit`` does not read ``time_limit``: fitting prepares the context without training, and the
    library has no time budget for prediction, whose cost grows with context rows times query rows
    (the out-of-fold predictions inside a bagged fit included).

    Size caps of the wrapper, as hyperparameters named like LimiX-2's (``max_cols``, ``max_cells``). They
    reduce the table a fit sees; TabArena's ``MethodSettings`` limits of the same kind skip a task instead.
    A training table wider than ``max_cols`` keeps the columns with the highest univariate F-score on the
    fitted rows, then a table above ``max_cells`` keeps a stratified sample of its rows. The query rows are
    never dropped. Both are off by default: every item first fits on all of its data, and the caps come in
    only through ``fallbacks``, the steps an attempt after a failure on memory or time runs at. The library
    has no column cap, and above its GPU budget a fit fails instead of shrinking.
    """

    ag_key = "NOTSET"
    ag_name = "NOTSET"
    #: The checkpoint release the library loads (its ``model_version`` argument).
    model_version: ClassVar[str] = "NOTSET"
    ag_priority = 65
    seed_name = "random_state"
    #: A seed the library always gets in place of the run's; ``None`` passes the run's seed on.
    fixed_random_state: ClassVar[int | None] = None
    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    _default_auxiliary_params_extra = {"valid_raw_types": ["int", "float", "category"]}
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
    }
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}
    #: Default of the ``max_cols`` hyperparameter: the most columns a fit keeps; ``None`` keeps all.
    default_max_cols: ClassVar[int | None] = None
    #: Default of the ``max_cells`` hyperparameter: the most training cells (rows x kept columns) a fit
    #: keeps; ``None`` keeps all rows.
    default_max_cells: ClassVar[int | None] = None

    def _set_default_params(self):
        super()._set_default_params()
        self._set_default_param_value("max_cols", self.default_max_cols)
        self._set_default_param_value("max_cells", self.default_max_cells)

    def _fit(self, X, y, X_val=None, y_val=None, time_limit=None, num_cpus=1, num_gpus=0, **kwargs):
        import torch
        from causilo import CausiloClassifier, CausiloRegressor

        # Context fitting has no iterative training, early stopping or validation split.
        params = self._get_model_params().copy()
        if self.fixed_random_state is not None:
            params[self.seed_name] = self.fixed_random_state
        max_cols, max_cells = params.pop("max_cols", None), params.pop("max_cells", None)
        requested_device = params.pop("device", "auto")
        if requested_device == "cpu":
            device = "cpu"
        else:
            device = self._resolve_fit_device(
                num_gpus=num_gpus, gpu_device="cuda" if requested_device == "auto" else requested_device
            )
        cls = CausiloRegressor if self.problem_type == "regression" else CausiloClassifier
        self._inference_threads = num_cpus
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(num_cpus)
            self.device = device  # keys the shared network by fit device
            # "auto" places the network on the first visible GPU like "cuda", and the estimator's own
            # pickle records it, so a saved GPU fit also restores on a host without one.
            library_device = "auto" if device == "cuda" else device
            self.model = cls(device=library_device, model_version=self.model_version, **params)
            self._prepare_estimator(self.model)
            seed = params.get(self.seed_name)
            X, y = self._within_caps(
                self.preprocess(X, is_train=True),
                y,
                max_cols=max_cols,
                max_cells=max_cells,
                seed=seed if isinstance(seed, int) else 0,
            )
            self.model.fit(X, y)
        finally:
            torch.set_num_threads(previous_threads)

    def _prepare_estimator(self, estimator) -> None:
        """Hook between constructing the library's estimator and fitting it."""

    def _within_caps(
        self, X: pd.DataFrame, y: pd.Series, *, max_cols: int | None, max_cells: int | None, seed: int
    ) -> tuple[pd.DataFrame, pd.Series]:
        """The training table within ``max_cols`` columns and ``max_cells`` cells; unchanged within both.

        The columns go first (highest univariate F-score against the labels), then the rows (a stratified
        sample for classification, a uniform one for regression). The kept columns are stored for predict.
        """
        from tabarena.utils.wrapper_utils import rows_within_budget, stratified_row_subsample, univariate_top_columns

        classification = self.problem_type != "regression"
        n_rows, n_cols = X.shape
        self._keep_cols = None
        if max_cols is not None and n_cols > max_cols:
            self._keep_cols = univariate_top_columns(X, y.to_numpy(), max_cols, classification=classification)
            X = X[self._keep_cols]
        n_keep = n_rows if max_cells is None else rows_within_budget(n_rows, X.shape[1], max_cells)
        if n_keep < n_rows:
            keep = stratified_row_subsample(y.to_numpy(), n_keep, classification=classification, seed=seed)
            X, y = X.iloc[keep], y.iloc[keep]
        self._size_caps = {"rows": [n_rows, len(X)], "features": [n_cols, X.shape[1]]}
        if (len(X), X.shape[1]) != (n_rows, n_cols):
            logger.log(
                20,
                f"\t{self.ag_name}: training table {n_rows} x {n_cols} cut to {len(X)} x {X.shape[1]} "
                f"(max_cols={max_cols}, max_cells={max_cells}).",
            )
        return X, y

    def _predict_proba(self, X, **kwargs):
        import numpy as np
        import torch

        X = self.preprocess(X, **kwargs)
        keep = getattr(self, "_keep_cols", None)
        if keep is not None:
            X = X[keep]
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self._inference_threads)
            if self.problem_type == "regression":
                return self.model.predict(X)
            proba = self.model.predict_proba(X)
        finally:
            torch.set_num_threads(previous_threads)
        # The library returns one column per class of the fitted labels; a fold's training rows can miss
        # a class, so the columns are placed at their positions among AutoGluon's ``num_classes``.
        ordered = np.zeros((len(X), self.num_classes), dtype=proba.dtype)
        ordered[:, np.asarray(self.model.classes_, dtype=int)] = proba
        return self._convert_proba_to_unified_form(ordered)

    def get_device(self):
        return str(self.model._engine.device)

    def _set_device(self, device):
        """Restore the fitted context on ``device`` through the estimator's own save and load.

        ``export_estimator`` keeps the prepared context without the network, and ``import_estimator``
        places it on the requested device and loads the network there, as ``load_context(device=...)``
        does from a file.
        """
        import torch
        from autogluon.core.models.abstract.shared_weights import scope
        from causilo.serialization import export_estimator, import_estimator

        current = self.model._engine.device
        target = torch.device(device)
        if target.type == current.type and target.index in (None, current.index):
            return
        estimator = type(self.model).__new__(type(self.model))
        # The model owns its network (only such a model gets here), so the load neither takes from nor
        # adds to the shared registry. "auto" keeps the pickle loadable on a host without a GPU, as in _fit.
        with scope(self, enabled=False):
            import_estimator(
                estimator, export_estimator(self.model), device="auto" if str(device) == "cuda" else str(device)
            )
        self.model = estimator

    @classmethod
    def prefetch_weights(cls) -> str:
        """Download the pinned checkpoints of ``model_version`` into the Hugging Face cache; return the snapshot folder.

        The returned path lets the node staging and the SkyPilot seeding copy the repository directory,
        including the hub's ``trees`` listing that ``snapshot_download`` of a pinned commit needs offline.
        """
        from causilo.model_selection import MODEL_SOURCES
        from huggingface_hub import snapshot_download

        sources = [MODEL_SOURCES[cls.model_version, task] for task in ("classification", "regression")]
        (repository,) = {source.repository for source in sources}
        (revision,) = {source.revision for source in sources}
        return snapshot_download(
            repository,
            revision=revision,
            allow_patterns=[
                f"{source.folder}/{name}" for source in sources for name in ("config.json", "model.safetensors")
            ],
        )

    def get_info(self, include_feature_metadata: bool = True) -> dict:
        info = super().get_info(include_feature_metadata=include_feature_metadata)
        info["size_caps"] = getattr(self, "_size_caps", None)
        return info

    @classmethod
    def _class_tags(cls):
        # The estimator pickles through causilo's own ``export_estimator``, which leaves the network out.
        return {"pickles_pretrained_weights": False}

    def _more_tags(self):
        return {"can_refit_full": True}


class CausiloModel(CausiloModelBase):
    """Causilo 1.0 as used on TabArena."""

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``). It repeats the pin of
    #: the library version in ``pip_extra`` (``causilo.model_selection``); after a library bump that moves the pin, certify's
    #: ``pinned_files`` gate fails and prints the new line.
    hub_weights = (
        {
            "repo": "nums-ai/causilo",
            "commit": "94f2bd91db0737d4da59f347910662905ecb5a09",
            "files": (
                "classifier/config.json",
                "classifier/model.safetensors",
                "regressor/config.json",
                "regressor/model.safetensors",
            ),
        },
    )
    ag_key = "TA-CAUSILO"
    ag_name = "Causilo"
    model_version: ClassVar[str] = "1.0"
    #: Causilo 1.0 pins seed 42 for every fold and the refit model, as its hosted runs did, so a rerun reproduces
    #: them.
    fixed_random_state: ClassVar[int | None] = 42
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "causilo",
        "causilo.serialization",
        "causilo.v1_0.engine",
        "causilo.v1_0.runtime",
    )
    #: The 1.0 runtime builds the network in ``causilo.v1_0.checkpoints.load_hosted_model(task)`` and the
    #: engine moves it to its device; one build per task and device per process. The loader has no
    #: device input, so ``_fit`` records the device on ``self.device`` before the fit.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="causilo.v1_0.checkpoints:load_hosted_model", key=("task",)
    )
    #: Causilo 1.0 and 1.5 are registered separately; each owns its ``share_weights`` class setting.
    class_settings_per_subclass = True
    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the least
    #: reduction first; each bounds the columns and the cells, so one ladder serves wide and long tables.
    #: Columns: 1.0 holds the column summaries of every feature group (three columns) on the GPU, 393 kB per
    #: column while the second summaries are computed, against 80% of the free memory, which bounds a fit at
    #: about 200k columns on the 96 GB RTX PRO 6000 (a 506 x 473k methylation table failed the library's
    #: budget check). 140k keeps 30% of that free, and the second step halves it. Cells: the encoded context
    #: lives on the host, about 65 bytes per training cell on a CPU fit of maps_router_eta_1m (6.8 GB at
    #: 100M cells, 19.3 GB at 299M), so 1.5B cells take about 100 GB of the 176 GB host. The second step,
    #: 750M cells, holds at the highest rate the GPU runs recorded (160 bytes per cell, about 125 GB).
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {"max_cols": 140_000, "max_cells": 1_500_000_000},
        {"max_cols": 70_000, "max_cells": 750_000_000},
    )

    def _set_default_params(self):
        super()._set_default_params()
        self._set_default_param_value("n_estimators", 8)


class Causilo15Model(CausiloModelBase):
    """Causilo 1.5 with the library's task-specific ensemble defaults.

    Declares no ``shared_weights``: causilo 1.5.1's public loader would fit a declaration, but AutoGluon's
    weightless pickle would still carry the network's child modules, which the fitted runners reference.
    The fits share one network per process through the developer fix in ``causilo/_estimators.py`` instead,
    which keeps causilo's own pickle, and switch it off the way a declaring wrapper does
    (``ag_args_fit={"share_pretrained_weights": False}`` or the ``share_weights`` class setting).
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``). It repeats the pin of
    #: the library version in ``pip_extra`` (``causilo.model_selection``); after a library bump that moves the pin, certify's
    #: ``pinned_files`` gate fails and prints the new line.
    hub_weights = (
        {
            "repo": "nums-ai/causilo-1.5",
            "commit": "4ca2275bae85014a19422e8c18fcf8f24c5c14e1",
            "files": (
                "classifier/config.json",
                "classifier/model.safetensors",
                "regressor/config.json",
                "regressor/model.safetensors",
            ),
        },
    )
    ag_key = "TA-CAUSILO-1.5"
    ag_name = "TA-Causilo-1.5"
    model_version: ClassVar[str] = "1.5"
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "causilo",
        "causilo.serialization",
        "causilo.v1_5.engine",
        "causilo.v1_5.runtime",
        # Triton kernels of the CUDA path, imported at their first call.
        "causilo.v1_5.kernels.triton.cls_attention",
        "causilo.v1_5.kernels.triton.cls_readout",
        "causilo.v1_5.kernels.triton.head_normalization",
        "causilo.v1_5.kernels.triton.query_gain",
        "causilo.v1_5.kernels.triton.regression_mean",
        "causilo.v1_5.kernels.triton.residual_normalization",
        "causilo.v1_5.kernels.triton.swiglu",
    )
    #: The ``share_weights`` switch of ``model_class_settings``, as a declaring wrapper gets it.
    class_settings_cls = SharedWeightsClassSettings
    #: The steps of the attempts after a failure on memory or time, the least reduction first; each bounds
    #: the columns and the cells. Columns: 1.5 keeps the K/V summaries of all eight column layers on the
    #: GPU, 4.2 MB per column by the library's own estimate, against 80% of the free memory, which bounds a
    #: fit at about 21k columns on the 96 GB card (a 506 x 473k methylation table failed the library's budget
    #: check; kdd_cup_09_appetency, 12.7k columns, fitted at a 43 GB peak). 15k keeps 30% of that free, and
    #: the second step halves it. Cells: ``max_context`` already bounds the rows each member attends to,
    #: and the largest table fitted, numerai_v5_2_1m at 2.4B cells, peaked at 101 GB of host memory; 3B cells
    #: stay within the 176 GB host at that rate, and the second step halves it.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {"max_cols": 15_000, "max_cells": 3_000_000_000},
        {"max_cols": 7_500, "max_cells": 1_500_000_000},
    )

    def _set_default_params(self):
        super()._set_default_params()
        # The authors' setting for large tables: each member samples its own 200k-row context. Tables up to
        # 200k training rows (every TabArena-v0.1 split) take the same full-context path as max_context=None.
        self._set_default_param_value("max_context", 200_000)

    def _prepare_estimator(self, estimator) -> None:
        from tabarena.models.causilo._estimators import attach_shared_network

        self._shared_network = None
        aux = self.aux_params
        if aux.save_pretrained_weights or not getattr(aux, "share_pretrained_weights", True):
            return
        if not type(self).get_class_settings().share_weights:
            return
        task = "regression" if self.problem_type == "regression" else "classification"
        self._shared_network = attach_shared_network(estimator, task=task)

    def get_info(self, include_feature_metadata: bool = True) -> dict:
        from tabarena.models.causilo._estimators import shared_network_info

        info = super().get_info(include_feature_metadata=include_feature_metadata)
        record = getattr(self, "_shared_network", None)
        info["shared_weights"] = None if record is None else shared_network_info(record)
        return info

    def _preprocess(self, X: pd.DataFrame, is_train: bool = False, **kwargs) -> pd.DataFrame:
        """Give integer category labels string labels.

        The 1.5 runtime reads numeric category labels as ordered levels and interpolates a category
        missing from the context between its neighbours. AutoGluon codes every categorical column as
        integers (TabArena) or keeps a dataset's integer IDs (BeyondArena), so a fold-unseen category of a
        nominal column would get an interpolated code instead of the library's encoding for an unseen text
        category. The zero-padded labels keep the codes' order, so seen categories encode as before;
        AutoGluon drops categories seen fewer than twice, so every category a test row carries is in the
        refit model's context and only out-of-fold rows change.

        The fit decides which columns get labels and stores them: the same column can reach predict with
        another category dtype (BeyondArena's preprocessing returns an ``object`` index of Python ints
        there), and a column labelled at fit but not at predict matches no category of the context.
        """
        import pandas as pd

        X = super()._preprocess(X, **kwargs)
        if is_train:
            self._labelled_categories = [
                column
                for column in X.columns
                if isinstance(X[column].dtype, pd.CategoricalDtype)
                and len(X[column].cat.categories)
                and all(_integer_label(value) is not None for value in X[column].cat.categories)
            ]
        columns = [
            column
            for column in getattr(self, "_labelled_categories", ())
            if column in X.columns and isinstance(X[column].dtype, pd.CategoricalDtype)
        ]
        if not columns:
            return X
        X = X.copy(deep=False)
        for column in columns:
            X[column] = X[column].cat.rename_categories(_category_label)
        return X


def _integer_label(value) -> int | None:
    """``value`` as a Python int when it is an integer (also an integral float or an ``object`` int), else None."""
    import numbers

    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and float(value).is_integer():
        return int(value)
    return None


def _category_label(value) -> str:
    """The string label of a category: ``c`` plus the integer zero-padded to 19 digits, else ``s`` plus its text.

    A fixed width keeps a code's label the same whatever other categories the column's dtype holds
    (BeyondArena's preprocessing keeps unseen categories in the dtype at predict time).
    """
    code = _integer_label(value)
    return f"c{code:019d}" if code is not None else f"s{value}"
