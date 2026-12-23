from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class BoostICLModel(AbstractTorchModel):
    """BoostICL: GPU-boosted oblivious trees with a small pretrained in-context head.

    Paper: "BoostICL: In-Context Correction of Gradient-Boosted Trees", Doron Cohen and Ofir Lindenbaum (2026),
    preprint at https://github.com/Ofirlin/BoostICL/blob/v0.4.0/paper/BoostICL_preprint.pdf
    Code: https://github.com/Ofirlin/BoostICL (Apache-2.0)

    One configuration at every table size. A fit grows one bag of boosted oblivious decision trees on the
    GPU (up to 768 rounds for a binary target, 64 rounds per class one-vs-rest otherwise, with gradient-weighted
    (MVS) split rows above 16,384 rows for a binary target) and stores, with the trees, the training-side
    state of a frozen 401k-parameter head. The head was pretrained on synthetic and real OpenML tables,
    distilled from Kumo-Tabular-Small (no Kumo weights or code ship with it); it reads a query's leaves and
    the training rows that share them and corrects the trees' logit, at every table size. Prediction scores
    rows from the stored model, so a row's output does not depend on the rows scored with it.
    Classification only.

    A binary target stops its rounds on the log loss of the validation rows (they never enter split search
    or leaf values); the refit on all rows runs the rounds the fold stopped at, through ``params_trained``.
    Multiclass probabilities are the plain softmax of the one-vs-rest logits (no temperature is fitted;
    TabArena calibrates post hoc).

    ``time_limit``: the fit has no loop to stop, so the library checks the budget up front against its
    own estimate of the fit time, with a safety factor of 2 for the estimate's error (measured/estimated
    GPU fit time was 0.15 to 1.5 on 30 TabArena tables), and raises before fitting when it does not fit; the wrapper turns that into
    ``TimeLimitExceeded``. At TabArena's limit (3,600 s) no fit is skipped.
    """

    ag_key = "TA-BOOSTICL"
    ag_name = "TA-BoostICL"
    ag_priority = 65
    seed_name = "random_state"
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "boosticl",
        "boosticl.estimator",
        "boosticl.encoding",
        "boosticl.s5_model",
        "boosticl.s7_backbone",
        "boosticl.s7_ta",
        "boosticl.s23_state",
    )

    needs_validation = True  # without X_val a binary fit holds out a random 10% of the training rows
    _supported_problem_types: ClassVar[list[str]] = ["binary", "multiclass"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 0  # the library runs on the CPU as well, much slower

    _default_auxiliary_params_extra: ClassVar[dict] = {"valid_raw_types": ["int", "float", "category"]}
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        # Only the refit on all rows predicts (refit_folds), so a seed per fold would average nothing.
        "vary_seed_across_folds": False,
    }

    #: The head is one frozen network per checkpoint and device; ``load_network`` returns it.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="boosticl.estimator:load_network",
        key=("checkpoint",),
    )
    #: The default fit is already the cheap one (one bag).
    cheap_hyperparameters: ClassVar[dict] = {}

    def fit(self, **kwargs):
        # AutoGluon's resource preprocessing can replace an explicit zero with this class's GPU
        # preference. Keep CPU requests authoritative.
        self._fit_num_gpus_requested = kwargs.get("num_gpus")
        try:
            return super().fit(**kwargs)
        finally:
            self.__dict__.pop("_fit_num_gpus_requested", None)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        time_limit: float | None = None,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        import time

        import numpy as np
        from autogluon.core.utils.exceptions import TimeLimitExceeded
        from boosticl import BoostICLClassifier, FitTimeExceeded

        start = time.time()
        if getattr(self, "_fit_num_gpus_requested", None) == 0:
            num_gpus = 0
        params = self._get_model_params().copy()
        requested_device = params.pop("device", "auto")
        if requested_device == "cpu":
            device = "cpu"
        else:
            device = self._resolve_fit_device(
                num_gpus=num_gpus,
                gpu_device="cuda" if requested_device == "auto" else requested_device,
            )
        self.device = device  # also the shared network's device

        X = self.preprocess(X, is_train=True)
        if X_val is not None:
            X_val, y_val = self.preprocess(X_val), np.asarray(y_val)
        if time_limit is not None:
            # The library checks its estimate against the budget that is left after preprocessing.
            time_limit = time_limit - (time.time() - start)
        # The estimator scopes its thread count and float settings to each call and restores them.
        self.model = BoostICLClassifier(device=device, n_jobs=num_cpus, **params)
        try:
            # A fold's rows can miss a class; the estimator keeps one output column per label of the task.
            # Binary targets stop their boosting rounds on the log loss of the validation rows.
            self.model.fit(
                X, np.asarray(y), X_val=X_val, y_val=y_val, classes=np.arange(self.num_classes), time_limit=time_limit
            )
        except FitTimeExceeded as e:
            logger.warning(f"\tWarning: {e}; skipping the model.")
            raise TimeLimitExceeded from e
        if self.model.early_stopping == "val" and X_val is not None and self.num_classes == 2:
            # A refit on all rows has no validation rows: it runs the rounds this fit stopped at.
            self.params_trained["rounds_binary"] = max(1, round(self.model.rounds_))
            self.params_trained["early_stopping"] = False

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X, **kwargs)
        return self._convert_proba_to_unified_form(self.model.predict_proba(X))

    def get_device(self) -> str:
        return self.model.device_

    def _set_device(self, device: str):
        self.model.to(device)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}
