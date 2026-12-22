from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, ClassVar

from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

# Fit-time model for ``time_limit``: seconds ~ FIXED + head + rounds * per_round, where a "round" is one boosting
# round of one class (one-vs-rest multiclass runs n_classes per round). GPU constants: BoostICL 0.3.0 learning curves
# on an RTX 6000 Ada (1k-10M rows, 7-212 features; within ~1.4x of the measured fit above 100k rows). CPU constants:
# 8 threads on a Xeon host (scripts/s52_cpu_cal.py; within ~2x on 3k-150k rows); a CPU round has a ~30 ms floor.
FIT_FIXED_S = 0.5
GPU_ROUND_S, GPU_CELL_S = 4e-4, 4e-10  # per round, per round * row * feature
CPU_ROUND_S, CPU_CELL_S = 0.03, 1e-8  # binary: max(round, cell * n * d)
CPU_OVR_ROUND_S, CPU_OVR_CELL_S = 0.02, 1e-7  # multiclass, per class-round: round + cell * n * d
CPU_HEAD_ROW_S = 5e-5  # head state on the CPU, per training row and class
SAFETY_GPU, SAFETY_CPU = 1.5, 2.0  # the estimate is within ~1.4x (GPU) and ~2x (CPU); the fit cannot stop midway
MIN_ROUNDS = 48  # the smallest round count the entry runs at any size (binary, up to 40,000 rows)


class BoostICLModel(AbstractTorchModel):
    """BoostICL: GPU-boosted oblivious trees with a small pretrained in-context head.

    Paper: "BoostICL: In-Context Correction of Gradient-Boosted Trees", Doron Cohen and Ofir Lindenbaum (2026),
    preprint at https://github.com/Ofirlin/BoostICL/blob/v0.4.0/paper/BoostICL_preprint.pdf
    Code: https://github.com/Ofirlin/BoostICL (Apache-2.0)

    A fit grows one bag of boosted oblivious decision trees on the GPU (for a binary target 48 rounds up to
    100,000 training rows and 768 above, with gradient-weighted (MVS) split rows above 16,384 rows; 64 rounds
    per class one-vs-rest otherwise) and stores, with the trees, the training-side state of a frozen
    401k-parameter head. The head was pretrained on synthetic and real OpenML tables, distilled from
    Kumo-Tabular-Small (no Kumo weights or code ship with it); it reads a query's leaves and the training
    rows that share them and corrects the trees' logit. Above 40,000 training rows the head is skipped.
    Prediction scores rows from the stored model, so a row's output does not depend on the rows scored with
    it. Classification only.

    Multiclass probabilities are a softmax of the one-vs-rest logits at one temperature. A fold model
    picks it on the validation rows it is given and reports it as the trained ``log_temperature``; the
    refit model inherits the folds' mean. A fit without validation rows and without an inherited value
    picks it on an internal stratified 20% holdout, so the class states ``needs_validation`` and TabArena
    never runs it without validation rows.

    The boosting rounds stop early on a leave-one-out log loss over the training rows; no rows are split off
    and ``X_val`` is not used for it (it is used only for the multiclass temperature).

    ``time_limit``: the round count is planned before the fit and the fit itself has no loop to stop, so
    the budget is checked up front against an estimate of the fit time, with a safety factor for the
    estimate's error (1.5 on the GPU, 2 on the CPU). If the estimate does not fit the time left, a binary fit above 100,000 rows (768 rounds) is run with fewer rounds, never fewer
    than 48. A fit that does not fit even then, or a multiclass fit (64 rounds per class, not reduced),
    raises ``TimeLimitExceeded``, so AutoGluon skips the model. At TabArena's limit (3,600 s) no fit is
    cut.
    """

    ag_key = "TA-BOOSTICL"
    ag_name = "TA-BoostICL"
    ag_priority = 65
    seed_name = "random_state"
    needs_validation = True  # without X_val a multiclass fit picks its temperature on a random 20% of the training rows
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "boosticl",
        "boosticl.estimator",
        "boosticl.encoding",
        "boosticl.s5_model",
        "boosticl.s7_backbone",
        "boosticl.s7_ta",
        "boosticl.s23_state",
    )

    _supported_problem_types: ClassVar[list[str]] = ["binary", "multiclass"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 0  # the library runs on the CPU as well, much slower

    _default_auxiliary_params_extra: ClassVar[dict] = {"valid_raw_types": ["int", "float", "category"]}
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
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
        import numpy as np
        from boosticl import BoostICLClassifier

        time_start = time.time()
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

        multiclass = self.problem_type == "multiclass"
        temperature = params.pop("temperature", "auto")
        log_temperature = params.pop("log_temperature", None)
        validation = {}
        X = self.preprocess(X, is_train=True)
        if multiclass and X_val is not None and y_val is not None and len(X_val) > 0:
            validation = {"X_val": self.preprocess(X_val), "y_val": np.asarray(y_val)}
        elif multiclass and log_temperature is not None:
            temperature = float(np.exp(log_temperature))  # the refit model: the folds' mean

        # The estimator scopes its thread count and float settings to each call and restores them.
        self.model = BoostICLClassifier(device=device, n_jobs=num_cpus, temperature=temperature, **params)
        if time_limit is not None:
            holdout = multiclass and temperature == "auto" and not validation  # a second fit picks the temperature
            self._fit_within(time_limit - (time.time() - time_start), X.shape, device, holdout)
        # A fold's rows can miss a class; the estimator keeps one output column per label of the task.
        self.model.fit(X, np.asarray(y), classes=np.arange(self.num_classes), **validation)
        if multiclass:
            self.params_trained["log_temperature"] = float(np.log(self.model.temperature_))

    def _fit_within(self, time_left: float, shape: tuple[int, int], device: str, holdout: bool = False):
        """Plan the fit for ``time_left`` seconds: keep it, cut a large binary fit's rounds, or raise."""
        from autogluon.core.utils.exceptions import TimeLimitExceeded

        if time_left <= 0:
            raise TimeLimitExceeded
        n, d = shape
        d = max(d, 1)
        n_classes = int(self.num_classes)
        rounds = self.model.planned_rounds(n, n_classes)
        per_class = n_classes if n_classes > 2 else 1
        repeat = 2 if holdout else 1  # the temperature fit on 80% of the rows, then the full fit
        fixed = FIT_FIXED_S
        gpu = str(device).startswith("cuda")
        safety = SAFETY_GPU if gpu else SAFETY_CPU
        budget = time_left / safety
        if gpu:
            per_round = per_class * (GPU_ROUND_S + GPU_CELL_S * n * d)
        else:
            if n_classes > 2:
                per_round = per_class * (CPU_OVR_ROUND_S + CPU_OVR_CELL_S * n * d)
            else:
                per_round = max(CPU_ROUND_S, CPU_CELL_S * n * d)
            head_on = self.model.head and not (self.model.head_max_rows and n > self.model.head_max_rows)
            fixed += repeat * CPU_HEAD_ROW_S * n * per_class if head_on else 0.0
        per_round *= repeat
        expected = fixed + rounds * per_round
        if expected <= budget:
            return
        affordable = int((budget - fixed) / per_round) if budget > fixed else 0
        if n_classes == 2 and rounds > MIN_ROUNDS and affordable >= MIN_ROUNDS:
            logger.warning(
                f"\tWarning: BoostICL is expected to need {expected:.1f}s for {rounds} rounds, more than the "
                f"{time_left:.1f}s left allow at a {safety}x margin; fitting {affordable} rounds instead."
            )
            self.model.set_params(rounds_binary=affordable)
            return
        logger.warning(
            f"\tWarning: BoostICL is expected to need {expected:.1f}s to train, more than the {time_left:.1f}s "
            f"left allow at a {safety}x margin; skipping the model."
        )
        raise TimeLimitExceeded

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X, **kwargs)
        return self._convert_proba_to_unified_form(self.model.predict_proba(X))

    def get_device(self) -> str:
        return self.model.device_

    def _set_device(self, device: str):
        self.model.to(device)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}
