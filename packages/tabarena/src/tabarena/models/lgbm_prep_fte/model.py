"""LightGBM with TabPrep feature engineering, one config of the LightGBM-Prep-FTE portfolio.

:class:`LGBMPrepModel` is one bag child: AutoGluon's preprocessing, then (for a TabPrep config) TabPrep fitted on
the child's training rows only and applied to its validation rows, then AutoGluon's ``LGBModel`` with the config's
LightGBM parameters and the seed TabArena assigns to the child. The outer AutoGluon bag owns the folds and the
out-of-fold / test averaging. The portfolio's first config (no TabPrep, no LightGBM parameters) is the LightGBM
default. The two arena entries are thin subclasses, so each runs and is hosted under its own name.
"""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from autogluon.core.models import AbstractModel
from autogluon.core.utils.exceptions import TimeLimitExceeded
from autogluon.tabular.models import LGBModel

from tabarena.models.lgbm_prep_fte._tabprep import tabprep_frames

MAX_THREADS = 16
"""LightGBM and the feature cap use at most this many threads, as in the reference runs."""

TABPREP_BYTES_PER_CELL = 32
"""Peak fit memory per training row and TabPrep column budget, in bytes: four float64 copies.

Measured on synthetic tables (20k and 80k rows, 28 input columns), one child fit of a TabPrep config peaked at
2.6 to 3.6 times ``rows * budget * 8`` bytes, TabPrep's generation and the capped LightGBM fit together.
"""


class LGBMPrepModel(AbstractModel):
    """One fitted inner fold of an LGBM-Prep config.

    Hyperparameters (one portfolio config): ``config_id`` (its id in the selection's config bank, ``None`` for
    the default), ``lightgbm`` (LightGBM parameters), ``tabprep_enabled`` and ``tabprep`` (TabPrep budgets and
    generation seeds).
    """

    ag_key = "LGBM-PREP-FTE200"
    ag_name = "LGBMPrepFTE200"
    # A bag child needs its inner validation fold, which TabArena's untimed warm-up fit does not pass.
    warmup_dummy_fit = False
    warmup_modules: ClassVar[tuple[str, ...]] = ("lightgbm",)
    _default_ag_args_ensemble_extra: ClassVar[dict] = {"vary_seed_across_folds": True}  # trained: a seed per fold model
    _supported_problem_types = ["binary", "multiclass", "regression"]

    def _get_default_resources(self):
        return min(MAX_THREADS, os.cpu_count() or 1), 0

    def get_minimum_resources(self, is_gpu_available=False):
        return {"num_cpus": 1, "num_gpus": 0}

    def _more_tags(self):
        return {"can_refit_full": False}

    def _estimate_memory_usage(self, X: pd.DataFrame, **kwargs) -> int:
        """Peak fit memory of one child, so the bag fits fewer folds at once when they would not fit in memory.

        A TabPrep config generates up to its column budget (the input columns plus every generator's maximum)
        before the cap: ``TABPREP_BYTES_PER_CELL`` bytes per row and budget column. The plain LightGBM configs
        use LightGBM's own estimate.
        """
        params = self._get_model_params()
        if not params.get("tabprep_enabled"):
            return LGBModel.estimate_memory_usage_static(
                X=X,
                y=kwargs.get("y"),
                hyperparameters=copy.deepcopy(params.get("lightgbm", {})),
                problem_type=self.problem_type,
                num_classes=self.num_classes,
            )
        tabprep = params["tabprep"]
        budget = X.shape[1] + sum(
            int(tabprep[key])
            for key in ("groupby_max_feats", "oafe_max_feats", "cat_combine_max_feats", "rsfc_n_subsets")
        )
        return int(TABPREP_BYTES_PER_CELL * len(X) * budget)

    def _fit(self, X, y, X_val=None, y_val=None, time_limit=None, num_cpus=MAX_THREADS, num_gpus=0, **kwargs):
        if num_gpus:
            raise ValueError("LGBM-Prep runs on CPUs only (num_gpus=0)")
        if X_val is None or y_val is None:
            raise ValueError("LGBM-Prep needs the inner validation fold of its bag")
        started = time.monotonic()
        params = self._get_model_params()
        lgbm_params = copy.deepcopy(params.get("lightgbm", {}))  # empty: the LightGBM default
        # Inner folds can arrive with non-contiguous indices; align targets by position.
        X = self.preprocess(X).reset_index(drop=True)
        X_val = self.preprocess(X_val).reset_index(drop=True)
        threads = min(MAX_THREADS, num_cpus)
        self.tabprep_ = None
        self.selected_columns_ = list(X.columns)
        self.prep_report_ = {"tabprep_enabled": bool(params.get("tabprep_enabled")), "lightgbm_threads": threads}
        if params.get("tabprep_enabled"):
            frames, report, self.tabprep_, self.selected_columns_ = tabprep_frames(
                {"train": X, "val": X_val, "test": X_val.iloc[:0]},
                np.asarray(y),
                self.problem_type,
                params["tabprep"],
                num_cpus=num_cpus,
            )
            X, X_val = frames["train"], frames["val"]
            self.prep_report_.update(report)
            self.prep_report_["stage_seconds"] = self.tabprep_.timings_
        self.prep_report_["preprocessing_seconds"] = time.monotonic() - started
        remaining = None if time_limit is None else time_limit - (time.monotonic() - started)
        if remaining is not None and remaining <= 0:
            raise TimeLimitExceeded(f"TabPrep used the whole fold budget: {self.prep_report_}")
        self.model = LGBModel(
            path=str(Path(self.path) / "lightgbm"),
            name="LightGBM",
            problem_type=self.problem_type,
            eval_metric=self.eval_metric,
            hyperparameters=lgbm_params,
        )
        self.model.fit(
            X=X,
            y=pd.Series(np.asarray(y), index=X.index),
            X_val=X_val,
            y_val=pd.Series(np.asarray(y_val), index=X_val.index),
            time_limit=remaining,
            num_cpus=threads,
            num_gpus=0,
            random_seed=self.random_seed,  # the seed TabArena assigns to this bag child
            num_classes=self.num_classes,  # the bag's class count, not the classes this fold's rows hold
            verbosity=0,
        )

    def _predict_proba(self, X, num_cpus=2, **kwargs):
        X = self.preprocess(X)
        if self.tabprep_ is not None:
            X = self.tabprep_.transform(X).loc[:, self.selected_columns_]
        return self.model.predict_proba(X, num_cpus=num_cpus)


class LGBMPrepFTE25Model(LGBMPrepModel):
    """The BeyondArena entry (the portfolio's first 26 configs), under its own name."""

    ag_key = "LGBM-PREP-FTE25"
    ag_name = "LGBMPrepFTE25"
