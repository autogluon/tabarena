from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import pandas as pd
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


class HyperboxSystemModel(ExternalSystemModel):
    """TabArena system wrapper for ``hyperbox-gbdt`` (``HyperboxRegressor`` / ``HyperboxClassifier``).

    ``time_limit`` is best effort: hyperbox checks it between boosting rounds and chains. On every fold, the linear and
    spline base fits, feature binning, and the first boosting round run to completion, so a short budget can be exceeded.
    """

    warmup_modules = ("hyperbox_gbdt",)

    def __init__(self, *, mode: str = "standard", n_folds: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.n_folds = n_folds
        self._model = None
        self._drop_cols: list[str] = []

    def _fit_system(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        target_name: str,
        problem_type: str,
        eval_metric: Scorer,
        validation_metadata: ValidationMetadata,
        num_cpus: int | None,
        num_gpus: int | None,
        memory_limit: float | None,
        time_limit: float | None,
        random_state: int | None,
    ) -> HyperboxSystemModel:
        from hyperbox_gbdt import HyperboxClassifier, HyperboxRegressor, make_temporal_folds

        t0 = time.monotonic()
        n_jobs = int(num_cpus) if num_cpus is not None and num_cpus > 0 else -1
        seed = 42 if random_state is None else int(random_state)

        groups = None
        folds = None
        self._drop_cols = []
        group_col = getattr(validation_metadata, "group_on", None)
        if group_col is not None:
            group_cols = list(group_col) if isinstance(group_col, (list, tuple)) else [group_col]
            present = [col for col in group_cols if col in X.columns]
            if len(present) == len(group_cols) and present:
                groups = X[present[0]] if len(present) == 1 else X[present].astype(str).agg("_".join, axis=1)
                self._drop_cols = present
                X = X.drop(columns=present)
            else:
                missing = [col for col in group_cols if col not in X.columns]
                logger.warning("Dropping group_on=%r; missing columns in X: %s", group_col, missing)

        time_col = getattr(validation_metadata, "time_on", None)
        if groups is not None and isinstance(time_col, str) and time_col in X.columns:
            logger.info("Ignoring time_on=%r because group_on=%r is active.", time_col, group_col)
        if groups is None and isinstance(time_col, str) and time_col in X.columns:
            y_arr = None if problem_type == "regression" else y.to_numpy()
            try:
                folds = make_temporal_folds(X[time_col], n_folds=self.n_folds, y=y_arr)
            except ValueError as exc:
                logger.warning("Falling back from temporal folds on %r: %s", time_col, exc)
                folds = None

        if problem_type == "regression":
            model = HyperboxRegressor(
                mode=self.mode,
                n_folds=self.n_folds,
                random_state=seed,
                n_jobs=n_jobs,
            )
        else:
            metric_name = getattr(eval_metric, "name", "") or ""
            metric = "log_loss" if problem_type == "multiclass" or "log_loss" in metric_name else "roc_auc"
            model = HyperboxClassifier(
                mode=self.mode,
                n_folds=self.n_folds,
                metric=metric,
                random_state=seed,
                n_jobs=n_jobs,
            )

        fit_time_limit = None
        if time_limit is not None:
            remaining = float(time_limit) - (time.monotonic() - t0)
            fit_time_limit = max(0.0, 0.9 * remaining)

        model.fit(X, y, groups=groups, folds=folds, time_limit=fit_time_limit)
        for attr in ("oof_", "oof_covered_"):
            if hasattr(model, attr):
                delattr(model, attr)
        self._model = model
        return self

    def _prepare_predict_X(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._drop_cols:
            return X
        drop = [col for col in self._drop_cols if col in X.columns]
        return X.drop(columns=drop) if drop else X

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        import pandas as pd

        return pd.Series(self._model.predict(self._prepare_predict_X(X)), index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        import pandas as pd

        proba = self._model.predict_proba(self._prepare_predict_X(X))
        return pd.DataFrame(proba, index=X.index, columns=self._model.classes_)

    def cleanup(self) -> None:
        self._model = None
        self._drop_cols = []
