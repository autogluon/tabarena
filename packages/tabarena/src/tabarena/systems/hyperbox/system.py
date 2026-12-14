from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    import pandas as pd
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


class HyperboxSystemModel(ExternalSystemModel):
    """TabArena system wrapper for ``hyperbox-gbdt`` (``HyperboxRegressor`` / ``HyperboxClassifier``)."""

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
    ) -> None:
        from hyperbox_gbdt import HyperboxClassifier, HyperboxRegressor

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

        time_col = getattr(validation_metadata, "time_on", None)
        if groups is None and time_col is not None and time_col in X.columns:
            y_arr = None if problem_type == "regression" else y.to_numpy()
            cand = _make_expanding_temporal_folds(X[time_col], self.n_folds, y=y_arr)
            if cand:
                folds = cand

        if problem_type == "regression":
            model = HyperboxRegressor(
                mode=self.mode,
                n_folds=self.n_folds,
                random_state=seed,
                n_jobs=n_jobs,
            )
        else:
            metric_name = getattr(eval_metric, "name", "") or ""
            metric = "log_loss" if "log_loss" in metric_name else "roc_auc"
            model = HyperboxClassifier(
                mode=self.mode,
                n_folds=self.n_folds,
                metric=metric,
                random_state=seed,
                n_jobs=n_jobs,
            )

        model.fit(X, y, groups=groups, folds=folds)
        self._model = model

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


def _coerce_time_values(series: pd.Series) -> np.ndarray | None:
    import pandas as pd

    if pd.api.types.is_datetime64_any_dtype(series):
        vals = series.astype("int64").to_numpy(dtype=np.float64)
    elif pd.api.types.is_numeric_dtype(series):
        vals = series.to_numpy(dtype=np.float64)
    else:
        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.isna().any():
            return None
        vals = parsed.astype("int64").to_numpy(dtype=np.float64)
    if np.isnan(vals).any():
        return None
    return vals


def _make_expanding_temporal_folds(
    time_series: pd.Series,
    n_folds: int,
    *,
    y: np.ndarray | None = None,
) -> list[tuple[list[int], list[int]]]:
    time_vals = _coerce_time_values(time_series)
    if time_vals is None or len(time_vals) < 3:
        return []

    order = np.argsort(time_vals, kind="mergesort")
    sorted_t = time_vals[order]
    uniq_t, starts = np.unique(sorted_t, return_index=True)
    if len(uniq_t) < 3:
        return []

    blocks = np.split(order, starts[1:])
    n_chunks = min(max(2, n_folds) + 1, len(blocks))
    target_size = len(time_vals) / n_chunks

    chunks: list[list[int]] = []
    cur: list[int] = []
    for i, blk in enumerate(blocks):
        cur.extend(blk.tolist())
        remaining_blocks = len(blocks) - 1 - i
        remaining_chunks = n_chunks - len(chunks) - 1
        if remaining_chunks > 0 and (len(cur) >= target_size or remaining_blocks <= remaining_chunks):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    if len(chunks) < 2:
        return []

    train_acc: list[int] = list(chunks[0])
    start_chunk = 1
    if y is not None:
        all_classes = set(np.unique(y).tolist())
        while start_chunk < len(chunks) and set(np.unique(y[train_acc]).tolist()) != all_classes:
            train_acc.extend(chunks[start_chunk])
            start_chunk += 1
        if start_chunk >= len(chunks):
            return []

    folds: list[tuple[list[int], list[int]]] = []
    for ch in chunks[start_chunk:]:
        folds.append((list(train_acc), ch))
        train_acc.extend(ch)
    return folds
