from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tabarena.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    from autogluon.core.metrics import Scorer

    from tabarena.benchmark.task.metadata import ValidationMetadata

DEFAULT_HF_REPO = "tomcupr/Zitra-Tab-3.5"
DEFAULT_HF_REVISION = "22c0a522938366e10631ffae8db986aad35f5f2a"


def _log(msg: str) -> None:
    print(f"[Zitra-Tab-3.5 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _blas_thread_limit(num_cpus: int | None):
    from threadpoolctl import threadpool_limits

    limit = max(1, min(4, int(num_cpus))) if num_cpus is not None else 4
    return threadpool_limits(limits=limit, user_api="blas")


class ZitraTabSystemModel(ExternalSystemModel):
    """Zitra-Tab-3.5: Commercially permissive 11-expert multi-TFM tabular system.

    Combines open-weight foundation backbones (Kumo-Tabular, Inpriora, TabSil, TabICLv2,
    Mitra-v2) with RealMLP, TabM, CatBoost, XGBoost, and LightGBM using split-aware OOF
    stacking, CDF-space quantile pooling, and Mondrian conformal spread calibration.
    All predictions are strictly inductive: retrieval centroids, preprocessing, stacking
    weights, and spread calibration fit exclusively on training rows.

    Weights & model card: https://huggingface.co/tomcupr/Zitra-Tab-3.5
    Code: https://github.com/tomascupr/zitra-forecast
    """

    uses_ray = False
    warmup_modules = ("zitra_tab", "torch")
    warmup_torch_device = True

    def __init__(
        self,
        *,
        preset: str = "frontier",
        repo_id: str = DEFAULT_HF_REPO,
        revision: str = DEFAULT_HF_REVISION,
        device: str | None = None,
        weights_root: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.preset = preset
        self.repo_id = repo_id
        self.revision = revision
        self.device = device
        self.weights_root = weights_root
        self._x_tr: pd.DataFrame | None = None
        self._y_tr: np.ndarray | None = None
        self._classes: np.ndarray | None = None
        self._groups: np.ndarray | None = None
        self._timestamps: np.ndarray | None = None
        self._task_type: str = "regression"
        self._eval_metric: str = "auto"
        self._seed: int = 42
        self._device_resolved: str = "cpu"
        self._num_cpus: int | None = None
        self._memory_limit: float | None = None
        self._time_limit: float | None = None
        self._last_x_ref: pd.DataFrame | None = None
        self._last_pred: np.ndarray | None = None
        self._last_point_pred: np.ndarray | None = None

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
    ):
        import torch

        cuda_available = torch.cuda.is_available()
        if self.device is not None:
            self._device_resolved = self.device
        elif (num_gpus is None or num_gpus > 0) and cuda_available:
            self._device_resolved = "cuda"
        else:
            self._device_resolved = "cpu"

        self._task_type = "regression" if problem_type == "regression" else "classification"
        self._eval_metric = str(getattr(eval_metric, "name", eval_metric) or "auto").lower()
        self._seed = 42 if random_state is None else int(random_state)
        self._num_cpus = num_cpus
        self._memory_limit = memory_limit
        self._time_limit = time_limit
        self._x_tr = X.copy()
        self._last_x_ref = None
        self._last_pred = None
        self._last_point_pred = None

        self._groups = None
        self._timestamps = None
        if validation_metadata is not None:
            g_col = getattr(validation_metadata, "group_on", None)
            t_col = getattr(validation_metadata, "time_on", None)
            if isinstance(g_col, str) and g_col in X.columns:
                self._groups = pd.Categorical(X[g_col]).codes.astype(np.int64)
            elif isinstance(g_col, (list, tuple)) and len(g_col) > 0 and all(c in X.columns for c in g_col):
                self._groups = pd.Categorical(X[list(g_col)].astype(str).agg("_".join, axis=1)).codes.astype(np.int64)
            if isinstance(t_col, str) and t_col in X.columns:
                s_t = X[t_col]
                if pd.api.types.is_datetime64_any_dtype(s_t):
                    self._timestamps = (s_t.astype("int64") / 1e9).to_numpy(dtype=np.float64)
                else:
                    self._timestamps = pd.to_numeric(s_t, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        if self._task_type == "classification":
            cats = pd.Categorical(y)
            self._classes = np.asarray(cats.categories)
            self._y_tr = cats.codes.astype(np.int64)
        else:
            self._classes = None
            self._y_tr = np.asarray(y, dtype=np.float64)

        _log(
            f"prepared target={target_name!r} task={self._task_type} X={X.shape} "
            f"metric={self._eval_metric} device={self._device_resolved} "
            f"cpus={self._num_cpus} mem={self._memory_limit} time_limit={self._time_limit}"
        )
        return self

    def _run_zitra(self, X: pd.DataFrame) -> np.ndarray:
        if self._last_pred is not None and X is self._last_x_ref:
            return self._last_pred
        if self._x_tr is None or self._y_tr is None:
            raise RuntimeError("ZitraTabSystemModel must be fitted before calling predict.")

        from zitra_tab import ZitraTab

        eff_preset = self.preset
        if self._time_limit is not None and self._time_limit < 60.0 and eff_preset == "frontier":
            eff_preset = "fast"

        start = time.monotonic()
        with _blas_thread_limit(self._num_cpus):
            model = ZitraTab.from_pretrained(
                self.repo_id,
                revision=self.revision,
                task=self._task_type,
                preset=eff_preset,
                eval_metric=self._eval_metric,
                device=self._device_resolved,
                seed=self._seed,
                local_files_only=True,
                weights_root=self.weights_root,
            )
            model.fit(self._x_tr, self._y_tr, groups=self._groups, timestamps=self._timestamps)
            if self._task_type == "classification":
                out = model.predict_proba(X)
                point_pred = None
            else:
                out = model.predict_quantiles(X)
                point_pred = model.last_point_pred

        self._last_x_ref = X
        self._last_pred = out
        self._last_point_pred = point_pred
        _log(f"predict done in {time.monotonic() - start:.1f}s X={X.shape} failed={model.failed_experts}")
        return out

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        out = self._run_zitra(X)
        if self._task_type == "regression":
            if self._last_point_pred is not None:
                return pd.Series(self._last_point_pred, index=X.index)
            from zitra_tab import TAIL_DENSE_Q_GRID, quantile_expected_value

            return pd.Series(quantile_expected_value(out, TAIL_DENSE_Q_GRID), index=X.index)
        if self._classes is None:
            raise RuntimeError("Missing class labels for classification task.")
        idx = np.argmax(out, axis=-1)
        return pd.Series(self._classes[idx], index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._run_zitra(X)
        if self._classes is None:
            raise RuntimeError("_predict_proba is only valid for classification tasks.")
        return pd.DataFrame(out, index=X.index, columns=self._classes)

    def cleanup(self) -> None:
        self._x_tr = None
        self._y_tr = None
        self._groups = None
        self._timestamps = None
        self._last_x_ref = None
        self._last_pred = None
        self._last_point_pred = None
