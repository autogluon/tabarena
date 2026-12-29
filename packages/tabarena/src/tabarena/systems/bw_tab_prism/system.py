"""BW-TAB-PRISM: Commercial-Permissive Multi-Paradigm Tabular System for TabArena & BeyondArena.

Strictly inductive ExternalSystemModel combining orthogonal open commercial-permissive paradigms:
  1. Full-Context Native bf16 TabICLv2 (BSD-3-Clause) over raw view and domain-enriched multi-view
     (strictly fold-fit numeric-string recovery, orthogonal ratio/difference interactions, frequencies).
  2. Full-Context Native bf16 TabPFN v2 (Prior Labs License v1.1, strictly ModelVersion.V2; zero v2.5).
  3. Multi-Scale ARD-RKHS Dual Kernel Machine (Laplacian L1 + Matern-3/2 + RBF in Rank-Gaussian space).
  4. Native-Categorical Tuned GBDT Trio (CatBoost, LightGBM, LightGBM-ExtraTrees, XGBoost) plus
     skew-triggered Yeo-Johnson regression arm evaluated strictly in raw target space.
  5. Cosine-SWA Periodic Numerical Embedding (PLR) + Residual SwiGLU Network.
  6. Per-model fold-fit temperature calibration + nested-CV metric-aligned Caruana portfolio ensembling.

Time budget enforcement: checks deadline between model families so short budgets terminate cleanly;
each individual fold/refit completes before returning. Memory limit is best effort: TabICLv2 uses
``safety_factor=0.72`` and TabPFN v2 uses ``memory_saving_mode="auto"``; GBDT arms have no unified
memory cap.
"""

from __future__ import annotations

import gc
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.spatial.distance import cdist
from scipy.special import expit, logit, softmax
from sklearn.feature_selection import f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, StandardScaler

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


def _safe_clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    p = np.nan_to_num(p, nan=0.5)
    if p.ndim == 1:
        return np.clip(p, eps, 1.0 - eps)
    p = np.clip(p, eps, 1.0 - eps)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)


def _align_classes(p: np.ndarray, model_classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.full((len(p), n_classes), 1e-6, dtype=np.float64)
    for j, c in enumerate(model_classes):
        ci = int(c)
        if 0 <= ci < n_classes:
            out[:, ci] = p[:, j]
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def _stratified_or_uniform_cap(n: int, y: np.ndarray, max_n: int, problem_type: str, seed: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if problem_type in ("binary", "multiclass"):
        sub_idx = []
        for cls_v in np.unique(y):
            c_idx = np.where(y == cls_v)[0]
            take = max(2, min(len(c_idx), round(max_n * len(c_idx) / n)))
            sub_idx.append(rng.choice(c_idx, size=take, replace=False))
        sel = np.sort(np.concatenate(sub_idx))
        if len(sel) > max_n:
            sel = np.sort(rng.choice(sel, size=max_n, replace=False))
        return sel.astype(np.int64)
    return np.sort(rng.choice(n, size=max_n, replace=False)).astype(np.int64)


class _FoldPreprocessorV3:
    """Strictly inductive, fold-fit multi-view tabular preprocessor (zero test/val leakage)."""

    def __init__(self, problem_type: str, n_classes: int, max_interactions: int = 16, random_state: int = 42):
        self.problem_type = problem_type
        self.n_classes = n_classes
        self.max_interactions = max_interactions
        self.random_state = random_state

        self.num_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.recovered_num_cols: list[str] = []
        self.miss_cols: list[str] = []
        self.medians: dict[str, float] = {}
        self.cat_categories: dict[str, list[str]] = {}
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.freq_maps: dict[str, dict[str, float]] = {}
        self.te_maps: dict[str, dict[str, np.ndarray]] = {}
        self.te_prior: np.ndarray | None = None
        self.interact_pairs: list[tuple[int, int]] = []
        self.qtrans: QuantileTransformer | None = None
        self.scaler: StandardScaler | None = None
        self.rg_keep_idx: np.ndarray | None = None
        self.pfn_keep_idx: np.ndarray | None = None
        self.icl_keep_cols: list[str] | None = None
        self.pfn_cat_maps: dict[str, dict[str, int]] = {}
        self.pfn_num_cols: list[str] = []
        self.pfn_cat_cols: list[str] = []

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
        self.num_cols, self.cat_cols, self.recovered_num_cols = [], [], []
        for col in X.columns:
            dt = X[col].dtype
            if pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_bool_dtype(dt):
                self.num_cols.append(col)
            else:
                s_nn = X[col].dropna()
                if len(s_nn) > 0:
                    parsed = pd.to_numeric(s_nn.astype(str), errors="coerce")
                    if float(parsed.notna().mean()) >= 0.90 and int(parsed.nunique()) >= 5:
                        self.num_cols.append(col)
                        self.recovered_num_cols.append(col)
                        continue
                self.cat_cols.append(col)

        n = len(X)
        self.miss_cols = [c for c in X.columns if 0.005 <= float(X[c].isna().mean()) <= 0.98]

        num_arrs = []
        for c in self.num_cols:
            vals = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64)
            med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.0
            self.medians[c] = med
            vals = np.where(np.isfinite(vals), vals, med)
            num_arrs.append(vals)

        n_num = len(num_arrs)
        self.interact_pairs = []
        if 2 <= n_num <= 150:
            max_k = min(self.max_interactions, max(0, (n // max(len(X.columns) * 5, 1)) * 2))
            if max_k > 0:
                y_ref = y.astype(np.float64) if self.problem_type != "multiclass" else (y == 0).astype(np.float64)
                y_std = float(np.std(y_ref)) + 1e-12
                corrs = []
                for xi in num_arrs:
                    xs = float(np.std(xi))
                    corrs.append(
                        0.0
                        if xs < 1e-12
                        else abs(float(np.mean((xi - xi.mean()) * (y_ref - y_ref.mean()))) / (xs * y_std))
                    )
                top_idx = np.argsort(corrs)[::-1][: min(7, n_num)]
                for a_i in range(len(top_idx)):
                    for b_i in range(a_i + 1, len(top_idx)):
                        if len(self.interact_pairs) < max_k:
                            self.interact_pairs.append((int(top_idx[a_i]), int(top_idx[b_i])))

        if self.problem_type == "multiclass":
            prior = np.bincount(y.astype(int), minlength=self.n_classes).astype(np.float64) / max(n, 1)
            self.te_prior = prior
        else:
            self.te_prior = np.array([float(np.mean(y))], dtype=np.float64)

        m_smooth = max(12.0, 0.025 * n)
        for c in self.cat_cols:
            s = X[c].astype(str).fillna("__NA__")
            vc = s.value_counts()
            cats = [*list(vc.index), "__UNK__"]
            self.cat_categories[c] = cats
            self.cat_maps[c] = {k: idx + 1 for idx, k in enumerate(vc.index)}
            self.freq_maps[c] = {k: float(v) / max(n, 1) for k, v in vc.items()}

            te_d: dict[str, np.ndarray] = {}
            if self.problem_type == "multiclass":
                df_tmp = pd.DataFrame({"k": s.values, "y": y.astype(int)})
                for k, vals_y in df_tmp.groupby("k")["y"]:
                    cnt = len(vals_y)
                    bc = np.bincount(vals_y.values, minlength=self.n_classes).astype(np.float64)
                    te_d[str(k)] = (bc + m_smooth * self.te_prior) / (cnt + m_smooth)
            else:
                df_tmp = pd.DataFrame({"k": s.values, "y": y.astype(np.float64)})
                agg = df_tmp.groupby("k")["y"].agg(["count", "sum"])
                for k, row in agg.iterrows():
                    te_d[str(k)] = np.array(
                        [(row["sum"] + m_smooth * self.te_prior[0]) / (row["count"] + m_smooth)],
                        dtype=np.float64,
                    )
            self.te_maps[c] = te_d

        df_nat, X_num, cat_out_cols = self._build_views(X)

        if X_num.shape[1] > 320:
            scores = self._univariate_scores(X_num, y)
            self.rg_keep_idx = np.sort(np.argsort(scores)[::-1][:320])
        else:
            self.rg_keep_idx = None

        self.pfn_num_cols = list(self.num_cols)
        self.pfn_cat_cols = list(self.cat_cols)
        self.pfn_cat_maps = {c: dict(self.cat_maps[c]) for c in self.cat_cols}
        X_pfn_raw = self._build_compact_pfn(X)
        raw_col_order = list(self.pfn_num_cols) + list(self.pfn_cat_cols)
        if X_pfn_raw.shape[1] > 200:
            scores_p = self._univariate_scores(X_pfn_raw, y)
            self.pfn_keep_idx = np.sort(np.argsort(scores_p)[::-1][:200])
        else:
            self.pfn_keep_idx = None
        if X_pfn_raw.shape[1] > 256:
            scores_i = self._univariate_scores(X_pfn_raw, y)
            keep_i = np.sort(np.argsort(scores_i)[::-1][:384])
            self.icl_keep_cols = [raw_col_order[int(j)] for j in keep_i]
        else:
            self.icl_keep_cols = None

        X_for_rg = X_num[:, self.rg_keep_idx] if self.rg_keep_idx is not None else X_num
        n_q = min(max(12, n // 4), 500)
        self.qtrans = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=self.random_state)
        self.scaler = StandardScaler()
        X_rg = self.scaler.fit_transform(self.qtrans.fit_transform(X_for_rg)).astype(np.float32)
        X_rg = np.clip(np.nan_to_num(X_rg, nan=0.0, posinf=5.0, neginf=-5.0), -6.0, 6.0)
        return df_nat, X_num, X_rg, cat_out_cols

    def transform(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        df_nat, X_num, _ = self._build_views(X)
        X_for_rg = X_num[:, self.rg_keep_idx] if self.rg_keep_idx is not None else X_num
        X_rg = self.scaler.transform(self.qtrans.transform(X_for_rg)).astype(np.float32)
        X_rg = np.clip(np.nan_to_num(X_rg, nan=0.0, posinf=5.0, neginf=-5.0), -6.0, 6.0)
        return df_nat, X_num, X_rg

    def _build_compact_pfn(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        cols_out = []
        for c in self.pfn_num_cols:
            vals = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64)
            vals = np.where(np.isfinite(vals), vals, self.medians[c])
            cols_out.append(vals)
        for c in self.pfn_cat_cols:
            s = X[c].astype(str).fillna("__NA__").values
            cmap = self.pfn_cat_maps[c]
            cols_out.append(np.fromiter((cmap.get(v, 0) for v in s), dtype=np.float64, count=n))
        if not cols_out:
            return np.zeros((n, 1), dtype=np.float32)
        return np.nan_to_num(np.column_stack(cols_out), nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)

    def select_for_tabpfn(self, X: pd.DataFrame) -> np.ndarray:
        arr = self._build_compact_pfn(X)
        return arr[:, self.pfn_keep_idx] if self.pfn_keep_idx is not None else arr

    def select_for_tabicl_raw(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.icl_keep_cols is None:
            return X.reset_index(drop=True)
        return X[self.icl_keep_cols].reset_index(drop=True)

    def build_for_tabicl_fe(self, X: pd.DataFrame) -> pd.DataFrame:
        base = self.select_for_tabicl_raw(X).copy()
        for col in self.recovered_num_cols:
            if col in base.columns:
                vals = pd.to_numeric(base[col], errors="coerce").to_numpy(dtype=np.float64)
                base[col] = np.where(np.isfinite(vals), vals, self.medians[col]).astype(np.float32)
        if self.interact_pairs:
            num_arrs = []
            for c in self.num_cols:
                vals = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64)
                num_arrs.append(np.where(np.isfinite(vals), vals, self.medians[c]))
            for k_i, (i, j) in enumerate(self.interact_pairs[:6]):
                a, b = num_arrs[i], num_arrs[j]
                base[f"__bw_diff_{k_i}"] = (a - b).astype(np.float32)
                base[f"__bw_ratio_{k_i}"] = (a / (np.abs(b) + 1.0)).astype(np.float32)
        if self.miss_cols:
            base["__bw_na_cnt"] = X[self.miss_cols].isna().sum(axis=1).to_numpy(dtype=np.float32)
        for c_i, c in enumerate(self.cat_cols[:8]):
            s = X[c].astype(str).fillna("__NA__").values
            fmap = self.freq_maps[c]
            base[f"__bw_frq_{c_i}"] = np.fromiter((fmap.get(v, 0.0) for v in s), dtype=np.float32, count=len(X))
        return base

    def _univariate_scores(self, X_num: np.ndarray, y: np.ndarray) -> np.ndarray:
        try:
            if self.problem_type == "regression":
                sc, _ = f_regression(X_num, y)
            else:
                sc, _ = f_classif(X_num, y.astype(int))
            return np.nan_to_num(sc, nan=0.0, posinf=1e9, neginf=0.0)
        except Exception:
            return np.var(X_num, axis=0)

    def _build_views(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
        n = len(X)
        num_feats: list[np.ndarray] = []
        nat_dict: dict[str, Any] = {}
        cat_out_cols: list[str] = []

        num_arrs = []
        for idx, c in enumerate(self.num_cols):
            vals = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64)
            vals = np.where(np.isfinite(vals), vals, self.medians[c])
            num_arrs.append(vals)
            num_feats.append(vals)
            nat_dict[f"n_{idx}"] = vals.astype(np.float32)

        for k_i, (i, j) in enumerate(self.interact_pairs):
            a, b = num_arrs[i], num_arrs[j]
            d_ab = a - b
            r_ab = a / (np.abs(b) + 1.0)
            num_feats.append(d_ab)
            num_feats.append(r_ab)
            nat_dict[f"id_{k_i}"] = d_ab.astype(np.float32)
            nat_dict[f"ir_{k_i}"] = r_ab.astype(np.float32)

        for c_i, c in enumerate(self.cat_cols):
            s = X[c].astype(str).fillna("__NA__").values
            cats = self.cat_categories[c]
            cat_set = set(cats[:-1])
            mapped = [v if v in cat_set else "__UNK__" for v in s]
            col_key = f"c_{c_i}"
            nat_dict[col_key] = pd.Categorical(mapped, categories=cats)
            cat_out_cols.append(col_key)

            cmap = self.cat_maps[c]
            fmap = self.freq_maps[c]
            tmap = self.te_maps[c]
            ord_v = np.fromiter((cmap.get(v, 0) for v in s), dtype=np.float64, count=n)
            frq_v = np.fromiter((fmap.get(v, 0.0) for v in s), dtype=np.float64, count=n)
            num_feats.append(ord_v)
            num_feats.append(frq_v)
            nat_dict[f"cf_{c_i}"] = frq_v.astype(np.float32)

            if self.problem_type == "multiclass":
                te_mat = np.vstack([tmap.get(v, self.te_prior) for v in s])
                for k in range(self.n_classes):
                    num_feats.append(te_mat[:, k])
                    nat_dict[f"ct_{c_i}_{k}"] = te_mat[:, k].astype(np.float32)
            else:
                p0 = float(self.te_prior[0])
                te_v = np.fromiter((float(tmap[v][0]) if v in tmap else p0 for v in s), dtype=np.float64, count=n)
                num_feats.append(te_v)
                nat_dict[f"ct_{c_i}"] = te_v.astype(np.float32)

        for m_i, c in enumerate(self.miss_cols):
            mv = X[c].isna().to_numpy(dtype=np.float64)
            num_feats.append(mv)
            nat_dict[f"m_{m_i}"] = mv.astype(np.float32)

        if not num_feats:
            X_num = np.zeros((n, 1), dtype=np.float32)
            nat_dict["n_0"] = np.zeros(n, dtype=np.float32)
        else:
            X_num = np.nan_to_num(np.column_stack(num_feats), nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)

        return pd.DataFrame(nat_dict), X_num, cat_out_cols


class _ARDRKHSDualModel:
    """Multi-Scale ARD-RKHS Dual Kernel Machine (strictly inductive)."""

    KERNEL_MIXES = (
        (0.55, 0.25, 0.15, 0.05),
        (0.35, 0.25, 0.25, 0.15),
        (0.15, 0.15, 0.40, 0.30),
    )

    def __init__(self, problem_type: str, n_classes: int, seed: int = 42, max_landmarks: int = 1000):
        self.problem_type = problem_type
        self.n_classes = n_classes
        self.seed = seed
        self.max_landmarks = max_landmarks
        self.landmarks: np.ndarray | None = None
        self.sig_l1: float = 1.0
        self.sig_l2: float = 1.0
        self.feat_weights: np.ndarray | None = None
        self.mix_w: tuple[float, float, float, float] = self.KERNEL_MIXES[1]
        self.head: Any = None
        self.y_mu: float = 0.0
        self.y_sd: float = 1.0

    def _compute_blocks(self, X_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_l1 = cdist(X_w, self.landmarks, metric="cityblock")
        d_l2 = cdist(X_w, self.landmarks, metric="euclidean")
        k_lap1 = np.exp(-d_l1 / max(0.60 * self.sig_l1, 1e-6))
        k_lap2 = np.exp(-d_l1 / max(1.65 * self.sig_l1, 1e-6))
        r_m32 = (math.sqrt(3.0) * d_l2) / max(1.10 * self.sig_l2, 1e-6)
        k_m32 = (1.0 + r_m32) * np.exp(-r_m32)
        k_rbf = np.exp(-0.5 * (d_l2 / max(1.30 * self.sig_l2, 1e-6)) ** 2)
        return k_lap1, k_lap2, k_m32, k_rbf

    def _assemble_phi(
        self,
        blocks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        X_w: np.ndarray,
        mw: tuple[float, float, float, float],
    ) -> np.ndarray:
        K_mix = mw[0] * blocks[0] + mw[1] * blocks[1] + mw[2] * blocks[2] + mw[3] * blocks[3]
        return np.hstack([K_mix, 0.25 * X_w]).astype(np.float64)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        n, d = X_tr.shape

        try:
            sc, _ = f_regression(X_tr, y_tr) if self.problem_type == "regression" else f_classif(X_tr, y_tr.astype(int))
            sc = np.nan_to_num(sc, nan=0.0, posinf=100.0, neginf=0.0)
            w_f = np.log1p(np.maximum(sc, 0.0)) + 0.5
            w_f = w_f / (float(np.mean(w_f)) + 1e-8)
            self.feat_weights = np.clip(np.sqrt(w_f), 0.35, 3.2).astype(np.float64)
        except Exception:
            self.feat_weights = np.ones(d, dtype=np.float64)

        X_tr_w = X_tr.astype(np.float64) * self.feat_weights
        X_va_w = X_va.astype(np.float64) * self.feat_weights

        m = min(n, self.max_landmarks)
        if m < n:
            idx = np.sort(rng.choice(n, size=m, replace=False))
            self.landmarks = X_tr_w[idx].copy()
        else:
            self.landmarks = X_tr_w.copy()

        sub = self.landmarks[: min(len(self.landmarks), 420)]
        dl1 = cdist(sub, sub, metric="cityblock")
        dl2 = cdist(sub, sub, metric="euclidean")
        tri = np.triu_indices(len(sub), k=1)
        self.sig_l1 = float(np.median(dl1[tri])) if len(tri[0]) > 0 else float(d)
        self.sig_l2 = float(np.median(dl2[tri])) if len(tri[0]) > 0 else math.sqrt(float(d))
        if self.sig_l1 < 1e-6:
            self.sig_l1 = max(float(d), 1.0)
        if self.sig_l2 < 1e-6:
            self.sig_l2 = max(math.sqrt(float(d)), 1.0)

        blk_tr = self._compute_blocks(X_tr_w)
        blk_va = self._compute_blocks(X_va_w)

        if self.problem_type == "regression":
            self.y_mu = float(np.mean(y_tr))
            self.y_sd = float(np.std(y_tr)) + 1e-8
            y_tr_s = (y_tr - self.y_mu) / self.y_sd
            best_rmse, best_m, best_va = float("inf"), None, None
            for mw in self.KERNEL_MIXES:
                Phi_tr = self._assemble_phi(blk_tr, X_tr_w, mw)
                Phi_va = self._assemble_phi(blk_va, X_va_w, mw)
                for alpha in (0.02, 0.15, 0.8, 4.0, 20.0):
                    m_r = Ridge(alpha=alpha, solver="cholesky")
                    m_r.fit(Phi_tr, y_tr_s)
                    pv = m_r.predict(Phi_va) * self.y_sd + self.y_mu
                    rmse = float(np.sqrt(mean_squared_error(y_va, pv)))
                    if rmse < best_rmse:
                        best_rmse, best_m, best_va, self.mix_w = rmse, m_r, pv, mw
            self.head = best_m
            return best_va

        best_loss, best_m, best_va = float("inf"), None, None
        mix_pool = self.KERNEL_MIXES[:2] if n > 2000 else self.KERNEL_MIXES
        for mw in mix_pool:
            Phi_tr = self._assemble_phi(blk_tr, X_tr_w, mw)
            Phi_va = self._assemble_phi(blk_va, X_va_w, mw)
            for C in (0.2, 1.0, 4.0, 16.0):
                clf = LogisticRegression(C=C, max_iter=250, solver="lbfgs")
                clf.fit(Phi_tr, y_tr.astype(int))
                raw = clf.predict_proba(Phi_va)
                pv = _safe_clip_prob(raw[:, 1] if self.problem_type == "binary" else raw)
                lbls = [0, 1] if self.problem_type == "binary" else list(range(self.n_classes))
                ll = float(log_loss(y_va, pv, labels=lbls))
                if ll < best_loss:
                    best_loss, best_m, best_va, self.mix_w = ll, clf, pv, mw
        self.head = best_m
        return best_va

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_w = X.astype(np.float64) * self.feat_weights
        Phi = self._assemble_phi(self._compute_blocks(X_w), X_w, self.mix_w)
        if self.problem_type == "regression":
            return (self.head.predict(Phi) * self.y_sd + self.y_mu).astype(np.float64)
        raw = self.head.predict_proba(Phi)
        return _safe_clip_prob(raw[:, 1] if self.problem_type == "binary" else raw)


def _train_plr_swiglu_net(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    problem_type: str,
    n_classes: int,
    seed: int,
    device: str,
    max_epochs: int = 36,
    n_threads: int = 4,
):
    import torch
    from torch import nn

    if device == "cpu":
        torch.set_num_threads(max(1, min(int(n_threads), 6)))
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_samples, n_in = X_tr.shape
    out_dim = 1 if problem_type != "multiclass" else n_classes
    d_hid = 128 if n_samples < 3500 else 192
    drop = 0.25 if n_samples < 1500 else 0.18
    n_freq = 6

    y_mu, y_sd = 0.0, 1.0
    if problem_type == "regression":
        y_mu = float(np.mean(y_tr))
        y_sd = float(np.std(y_tr)) + 1e-8
        y_tr_t = torch.tensor((y_tr - y_mu) / y_sd, dtype=torch.float32, device=device).unsqueeze(1)
        y_va_t = torch.tensor((y_va - y_mu) / y_sd, dtype=torch.float32, device=device).unsqueeze(1)
    elif problem_type == "binary":
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device).unsqueeze(1)
        y_va_t = torch.tensor(y_va, dtype=torch.float32, device=device).unsqueeze(1)
    else:
        y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
        y_va_t = torch.tensor(y_va, dtype=torch.long, device=device)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=device)

    class _PLRNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_plr = n_in <= 96
            if self.use_plr:
                self.freqs = nn.Parameter(torch.randn(n_in, n_freq) * 0.45)
                self.phases = nn.Parameter(torch.zeros(n_in, n_freq))
                in_dim = n_in + n_in * 2 * n_freq
            else:
                in_dim = n_in
            self.in_proj = nn.Sequential(nn.Linear(in_dim, d_hid), nn.LayerNorm(d_hid), nn.SiLU())
            self.b1_n = nn.LayerNorm(d_hid)
            self.b1_u = nn.Linear(d_hid, d_hid * 2)
            self.b1_o = nn.Sequential(nn.Dropout(drop), nn.Linear(d_hid, d_hid))
            self.b2_n = nn.LayerNorm(d_hid)
            self.b2_u = nn.Linear(d_hid, d_hid * 2)
            self.b2_o = nn.Sequential(nn.Dropout(drop), nn.Linear(d_hid, d_hid))
            self.head = nn.Sequential(nn.LayerNorm(d_hid), nn.Linear(d_hid, out_dim))

        def forward(self, x):
            if self.use_plr:
                ang = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0) + self.phases.unsqueeze(0)
                h = torch.cat([x, torch.sin(ang).flatten(1), torch.cos(ang).flatten(1)], dim=1)
            else:
                h = x
            h = self.in_proj(h)
            u1, v1 = self.b1_u(self.b1_n(h)).chunk(2, dim=-1)
            h = h + self.b1_o(u1 * torch.sigmoid(v1))
            u2, v2 = self.b2_u(self.b2_n(h)).chunk(2, dim=-1)
            h = h + self.b2_o(u2 * torch.sigmoid(v2))
            return self.head(h)

    model = _PLRNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-4)
    loss_fn = (
        nn.MSELoss()
        if problem_type == "regression"
        else (nn.BCEWithLogitsLoss() if problem_type == "binary" else nn.CrossEntropyLoss(label_smoothing=0.015))
    )

    bs = min(max(32, n_samples // 16), 256)
    top_snaps: list[tuple[float, dict[str, torch.Tensor]]] = []
    best_loss, patience, bad = float("inf"), 12, 0

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        for i in range(0, n_samples, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(X_va_t), y_va_t).item())
        if len(top_snaps) < 3 or va_loss < top_snaps[-1][0]:
            snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_snaps.append((va_loss, snap))
            top_snaps.sort(key=lambda t: t[0])
            top_snaps = top_snaps[:3]
        if va_loss < best_loss - 1e-5:
            best_loss, bad = va_loss, 0
        else:
            bad += 1
            if bad >= patience:
                break

    avg_state = {k: sum(s[1][k] for s in top_snaps) / float(len(top_snaps)) for k in top_snaps[0][1]}
    model = model.to("cpu")
    model.load_state_dict(avg_state)
    model.eval()
    if device == "cuda":
        del X_tr_t, X_va_t, y_tr_t, y_va_t
        torch.cuda.empty_cache()

    def predict_fn(X_in: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t_in = torch.tensor(X_in, dtype=torch.float32)
            outs = [model(t_in[i : i + 2048]).numpy() for i in range(0, len(X_in), 2048)]
            raw = np.concatenate(outs, axis=0)
        if problem_type == "regression":
            return (raw.ravel() * y_sd + y_mu).astype(np.float64)
        if problem_type == "binary":
            return _safe_clip_prob(expit(raw.ravel()))
        return _safe_clip_prob(softmax(raw, axis=1))

    return predict_fn


class BWTabPrismSystemModel(ExternalSystemModel):
    """TabArena ExternalSystemModel for BW-TAB-PRISM (100% commercial-permissive, strictly inductive)."""

    uses_ray = False
    uses_run_folds = True
    warmup_torch_device = True

    def __init__(
        self,
        *,
        preset: str = "gpu_fm",
        n_folds: int = 5,
        use_foundation_models: bool = True,
        n_fm_estimators: int = 8,
        use_bf16: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.preset = preset
        self.n_folds = n_folds
        self.use_foundation_models = use_foundation_models
        self.n_fm_estimators = n_fm_estimators
        self.use_bf16 = use_bf16

        self._classes: np.ndarray | None = None
        self._problem_type: str = "binary"
        self._eval_metric_name: str = "roc_auc"
        self._group_columns: list[str] = []
        self._fold_artifacts: list[dict[str, Any]] = []
        self._full_fm_ctx: dict[str, Any] = {}
        self._model_names: list[str] = []
        self._weights: np.ndarray | None = None
        self._model_temps: np.ndarray | None = None
        self._blend_mode: str = "logit"
        self._temp: float = 1.0
        self._device: str = "cpu"
        self._meta: dict[str, Any] = {}

    def _run_tabicl_inproc(
        self,
        X_tr: pd.DataFrame,
        y_tr: np.ndarray,
        X_eval: pd.DataFrame,
        n_classes: int,
        n_est: int,
        seed: int,
    ) -> np.ndarray:
        import torch
        from tabicl import TabICLClassifier, TabICLRegressor

        use_amp = bool(self.use_bf16 and self._device == "cuda")
        icl_cfg = {
            "COL_CONFIG": {"safety_factor": 0.72, "auto_offload_threshold": 0.68},
            "ROW_CONFIG": {"safety_factor": 0.72, "auto_offload_threshold": 0.68},
            "ICL_CONFIG": {"safety_factor": 0.72},
        }
        chunk_sz = 512 if self._device == "cuda" else 256
        if self._problem_type == "regression":
            y_mu = float(np.mean(y_tr))
            y_sd = float(np.std(y_tr)) + 1e-8
            y_scaled = (np.asarray(y_tr, dtype=np.float64) - y_mu) / y_sd
            model = TabICLRegressor(
                device=self._device,
                n_estimators=n_est,
                batch_size=1,
                use_amp=use_amp,
                inference_config=icl_cfg,
                random_state=seed,
                verbose=False,
            )
            model.fit(X_tr, y_scaled)
            ckpt = str(getattr(model, "model_path_", "tabicl-regressor-v2")).lower()
            assert "2.5" not in ckpt, f"Forbidden checkpoint: {ckpt}"
            chunks = [
                np.asarray(model.predict(X_eval.iloc[s : s + chunk_sz]), dtype=np.float64).ravel() * y_sd + y_mu
                for s in range(0, len(X_eval), chunk_sz)
            ]
            out = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float64)
        else:
            model = TabICLClassifier(
                device=self._device,
                n_estimators=n_est,
                batch_size=1,
                use_amp=use_amp,
                inference_config=icl_cfg,
                random_state=seed,
                verbose=False,
            )
            model.fit(X_tr, np.asarray(y_tr, dtype=np.int64))
            ckpt = str(getattr(model, "model_path_", "tabicl-classifier-v2")).lower()
            assert "2.5" not in ckpt, f"Forbidden checkpoint: {ckpt}"
            chunks = []
            for s in range(0, len(X_eval), chunk_sz):
                p = np.asarray(model.predict_proba(X_eval.iloc[s : s + chunk_sz]), dtype=np.float64)
                if self._problem_type == "multiclass":
                    p = _align_classes(p, model.classes_, n_classes)
                chunks.append(_safe_clip_prob(p[:, 1] if (self._problem_type == "binary" and p.ndim == 2) else p))
            out = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float64)
        del model
        gc.collect()
        if self._device == "cuda":
            torch.cuda.empty_cache()
        return out

    def _run_tabpfn_inproc(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_eval: np.ndarray,
        n_classes: int,
        n_est: int,
        seed: int,
    ) -> np.ndarray:
        import torch
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.model_loading import ModelVersion

        assert list(ModelVersion) == [ModelVersion.V2], f"Commercial-only guard: {list(ModelVersion)}"
        prec = torch.bfloat16 if (self.use_bf16 and self._device == "cuda" and len(X_tr) > 800) else torch.float32
        chunk_sz = 256
        if self._problem_type == "regression":
            y_mu = float(np.mean(y_tr))
            y_sd = float(np.std(y_tr)) + 1e-8
            y_scaled = (np.asarray(y_tr, dtype=np.float64) - y_mu) / y_sd
            model = TabPFNRegressor(
                device=self._device,
                n_estimators=n_est,
                inference_precision=prec,
                memory_saving_mode="auto",
                random_state=seed,
                ignore_pretraining_limits=True,
            )
            model.fit(X_tr, y_scaled)
            chunks = [
                np.asarray(model.predict(X_eval[s : s + chunk_sz]), dtype=np.float64).ravel() * y_sd + y_mu
                for s in range(0, len(X_eval), chunk_sz)
            ]
            out = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float64)
        else:
            model = TabPFNClassifier(
                device=self._device,
                n_estimators=n_est,
                inference_precision=prec,
                memory_saving_mode="auto",
                random_state=seed,
                ignore_pretraining_limits=True,
            )
            model.fit(X_tr, np.asarray(y_tr, dtype=np.int64))
            chunks = []
            for s in range(0, len(X_eval), chunk_sz):
                p = np.asarray(model.predict_proba(X_eval[s : s + chunk_sz]), dtype=np.float64)
                if self._problem_type == "multiclass":
                    p = _align_classes(p, model.classes_, n_classes)
                chunks.append(_safe_clip_prob(p[:, 1] if (self._problem_type == "binary" and p.ndim == 2) else p))
            out = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float64)
        del model
        gc.collect()
        if self._device == "cuda":
            torch.cuda.empty_cache()
        return out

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
        import lightgbm as lgb
        import torch
        import xgboost as xgb
        from catboost import CatBoostClassifier, CatBoostRegressor

        t_start = time.monotonic()
        budget = float(time_limit) if time_limit is not None else 3600.0
        deadline = t_start + max(budget * 0.88, 25.0)
        n_threads = max(1, min(int(num_cpus), 8)) if num_cpus is not None and num_cpus > 0 else 4
        seed = int(random_state) if random_state is not None else 42
        use_cuda = bool(torch.cuda.is_available() and (num_gpus is None or num_gpus > 0))
        self._device = "cuda" if use_cuda else "cpu"

        self._problem_type = problem_type
        self._eval_metric_name = getattr(eval_metric, "name", str(eval_metric)).lower()

        fold_of = getattr(self, "fold_of", None)
        on = validation_metadata.group_on if validation_metadata is not None else None
        raw_group_cols = [on] if isinstance(on, str) else list(on or [])
        present_group_cols = [c for c in raw_group_cols if c in X.columns]
        self._group_columns = present_group_cols
        groups_arr = None
        if fold_of is None and present_group_cols:
            if len(present_group_cols) == 1:
                groups_arr = X[present_group_cols[0]].to_numpy()
            else:
                groups_arr = X[present_group_cols].astype(str).agg("_".join, axis=1).to_numpy()
        X_clean = X.drop(columns=present_group_cols).reset_index(drop=True)

        if problem_type in ("binary", "multiclass"):
            self._classes = np.unique(y.values)
            cls_to_i = {c: i for i, c in enumerate(self._classes)}
            y_arr = np.asarray([cls_to_i[v] for v in y.values], dtype=np.int64)
            n_classes = len(self._classes)
        else:
            self._classes = None
            y_arr = y.to_numpy(dtype=np.float64)
            n_classes = 1

        n_samples, n_raw_cols = X_clean.shape
        n_cells = n_samples * max(n_raw_cols, 1)
        eff_folds = self.n_folds if (not self.use_foundation_models or n_cells <= 160_000) else min(self.n_folds, 3)

        if fold_of is not None:
            fvals = fold_of.reindex(X.index).to_numpy()
            uniq_f = np.unique(fvals)
            splits = [(np.where(fvals != uf)[0], np.where(fvals == uf)[0]) for uf in uniq_f if np.any(fvals != uf)]
        elif groups_arr is not None:
            n_uniq_g = len(np.unique(groups_arr))
            k = min(eff_folds, max(2, n_uniq_g))
            if problem_type in ("binary", "multiclass"):
                splits = list(
                    StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X_clean, y_arr, groups_arr)
                )
            else:
                splits = list(GroupKFold(n_splits=k).split(X_clean, y_arr, groups_arr))
        else:
            k = min(eff_folds, max(3, n_samples // 15))
            if problem_type in ("binary", "multiclass"):
                k = min(k, max(2, int(np.bincount(y_arr).min())))
                splits = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X_clean, y_arr))
            else:
                splits = list(KFold(n_splits=k, shuffle=True, random_state=seed).split(X_clean))

        use_yj_arm = False
        if problem_type == "regression" and n_samples >= 200:
            y_sd = float(np.std(y_arr)) + 1e-12
            skew = abs(float(np.mean(((y_arr - float(np.mean(y_arr))) / y_sd) ** 3)))
            use_yj_arm = skew >= 0.85

        model_names: list[str] = []
        if self.use_foundation_models and self._device == "cuda":
            model_names.append("tabicl_v2_raw")
            if n_raw_cols <= 128 and n_cells <= 360_000:
                model_names.append("tabicl_v2_fe")
            model_names.append("tabpfn_v2")
        model_names.extend(["catboost_nat", "lgb_nat", "ard_rkhs_dual", "xgb_nat", "lgb_xt", "plr_resnet"])
        if use_yj_arm:
            model_names.append("catboost_yj")

        self._model_names = model_names
        n_m = len(model_names)
        oof = (
            np.zeros((n_m, n_samples, n_classes), dtype=np.float64)
            if problem_type == "multiclass"
            else np.zeros((n_m, n_samples), dtype=np.float64)
        )
        trained_mask = np.zeros(n_m, dtype=bool)
        self._fold_artifacts = []
        self._full_fm_ctx = {}

        fold_data = []
        for f_i, (tr_idx, va_idx) in enumerate(splits):
            X_tr_df, X_va_df = X_clean.iloc[tr_idx], X_clean.iloc[va_idx]
            y_tr, y_va = y_arr[tr_idx], y_arr[va_idx]
            prep = _FoldPreprocessorV3(problem_type, n_classes, max_interactions=16, random_state=seed + f_i)
            df_tr_nat, X_tr_num, X_tr_rg, cat_cols = prep.fit_transform(X_tr_df, y_tr)
            df_va_nat, X_va_num, X_va_rg = prep.transform(X_va_df)
            y_pt, y_tr_t, y_va_t = None, y_tr, y_va
            if use_yj_arm:
                try:
                    pt = PowerTransformer(method="yeo-johnson", standardize=True)
                    y_tr_t = pt.fit_transform(y_tr.reshape(-1, 1)).ravel()
                    y_va_t = pt.transform(y_va.reshape(-1, 1)).ravel()
                    y_pt = pt
                except Exception:
                    y_pt = None
            self._fold_artifacts.append({"prep": prep, "cat_cols": cat_cols, "y_pt": y_pt, "models": {}})
            fold_data.append(
                (
                    va_idx,
                    X_tr_df,
                    X_va_df,
                    df_tr_nat,
                    df_va_nat,
                    X_tr_num,
                    X_va_num,
                    X_tr_rg,
                    X_va_rg,
                    y_tr,
                    y_va,
                    y_tr_t,
                    y_va_t,
                    cat_cols,
                    y_pt,
                )
            )

        n_est = 1400 if n_samples >= 800 else 900

        def _inv_y(pred: np.ndarray, y_pt: PowerTransformer | None) -> np.ndarray:
            if y_pt is None:
                return np.asarray(pred, dtype=np.float64)
            inv = y_pt.inverse_transform(np.asarray(pred, dtype=np.float64).reshape(-1, 1)).ravel()
            return np.nan_to_num(inv, nan=float(np.median(y_arr)))

        for m_idx, m_name in enumerate(model_names):
            if m_idx > 0 and time.monotonic() >= deadline:
                break
            try:
                for f_i, (
                    va_idx,
                    X_tr_df,
                    X_va_df,
                    df_tr_nat,
                    df_va_nat,
                    X_tr_num,
                    X_va_num,
                    X_tr_rg,
                    X_va_rg,
                    y_tr,
                    y_va,
                    y_tr_t,
                    y_va_t,
                    cat_cols,
                    y_pt,
                ) in enumerate(fold_data):
                    prep: _FoldPreprocessorV3 = self._fold_artifacts[f_i]["prep"]
                    if m_name in ("tabicl_v2_raw", "tabicl_v2_fe"):
                        X_tr_icl = (
                            prep.select_for_tabicl_raw(X_tr_df)
                            if m_name == "tabicl_v2_raw"
                            else prep.build_for_tabicl_fe(X_tr_df)
                        )
                        X_va_icl = (
                            prep.select_for_tabicl_raw(X_va_df)
                            if m_name == "tabicl_v2_raw"
                            else prep.build_for_tabicl_fe(X_va_df)
                        )
                        ec = len(X_tr_icl) * max(X_tr_icl.shape[1], 1)
                        icl_est = min(self.n_fm_estimators, 6) if ec <= 100_000 else (4 if ec <= 280_000 else 2)
                        oof[m_idx, va_idx] = self._run_tabicl_inproc(
                            X_tr_icl,
                            y_tr,
                            X_va_icl,
                            n_classes,
                            icl_est,
                            seed + (17 if m_name == "tabicl_v2_fe" else 0) + f_i,
                        )
                        self._fold_artifacts[f_i]["models"][m_name] = ("fm_full", None)
                    elif m_name == "tabpfn_v2":
                        X_tr_pfn = prep.select_for_tabpfn(X_tr_df)
                        X_va_pfn = prep.select_for_tabpfn(X_va_df)
                        d_p = X_tr_pfn.shape[1]
                        max_pfn_n = 3200 if d_p <= 35 else (2400 if d_p <= 90 else 1800)
                        sel = _stratified_or_uniform_cap(len(X_tr_pfn), y_tr, max_pfn_n, problem_type, seed + 700 + f_i)
                        pfn_est = 4 if (len(sel) <= 1800 and d_p <= 80) else 2
                        oof[m_idx, va_idx] = self._run_tabpfn_inproc(
                            X_tr_pfn[sel], y_tr[sel], X_va_pfn, n_classes, pfn_est, seed + 50 + f_i
                        )
                        self._fold_artifacts[f_i]["models"]["tabpfn_v2"] = ("fm_full", None)
                    elif m_name == "ard_rkhs_dual":
                        rkhs = _ARDRKHSDualModel(
                            problem_type,
                            n_classes,
                            seed=seed + 100 + f_i,
                            max_landmarks=700 if n_samples > 3000 else 1000,
                        )
                        oof[m_idx, va_idx] = rkhs.fit(X_tr_rg, y_tr, X_va_rg, y_va)
                        self._fold_artifacts[f_i]["models"]["ard_rkhs_dual"] = ("rkhs", (rkhs, None))
                    elif m_name in ("catboost_nat", "catboost_yj"):
                        is_yj = (m_name == "catboost_yj") and (y_pt is not None)
                        is_wide = df_tr_nat.shape[1] > 250
                        cb_kw = dict(
                            iterations=min(n_est, 500 if not is_wide else 400),
                            learning_rate=0.06,
                            border_count=64,
                            one_hot_max_size=32,
                            max_ctr_complexity=1,
                            rsm=0.18 if is_wide else 1.0,
                            depth=6 if n_samples > 700 else 5,
                            l2_leaf_reg=4.0,
                            random_strength=1.0,
                            random_seed=seed + (260 if is_yj else 200) + f_i,
                            thread_count=n_threads,
                            allow_writing_files=False,
                            verbose=0,
                        )
                        use_cb_cats = 0 < len(cat_cols) <= 14
                        if use_cb_cats:
                            cat_idx = [df_tr_nat.columns.get_loc(c) for c in cat_cols]
                            df_tr_cb, df_va_cb = df_tr_nat.copy(), df_va_nat.copy()
                            for c in cat_cols:
                                df_tr_cb[c] = df_tr_cb[c].astype(str)
                                df_va_cb[c] = df_va_cb[c].astype(str)
                            X_cb_tr, X_cb_va = df_tr_cb, df_va_cb
                        else:
                            cat_idx, X_cb_tr, X_cb_va = [], X_tr_num, X_va_num
                        if problem_type == "regression":
                            m = CatBoostRegressor(**cb_kw)
                            m.fit(
                                X_cb_tr,
                                y_tr_t if is_yj else y_tr,
                                cat_features=cat_idx,
                                eval_set=(X_cb_va, y_va_t if is_yj else y_va),
                                early_stopping_rounds=55,
                                verbose=False,
                            )
                            oof[m_idx, va_idx] = _inv_y(m.predict(X_cb_va), y_pt if is_yj else None)
                        else:
                            m = CatBoostClassifier(**cb_kw)
                            m.fit(
                                X_cb_tr,
                                y_tr,
                                cat_features=cat_idx,
                                eval_set=(X_cb_va, y_va),
                                early_stopping_rounds=55,
                                verbose=False,
                            )
                            p = m.predict_proba(X_cb_va)
                            oof[m_idx, va_idx] = _safe_clip_prob(p[:, 1] if problem_type == "binary" else p)
                        self._fold_artifacts[f_i]["models"][m_name] = (
                            "cb_nat" if use_cb_cats else "cb_num",
                            (m, y_pt if is_yj else None),
                        )
                    elif m_name in ("lgb_nat", "lgb_xt"):
                        is_xt = m_name == "lgb_xt"
                        lgb_kw = dict(
                            extra_trees=is_xt,
                            n_estimators=n_est,
                            learning_rate=0.025 if not is_xt else 0.03,
                            num_leaves=(47 if n_samples > 2000 else 23) if is_xt else (31 if n_samples > 1200 else 15),
                            min_child_samples=max(5, min(25, len(y_tr) // 30)),
                            subsample=0.8,
                            subsample_freq=1,
                            colsample_bytree=0.55 if is_xt else 0.72,
                            reg_alpha=0.3,
                            reg_lambda=3.5 if is_xt else 2.0,
                            force_col_wise=True,
                            random_state=seed + (350 if is_xt else 300) + f_i,
                            n_jobs=n_threads,
                            verbose=-1,
                        )
                        if problem_type == "regression":
                            m = lgb.LGBMRegressor(**lgb_kw)
                            m.fit(
                                df_tr_nat,
                                y_tr,
                                eval_set=[(df_va_nat, y_va)],
                                callbacks=[lgb.early_stopping(60, verbose=False)],
                            )
                            oof[m_idx, va_idx] = np.asarray(m.predict(df_va_nat), dtype=np.float64)
                        else:
                            m = lgb.LGBMClassifier(**lgb_kw)
                            m.fit(
                                df_tr_nat,
                                y_tr,
                                eval_set=[(df_va_nat, y_va)],
                                callbacks=[lgb.early_stopping(60, verbose=False)],
                            )
                            p = m.predict_proba(df_va_nat)
                            oof[m_idx, va_idx] = _safe_clip_prob(p[:, 1] if problem_type == "binary" else p)
                        self._fold_artifacts[f_i]["models"][m_name] = ("lgb_nat", (m, None))
                    elif m_name == "xgb_nat":
                        xgb_kw = dict(
                            tree_method="hist",
                            enable_categorical=True,
                            max_cat_to_onehot=8,
                            n_estimators=min(n_est, 850),
                            learning_rate=0.035,
                            max_depth=6 if n_samples > 1200 else 4,
                            min_child_weight=max(2, min(12, len(y_tr) // 45)),
                            subsample=0.8,
                            colsample_bytree=0.68,
                            reg_alpha=0.4,
                            reg_lambda=3.5,
                            random_state=seed + 400 + f_i,
                            n_jobs=n_threads,
                            verbosity=0,
                            early_stopping_rounds=50,
                        )
                        if problem_type == "regression":
                            m = xgb.XGBRegressor(**xgb_kw)
                            m.fit(df_tr_nat, y_tr, eval_set=[(df_va_nat, y_va)], verbose=False)
                            oof[m_idx, va_idx] = np.asarray(m.predict(df_va_nat), dtype=np.float64)
                        else:
                            m = xgb.XGBClassifier(**xgb_kw)
                            m.fit(df_tr_nat, y_tr, eval_set=[(df_va_nat, y_va)], verbose=False)
                            p = m.predict_proba(df_va_nat)
                            oof[m_idx, va_idx] = _safe_clip_prob(p[:, 1] if problem_type == "binary" else p)
                        self._fold_artifacts[f_i]["models"]["xgb_nat"] = ("xgb_nat", (m, None))
                    elif m_name == "plr_resnet":
                        nn_fn = _train_plr_swiglu_net(
                            X_tr_rg,
                            y_tr,
                            X_va_rg,
                            y_va,
                            problem_type,
                            n_classes,
                            seed=seed + 500 + f_i,
                            device=self._device,
                            max_epochs=36 if n_samples < 5000 else 26,
                            n_threads=n_threads,
                        )
                        oof[m_idx, va_idx] = nn_fn(X_va_rg)
                        self._fold_artifacts[f_i]["models"]["plr_resnet"] = ("nn_fn", (nn_fn, None))
                trained_mask[m_idx] = True
            except Exception as exc:
                for art in self._fold_artifacts:
                    art["models"].pop(m_name, None)
                trained_mask[m_idx] = False
                self._meta[f"err_{m_name}"] = str(exc)[:200]

        active_idx = np.where(trained_mask)[0]
        if len(active_idx) == 0:
            raise RuntimeError("BW-TAB-PRISM failed to fit any base model.")

        if self.use_foundation_models and self._device == "cuda":
            full_prep = _FoldPreprocessorV3(problem_type, n_classes, max_interactions=16, random_state=seed + 999)
            full_prep.fit_transform(X_clean, y_arr)
            X_full_pfn = full_prep.select_for_tabpfn(X_clean)
            d_pf = X_full_pfn.shape[1]
            max_pfn_full = 3500 if d_pf <= 35 else (2600 if d_pf <= 90 else 2000)
            sel_pf = _stratified_or_uniform_cap(len(X_full_pfn), y_arr, max_pfn_full, problem_type, seed + 888)
            self._full_fm_ctx = {
                "X_raw": X_clean.copy(),
                "y": y_arr.copy(),
                "prep": full_prep,
                "X_pfn": X_full_pfn[sel_pf].copy(),
                "y_pfn": y_arr[sel_pf].copy(),
                "seed": seed + 777,
            }

        w_opt, m_temps, blend_mode, temp_opt = self._optimize_portfolio_nested(
            oof[active_idx], y_arr, n_classes, splits
        )
        full_w = np.zeros(n_m, dtype=np.float64)
        full_w[active_idx] = w_opt
        full_mt = np.ones(n_m, dtype=np.float64)
        full_mt[active_idx] = m_temps
        self._weights = full_w
        self._model_temps = full_mt
        self._blend_mode = blend_mode
        self._temp = temp_opt
        self._meta.update(
            {
                "preset": self.preset,
                "device": self._device,
                "n_folds": len(splits),
                "blend_mode": blend_mode,
                "weights": {m: round(float(w), 4) for m, w in zip(model_names, full_w, strict=True)},
                "temperature": round(float(temp_opt), 4),
                "fit_seconds": round(time.monotonic() - t_start, 2),
            }
        )
        return self

    def _fit_per_model_temps(self, oof_sub: np.ndarray, y_sub: np.ndarray, n_classes: int) -> np.ndarray:
        k = oof_sub.shape[0]
        temps = np.ones(k, dtype=np.float64)
        if self._problem_type == "regression":
            return temps
        for j in range(k):
            if self._problem_type == "binary":
                lg = logit(np.clip(oof_sub[j], 1e-6, 1.0 - 1e-6))
                res = minimize(
                    lambda t, _lg=lg: float(log_loss(y_sub, _safe_clip_prob(expit(_lg / float(t[0]))), labels=[0, 1])),
                    [1.0],
                    bounds=[(0.25, 4.0)],
                    method="L-BFGS-B",
                )
                temps[j] = float(res.x[0])
            else:
                lp = np.log(np.clip(oof_sub[j], 1e-6, 1.0 - 1e-6))
                res = minimize(
                    lambda t, _lp=lp: float(
                        log_loss(
                            y_sub, _safe_clip_prob(softmax(_lp / float(t[0]), axis=1)), labels=list(range(n_classes))
                        )
                    ),
                    [1.0],
                    bounds=[(0.25, 4.0)],
                    method="L-BFGS-B",
                )
                temps[j] = float(res.x[0])
        return temps

    def _score_preds(self, pred: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
        if self._problem_type == "regression":
            return -float(np.sqrt(mean_squared_error(y_true, pred)))
        if self._problem_type == "binary" and "auc" in self._eval_metric_name:
            return float(roc_auc_score(y_true, pred))
        if self._problem_type == "binary":
            return -float(log_loss(y_true, _safe_clip_prob(pred), labels=[0, 1]))
        return -float(log_loss(y_true, _safe_clip_prob(pred), labels=list(range(n_classes))))

    def _combine_with_mode(
        self, preds: np.ndarray, w: np.ndarray, m_temps: np.ndarray, mode: str, global_temp: float
    ) -> np.ndarray:
        if self._problem_type == "regression":
            return np.tensordot(w, preds, axes=(0, 0))
        if self._problem_type == "binary":
            cal_logits = logit(np.clip(preds, 1e-6, 1.0 - 1e-6)) / m_temps[:, None]
            if mode == "prob":
                cal_p = np.clip(expit(cal_logits), 1e-6, 1.0 - 1e-6)
                return np.clip(np.tensordot(w, cal_p, axes=(0, 0)), 1e-6, 1.0 - 1e-6)
            bl = np.tensordot(w, cal_logits, axes=(0, 0)) / global_temp
            return np.clip(expit(bl), 1e-6, 1.0 - 1e-6)
        cal_lp = np.log(np.clip(preds, 1e-6, 1.0 - 1e-6)) / m_temps[:, None, None]
        if mode == "prob":
            cal_p = np.stack([_safe_clip_prob(softmax(cal_lp[j], axis=1)) for j in range(len(w))], axis=0)
            return _safe_clip_prob(np.tensordot(w, cal_p, axes=(0, 0)))
        bl = np.tensordot(w, cal_lp, axes=(0, 0)) / global_temp
        return _safe_clip_prob(softmax(bl, axis=1))

    def _fit_caruana_weights(
        self, oof_sub: np.ndarray, y_sub: np.ndarray, n_classes: int, m_temps: np.ndarray, mode: str, n_steps: int = 50
    ) -> tuple[np.ndarray, float]:
        k = oof_sub.shape[0]
        if self._problem_type == "regression":
            if mode == "nnls":
                coef, _ = nnls(oof_sub.T, y_sub)
                if coef.sum() > 1e-12:
                    best_w = coef / coef.sum()
                else:
                    best_j = int(np.argmax([self._score_preds(oof_sub[j], y_sub, n_classes) for j in range(k)]))
                    best_w = np.zeros(k, dtype=np.float64)
                    best_w[best_j] = 1.0
                return best_w, 1.0
            counts, cur_sum, best_w, best_overall = np.zeros(k), np.zeros_like(oof_sub[0]), np.zeros(k), -float("inf")
            for step in range(1, n_steps + 1):
                best_j, best_sc = 0, -float("inf")
                for j in range(k):
                    sc = -float(np.sqrt(mean_squared_error(y_sub, (cur_sum + oof_sub[j]) / step)))
                    if sc > best_sc:
                        best_sc, best_j = sc, j
                cur_sum = cur_sum + oof_sub[best_j]
                counts[best_j] += 1.0
                if best_sc > best_overall + 1e-12:
                    best_overall, best_w = best_sc, counts / counts.sum()
            return best_w, 1.0

        if self._problem_type == "binary":
            cal_logits = logit(np.clip(oof_sub, 1e-6, 1.0 - 1e-6)) / m_temps[:, None]
            base_mat = np.clip(expit(cal_logits), 1e-6, 1.0 - 1e-6) if mode == "prob" else cal_logits
            counts, cur_sum, best_w, best_overall = np.zeros(k), np.zeros_like(base_mat[0]), np.zeros(k), -float("inf")
            use_auc = "auc" in self._eval_metric_name
            for step in range(1, n_steps + 1):
                best_j, best_sc = 0, -float("inf")
                for j in range(k):
                    cand = (cur_sum + base_mat[j]) / step
                    sc = (
                        float(roc_auc_score(y_sub, cand))
                        if use_auc
                        else -float(
                            log_loss(y_sub, cand if mode == "prob" else _safe_clip_prob(expit(cand)), labels=[0, 1])
                        )
                    )
                    if sc > best_sc:
                        best_sc, best_j = sc, j
                cur_sum = cur_sum + base_mat[best_j]
                counts[best_j] += 1.0
                if best_sc > best_overall + 1e-12:
                    best_overall, best_w = best_sc, counts / counts.sum()
            temp_val = 1.0
            if mode != "prob":
                bl = np.tensordot(best_w, cal_logits, axes=(0, 0))
                t_res = minimize(
                    lambda t: float(log_loss(y_sub, _safe_clip_prob(expit(bl / float(t[0]))), labels=[0, 1])),
                    [1.0],
                    bounds=[(0.25, 4.0)],
                    method="L-BFGS-B",
                )
                temp_val = float(t_res.x[0])
            return best_w, temp_val

        cal_lp = np.log(np.clip(oof_sub, 1e-6, 1.0 - 1e-6)) / m_temps[:, None, None]
        base_mat = (
            np.stack([_safe_clip_prob(softmax(cal_lp[j], axis=1)) for j in range(k)], axis=0)
            if mode == "prob"
            else cal_lp
        )
        counts, cur_sum, best_w, best_overall = np.zeros(k), np.zeros_like(base_mat[0]), np.zeros(k), -float("inf")
        lbls = list(range(n_classes))
        for step in range(1, n_steps + 1):
            best_j, best_sc = 0, -float("inf")
            for j in range(k):
                cand = (cur_sum + base_mat[j]) / step
                p_c = _safe_clip_prob(cand) if mode == "prob" else _safe_clip_prob(softmax(cand, axis=1))
                sc = -float(log_loss(y_sub, p_c, labels=lbls))
                if sc > best_sc:
                    best_sc, best_j = sc, j
            cur_sum = cur_sum + base_mat[best_j]
            counts[best_j] += 1.0
            if best_sc > best_overall + 1e-12:
                best_overall, best_w = best_sc, counts / counts.sum()
        temp_val = 1.0
        if mode != "prob":
            bl = np.tensordot(best_w, cal_lp, axes=(0, 0))
            t_res = minimize(
                lambda t: float(log_loss(y_sub, _safe_clip_prob(softmax(bl / float(t[0]), axis=1)), labels=lbls)),
                [1.0],
                bounds=[(0.25, 4.0)],
                method="L-BFGS-B",
            )
            temp_val = float(t_res.x[0])
        return best_w, temp_val

    def _optimize_portfolio_nested(
        self, oof_active: np.ndarray, y: np.ndarray, n_classes: int, splits: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, np.ndarray, str, float]:
        k = oof_active.shape[0]
        if k == 1:
            return np.array([1.0]), self._fit_per_model_temps(oof_active, y, n_classes), "logit", 1.0

        candidates = (
            ["single", "caruana", "nnls"] if self._problem_type == "regression" else ["single", "logit", "prob"]
        )
        best_cand, best_nested_sc = ("caruana" if self._problem_type == "regression" else "logit"), -float("inf")
        for cand in candidates:
            meta_oof = np.zeros_like(oof_active[0])
            for tr_idx, va_idx in splits:
                oof_tr = oof_active[:, tr_idx, :] if self._problem_type == "multiclass" else oof_active[:, tr_idx]
                oof_va = oof_active[:, va_idx, :] if self._problem_type == "multiclass" else oof_active[:, va_idx]
                mt_f = self._fit_per_model_temps(oof_tr, y[tr_idx], n_classes)
                if cand == "single":
                    best_j = int(
                        np.argmax(
                            [
                                self._score_preds(
                                    self._combine_with_mode(
                                        oof_tr[j : j + 1], np.array([1.0]), mt_f[j : j + 1], "logit", 1.0
                                    ),
                                    y[tr_idx],
                                    n_classes,
                                )
                                for j in range(k)
                            ]
                        )
                    )
                    w_f = np.zeros(k)
                    w_f[best_j] = 1.0
                    t_f, mode_eff = 1.0, "logit"
                else:
                    w_f, t_f = self._fit_caruana_weights(oof_tr, y[tr_idx], n_classes, mt_f, cand, n_steps=50)
                    mode_eff = cand
                meta_oof[va_idx] = self._combine_with_mode(oof_va, w_f, mt_f, mode_eff, t_f)
            sc = self._score_preds(meta_oof, y, n_classes)
            if sc > best_nested_sc:
                best_nested_sc, best_cand = sc, cand

        mt_full = self._fit_per_model_temps(oof_active, y, n_classes)
        if best_cand == "single":
            best_j = int(
                np.argmax(
                    [
                        self._score_preds(
                            self._combine_with_mode(
                                oof_active[j : j + 1], np.array([1.0]), mt_full[j : j + 1], "logit", 1.0
                            ),
                            y,
                            n_classes,
                        )
                        for j in range(k)
                    ]
                )
            )
            w_full = np.zeros(k)
            w_full[best_j] = 1.0
            return w_full, mt_full, "logit", 1.0
        w_full, t_full = self._fit_caruana_weights(oof_active, y, n_classes, mt_full, best_cand, n_steps=50)
        return w_full, mt_full, best_cand, t_full

    def _predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        X_clean = X.drop(columns=[c for c in self._group_columns if c in X.columns]).reset_index(drop=True)
        n_m, n = len(self._model_names), len(X_clean)
        n_classes = len(self._classes) if self._classes is not None else 1
        preds_sum = np.zeros((n_m, n, n_classes)) if self._problem_type == "multiclass" else np.zeros((n_m, n))
        counts = np.zeros(n_m)

        def _inv_y(pred: np.ndarray, y_pt: PowerTransformer | None) -> np.ndarray:
            if y_pt is None:
                return np.asarray(pred, dtype=np.float64)
            return y_pt.inverse_transform(np.asarray(pred, dtype=np.float64).reshape(-1, 1)).ravel()

        fm_full_preds: dict[str, np.ndarray] = {}
        if self.use_foundation_models and self._full_fm_ctx:
            full_prep: _FoldPreprocessorV3 = self._full_fm_ctx["prep"]
            X_raw_full, y_full = self._full_fm_ctx["X_raw"], self._full_fm_ctx["y"]
            for idx, mname in enumerate(self._model_names):
                if mname not in ("tabicl_v2_raw", "tabicl_v2_fe", "tabpfn_v2") or self._weights[idx] <= 1e-4:
                    continue
                if mname in ("tabicl_v2_raw", "tabicl_v2_fe"):
                    X_tr_i = (
                        full_prep.select_for_tabicl_raw(X_raw_full)
                        if mname == "tabicl_v2_raw"
                        else full_prep.build_for_tabicl_fe(X_raw_full)
                    )
                    X_te_i = (
                        full_prep.select_for_tabicl_raw(X_clean)
                        if mname == "tabicl_v2_raw"
                        else full_prep.build_for_tabicl_fe(X_clean)
                    )
                    est = self.n_fm_estimators if X_tr_i.shape[1] <= 256 else min(self.n_fm_estimators, 4)
                    fm_full_preds[mname] = self._run_tabicl_inproc(
                        X_tr_i,
                        y_full,
                        X_te_i,
                        n_classes,
                        est,
                        self._full_fm_ctx["seed"] + (17 if mname == "tabicl_v2_fe" else 0),
                    )
                elif mname == "tabpfn_v2":
                    X_te_p = full_prep.select_for_tabpfn(X_clean)
                    est = (
                        self.n_fm_estimators
                        if len(self._full_fm_ctx["X_pfn"]) <= 2000
                        else min(self.n_fm_estimators, 4)
                    )
                    fm_full_preds["tabpfn_v2"] = self._run_tabpfn_inproc(
                        self._full_fm_ctx["X_pfn"],
                        self._full_fm_ctx["y_pfn"],
                        X_te_p,
                        n_classes,
                        est,
                        self._full_fm_ctx["seed"] + 50,
                    )

        for art in self._fold_artifacts:
            prep: _FoldPreprocessorV3 = art["prep"]
            cat_cols: list[str] = art["cat_cols"]
            need_cpu = any(
                mname in art["models"] and art["models"][mname][0] != "fm_full" and self._weights[idx] > 1e-4
                for idx, mname in enumerate(self._model_names)
            )
            df_nat, X_num, X_rg = prep.transform(X_clean) if need_cpu else (None, None, None)
            df_cb = None
            for idx, mname in enumerate(self._model_names):
                if mname not in art["models"] or self._weights[idx] <= 1e-4:
                    continue
                kind, obj = art["models"][mname]
                if kind == "fm_full":
                    if mname in fm_full_preds and counts[idx] == 0:
                        preds_sum[idx] += fm_full_preds[mname]
                        counts[idx] += 1.0
                    continue
                if kind == "rkhs":
                    p = obj[0].predict(X_rg)
                elif kind in ("cb_nat", "cb_num"):
                    m, y_pt = obj
                    if kind == "cb_nat":
                        if df_cb is None:
                            df_cb = df_nat.copy()
                            for c in cat_cols:
                                df_cb[c] = df_cb[c].astype(str)
                        X_cb_te = df_cb
                    else:
                        X_cb_te = X_num
                    if self._problem_type == "regression":
                        p = _inv_y(m.predict(X_cb_te), y_pt)
                    else:
                        raw = m.predict_proba(X_cb_te)
                        p = _safe_clip_prob(raw[:, 1] if self._problem_type == "binary" else raw)
                elif kind in ("lgb_nat", "xgb_nat"):
                    m, y_pt = obj
                    if self._problem_type == "regression":
                        p = _inv_y(m.predict(df_nat), y_pt)
                    else:
                        raw = m.predict_proba(df_nat)
                        p = _safe_clip_prob(raw[:, 1] if self._problem_type == "binary" else raw)
                elif kind == "nn_fn":
                    p = obj[0](X_rg)
                else:
                    continue
                preds_sum[idx] += p
                counts[idx] += 1.0

        active = (counts > 0) & (self._weights > 1e-4)
        act_idx = np.where(active)[0]
        w = self._weights[act_idx]
        w = w / np.maximum(w.sum(), 1e-12)
        avg = np.stack([preds_sum[i] / counts[i] for i in act_idx], axis=0)
        return self._combine_with_mode(avg, w, self._model_temps[act_idx], self._blend_mode, self._temp)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        raw = self._predict_raw(X)
        if self._problem_type == "regression":
            return pd.Series(raw, index=X.index)
        if self._problem_type == "binary":
            return pd.Series(self._classes[(raw >= 0.5).astype(int)], index=X.index)
        return pd.Series(self._classes[np.argmax(raw, axis=1)], index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = self._predict_raw(X)
        if self._problem_type == "binary":
            return pd.DataFrame({self._classes[0]: 1.0 - raw, self._classes[1]: raw}, index=X.index)
        return pd.DataFrame(raw, columns=list(self._classes), index=X.index)

    def get_metadata(self) -> dict:
        return dict(self._meta)

    def cleanup(self) -> None:
        self._fold_artifacts.clear()
        self._full_fm_ctx.clear()
