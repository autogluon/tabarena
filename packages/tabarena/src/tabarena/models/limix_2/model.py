from __future__ import annotations

import copy
import json
import logging
from importlib import resources
from typing import ClassVar

import numpy as np
import pandas as pd
from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.core.constants import BINARY, MULTICLASS
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel
from scipy.sparse.linalg import ArpackError
from sklearn.decomposition import TruncatedSVD

from tabarena.models._fallbacks import ladder
from tabarena.utils.wrapper_utils import (
    import_many_class_classifier,
    rows_within_budget,
    stratified_row_subsample,
    univariate_top_columns,
)

logger = logging.getLogger(__name__)

_HF_REPO = "stable-ai/LimiX-2-1016"
_HF_FILENAME = "LimiX-2-1016.ckpt"
#: Commit pinned so the checkpoint fetched here never silently changes if the repo's default branch
#: moves. Bump deliberately (with a note on what changed) when picking up a newer checkpoint.
#: LimiX-2-1016.ckpt on stable-ai/LimiX-2-1016, commit "Upload 2 files" (2026-11-11).
_HF_REVISION = "bbbf26c5316c6f2f7a994063447ab3deaedc8ec5"
#: The release's no-retrieval inference configs, one per task type, packaged in the LimiX
#: distribution's top-level ``config`` package.
_DEFAULT_CONFIGS = {
    "classification": "cls_default_noretrieval_v2.json",
    "regression": "reg_default_noretrieval_v2.json",
}
#: Size caps for the stored in-context training table, an intermediate placeholder measured on the 96 GB RTX
#: PRO 6000 under BeyondArena's bagged protocol (32 pipeline members for classification): 38k x 318 passed in
#: 4 h, while 53.6k x 243 and 7.9k x 1652 ran into the 16 h limit on LimiX's own smaller-batch fallback, which
#: slows a fit to hours per fold instead of raising. A table above ``LIMIX2_MAX_CELLS`` training cells is cut
#: down: columns to ``LIMIX2_MAX_COLS`` (highest univariate F-score), then rows to ``LIMIX2_MAX_ROWS`` and to the
#: cell cap (stratified sub-sample). Smaller tables, including the wide gene-expression ones, are untouched.
LIMIX2_MAX_CELLS = 10_000_000
LIMIX2_MAX_COLS = 500
LIMIX2_MAX_ROWS = 30_000
#: Query rows per forward pass once a cap engaged; the library's default scores the whole query set first and
#: only halves the batch after a CUDA out-of-memory error. With ``plan_predict`` it is the smallest batch: every
#: forward pass recomputes the training table, so a narrow table takes larger batches, up to ``LIMIX2_MAX_TEST_BATCH_SIZE``
#: and as long as the training plus query rows of one pass stay within ``LIMIX2_FORWARD_CELLS`` cells. The
#: batch does not change a prediction: query rows do not attend to each other, and every pass is seeded alike.
LIMIX2_TEST_BATCH_SIZE = 4096
LIMIX2_MAX_TEST_BATCH_SIZE = 65_536
#: 34k x 112 (the 30k-row table of consumer_complaints_1m and a batch of 4096) ran on the 96 GB RTX PRO 6000;
#: 34k x 246 (amex_non_iid_1m) needed one smaller-batch retry.
LIMIX2_FORWARD_CELLS = 4_000_000
#: With ``plan_predict`` (the fallback steps of ``LimiX2Model``), when the run states a predict limit
#: (``predict_limit_s``), a fit is sized for its predict, whether or not a cap engaged: the query rows it may get scored within
#: ``predict_share`` (default ``LIMIX2_PREDICT_SHARE``) of that limit. The cost model below
#: matched the measured predict times within 15%; a quarter of the limit is left for that error and for the
#: preprocessing of the members, which it leaves out. The query rows of a fit are taken as half its training rows
#: (the share of an outer split of v0.2), at most ``LIMIX2_QUERY_ROWS``; the rows actually given at predict never
#: change the fit. Over that time, the members are cut first (to ``LIMIX2_MIN_ESTIMATORS``), then the training rows
#: (to ``LIMIX2_MIN_ROWS``), then the columns. The cost model was fitted at about 30k training rows and holds
#: there; above them a pass's activations stop fitting the card and LimiX's autobatch retries every layer, so
#: the steps keep at most ``LIMIX2_MAX_ROWS`` training rows on every table. Above 10 classes the output coding predicts the whole table once per
#: sub-estimator (8 at 11 classes), and the plan counts every one of them. Without a limit (outside a run) a fit
#: only takes the larger batches.
LIMIX2_PREDICT_SHARE = 0.75
LIMIX2_QUERY_ROWS = 500_000
LIMIX2_MIN_ESTIMATORS = 8
LIMIX2_MIN_ROWS = 10_000
#: The predict seconds of the 32 packaged members with a batch of 4096, per query row x training row x
#: (columns + offset), fitted on the first TabArena-v0.2 trial (RTX PRO 6000, 9 capped tasks within 15%):
#: e.g. 500k query rows on 30k x 17 took 9.3k s (binary), on 30k x 24 an estimated 23k s (regression).
LIMIX2_PREDICT_COST = {"Classification": (18.5e-9, 17), "Regression": (22.9e-9, 44)}
#: Query rows per call of the predictor once a cap engaged. A regression member keeps its bucket logits of
#: every query row until all members ran (about 10 kB a row: 500k rows of 32 members held 157 GB of host
#: memory), so the wrapper hands the query rows over in parts of about this size, each a whole number of
#: forward batches.
LIMIX2_QUERY_CHUNK_ROWS = 100_000

_INSTALL_HINT = "LimiX-2 needs the LimiX inference package, installed without its dependency tree: see the docstring."
#: Per-row state a ``LimiXPredictor.predict`` leaves on the regression decoder (a copy of the training table).
_REG_DECODE_STATE = ("_reg_decode_x_train", "_reg_decode_y_train", "_reg_decode_y_train_ori")


def _patch_predictor(predictor_cls: type) -> None:
    """Developer fix (LimiX ``977c3de``): ``LimiXPredictor.close()`` (also run by ``__del__``) moves the
    network to the CPU. With the network shared by the bagged children, one collected child would move it
    away from the estimators still using it, and the next timed predict would pay the copy back, so
    ``close`` only shuts the pipeline-parallel worker pool down. Upstream should leave a network it did
    not build alone. Applied once per process.
    """
    if getattr(predictor_cls, "_tabarena_patched", False):
        return

    def close(self):
        pool = getattr(self, "_pipeline_gpu_pool", None)
        if pool is not None:
            pool.close()
            self._pipeline_gpu_pool = None

    predictor_cls.close = close
    predictor_cls._tabarena_patched = True


class _TruncatedSVDWithArpackFallback(TruncatedSVD):
    """``TruncatedSVD`` that retries with the randomized solver when ARPACK fails.

    Module-level so the fitted preprocessing pipelines that hold it pickle with the model.
    """

    _tabarena_arpack_fallback = True

    def fit_transform(self, X, y=None):
        try:
            return super().fit_transform(X, y)
        except ArpackError as exc:
            logger.log(
                20,
                f"\tLimiX-2: ARPACK failed on a {X.shape[0]} x {X.shape[1]} fold ({exc}); "
                "retrying the SVD member with the randomized solver.",
            )
            self.algorithm = "randomized"
            return super().fit_transform(X, y)


def _patch_svd_fallback() -> None:
    """Developer fix (LimiX ``977c3de``): let LimiX's SVD preprocessing survive an ARPACK failure on a tiny
    or degenerate training fold.

    ``inference.v2_0.preprocess`` builds ``TruncatedSVD(algorithm="arpack", ...)`` for its SVD-augmented
    members. On a fold with few rows and near-duplicate columns ARPACK can raise ``ArpackError`` ("No
    shifts could be applied during a cycle of the Implicitly restarted Arnoldi iteration"), which failed a
    134-row BeyondArena split. The name the module looks up at construction time is replaced by
    :class:`_TruncatedSVDWithArpackFallback`; the member is otherwise unchanged. Idempotent. The
    library-side fix is the same fallback (or ``algorithm="randomized"``) in LimiX itself.
    """
    from inference.v2_0 import preprocess

    if getattr(preprocess.TruncatedSVD, "_tabarena_arpack_fallback", False):
        return
    preprocess.TruncatedSVD = _TruncatedSVDWithArpackFallback


def _build_limix2_predictor(*, device_str, model_path, inference_config, preprocess_num_jobs, hps):
    """Construct one ``LimiXPredictor`` instance (LimiX-2 is stateless per ``predict()`` call, so
    this is the whole "fit"). Factored out of ``LimiX2Model._fit`` so the exact same construction
    logic is reused per cloned sub-estimator when ``ManyClassClassifier`` (ECOC) wraps this model
    for many-class datasets -- each sub-estimator gets its own independently-built predictor,
    matching the identical fix already applied to LimiX-16M (``tabarena.models.limix.model``).
    """
    import torch
    from inference.v2_0.predictor import LimiXPredictor

    _patch_predictor(LimiXPredictor)
    _patch_svd_fallback()
    predictor = LimiXPredictor(
        device=torch.device(device_str),
        model_path=str(model_path),
        inference_config=inference_config,
        preprocess_num_jobs=preprocess_num_jobs,
        **hps,
    )
    # The unfitted member pipelines, restored after every predict by `_drop_query_state`.
    predictor._tabarena_unfitted_pipelines = copy.deepcopy(predictor.preprocess_pipelines)
    return predictor


def _drop_query_state(predictor) -> None:
    """Developer fix (LimiX ``977c3de``): forget the per-row state a ``predict`` leaves on the predictor.

    Every predict refits each member's preprocessing steps on the training rows and transforms the training plus
    query rows, and the fitted steps keep row-sized state afterwards: ``FingerprintFeatureEncoder`` one hash per
    training row, ``FilterValidFeatures`` the training and query rows of every dropped column, and the regression
    decoder a copy of the training table. Nothing reads it before the next predict refits the steps, but
    ``get_info`` and ``get_memory_size`` pickle it. Swapping
    in a fresh copy of the pipelines as built leaves the predictions unchanged (each step is refit from the
    seeds fixed at construction); rebuilding them with ``build_preprocess_pipeline`` would reseed the global
    ``random``. Upstream should not keep the state once ``predict`` returns.
    """
    unfitted = getattr(predictor, "_tabarena_unfitted_pipelines", None)
    if unfitted is not None:
        predictor.preprocess_pipelines = copy.deepcopy(unfitted)
    for attr in _REG_DECODE_STATE:
        if getattr(predictor, attr, None) is not None:
            setattr(predictor, attr, None)


def limix2_test_batch(n_rows: int, n_cols: int) -> int:
    """The query rows of one forward pass over ``n_rows`` x ``n_cols`` stored training rows (see the constants)."""
    room = LIMIX2_FORWARD_CELLS // max(int(n_cols), 1) - int(n_rows)
    return int(min(LIMIX2_MAX_TEST_BATCH_SIZE, max(LIMIX2_TEST_BATCH_SIZE, room)))


def limix2_predict_seconds(
    n_query: int, n_rows: int, n_cols: int, *, members: int, task_type: str, passes: int = 1
) -> float:
    """The predict seconds :data:`LIMIX2_PREDICT_COST` gives for ``n_query`` query rows, at the batch of the table.

    A larger batch recomputes the training rows less often: the cost of a batch of 4096 is scaled by the training
    plus query rows a query row's pass carries, ``(n_rows + batch) / batch``. ``passes`` counts the predictions of
    the whole table: the sub-estimators of the output coding above 10 classes (:func:`limix2_ecoc_passes`).
    """
    per, offset = LIMIX2_PREDICT_COST[task_type]
    batch = limix2_test_batch(n_rows, n_cols)
    at_4096 = (n_rows + LIMIX2_TEST_BATCH_SIZE) / LIMIX2_TEST_BATCH_SIZE
    scale = (n_rows + batch) / batch / at_4096
    return per * n_query * n_rows * (n_cols + offset) * scale * members / 32 * passes


def limix2_ecoc_passes(n_classes: int | None, threshold: int) -> int:
    """The sub-estimators ``ManyClassClassifier`` fits above ``threshold`` classes, each a whole LimiX prediction;
    1 at or below it. force_2020 (11 classes) runs 8.
    """
    if n_classes is None or n_classes <= threshold:
        return 1
    many_class = import_many_class_classifier()
    return int(many_class(estimator=None, alphabet_size=threshold)._get_n_estimators(n_classes, threshold))


def limix2_predict_plan(
    n_train: int,
    n_rows: int,
    n_cols: int,
    *,
    members: int,
    task_type: str,
    limit_s: float,
    share: float = LIMIX2_PREDICT_SHARE,
    keep_members: bool = False,
    passes: int = 1,
) -> tuple[int, int, int]:
    """Members, training rows and columns that score the query rows of a fit in ``share`` of ``limit_s``.

    ``n_train`` is the training rows the fit was given, ``n_rows`` x ``n_cols`` the stored table after the caps.
    Members are cut first (not with ``keep_members``, for members a config states), then rows, then columns, each
    no lower than its floor; the plan is the table as it is when it is within the time already. ``passes`` is the
    predictions of the table per predict (:func:`limix2_ecoc_passes`).
    """
    n_query = min(LIMIX2_QUERY_ROWS, max(1, n_train // 2))

    def seconds(m: int, r: int, c: int) -> float:
        return limix2_predict_seconds(n_query, r, c, members=m, task_type=task_type, passes=passes)

    target = share * limit_s
    if seconds(members, n_rows, n_cols) <= target:
        return members, n_rows, n_cols
    floor_members = members if keep_members else min(members, LIMIX2_MIN_ESTIMATORS)
    m = max(floor_members, min(members, int(members * target / seconds(members, n_rows, n_cols))))
    r = n_rows
    if seconds(m, r, n_cols) > target:
        floor_rows = min(n_rows, LIMIX2_MIN_ROWS)
        while r > floor_rows and seconds(m, r, n_cols) > target:
            r = max(floor_rows, int(r * 0.95))
    c = n_cols
    while c > 1 and seconds(m, r, c) > target:
        c = max(1, int(c * 0.95))
    return m, r, c


def limix2_query_chunks(n_query: int, batch: int) -> list[slice]:
    """The parts of ``n_query`` query rows a capped fit scores per predictor call (:data:`LIMIX2_QUERY_CHUNK_ROWS`)."""
    size = max(batch, LIMIX2_QUERY_CHUNK_ROWS // batch * batch)
    return [slice(start, min(start + size, n_query)) for start in range(0, n_query, size)]


def _predict_proba_limix2(predictor, X_train, y_train, X_test, *, task_type: str) -> np.ndarray:
    """One in-context forward pass, factored out of ``LimiX2Model._predict_proba`` so both the
    plain and ECOC-wrapped paths share it.
    """
    import torch

    preds = predictor.predict(X_train, y_train, X_test, task_type=task_type)
    _drop_query_state(predictor)
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().float().cpu().numpy()
    # The regression decoder squeezes a single query row to a 0-d array; keep one entry (or row) per query row.
    preds = np.asarray(preds, dtype=np.float32)
    return preds.reshape(len(X_test)) if task_type == "Regression" else preds.reshape(len(X_test), -1)


class _LimiX2SklearnWrapper:
    """Sklearn-compatible ``fit``/``predict_proba`` wrapper for one ECOC sub-task.

    LimiX-2 has no sklearn fit API of its own -- ``LimiXPredictor.predict()`` takes the training
    table and query rows together, in-context, same as LimiX-16M -- so ``ManyClassClassifier``
    (which clones a base estimator per one-vs-rest-style sub-task and expects standard
    ``fit(X, y)``/``predict_proba(X)``/``classes_``) needs this wrapper. Mirrors LimiX-16M's own
    ``_LimiXSklearnWrapper`` and AutoGluon core's ``_MitraSklearnWrapper`` for the identical
    problem.

    ``ManyClassClassifier`` hands its sub-estimators an object ndarray (``validate_data(dtype=None)``), on
    which LimiX would treat every column as categorical and encode the numeric query values as unseen
    categories (NaN). ``columns`` and ``dtypes`` rebuild the frame the plain path passes.
    """

    def __init__(self, *, device_str, model_path, inference_config, preprocess_num_jobs, hps, columns, dtypes):
        self._device_str = device_str
        self._model_path = model_path
        self._inference_config = inference_config
        self._preprocess_num_jobs = preprocess_num_jobs
        self._hps = hps
        self._columns = columns
        self._dtypes = dtypes

    def _as_frame(self, X) -> pd.DataFrame:
        """``X`` as a frame with the training table's column names and dtypes."""
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(np.asarray(X), columns=self._columns).astype(self._dtypes)

    def fit(self, X, y):
        self._model = _build_limix2_predictor(
            device_str=self._device_str,
            model_path=self._model_path,
            inference_config=self._inference_config,
            preprocess_num_jobs=self._preprocess_num_jobs,
            hps=self._hps,
        )
        self._X_train = self._as_frame(X)
        self._y_train = np.asarray(y)
        self.classes_ = np.unique(self._y_train)
        return self

    def predict_proba(self, X):
        return _predict_proba_limix2(
            self._model, self._X_train, self._y_train, self._as_frame(X), task_type="Classification"
        )

    def get_params(self, deep=True):  # sklearn clone() compatibility
        return {
            "device_str": self._device_str,
            "model_path": self._model_path,
            "inference_config": self._inference_config,
            "preprocess_num_jobs": self._preprocess_num_jobs,
            "hps": self._hps,
            "columns": self._columns,
            "dtypes": self._dtypes,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, f"_{key}", value)
        return self


class LimiX2Model(AbstractTorchModel):
    """LimiX-2 TabArena integration.

    A stored in-context training table above ``LIMIX2_MAX_CELLS`` cells is cut to ``LIMIX2_MAX_COLS`` columns
    (highest univariate F-score), then to ``LIMIX2_MAX_ROWS`` rows and the cell cap (stratified sub-sample), and
    such a fit scores the query rows in fixed batches (:mod:`tabarena.utils.wrapper_utils`): LimiX has no cap
    of its own and, on tables of that size, spent hours per fold in its smaller-batch fallback before
    AutoGluon's fold scheduler gave up. The ``max_cells``, ``max_cols`` and ``max_rows`` hyperparameters
    override the defaults (``max_cells=None`` disables the caps).

    With ``plan_predict=True`` every fit is sized for the predict limit of its run, under the cell cap too: every
    forward pass recomputes the stored table, and on 1M-row tasks with 500k query rows 32 members took 6 to 20 h
    (bcsc_risk_estimation, 672k x 12 and so under the cap, an estimated 121k s). A narrow table then takes larger
    batches, and over ``predict_share`` of the limit the members, the rows and the
    columns are cut in that order (:func:`limix2_predict_plan`); the query rows go to the predictor in parts,
    so a regression's per-member bucket logits fit in host memory. The sizing is a reduction, so only the
    fallback steps turn it on (``fallbacks``, the attempts after one that failed on memory or time).

    LimiX-2 is Stable AI's 400M-parameter tabular foundation model, a Contextual Mechanism Network
    pretrained with context-conditional masked modeling on synthetic data from structural causal
    models. Prediction is in context: the fit stores the training table, and every predict passes it
    together with the query rows through an ensemble of preprocessing pipelines (32 members per task
    type) into one forward pass each. No parameter is updated, so the
    fit consumes no validation data and ignores the time limit. Regression predictions come back on
    the original target scale.

    Paper: LimiX-2: A Large Foundation Model for Structured Data (LimiX Team, Stable AI, 2026),
    https://arxiv.org/abs/2609.17488
    Codebase: https://github.com/limix-ldm-ai/LimiX (Stable AI Technology Co., Ltd. License, Version 1.0)
    Weights: https://huggingface.co/stable-ai/LimiX-2-1016 (LimiX-2-1016.ckpt,
    StableAI LimiX Non-Commercial License v1.0)

    The inference package is not on PyPI, and its requirements would be resolved against the torch every
    other model runs on (its constraints file pins ``torch==2.9.1``), so install it without its
    dependency tree next to the torch already present (it needs ``nvtx`` on top)::

        pip install --no-deps "LimiX @ git+https://github.com/limix-ldm-ai/LimiX.git@a917fa052eb637db98318b65712def280055ec34"
        pip install nvtx

    Hyperparameters: ``n_estimators`` keeps the first members of the packaged config (``None``, the
    default, keeps all), ``inference_config`` replaces the packaged config with a dict of the same
    shape, ``model_path`` points at another checkpoint, and every other key is forwarded to
    ``LimiXPredictor`` (``seed``, ``softmax_temperature``, ``test_batch_size``, ``deterministic``, ...).
    ``softmax_temperature`` defaults to 1.0 on regression and 0.9 otherwise. ``use_data_cache`` is rejected:
    LimiX's preprocessing cache is keyed without the data, so one fold would reuse another fold's matrices.

    The checkpoint's classification head is fixed-width (``many_class_threshold``, 10 classes); above
    that, ``_fit`` wraps a :class:`_LimiX2SklearnWrapper` in
    ``tabpfn_extensions.many_class.ManyClassClassifier`` (ECOC), matching Mitra/RealTabPFN/LimiX-16M's
    own native pattern, instead of failing outright.
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = ({"repo": _HF_REPO, "commit": _HF_REVISION, "files": (_HF_FILENAME,)},)
    ag_key = "TA-LIMIX-2"
    ag_name = "TA-LimiX-2"
    ag_priority = 100
    warmup_modules: ClassVar[tuple[str, ...]] = (
        "limix",
        "inference.v2_0.predictor",
        "model.v2_0.loading",
        "huggingface_hub",
    )
    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``). Both keep
    #: at most ``LIMIX2_MAX_ROWS`` training rows on every table, where the cost model holds. The first keeps at
    #: most 16 of the 32 members and sizes the predict for 75% of the limit; the second keeps at most 8 and
    #: leaves half the limit, for a table the cost model misses (a wide one that fills the card) or a slower card.
    fallbacks: ClassVar[tuple[dict, ...]] = ladder(
        {"plan_predict": True, "max_members": 16},
        {"predict_share": 0.5, "max_members": 8},
    )
    gpu_strongly_recommended = True  # in-context inference over the training table is far slower on a CPU

    _supported_problem_types = ["binary", "multiclass", "regression"]
    # max_classes moves from a hard 10 to None + many_class_threshold: 10, matching Mitra/RealTabPFN/
    # LimiX-16M's own config exactly -- see the ManyClassClassifier (ECOC) branch in _fit below.
    _default_auxiliary_params_extra = {"max_classes": None, "many_class_threshold": 10}
    #: One fold at a time, and a refit on the full data instead of the bag: same quality for an
    #: in-context model, one network at inference.
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
    }
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    #: The predictor builds its network through ``load_model`` (the ``utils.loading`` dispatcher, bound
    #: in the v2 predictor module), which reads the checkpoint on the CPU; one build per checkpoint
    #: and device per process. The loader names no device, so ``_fit`` records it on ``self.device``
    #: before constructing the predictor.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="inference.v2_0.predictor:load_model",
        key=("model_path", "mask_prediction", "deterministic"),
    )
    #: One ensemble member keeps the warm-up's dummy fit cheap; the member count never touches the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._X_train: pd.DataFrame | None = None
        self._y_train: np.ndarray | None = None
        self._keep_cols: list | None = None  # the columns kept by the column cap, applied to the query rows too
        self._query_batch: int | None = None  # the forward batch of a capped fit; its query rows go over in parts
        self._use_many_class = False  # True when ManyClassClassifier (ECOC) is active

    def _preprocess(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Hand LimiX the frame it encodes itself, with pandas ``category`` and ``string`` columns as
        ``object`` (the dtype its CSV-fed examples see).
        """
        X = super()._preprocess(X, **kwargs)
        to_object = [
            col
            for col, dtype in X.dtypes.items()
            if isinstance(dtype, pd.CategoricalDtype)
            or (pd.api.types.is_string_dtype(dtype) and not pd.api.types.is_object_dtype(dtype))
        ]
        return X.astype(dict.fromkeys(to_object, object)) if to_object else X

    def _default_inference_config(self) -> dict:
        """The packaged no-retrieval configuration of this task type."""
        task = "classification" if self.problem_type in [BINARY, MULTICLASS] else "regression"
        try:
            text = resources.files("config").joinpath(_DEFAULT_CONFIGS[task]).read_text()
        except ModuleNotFoundError as err:
            raise ImportError(_INSTALL_HINT) from err
        return json.loads(text)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        try:
            import inference.v2_0.predictor  # noqa: F401  -- fail fast with the friendly hint below
        except ImportError as err:
            raise ImportError(_INSTALL_HINT) from err

        self.device = self._resolve_fit_device(num_gpus)  # keys the shared network; the loader names no device
        hps = self._get_model_params()
        many_class_threshold = self.params_aux.get("many_class_threshold", 10)
        model_path = hps.pop("model_path", None) or self.prefetch_weights()
        inference_config = hps.pop("inference_config", None) or self._default_inference_config()
        n_estimators = hps.pop("n_estimators", None)
        # LimiX keys its preprocessing cache by config, seeds and an optional dataset name, never by the data,
        # so with the cache on a fold (or the next dataset on the node) would get another fold's matrices.
        if hps.pop("use_data_cache", False):
            raise ValueError("LimiX-2: use_data_cache is not supported; its cache key does not include the data.")
        hps.pop("cache_dir", None)
        if n_estimators is not None:
            inference_config = {**inference_config, "pipelines": inference_config["pipelines"][:n_estimators]}
        # Default softmax temperature to 1.0 on regression and 0.9 (default for classification) otherwise.
        if self.problem_type == "regression":
            hps.setdefault("softmax_temperature", 1.0)

        self._X_train = self.preprocess(X)
        self._y_train = y.to_numpy()
        # Size caps (see the module constants): LimiX has no row or column cap of its own, and above the cell
        # cap its smaller-batch fallback turns a fit into hours per fold.
        max_cells = hps.pop("max_cells", LIMIX2_MAX_CELLS)
        max_cols = hps.pop("max_cols", LIMIX2_MAX_COLS)
        max_rows = hps.pop("max_rows", LIMIX2_MAX_ROWS)
        plan_predict = hps.pop("plan_predict", False)
        predict_share = hps.pop("predict_share", LIMIX2_PREDICT_SHARE)
        max_members = hps.pop("max_members", None)
        classification = self.problem_type in [BINARY, MULTICLASS]
        n_rows, n_cols = self._X_train.shape
        over_cap = max_cells is not None and n_rows * n_cols > max_cells
        # the run class of a TabArena run sets it before the fit (tabarena.method.autogluon.predict_limit_s);
        # read as an attribute, so the model imports nothing of the run
        limit_s = getattr(self, "predict_limit_s", None)
        # The predict plan sizes every table once a fallback step turns it on, also one under the cell cap, and
        # keeps at most ``max_rows`` training rows there too: the cost model holds up to about 30k training rows
        # (force_2020 at 23k within 1%), while above them the activations of a pass stop fitting the card and
        # LimiX's autobatch splits and retries every layer (fremtpl2 at 425k rows ran 14 times its estimate,
        # bcsc_risk_estimation at 328k rows 3 times).
        planned = plan_predict and limit_s is not None
        if over_cap or planned:
            n_keep = n_rows
            if over_cap:
                if max_cols is not None and n_cols > max_cols:
                    self._keep_cols = univariate_top_columns(
                        self._X_train, self._y_train, max_cols, classification=classification
                    )
                    self._X_train = self._X_train[self._keep_cols]
                n_keep = rows_within_budget(n_rows, self._X_train.shape[1], max_cells)
            if max_rows is not None:
                n_keep = min(n_keep, max_rows)
            members = len(inference_config["pipelines"])
            if planned and max_members is not None and max_members < members:
                # a step after a failed attempt keeps at most these members, whatever the cost model says: on a
                # wide table that filled the card (open_soil_spectral_library, 20k x 500) it was off by over 2x
                inference_config = {**inference_config, "pipelines": inference_config["pipelines"][:max_members]}
                members = max_members
            plan_members, plan_rows, plan_cols = members, n_keep, self._X_train.shape[1]
            if planned:
                plan_members, plan_rows, plan_cols = limix2_predict_plan(
                    n_rows,
                    n_keep,
                    self._X_train.shape[1],
                    members=members,
                    task_type="Classification" if classification else "Regression",
                    limit_s=limit_s,
                    share=predict_share,
                    keep_members=n_estimators is not None,  # stated members are kept
                    passes=limix2_ecoc_passes(self.num_classes, many_class_threshold) if classification else 1,
                )
            if plan_cols < self._X_train.shape[1]:
                kept = univariate_top_columns(self._X_train, self._y_train, plan_cols, classification=classification)
                self._keep_cols = kept if self._keep_cols is None else [c for c in self._keep_cols if c in kept]
                self._X_train = self._X_train[self._keep_cols]
            n_keep = min(n_keep, plan_rows)
            if n_keep < n_rows:
                keep = stratified_row_subsample(
                    self._y_train,
                    n_keep,
                    classification=classification,
                    seed=self.random_seed if isinstance(getattr(self, "random_seed", None), int) else 0,
                )
                self._X_train = self._X_train.iloc[keep]
                self._y_train = self._y_train[keep]
            if plan_members < members:
                inference_config = {**inference_config, "pipelines": inference_config["pipelines"][:plan_members]}
            hps.setdefault("test_batch_mode", "fixed")
            if plan_predict:
                hps.setdefault("test_batch_size", limix2_test_batch(*self._X_train.shape))
                self._query_batch = hps["test_batch_size"]
            else:
                hps.setdefault("test_batch_size", LIMIX2_TEST_BATCH_SIZE)
            reason = (
                f"exceeds {max_cells} cells" if over_cap else f"is sized for {predict_share:.0%} of the predict limit"
            )
            logger.log(
                20,
                f"\tLimiX-2: training table {n_rows} x {n_cols} {reason}, cut to "
                f"{self._X_train.shape[0]} x {self._X_train.shape[1]} with {plan_members} of {members} members; "
                f"query rows scored in batches of {hps['test_batch_size']}.",
            )
        self._use_many_class = (
            self.problem_type in [BINARY, MULTICLASS]
            and self.num_classes is not None
            and self.num_classes > many_class_threshold
        )

        if self._use_many_class:
            try:
                ManyClassClassifier = import_many_class_classifier()
            except ImportError:
                logger.log(
                    40,
                    "LimiX-2: many-class (ECOC) support requires tabpfn_extensions (install with the `models` extra).",
                )
                raise
            logger.log(
                20,
                f"\tLimiX-2: {self.num_classes} classes exceeds native limit ({many_class_threshold}). "
                "Using ManyClassClassifier (ECOC wrapper).",
            )
            base_model = _LimiX2SklearnWrapper(
                device_str=self.device,
                model_path=model_path,
                inference_config=inference_config,
                preprocess_num_jobs=num_cpus,
                hps=hps,
                columns=list(self._X_train.columns),
                dtypes=self._X_train.dtypes.to_dict(),
            )
            self.model = ManyClassClassifier(
                estimator=base_model,
                alphabet_size=many_class_threshold,
                # The codebook is drawn at fit; without a seed it comes from the global numpy RNG.
                random_state=self.random_seed if isinstance(getattr(self, "random_seed", None), int) else 0,
            ).fit(self._X_train, self._y_train)
            self._X_train = None  # the output coding keeps its own copy of the training rows
        else:
            # The ``limix.LimiXPredictor`` factory reads the checkpoint itself and hands the dict to
            # this constructor; constructed directly, the v2 class reads it through ``load_model``,
            # the call the shared-weights declaration names.
            self.model = _build_limix2_predictor(
                device_str=self.device,
                model_path=model_path,
                inference_config=inference_config,
                preprocess_num_jobs=num_cpus,
                hps=hps,
            )

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        """One in-context pass over the stored training table and the query rows (LimiX has no
        sklearn fit API). The regression decoder can return a tensor; both come back as float32.
        """
        X_test = self.preprocess(X, **kwargs)
        if self._keep_cols is not None:
            X_test = X_test[self._keep_cols]
        if self._use_many_class:
            # ManyClassClassifier (ECOC) exposes its own predict_proba, which internally
            # dispatches to each sub-estimator's predict_proba (i.e.
            # _LimiX2SklearnWrapper.predict_proba, the same in-context forward pass below).
            return self._convert_proba_to_unified_form(self.model.predict_proba(X_test))

        task_type = "Classification" if self.problem_type in [BINARY, MULTICLASS] else "Regression"
        batch = getattr(self, "_query_batch", None)
        parts = limix2_query_chunks(len(X_test), batch) if batch else [slice(None)]
        preds = np.concatenate(
            [
                _predict_proba_limix2(self.model, self._X_train, self._y_train, X_test.iloc[part], task_type=task_type)
                for part in parts
            ]
        )
        return self._convert_proba_to_unified_form(preds)

    def _ag_params(self) -> set[str]:
        return super()._ag_params() | {"many_class_threshold"}

    def get_device(self) -> str:
        # `self.device` (set in `_fit`) is authoritative regardless of which branch ran -- unlike
        # `self.model`, which is a `ManyClassClassifier` (no `.device` attribute of its own) rather
        # than a raw `LimiXPredictor` when `self._use_many_class` (confirmed the hard way on
        # LimiX-16M's identical fix: AttributeError: 'ManyClassClassifier' object has no attribute
        # 'device').
        return self.device

    def _set_device(self, device: str):
        torch_device = self.to_torch_device(device)

        def _move(predictor) -> None:
            predictor.device = torch_device
            predictor.model.to(torch_device)
            if torch_device.type == "cpu":
                # LimiX turns mixed precision off for a CPU device only in its constructor; a model fit on a GPU
                # and moved to the CPU would otherwise predict under bfloat16 autocast.
                predictor.mix_precision = False

        if self._use_many_class:
            # Output coding keeps no fitted rows: `ManyClassClassifier` refits every code row at predict
            # time from its base wrapper (`estimators_` is None), so the device to record is the base
            # wrapper's. The single-fit shortcut, taken when no codebook was needed, holds one fitted row.
            self.model.estimator._device_str = device
            for estimator in self.model.estimators_ or ():
                _move(estimator._model)
        else:
            _move(self.model)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}  # no validation data is consumed by the fit

    @classmethod
    def _estimate_memory_usage_static(cls, *, X: pd.DataFrame, **kwargs) -> int:
        """A 10 GB baseline (the 400M-parameter network, its activations and the per-member
        preprocessing copies) plus five times the frame.
        """
        return int(10 * 1e9 + 5 * get_approximate_df_mem_usage(X).sum())

    @classmethod
    def prefetch_weights(cls) -> str:
        """Resolve the pinned ``LimiX-2-1016.ckpt`` to a local path: the Hugging Face cache first (no
        network round trip on an offline node), a download otherwise.
        """
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        kwargs = {"repo_id": _HF_REPO, "filename": _HF_FILENAME, "revision": _HF_REVISION}
        try:
            return hf_hub_download(**kwargs, local_files_only=True)
        except LocalEntryNotFoundError:
            return hf_hub_download(**kwargs)
