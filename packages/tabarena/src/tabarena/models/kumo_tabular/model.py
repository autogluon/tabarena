from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

_TARGET = "__target__"
#: Smallest query pass the out-of-memory fallback in ``_predict_values`` splits down to.
_MIN_QUERY_PASS_ROWS = 512
#: The Hub repository of the Kumo Tabular checkpoints.
HF_REPO_ID = "nvidia/Kumo-Tabular"
#: The commit the Hub tag ``v1.0.1`` points to, the revision the library itself loads: the ``v1.0.0`` checkpoints
#: plus the ``config.json`` the Hub's download statistics count. Pinned so a push to the repo never silently
#: changes the benchmarked weights. It is the commit and not the id of the tag (``b2f5a9d6...``): the Hub serves
#: both, but a Hub cache files a download under the id it was asked for, so only the commit is found offline by
#: every reader.
HF_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"


def to_signed_integers(X: pd.DataFrame) -> pd.DataFrame:
    """``X`` with its ``uint16`` / ``uint32`` / ``uint64`` columns cast to ``int64`` (``float64`` above its range).

    The library keeps the unsigned dtype for the category values of such columns when it infers them as
    categorical, and torch pickles those tensors with a storage its own unpickler cannot read back
    (``'UntypedStorage' has no attribute 'dtype'``), so the fitted child fails to load at refit:
    home_credit_default_stability_1m has 20 ``uint32`` columns, 17 of them inferred as categorical. The
    values and the inferred semantic types are unchanged.
    """
    casts = {}
    for column, dtype in X.dtypes.items():
        if dtype.kind == "u" and dtype.itemsize > 1:
            fits = dtype.itemsize < 8 or X[column].max() <= np.iinfo(np.int64).max
            casts[column] = "int64" if fits else "float64"
    return X.astype(casts) if casts else X


#: The weight of a cell of a context that every member shares, against one drawn per member. The library's
#: preprocessing peaks at about 27 bytes per member cell for drawn contexts (the stacked float32 copy, the float64
#: chain and the gathered options of its ``Choice`` stage) and at about 20 for a shared one, whose input is an
#: expanded view.
_SHARED_CELL_WEIGHT = 0.75
#: The fallback steps that cap the context, the least reduction first (``KumoTabularModel.fallbacks``).
_CAP_STEPS: tuple[dict, ...] = (
    {"max_context_cells": 3.3e9, "max_cache_bytes": 64e9},
    {"max_context_cells": 1.6e9, "max_cache_bytes": 32e9},
)
#: The fallback step that fits without a KV cache, the model fitted on all rows included: no row is dropped and the
#: predictions match the cached ones up to rounding, but the prediction encodes the whole context again.
_UNCACHED_STEP: dict = {"cache_context": False, "ag.refit_hyperparameters": {"cache_context": False}}
#: The classes of the library's classification head; above them ``ECOC`` runs code tasks.
_ECOC_MAX_CLASSES = 10
_FLOAT16_BYTES = 2
#: The fewest context rows per member the cell cap leaves.
_MIN_CONTEXT_ROWS = 1024
#: A categorical column with more levels than this gets a count column in the library's recipe
#: (``AddCategoryCounts(min_cardinality=50)``).
_COUNT_COLUMN_LEVELS = 50


def context_columns(X: pd.DataFrame, stypes: dict) -> int:
    """The columns of a context as the library's recipe preprocesses them: the features and the count columns."""
    import sdm

    counted = sum(
        1
        for column, stype in stypes.items()
        if stype == sdm.Stype.categorical and X[column].nunique(dropna=True) > _COUNT_COLUMN_LEVELS
    )
    return X.shape[1] + counted


def ecoc_tasks(num_classes: int | None) -> int:
    """The code tasks the library's ``ECOC`` runs a context as: one up to its 10 classes, as ``sdm.models.ECOC``."""
    if not num_classes or num_classes <= _ECOC_MAX_CLASSES:
        return 1
    return max(
        math.ceil(num_classes / (_ECOC_MAX_CLASSES - 1)), 4 * math.ceil(math.log(num_classes, _ECOC_MAX_CLASSES))
    )


def cache_bytes_of(network, n_columns: int) -> tuple[int, int]:
    """The bytes of the fitted KV cache per context row and per member, for one code task in float16.

    Per row, each layer of the in-context block keeps a key and a value of its ``kv_heads`` heads. Per member, the
    column blocks keep their inducing points per column (the library's recipe counts at most 500 columns). Both
    match the caches fits keep on the CPU in float32 (2,000 rows and 76 columns, 10 and 11 classes, each size) at
    twice these float16 bytes.
    """
    icl = network.icl_block
    attn = icl.layers[0].attn
    heads = icl.kv_heads or attn.num_key_value_heads
    per_row = _FLOAT16_BYTES * 2 * heads * attn.head_dim * len(icl.layers)
    row = network.row_embedding
    inducing = sum(block.inducing_points.size(0) for block in row.col_blocks)
    per_member = _FLOAT16_BYTES * min(2 * n_columns, 500) * inducing * row.channels
    return per_row, per_member


def cache_bytes(
    n_rows: int, num_estimators: int, max_context_size: int | None, tasks: int, per_row: int, per_member: int
) -> float:
    """The bytes of the KV cache a cached fit keeps in host memory: members x code tasks x (rows x row bytes + member)."""
    rows = n_rows if max_context_size is None else min(n_rows, max_context_size)
    return num_estimators * tasks * (rows * per_row + per_member)


def context_cells(n_rows: int, n_columns: int, num_estimators: int, max_context_size: int | None) -> float:
    """The cells of the members' contexts the cap counts: members x rows x columns, a shared context at 0.75."""
    rows = n_rows if max_context_size is None else min(n_rows, max_context_size)
    weight = _SHARED_CELL_WEIGHT if rows == n_rows else 1.0
    return num_estimators * rows * n_columns * weight


def context_rows_within(
    n_rows: int,
    n_columns: int,
    num_estimators: int,
    max_context_size: int | None,
    max_context_cells: float | None,
    max_cache_bytes: float | None = None,
    cache: tuple[int, int, int] = (1, 0, 0),
) -> int | None:
    """The ``max_context_size`` a fit runs with: the stated one, lowered where the contexts exceed a cap.

    ``n_columns`` counts the columns as :func:`context_columns` does. Above ``max_context_cells``
    (:func:`context_cells`) or ``max_cache_bytes`` (:func:`cache_bytes`, with ``cache`` the code tasks, the row
    and the member bytes) each member gets its own context of fewer rows, at least ``_MIN_CONTEXT_ROWS``, drawn as
    above ``max_context_size`` (:func:`context_subsample_index`), so the members together still read every row.
    """
    rows = n_rows if max_context_size is None else min(n_rows, max_context_size)
    caps = []
    if max_context_cells is not None and context_cells(n_rows, n_columns, num_estimators, max_context_size) > (
        max_context_cells
    ):
        caps.append(int(max_context_cells // (num_estimators * max(n_columns, 1))))
    tasks, per_row, per_member = cache
    if max_cache_bytes is not None and cache_bytes(n_rows, num_estimators, max_context_size, *cache) > max_cache_bytes:
        caps.append(int((max_cache_bytes / (num_estimators * tasks) - per_member) // max(per_row, 1)))
    if not caps:
        return max_context_size
    return max(_MIN_CONTEXT_ROWS, min(*caps, rows - 1))


def context_subsample_index(n_rows: int, num_estimators: int, max_context_size: int | None, seed: int | None):
    """Row indices of each ensemble member's context, shape ``[num_estimators, max_context_size]``.

    ``None`` when the context fits within ``max_context_size``. Otherwise NVIDIA's adapter rule: the members
    take consecutive slices of concatenated random permutations, so every row is used about equally often
    (a member whose slice spans two permutations can draw a row twice).
    """
    import torch

    if max_context_size is None or n_rows <= max_context_size:
        return None
    generator = torch.Generator().manual_seed(seed) if isinstance(seed, int) else None
    num_repeats = -(-num_estimators * max_context_size // n_rows)
    perm = torch.cat([torch.randperm(n_rows, generator=generator) for _ in range(num_repeats)])
    return perm[: num_estimators * max_context_size].view(num_estimators, max_context_size)


def stack_member_contexts(x_context, y_context, context_index):
    """One context per ensemble member along a leading axis, which the library reads as the ensemble."""
    index = context_index.flatten()
    return x_context[index].unflatten(0, context_index.shape), y_context[index].unflatten(0, context_index.shape)


class KumoTabularModel(AbstractTorchModel):
    """Kumo Tabular: NVIDIA's pretrained in-context-learning tabular foundation model (large checkpoint).

    An interleaved row/column encoder (induced set attention across rows per feature group, then
    attention across a row's feature groups and readout tokens) turns cells into row embeddings, and a
    dataset-wise in-context-learning transformer predicts the query rows from the labeled context rows.
    Classification uses a 10-class head (error-correcting output codes above that); regression predicts
    999 quantiles, read out here as their mean. Classification and regression are separate checkpoints,
    released in three sizes; the medium and small subclasses below run the smaller ones.

    Paper: NVIDIA Kumo Tabular Sets a New Accuracy-Efficiency Frontier for Tabular Prediction
        (https://huggingface.co/blog/nvidia/kumo-tabular)
    Authors: Qu et al. (NVIDIA)
    Codebase: https://github.com/NVIDIA/structured-data-models (weights: https://huggingface.co/nvidia/Kumo-Tabular)
    License: code under Apache-2.0, weights under OpenMDW 1.1.

    ``fit`` fits the preprocessing recipe and records the context KV cache. ``predict`` reuses both in
    query-row batches, under float16 autocast on CUDA. The recipe computes numerical statistics in
    float64. ``estimator_batch_size`` and ``ag.max_batch_size`` default to conservative memory-based
    estimates; positive integer overrides fix either size. These estimates are not an OOM guarantee:
    fitting stores the ensemble's KV cache in host memory. Above ``max_context_size`` training rows
    (default 200,000), each member uses its own random context subsample. ``max_context_cells`` lowers
    ``max_context_size`` where the members' contexts hold more cells (:func:`context_cells`): the library
    preprocesses all members' contexts at once in float64 before ``estimator_batch_size`` batches them, which
    peaks at about 27 bytes per cell for contexts drawn per member and about 20 for a shared one, and smaller
    query passes do not reduce it. ``max_cache_bytes`` lowers it where the KV cache a cached fit keeps in host
    memory would hold more bytes (:func:`cache_bytes`): every member keeps the keys and values of its context rows
    in every layer, once per code task, and above 10 classes ``ECOC`` runs 8 or more code tasks, so on
    force_2020 (11 classes, 200k rows per member) the cache needs 165 to 330 GB. A fit runs without these caps; they
    are the method's fallback for an attempt after one that ran out of memory or time (``fallbacks``). Prediction retries CUDA
    out-of-memory errors with smaller query passes; the allocator uses expandable segments.

    With ``cache_context=False``, ``fit`` keeps only the context rows and every predict call runs the
    library's stateless forward over context and query, so no KV cache is held in host memory; the
    predictions match the cached path up to floating-point rounding. TabArena's config fits the bagged fold
    models this way, since each predicts its out-of-fold rows once and is then dropped (``refit_folds``), and
    turns the cache back on for the refit model through ``ag.refit_hyperparameters``.
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": HF_REPO_ID,
            "commit": HF_REVISION,
            "files": ("config.json", "large/classifier.pt", "large/regressor.pt"),
        },
    )
    ag_key = "TA-KUMO-TABULAR"
    ag_name = "TA-Kumo-Tabular"
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types: ClassVar[list[str]] = [BINARY, MULTICLASS, REGRESSION]
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    minimum_num_gpus = 1
    #: One seed for every fold model of a bag and for its refit: the seed decides the context
    #: subsample and the estimators' draws, so fold models with seeds of their own would not be the
    #: refit that predicts, and the validation predictions would be misleading for it. A default: a
    #: config that sets ``vary_seed_across_folds`` (as the benchmark bundles' seed policy does) wins.
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    warmup_modules: ClassVar[tuple[str, ...]] = ("sdm", "sdm.models.kumo.tabular")
    #: The library loads inside its constructor, so the loading half is replicated in
    #: ``_estimators.load_network`` (a developer fix, see that module); one build per task, size and
    #: device per process.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="tabarena.models.kumo_tabular._estimators:load_network", key=("task", "size")
    )
    #: The three sizes are registered separately; each owns its ``share_weights`` class setting.
    class_settings_per_subclass = True
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"num_estimators": 1}
    #: The KV cache stays on the CPU and is streamed to the GPU per batch; AutoGluon pins it on load.
    pin_tensors_on_load: ClassVar[bool] = True

    #: The checkpoint size this class runs.
    size: ClassVar[str] = "large"
    #: The library's default for the large model; NVIDIA's adapter uses 8 for the smaller two.
    default_num_estimators: ClassVar[int] = 16
    default_max_context_size: ClassVar[int] = 200_000
    #: No cap: a first attempt fits as the library does on all rows.
    default_max_context_cells: ClassVar[float | None] = None
    #: The configs of the attempts after one that ran out of memory or time, the least reduction first. The caps were
    #: calibrated on the outcomes of the 96 GB RTX PRO 6000: the largest context that passed held 3.18e9 cells (large
    #: model, 16 members x 200k x 995, maps_router_eta_1m), a shared one of 3.83e9 cells (2.87e9 counted) passed
    #: (gse40279_methylation_age), and the smallest that ran out of memory held 3.80e9 cells (medium model, 8 x 200k
    #: x 2,377, numerai_v5_2_1m). The first step keeps every context that fitted and cuts every one that did not;
    #: the second halves it, for the device memory the cells do not count (the query and its preprocessing, the
    #: fitted contexts, the weights and the forward pass). The cache caps bound the host memory of the KV cache
    #: (:func:`cache_bytes`) on the 128 GB machines of the large tier; the largest caches native fits kept were
    #: about 51 GB (large model, micro_mass, 20 classes) and 46 GB (maps_router_eta_1m), and force_2020 (11 classes) ran out of the host's memory at
    #: 165 GB (medium) to 330 GB (large) counted, at every step of the cell cap. The medium and small models first
    #: try a fit without the cache (``_UNCACHED_STEP``); the large one does not, since its prediction without the
    #: cache ran out of the 4 h predict limit on force_2020 (each query pass encodes the context of 8 code tasks).
    fallbacks: ClassVar[tuple[dict, ...]] = _CAP_STEPS

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs):
        """Fit preprocessing and cache the context, or keep only the context rows (``cache_context=False``).

        An in-context-learning model without a training loop, so ``X_val`` / ``y_val`` and
        ``time_limit`` are unused, like in the other foundation-model wrappers.
        """
        import sdm
        import torch

        from tabarena.models.kumo_tabular import _estimators
        from tabarena.models.warmup import configure_cuda_allocator

        configure_cuda_allocator(pinned_cache=True)
        task = "regression" if self.problem_type == REGRESSION else "classification"
        network = _estimators.load_network(task=task, size=self.size, device=self._resolve_fit_device(num_gpus))
        device = next(network.parameters()).device
        self.model = _estimators.FittedNetwork(task=task, size=self.size, network=network)

        X = self.preprocess(X, y=y)
        # AutoGluon hands binary columns over as integers; the library then treats them as categorical.
        self._stypes = sdm.infer_stypes(X, _low_cardinality="infer")
        x_context = sdm.TableTensor.from_pandas(df=X, stypes=self._stypes)
        target_stype = "numerical" if task == "regression" else "categorical"
        y_context = sdm.TableTensor.from_pandas(df=y.rename(_TARGET).to_frame(), stypes={_TARGET: target_stype})
        # Include target classes absent from this fold in batch estimates.
        self._y_metadata = y_context[:0].cpu()
        if task == "classification":
            self._y_metadata = sdm.TableTensor(
                columns=y_context.columns,
                categorical=sdm.CategoricalTensor(
                    code=self._y_metadata.categorical.code,
                    categories=(torch.arange(self.num_classes),),
                ),
            )
        params = self._get_model_params()
        n_columns = context_columns(X, self._stypes)
        tasks = ecoc_tasks(None if task == "regression" else self.num_classes)
        cache = (tasks, *cache_bytes_of(network, n_columns))
        self._max_context_size = context_rows_within(
            n_rows=len(X),
            n_columns=n_columns,
            num_estimators=params["num_estimators"],
            max_context_size=params["max_context_size"],
            max_context_cells=params["max_context_cells"],
            max_cache_bytes=params["max_cache_bytes"],
            cache=cache,
        )
        if self._max_context_size != params["max_context_size"]:
            counted = cache_bytes(len(X), params["num_estimators"], params["max_context_size"], *cache)
            logger.log(
                20,
                f"\tKumo-Tabular: {params['num_estimators']} contexts of {len(X)} x {n_columns} ({tasks} code tasks, "
                f"{counted / 1e9:.1f} GB of cache) exceed {params['max_context_cells']} cells or "
                f"{params['max_cache_bytes']} bytes; each member reads {self._max_context_size} rows.",
            )
        context_index = context_subsample_index(
            n_rows=len(X),
            num_estimators=params["num_estimators"],
            max_context_size=self._max_context_size,
            seed=self.random_seed,
        )
        num_estimators = params["num_estimators"]
        self._context_subsampled = context_index is not None
        self._num_cpus = num_cpus
        estimator = self.model.estimator()
        if not params["cache_context"]:
            # Indices rather than the stacked subsamples, so the context is held once.
            self.model.context = (x_context, y_context, context_index)
            member_context = x_context if context_index is None else x_context[: context_index.size(1)]
            self._estimator_batch_size = self._resolve_estimator_batch_size(estimator, member_context, device)
            return
        if self._context_subsampled:
            x_context, y_context = stack_member_contexts(x_context, y_context, context_index)
            num_estimators = None
        x_context = x_context.to(device)
        y_context = y_context.to(device)
        batch_size = self._resolve_estimator_batch_size(estimator, x_context, device)
        self._estimator_batch_size = batch_size
        generator = torch.Generator(device).manual_seed(self.random_seed) if isinstance(self.random_seed, int) else None
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(num_cpus)
            with (
                torch.inference_mode(),
                torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
            ):
                estimator.fit(
                    x=x_context,
                    y=y_context,
                    num_estimators=num_estimators,
                    estimator_batch_size=batch_size,
                    generator=generator,
                )
            # Multi-member fits already offload to pinned CPU memory; also offload singleton fits.
            self.model.cache = estimator._cache.cpu()
            # Query batch estimation only needs feature and target metadata.
            self._x_metadata = sdm.TableTensor.from_tensor(torch.empty(0, x_context.size(-1), device="cpu"))
        finally:
            torch.set_num_threads(previous_threads)

    def _resolve_estimator_batch_size(self, estimator, x_context, device) -> int:
        """``estimator_batch_size``, else SDM's memory-based estimate on CUDA and one member at a time on the CPU.

        The estimate reads only the shape of one member's context, ``x_context.shape[-2:]``.
        """
        from sdm.models.kumo.tabular import estimate_fit_batch_size

        from tabarena.models.kumo_tabular import _estimators

        params = self._get_model_params()
        if params["estimator_batch_size"] is not None:
            return params["estimator_batch_size"]
        if device.type != "cuda":
            return 1
        return estimate_fit_batch_size(
            model=estimator,
            x=x_context,
            y=self._y_metadata,
            num_estimators=params["num_estimators"],
            memory_budget=_estimators.available_memory(device),
        )

    def _get_max_batch_size(self) -> int | None:
        import torch
        from sdm._memory import chunk_memory_limit
        from sdm.models.kumo.tabular import estimate_predict_batch_size

        from tabarena.models.kumo_tabular import _estimators

        batch_size = super()._get_max_batch_size()
        device = torch.device(self.get_device())
        # Without the cache every call encodes the context again, so the query goes in one call.
        if batch_size is not None or device.type != "cuda" or not self._get_model_params()["cache_context"]:
            return batch_size
        estimator = self.model.estimator()
        params = self._get_model_params()
        cache = self.model.cache
        # SDM overlaps transfer of the next estimator batch with execution of the current one.
        staging_bytes = 2 * max(cache[i].size() for i in range(cache["num_batches"]))
        budget = min(chunk_memory_limit(device), max(0, _estimators.available_memory(device) - staging_bytes) // 2)
        return estimate_predict_batch_size(
            model=estimator,
            x=self._x_metadata,
            y=self._y_metadata,
            num_estimators=params["num_estimators"],
            estimator_batch_size=self._estimator_batch_size,
            memory_budget=2 * budget,
        )

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        import sdm
        import torch

        device = torch.device(self.get_device())
        X = self.preprocess(X, **kwargs)
        query = sdm.TableTensor.from_pandas(df=X, stypes=self._stypes, device=device)
        labels, values = self._predict_values(query, device=device)
        if self.problem_type == REGRESSION:
            return values[:, 0]
        predictions = np.zeros((len(X), self.num_classes), dtype=np.float32)
        predictions[:, [int(label) for label in labels]] = values
        return self._convert_proba_to_unified_form(predictions)

    def _predict_values(self, x_query, device) -> tuple[list, np.ndarray]:
        """The output columns and values for ``x_query``, in one pass or, after a CUDA out-of-memory error, two.

        Each query row is predicted from the context alone, so splitting the query rows changes the
        predictions only by floating-point rounding.
        """
        import torch

        try:
            return self._forward(x_query, device=device)
        except torch.OutOfMemoryError:
            if len(x_query) <= _MIN_QUERY_PASS_ROWS:
                raise
        # Outside the except block, so the failed pass's tensors are released before the retry.
        torch.cuda.empty_cache()
        half = len(x_query) // 2
        labels, first = self._predict_values(x_query[:half], device=device)
        _, second = self._predict_values(x_query[half:], device=device)
        return labels, np.concatenate([first, second])

    def _forward(self, x_query, device) -> tuple[list, np.ndarray]:
        import sdm
        import torch

        params = self._get_model_params()
        if self._context_subsampled:
            x_query = x_query.expand(params["num_estimators"], *x_query.size())
        # Built outside inference mode, where ``unflatten`` reaches ``TableTensor`` undecomposed and fails.
        uncached = None if params["cache_context"] else self._uncached_context(device)
        estimator = self.model.estimator()
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self._num_cpus)
            with (
                torch.inference_mode(),
                torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
            ):
                out = estimator.predict(x_query) if uncached is None else estimator(x_query=x_query, **uncached)
                if self.problem_type == REGRESSION:
                    values = out.numerical.float().mean(dim=-1, keepdim=True)
                    return [_TARGET], values.cpu().numpy()
                return list(out.columns[sdm.Stype.numerical]), out.numerical.float().cpu().numpy()
        finally:
            torch.set_num_threads(previous_threads)

    def _uncached_context(self, device) -> dict:
        """Keyword arguments of the library's stateless forward, which encodes the context with the fit's seed per call."""
        import torch

        x_context, y_context, context_index = self.model.context
        num_estimators = self._get_model_params()["num_estimators"]
        if context_index is not None:
            x_context, y_context = stack_member_contexts(x_context, y_context, context_index)
            num_estimators = None
        generator = torch.Generator(device).manual_seed(self.random_seed) if isinstance(self.random_seed, int) else None
        return {
            "x_context": x_context.to(device),
            "y_context": y_context.to(device),
            "num_estimators": num_estimators,
            "estimator_batch_size": self._estimator_batch_size,
            "generator": generator,
        }

    def _preprocess(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return to_signed_integers(super()._preprocess(X, **kwargs))

    def _set_default_params(self):
        self._set_default_param_value("num_estimators", self.default_num_estimators)
        self._set_default_param_value("estimator_batch_size", None)
        self._set_default_param_value("max_context_size", self.default_max_context_size)
        self._set_default_param_value("max_context_cells", self.default_max_context_cells)
        self._set_default_param_value("max_cache_bytes", None)
        self._set_default_param_value("cache_context", True)

    def get_device(self) -> str:
        param = next(self.model.network.parameters(), None)
        return str(param.device) if param is not None else "cpu"

    def _set_device(self, device: str):
        self.model.network.to(device)

    def set_device(self, device: str):
        # AutoGluon's shared-weight device walker would also move the offloaded KV cache (or the raw context) onto the GPU.
        cache, context = self.model.cache, self.model.context
        self.model.cache = self.model.context = None
        try:
            super().set_device(device)
        finally:
            self.model.cache, self.model.context = cache, context
        self.model.move_processors(device)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def warmup(cls, *, num_gpus: float | None = None, **kwargs) -> None:
        """Configure the CUDA allocator before the CUDA context exists, then create that context.

        The allocator reads ``PYTORCH_CUDA_ALLOC_CONF`` when it first runs, so this runs before the
        generic torch layer of ``warmup_model_cls`` and calls :func:`warmup_torch` itself (idempotent).
        """
        from tabarena.models.warmup import configure_cuda_allocator, warmup_torch

        configure_cuda_allocator(pinned_cache=True)
        warmup_torch(cuda=None if num_gpus is None else num_gpus > 0)

    @classmethod
    def prefetch_weights(cls) -> list:
        """Download this size's classification and regression checkpoints; return their cache paths."""
        from tabarena.models.kumo_tabular._estimators import download_checkpoint

        return [download_checkpoint(task, cls.size) for task in ("classification", "regression")]


class KumoTabularMediumModel(KumoTabularModel):
    """Kumo Tabular with the medium checkpoint and 8 estimators."""

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": HF_REPO_ID,
            "commit": HF_REVISION,
            "files": ("config.json", "medium/classifier.pt", "medium/regressor.pt"),
        },
    )
    ag_key = "TA-KUMO-TABULAR-MEDIUM"
    ag_name = "TA-Kumo-Tabular-Medium"
    size = "medium"
    default_num_estimators = 8
    #: A fit without the KV cache first: it passed force_2020 (11 classes) on a 96 GB card, where the cache
    #: needs about 165 GB of host memory.
    fallbacks: ClassVar[tuple[dict, ...]] = (_UNCACHED_STEP, *_CAP_STEPS)


class KumoTabularSmallModel(KumoTabularModel):
    """Kumo Tabular with the small checkpoint and 8 estimators."""

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": HF_REPO_ID,
            "commit": HF_REVISION,
            "files": ("config.json", "small/classifier.pt", "small/regressor.pt"),
        },
    )
    ag_key = "TA-KUMO-TABULAR-SMALL"
    ag_name = "TA-Kumo-Tabular-Small"
    size = "small"
    default_num_estimators = 8
    #: A fit without the KV cache first: it passed force_2020 (11 classes) on a 96 GB card, where the cache
    #: needs about 315 GB of host memory.
    fallbacks: ClassVar[tuple[dict, ...]] = (_UNCACHED_STEP, *_CAP_STEPS)
