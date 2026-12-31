from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import numbers
import os
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import pandas as pd

logger = logging.getLogger(__name__)

#: The Hub repository of the TabVD-Small-v1.0 weights.
HF_REPO_ID = "vdrivelab/tabvd-small-v1.0"
#: The commit of that repository the benchmark reads, so a push never changes the benchmarked weights: the end
#: of the third and last training stage (the file has the sha256 4a6e24f633e4...). The hyperparameter
#: ``model_path`` or ``TABVD_WEIGHTS`` names a local weights file instead.
HF_REVISION = "15cad944d76acf39f305dd9d91d4468558e14ef4"
#: The weights file of TabVD-Small-v1.0 in the repository.
HF_FILENAME = "tabvd-small-v1.0.safetensors"
#: Names a local weights file for a fit without the ``model_path`` hyperparameter (development and offline runs).
WEIGHTS_ENV = "TABVD_WEIGHTS"
#: Smallest number of query rows per forward pass the out-of-memory fallback goes down to.
_MIN_QUERY_CHUNK = 128
#: Smallest number of query rows per forward pass that ``query_chunk="auto"`` picks.
_AUTO_QUERY_CHUNK_FLOOR = 2048
#: The library's two values of ``fit_mode``: with and without the kept context cache.
_FIT_WITH_CACHE, _FIT_WITHOUT_CACHE = "fit_with_cache", "fit_preprocessors"
#: The largest context cache a fit keeps, by the library's estimate. The cache rests in host memory and is saved
#: with the model, so it has to fit a worker's disk (128 GB on the SkyPilot pool) and stay below the memory guard
#: of the untimed load (40% of the host's memory). A fixed size, so the same tables are cached on every machine.
_MAX_CACHE_BYTES = 32 * 2**30


def resolve_query_chunk(query_chunk: int | str, context_rows: int) -> int:
    """The query rows of one forward pass: ``query_chunk``, or for ``"auto"`` as many as the context has rows.

    With as many query rows as context rows, a pass holds at most about twice the memory the context alone
    needs, and a prediction takes few passes.
    """
    if query_chunk == "auto":
        return max(_AUTO_QUERY_CHUNK_FLOOR, int(context_rows))
    return int(query_chunk)


def local_weights(model_path: str | None = None) -> str | None:
    """The local weights file that replaces the pinned one: ``model_path``, else ``TABVD_WEIGHTS``, else None.

    A file named by ``TABVD_WEIGHTS`` replaces the pinned one for every fit of the process, so its use is
    logged; :func:`weights_record` stores the hash of the file a fit read.
    """
    if model_path:
        return str(model_path)
    path = os.environ.get(WEIGHTS_ENV)
    if path:
        logger.warning(
            "%s is set: the TabVD weights are read from %s, not from the pinned revision %s of %s.",
            WEIGHTS_ENV,
            path,
            HF_REVISION[:8],
            HF_REPO_ID,
        )
        return str(path)
    return None


def weights_path(model_path: str | None = None) -> str:
    """The weights file of a fit on this machine: a local file (:func:`local_weights`), else the pinned Hub file."""
    local = local_weights(model_path)
    if local is not None:
        return local
    from tabarena.models.prefetch import resolve_hf_file

    return resolve_hf_file(HF_REPO_ID, HF_FILENAME, revision=HF_REVISION)


def load_network(task: str, device: str = "cpu", model_path: str | None = None):
    """The network of ``task`` on ``device``, built by the library from the weights file of a fit.

    The loader the class declares in ``shared_weights``. Its inputs are recorded with every result and in
    the pickle of a fitted model, so they name the checkpoint without a path of the machine that fitted:
    ``model_path`` is None for the pinned Hub file, which every machine resolves in its own cache, and a path
    only for a local file a fit was given (:func:`local_weights`).
    """
    import tabvd

    return tabvd.load_network(path=weights_path(model_path), task=task, device=device)


@functools.lru_cache(maxsize=8)
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    """SHA-256 of a weights file, computed once per file state and process (the file does not depend on the task)."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def context_cap(max_context: int | str | None, rows: int, columns: int) -> int | str | None:
    """``max_context`` for a table of ``rows`` rows and ``columns`` columns, brought under the library's limits.

    The library takes a context of at most 1,000,000 rows and 10,000,000 cells (rows times columns) and
    refuses a larger one. Above the limits, ``None`` (every row) and a larger integer become the most rows
    the limits allow, ``tabvd.estimator.context_limit``: the same context on every machine. ``"auto"`` is
    left to the library, which applies the limits and then lowers the rows to the device's free memory.
    """
    if isinstance(max_context, str):
        return max_context
    from tabvd.estimator import context_limit

    limit = context_limit(columns)
    wanted = rows if max_context is None else min(rows, int(max_context))
    return limit if 1 <= limit < wanted else max_context


def device_memory(device: str) -> int | None:
    """The total memory of a CUDA device in bytes, None for any other device."""
    import torch

    device = torch.device(device)
    if device.type != "cuda":
        return None
    return int(torch.cuda.get_device_properties(device).total_memory)


def moved(value, device: str):
    """``value`` with every tensor in it on ``device``: a tensor, a dataclass, a list or a tuple of them.

    The library's context cache is a dataclass of tensors and of lists of tensor tuples without a ``to``
    of its own. Anything else is returned as it is.
    """
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: moved(getattr(value, f.name), device) for f in dataclasses.fields(value)}
        return dataclasses.replace(value, **fields)
    if isinstance(value, (list, tuple)):
        return type(value)(moved(v, device) for v in value)
    return value


def cached_query_chunk(device: str, *, rows: int, columns: int, wanted: int, **settings) -> int | None:
    """The query rows per pass of a fit that keeps the context cache on ``device``, None when the cache does not fit.

    By the library's estimate (``tabvd.memory``): the cache is kept when it is at most ``_MAX_CACHE_BYTES``
    and the fitted tables, the caches of all members and a pass of the smallest automatic chunk are within
    the share of the device's total memory the library plans with (``BUDGET``). A pass then takes as many of
    the ``wanted`` query rows as fit next to the caches. The total and not the free memory, so the answer is
    the same for every fit on one kind of card. Off CUDA only the size limit applies.
    """
    from tabvd import memory

    if memory.cache_bytes(rows, columns, settings["members"], settings["amp"]) > _MAX_CACHE_BYTES:
        return None
    total = device_memory(device)
    if total is None:
        return wanted
    budget = int(memory.BUDGET * total)
    floor = min(wanted, _AUTO_QUERY_CHUNK_FLOOR)
    if memory.needed_bytes(rows, floor, columns, cached=True, **settings) > budget:
        return None
    kept = memory.cache_bytes(rows, columns, settings["members"], settings["amp"]) + memory.stored_bytes(
        rows, columns, settings["members"], settings["recipe"]
    )
    return memory.largest_chunk(rows, columns, wanted, budget - kept, cached=True, **settings)


def weights_record(path: str, *, pinned: bool = False) -> dict:
    """What identifies the checkpoint and the code of a fit: the file's hash, the name and precision in its
    header, and the version of the library; for the ``pinned`` Hub file also its repository and commit.
    """
    import tabvd

    config = tabvd.load_config(path)
    stat = os.stat(path)
    # The imported module's own version: an installed distribution of another version can sit behind a
    # copy of the package on the path.
    versions = {"tabvd": getattr(tabvd, "__version__", None)}
    record = {
        # The cache stores the pinned file under its hash, so its name comes from the pin.
        "file": HF_FILENAME if pinned else os.path.basename(path),
        "sha256": _file_sha256(str(path), stat.st_size, stat.st_mtime_ns),
        "name": config.get("name"),
        "precision": config.get("precision"),
        "versions": versions,
    }
    if pinned:
        record["repo"], record["revision"] = HF_REPO_ID, HF_REVISION
    return record


@contextlib.contextmanager
def _torch_threads(num_cpus: int) -> Iterator[None]:
    """Run with ``num_cpus`` torch threads and restore the process-wide count on exit."""
    import torch

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(max(1, int(num_cpus)))
        yield
    finally:
        torch.set_num_threads(previous)


class TabVDSmallV1p0Model(AbstractTorchModel):
    """TabVD-Small-v1.0: a pretrained in-context-learning tabular foundation model, one checkpoint for both tasks.

    A 36.7 M parameter network pretrained on synthetic tables only. A row embedding turns every row into a few
    tokens from its cell values, the labels of the context rows and neighbour statistics (for each cell, how the
    labels of the context rows with a similar value in its column differ from the mean label of the context). An
    in-context learning block of 16 transformer layers then lets every row attend to the labeled context rows.
    One attention read-out serves both tasks: the attention of a query row over the context rows is summed per
    class for classification (up to 32 classes per pass), and for regression per bin of the context targets
    (100 bins), a distribution returned here as its mean.

    The pinned revision is the end of the third and last training stage, trained on tables of up to 60,000
    rows and 100 columns.

    Paper: none yet; a technical report is in preparation
    Authors: Kien Tran, Linh Le, Phong Vo, An Pham, Loi Nguyen, An Nguyen, Duc Nguyen (VDrive Lab)
    Codebase: https://github.com/VDriveLab/tabvd (the ``tabvd`` package; weights:
        https://huggingface.co/vdrivelab/tabvd-small-v1.0)
    License: Apache-2.0 (code); TabVD Non-Commercial Model Weights License (weights)

    ``fit`` keeps the context rows and fits the preprocessing of an ensemble of ``num_estimators`` members
    on them. With the default ``recipe="tabvd"``, the package's own recipe, the first member sees the
    table as it is, with far outliers of a numerical column clipped, and every other member sees its own
    feature transforms, column order and class coding (in regression, every second member the negated
    targets). ``recipe="sdm"`` is the package's implementation
    of the default inference recipe of ``structured-data-models`` (that of Kumo Tabular), in which every
    member is such a processed view. ``predict`` runs every member over the query rows in chunks of
    ``query_chunk`` rows (``"auto"``: as many as the context has rows, at least 2,048) and combines them
    (the mean of the class logits; a trimmed mean of the sorted quantiles). ``recipe=None`` is a single
    forward pass without that preprocessing. Every statistic and every attention path that crosses rows
    uses the context rows only, so a query row's prediction does not depend on the other query rows or on
    the chunk it is in, up to floating-point rounding; a CUDA out-of-memory error is therefore retried with
    smaller chunks. That rounding is none in float32 on the tables the authors compared and larger under
    bfloat16, where a few rows in a thousand had a class probability that moved by more than 0.01 (at most
    0.05) between chunk sizes (the library's ``docs/limits.md``). ``query_pad`` pads the query rows of every
    forward pass with copies of the last row to a multiple of 256 rows, so calls whose row counts round up
    to the same multiple run the same shapes: without it, kernels and thread splits of other shapes change
    the last bits of the predictions.

    The network runs under bfloat16 autocast on CUDA, the precision its weights file names (``amp="auto"``
    reads it there), and in float32 on the CPU. ``max_context`` caps the context rows
    (each member then draws its own subsample); the default uses every training row. The library takes a
    context of at most 1,000,000 rows and 10,000,000 cells (rows times columns): a larger table gets the
    most rows those limits allow as its context (:func:`context_cap`), the same on every machine. No
    TabArena-v0.1 task is that large (the largest has 8.6 M cells). ``max_context="auto"`` is the library's
    own rule, which also lowers the rows to the free memory of the device.
    Categorical columns go in as their category codes, flagged as categorical, and missing values stay
    missing: the network imputes and flags missing numbers itself, and the processed members give a missing
    category a code of its own. A task with more than 32 classes is skipped.

    ``fit_mode="fit_with_cache"`` turns on the library's context cache: ``fit`` also encodes the context in
    the network and keeps the result, so a prediction costs its query rows only. TabArena's config
    (``hpo.py``) fits the bagged fold models without it, since each predicts its out-of-fold rows once and is
    then dropped, and turns it on for the refit model through ``ag.refit_hyperparameters``. The cache takes
    about 33 KB per context row and member under bfloat16, twice that in float32. After a CUDA fit it rests in
    host memory, AutoGluon saves it with the fitted model in ``model_tensors.pt`` (for a fit that shares its
    network, the default), and every ``predict`` call copies it to the device for the call (``_staged_cache``),
    so the transfer is part of the measured prediction.
    A table whose cache is estimated above 32 GiB or not to fit on the device next to a prediction
    (:func:`cached_query_chunk`), or whose cache runs the device out of memory while it is built or in a
    prediction, is run without it; the predictions agree up to the floating-point differences of another
    pass shape (under bfloat16 those of another chunk size, see above). Without the cache, the class default
    ``"fit_preprocessors"``, every ``predict`` call encodes the context again, once per member and block of
    query rows (one or more chunks, at most 65,536 rows unless a single chunk is larger). The library has no
    time budget, so ``time_limit`` cannot stop a prediction that is under way; ``max_context`` is the lever
    for a table that does not finish in time.
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = ({"repo": HF_REPO_ID, "commit": HF_REVISION, "files": (HF_FILENAME,)},)
    ag_key = "TA-TABVD-SMALL-V1.0"
    ag_name = "TA-TabVD-Small-v1.0"
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types: ClassVar[list[str]] = [BINARY, MULTICLASS, REGRESSION]
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    minimum_num_gpus = 1
    #: One seed for every fold model of a bag and for its refit: the seed decides the ensemble members'
    #: draws and a capped context's subsample, so fold models with seeds of their own would not be the
    #: refit that predicts.
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    #: The read-out has 32 class outputs per pass. The library splits a task with more classes into sub-problems
    #: (output codes); the benchmark entry does not use that and skips such a task.
    _default_auxiliary_params_extra: ClassVar[dict] = {"max_classes": 32}
    warmup_modules: ClassVar[tuple[str, ...]] = ("tabvd",)
    #: :func:`load_network` builds the network of a task with the library's ``tabvd.load_network``; one build
    #: per weights file, task and device per process.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="tabarena.models.tabvd.model:load_network", key=("model_path", "task")
    )
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"num_estimators": 1}
    #: The refit model's context cache rests on the CPU, from which a prediction stages it; AutoGluon pins it on load.
    pin_tensors_on_load: ClassVar[bool] = True

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs):
        """Keep the context and fit the ensemble's preprocessing on it.

        An in-context-learning model without a training loop, so ``X_val`` / ``y_val`` and ``time_limit``
        are unused, like in the other foundation-model wrappers.
        """
        import tabvd

        from tabarena.models.warmup import configure_cuda_allocator

        configure_cuda_allocator(pinned_cache=True)
        device = self._resolve_fit_device(num_gpus)
        params = self._get_model_params()
        task = "regression" if self.problem_type == REGRESSION else "classification"
        local = local_weights(params["model_path"])
        network = load_network(task=task, device=device, model_path=local)
        # Recorded with every result (get_info), so a run names the checkpoint and the code it used.
        self._weights_record = weights_record(weights_path(local), pinned=local is None)
        amp = params["amp"]
        if amp == "auto":
            amp = self._weights_record["precision"] == "bf16"
        recipe = None if params["recipe"] in (None, "none") else params["recipe"]
        estimator_cls = tabvd.TabVDRegressor if task == "regression" else tabvd.TabVDClassifier
        X = self.preprocess(X, y=y, is_train=True)
        max_context = context_cap(params["max_context"], rows=X.shape[0], columns=X.shape[1])
        if max_context != params["max_context"]:
            logger.warning(
                "%s: %d rows of %d columns are above the context the library takes; the context is a random "
                "subsample of %d rows.",
                self.name,
                X.shape[0],
                X.shape[1],
                max_context,
            )
        # "auto" lets the library lower the context to the device's free memory: the chunk then follows all rows.
        context_rows = min(len(X), max_context) if isinstance(max_context, numbers.Integral) else len(X)
        query_chunk = resolve_query_chunk(params["query_chunk"], context_rows)
        #: The chunk of a prediction without the cache, for a model that gives its cache up later.
        self._uncached_query_chunk = query_chunk
        members = params["num_estimators"] if recipe is not None else 1
        fit_mode = params["fit_mode"]
        if fit_mode == _FIT_WITH_CACHE:
            cached_chunk = cached_query_chunk(
                device,
                rows=context_rows,
                columns=X.shape[1],
                wanted=query_chunk,
                task=task,
                recipe=recipe,
                members=members,
                amp=bool(amp) and device != "cpu",
            )
            if cached_chunk is None:
                logger.warning(
                    "%s: the context cache of %d rows and %d columns is estimated not to fit on %s; fitting "
                    "without it.",
                    self.name,
                    context_rows,
                    X.shape[1],
                    device,
                )
                fit_mode = _FIT_WITHOUT_CACHE
            else:
                query_chunk = cached_chunk
        self.model = estimator_cls(
            network,
            device=device,
            max_context=max_context,
            query_chunk=query_chunk,
            seed=int(self.random_seed) if isinstance(self.random_seed, numbers.Integral) else 0,
            amp=bool(amp),
            recipe=recipe,
            num_estimators=members if recipe is not None else None,
            fit_mode=fit_mode,
        )
        self.model.query_pad = params["query_pad"]
        self._num_cpus = num_cpus
        with _torch_threads(num_cpus):
            self._fit_estimator(X, y.to_numpy())
        if self.model.caches_ is not None and device != "cpu":
            # The cache is encoded training context: it rests in host memory, and a prediction stages it.
            self.model.caches_ = moved(self.model.caches_, "cpu")

    def _fit_estimator(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the library's estimator; a cache that runs the device out of memory is given up and the fit repeated.

        The cached and the uncached path predict the same up to floating-point rounding, so only the speed of
        a prediction depends on which one a table gets.
        """
        import torch

        try:
            self.model.fit(X, y, cat_idx=self._cat_indices)
            return
        except torch.OutOfMemoryError:
            if self.model.fit_mode != _FIT_WITH_CACHE:
                raise
        # Outside the except block, so the failed fit's tensors are released before the second fit.
        torch.cuda.empty_cache()
        logger.warning("%s: CUDA out of memory while the context cache was built; fitting without it.", self.name)
        self._drop_cache()
        self.model.fit(X, y, cat_idx=self._cat_indices)

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        X = self.preprocess(X, **kwargs)
        with _torch_threads(self._num_cpus), self._staged_cache():
            if self.problem_type == REGRESSION:
                return self._predict_rows(self.model.predict, X)
            values = self._predict_rows(self.model.predict_proba, X)
        # A fold can miss a class: the estimator scores the classes of its context only.
        predictions = np.zeros((len(X), self.num_classes), dtype=np.float32)
        predictions[:, np.asarray(self.model.classes_, dtype=np.int64)] = values
        return self._convert_proba_to_unified_form(predictions)

    def _predict_rows(self, predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> np.ndarray:
        """``predict(X)``, retried with half the query rows per forward pass after a CUDA out-of-memory error.

        Each query row is predicted from the context alone, so the chunk size changes the predictions only
        by floating-point rounding. The smaller chunk stays for the later calls on this model. A model that
        keeps the context cache and runs out of memory with the smallest chunk drops the cache and predicts
        without it, with the chunk of an uncached fit.
        """
        import torch

        while True:
            try:
                return predict(X)
            except torch.OutOfMemoryError:
                cached = self.model.fit_mode == _FIT_WITH_CACHE
                # A cache the library gave up while it built it does not fit with fewer query rows either.
                drop = cached and (self.model.caches_ is None or self.model.query_chunk <= _MIN_QUERY_CHUNK)
                if not drop and self.model.query_chunk <= _MIN_QUERY_CHUNK:
                    raise
            # Outside the except block, so the failed pass's tensors are released before the retry.
            if drop:
                self._drop_cache()
                message = "%s: CUDA out of memory in predict; the context cache is dropped (%d query rows per pass)."
            else:
                self.model.query_chunk = max(_MIN_QUERY_CHUNK, self.model.query_chunk // 2)
                message = "%s: CUDA out of memory in predict; retrying with %d query rows per forward pass."
            torch.cuda.empty_cache()
            logger.warning(message, self.name, self.model.query_chunk)

    def _drop_cache(self) -> None:
        """Give the context cache up for good: the estimator predicts without it, with the chunk of an uncached fit."""
        self.model.fit_mode, self.model.caches_ = _FIT_WITHOUT_CACHE, None
        self.model.query_chunk = getattr(self, "_uncached_query_chunk", _AUTO_QUERY_CHUNK_FLOOR)

    @contextlib.contextmanager
    def _staged_cache(self) -> Iterator[None]:
        """The context cache on the estimator's device for the predictions made inside, and back in host memory after.

        The cache of a CUDA fit rests on the CPU (see ``_fit``), so moving it to the device is part of every
        prediction, like the staging of the context in a model without a cache. A cache that does not fit on
        the device any more is given up.
        """
        import torch

        host = getattr(self.model, "caches_", None)
        device = str(self.model.device)
        if host is None or device == "cpu":
            yield
            return
        key = self.model._cache_key
        try:
            self.model.caches_ = moved(host, device)
        except torch.OutOfMemoryError:
            staged = False
        else:
            staged = True
        if not staged:
            self._drop_cache()
            torch.cuda.empty_cache()
            logger.warning("%s: the context cache does not fit on %s; predicting without it.", self.name, device)
        try:
            yield
        finally:
            # A cache the library built again inside (its key changed) replaces the host copy and stays where it is.
            if self.model.fit_mode == _FIT_WITH_CACHE and self.model._cache_key == key:
                self.model.caches_ = host

    def _preprocess(self, X: pd.DataFrame, is_train: bool = False, **kwargs) -> np.ndarray:
        """Float32 rows for the library: categorical columns as their codes, missing values as NaN."""
        X = super()._preprocess(X, **kwargs)
        X = self._label_encode_categoricals(X, is_train=is_train, preserve_missing=True)
        if is_train:
            self._cat_indices = [X.columns.get_loc(column) for column in self._label_encoder.features_in]
        return X.to_numpy(dtype=np.float32, na_value=np.nan)

    def _set_default_params(self):
        self._set_default_param_value("model_path", None)
        self._set_default_param_value("recipe", "tabvd")
        self._set_default_param_value("num_estimators", 8)
        self._set_default_param_value("max_context", None)
        self._set_default_param_value("query_chunk", "auto")
        self._set_default_param_value("query_pad", 256)
        self._set_default_param_value("amp", "auto")
        self._set_default_param_value("fit_mode", _FIT_WITHOUT_CACHE)

    def get_info(self, include_feature_metadata: bool = True) -> dict:
        info = super().get_info(include_feature_metadata=include_feature_metadata)
        info["weights"] = getattr(self, "_weights_record", None)
        # Whether this model predicts from the kept context cache: False for a table whose cache did not fit.
        cached = getattr(self.model, "fit_mode", None) == _FIT_WITH_CACHE
        info["context_cache"] = cached and getattr(self.model, "caches_", None) is not None
        return info

    def set_device(self, device: str):
        """AutoGluon's move, with the context cache left in host memory.

        The cache is taken off the estimator for the move, so neither the library's ``to`` (which clears it)
        nor AutoGluon's device walker touches it, and put back after: it stays in host memory for
        ``_staged_cache`` to place inside a prediction. A move to another kind of device gives the cache up
        for good, since it holds the dtypes of the device it was built for (bfloat16 on CUDA, float32 on the
        CPU). That includes the save of a fit that does not share its network, which AutoGluon moves to the
        CPU and back: the cache is saved with the model only for a fit that shares its network (the default).
        """
        before = str(getattr(self, "device", None)).split(":")[0]
        caches = getattr(self.model, "caches_", None)
        if caches is not None:
            self.model.caches_ = None
        try:
            super().set_device(device)
        finally:
            if caches is not None:
                if str(self.device).split(":")[0] == before:
                    self.model.caches_ = caches
                else:
                    self._drop_cache()

    def get_device(self) -> str:
        network = getattr(self.model, "model", None)
        if network is None:  # reloaded, and the shared network is not back yet
            return super().get_device()
        return str(next(network.parameters()).device)

    def _set_device(self, device: str):
        self.model.to(device)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def warmup(cls, *, num_gpus: float | None = None, **kwargs) -> None:
        """Configure the CUDA allocator before the CUDA context exists, then create that context.

        The allocator reads ``PYTORCH_CUDA_ALLOC_CONF`` when it first runs, so this runs before the generic
        torch layer of ``warmup_model_cls`` and calls :func:`warmup_torch` itself (idempotent).
        """
        from tabarena.models.warmup import configure_cuda_allocator, warmup_torch

        configure_cuda_allocator(pinned_cache=True)
        warmup_torch(cuda=None if num_gpus is None else num_gpus > 0)

    @classmethod
    def prefetch_weights(cls) -> list:
        """Download the pinned weights file (or name the local one) and return its path."""
        return [weights_path()]
