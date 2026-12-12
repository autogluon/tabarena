"""``AbstractArenaContext`` — the arena-agnostic core shared by every arena context.

An "arena context" bundles a benchmark's task metadata and method metadata and exposes the
operations that depend only on them: building a scoped ``ExperimentBatchRunner``, loading the
methods' artifacts (results, repos, hyperparameters), running HPO / portfolio simulation,
computing a leaderboard via ``compare``, subsetting results, plotting, and rendering a website
leaderboard. A context also owns the arena's official inner validation protocol
(:attr:`AbstractArenaContext.OFFICIAL_VALIDATION_PROTOCOL`): ``build_jobs`` / ``run_jobs`` stamp it
onto the experiments and refuse a bagged experiment that carries another one, unless the context was
built with ``official_validation_protocol=False``. None of that is specific to TabArena — it works for any benchmark whose
tasks/methods are described by a :class:`TaskMetadataCollection` /
:class:`MethodMetadataCollection`, and the class is directly instantiable with an explicit
``methods`` list and ``task_metadata`` collection (e.g. for a self-contained custom benchmark).

A concrete arena subclass may override two hooks to support *named presets*:

* :meth:`_resolve_task_metadata_preset` — turn a named preset (e.g. ``"tabarena"``) into a
  :class:`TaskMetadataCollection`.
* :meth:`_resolve_methods_preset` — turn a named methods preset into a ``list[MethodMetadata]``.

(the base accepts no preset names), and may override the class-level :attr:`SUBSET_PREDICATES`
and :attr:`_default_subsets` to declare arena-specific subset filters.
:class:`~tabarena.contexts.tabarena.context.TabArenaContext` is the reference arena
(TabArena v0.1 presets + the paper-specific workflow); ``BeyondArenaContext`` subclasses it.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import os
import tempfile
import warnings
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import pandas as pd

from tabarena.evaluation.leaderboard_reporter import LeaderboardReporter
from tabarena.legacy.benchmark.task.metadata.collection import TaskMetadataCollection, TaskSubset
from tabarena.legacy.benchmark.task.subset_predicate import SubsetPredicate
from tabarena.legacy.benchmark.validation_protocol import (
    ValidationProtocol,
    ValidationProtocolError,
    experiment_violations,
    format_violations,
)
from tabarena.legacy.nips2025_utils.per_dataset_tables import get_per_dataset_tables
from tabarena.models._in_memory_method_metadata import InMemoryMethodMetadata
from tabarena.models._method_metadata import MethodMetadata, infer_validation_protocol
from tabarena.models._method_metadata_collection import MethodMetadataCollection
from tabarena.models._method_simulator import MethodSimulator
from tabarena.repository import EvaluationRepository, EvaluationRepositoryCollection
from tabarena.simulation.repo_simulator import RepoSimulator
from tabarena.website.website_format import format_leaderboard, system_display_names

if TYPE_CHECKING:
    from tabarena.caching import CacheConfig
    from tabarena.legacy.benchmark.experiment import Experiment, Job
    from tabarena.legacy.benchmark.result import BaselineResult
    from tabarena.legacy.benchmark.task.metadata.schema import TabArenaTaskMetadata
    from tabarena.repository.abstract_repository import AbstractRepository

# Sentinel default for `run_jobs`/`build_and_run_jobs` `expname`, distinguishing "caller omitted
# expname" (fall back to `cache_config.results`, else error) from an explicit `expname=None`
# (always a throwaway temp dir). Keeps the original "expname is required; None means throwaway" API.
_EXPNAME_UNSET: Any = object()

#: The task-metadata fields that define a dataset's split structure (what task-specific validation acts
#: on); compared against the arena's official collection under an enforced protocol.
_SPLIT_STRUCTURE_FIELDS = (
    "stratify_on",
    "group_on",
    "time_on",
    "group_time_on",
    "group_labels",
    "split_time_horizon",
    "split_time_horizon_unit",
)


def _structure_value(value: Any) -> Any:
    """Comparable form of a split-structure field: enum members by value, NaN as None, lists as tuples."""
    value = getattr(value, "value", value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, list):
        return tuple(value)
    return value


def _default_max_workers() -> int:
    """One process per available CPU less one, so the machine keeps a core for everything else.

    Counts the CPUs this process may actually run on rather than the ones the machine has, which
    differ under an affinity mask or a container quota.
    """
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count() or 1
    return max(1, available - 1)


def _composite_points(
    output_dir: Path, suffixes: list[str], filename: str
) -> tuple[pd.DataFrame, list[tuple[str, str]]] | None:
    """Each subset's explorer points (``<output_dir>/<suffix>/<filename>``) tagged with their ``subset``, and the
    ``(key, label)`` of the subsets that wrote them, in ``suffixes``' order; ``None`` when none did.
    """
    frames = []
    for suffix in suffixes:
        path = output_dir / suffix / filename
        if path.exists():
            frames.append(pd.read_csv(path).assign(subset=suffix))
    if not frames:
        return None
    points = pd.concat(frames, ignore_index=True)
    if "shade" in points.columns:
        points["shade"] = points["shade"].astype(object).where(points["shade"].notna(), None)
    if "api" in points.columns:
        points["api"] = points["api"].fillna(False).astype(bool)
    return points, [(suffix, suffix) for suffix in suffixes if suffix in set(points["subset"])]


class AbstractArenaContext:
    """Arena-agnostic base: task/method metadata + artifact loading, simulation, comparison,
    runner, and leaderboard plumbing. Directly instantiable; subclasses add named presets.
    """

    #: Human-readable benchmark name, vended to plot titles (e.g. ``"Arena-large Pareto
    #: Frontier"``). Subclasses override (``TabArenaContext`` -> ``"TabArena"``,
    #: ``BeyondArenaContext`` -> ``"BeyondArena"``).
    benchmark_name: str = "Arena"

    #: The inner validation protocol the arena's official results were produced under (bagging folds x
    #: sets, tiny-data regime, task-specific splits, class-adaptive folds), or ``None`` when the arena
    #: declares none (a bare context asserts only a protocol passed to its constructor). Subclasses set
    #: their constant (``TabArenaContext``: :data:`~tabarena.legacy.benchmark.validation_protocol.TABARENA_V0PT1_VALIDATION_PROTOCOL`,
    #: ``BeyondArenaContext``: :data:`~tabarena.legacy.benchmark.validation_protocol.BEYONDARENA_VALIDATION_PROTOCOL`).
    OFFICIAL_VALIDATION_PROTOCOL: ClassVar[ValidationProtocol | None] = None

    #: The experiment flavours whose results count as official: bagged models (which run the protocol) and
    #: systems (which own their validation). Outer, holdout and full-predictor fits run outside the
    #: protocol by construction; they need no flag and are recorded as such.
    OFFICIAL_VALIDATION_FLAVOURS: ClassVar[frozenset[str]] = frozenset({"bagged", "system"})

    #: The experiment bundle paired with this arena, named in the error when experiments built for
    #: another arena (carrying its protocol) are run here.
    OFFICIAL_BUNDLE_HINT: ClassVar[str | None] = None

    #: Subset-filter predicates available to `compare` / `build_jobs`, keyed by
    #: name. Each :class:`SubsetPredicate` declares the grid columns it needs (validated before
    #: it runs). Subclasses override to add arena-specific filters (size buckets, split regimes,
    #: ...). Read via :attr:`subset_predicates` so subclass overrides take effect.
    SUBSET_PREDICATES: dict[str, SubsetPredicate] = {
        "all": SubsetPredicate(lambda df: pd.Series(True, index=df.index)),
        "binary": SubsetPredicate(lambda df: df["problem_type"] == "binary", ("problem_type",)),
        "multiclass": SubsetPredicate(lambda df: df["problem_type"] == "multiclass", ("problem_type",)),
        "classification": SubsetPredicate(
            lambda df: df["problem_type"].isin(["binary", "multiclass"]), ("problem_type",)
        ),
        "regression": SubsetPredicate(lambda df: df["problem_type"] == "regression", ("problem_type",)),
        # split-level filter: keeps split 0 == (fold 0, repeat 0). Evaluated on the task grid's
        # "split" column (see TaskMetadataCollection.task_grid); a results frame's "fold" is the
        # split, so this maps to fold == 0 there.
        "lite": SubsetPredicate(lambda df: df["split"] == 0, ("split",)),
    }

    #: Named shortcuts for standard subslices, each a list of subset expressions AND-ed together
    #: (the same form ``compare`` / ``build_jobs`` accept as a ``subset``: atoms are
    #: :attr:`SUBSET_PREDICATES` names, a leading ``!`` negates an atom, ``|`` is a union). Lets
    #: callers refer to a reusable slice (e.g. ``"high_dim"`` -> ``["core", "high-dim"]``) by name
    #: instead of respelling the expression list. Base context defines none; subclasses override.
    #: Read via :attr:`subset_shortcuts` so subclass overrides take effect.
    SUBSET_SHORTCUTS: dict[str, list[str]] = {}

    def __init__(
        self,
        methods: str | list[MethodMetadata],
        task_metadata: str | TaskMetadataCollection,
        *,
        extra_methods: list[MethodMetadata] | None = None,
        backend: Literal["ray", "native"] = "ray",
        fillna_method: str | None = None,
        calibration_method: str | None = None,
        only_valid_tasks: bool = False,
        subset: str | list[str] | None = None,
        cache_config: CacheConfig | None = None,
        validation_protocol: ValidationProtocol | dict | None = None,
        official_validation_protocol: bool = True,
    ):
        # Configure the caches first: `cache_config.apply()` points this (driver) process at
        # the declared OpenML / HuggingFace / TabArena locations, so resolving + materializing
        # task metadata below — and any later `build_jobs(pre_materialize=...)` / `compare()` —
        # reads and writes the right directories. `cache_config.apply_on_run` re-applies the same
        # config inside `run_jobs`, so a worker that runs this context inherits it too. Stored
        # before resolving the collection so preset hooks can honor it.
        #
        # `cache_config.scope_openml=True` keeps the ambient `openml.config` untouched: we apply
        # only the TabArena/HuggingFace caches here (the TabArena cache is needed by `compare`, and
        # is private to us), and point OpenML at `cache_config.openml` *only* for the duration of
        # each data operation (see `_cache_scope`), restoring the prior OpenML location after.
        self.cache_config = cache_config
        if cache_config is not None:
            cache_config.apply(openml=not cache_config.scope_openml)

        # The inner validation protocol this context runs experiments under, and whether it asserts it.
        # `official_validation_protocol=True` (the default) means: the arena's declared protocol (or the
        # one given to a bare context) is stamped onto every bagged experiment and a bagged experiment
        # carrying another protocol is refused. `False` lets `validation_protocol` (or per-bundle /
        # per-experiment protocols) run, recorded and marked as custom.
        self.validation_protocol, self.enforces_validation_protocol = self._resolve_validation_protocol(
            validation_protocol, official=official_validation_protocol
        )

        # A TaskMetadataCollection is the single source of truth; the legacy `task_metadata`
        # DataFrame view is derived from it on demand (see the `task_metadata` cached_property).
        self.task_metadata_collection = self._resolve_task_metadata_collection(task_metadata)
        # `subset=` scopes the whole context to one slice of the tasks (e.g. BeyondArena's "core2k"): the
        # collection is cut down here, so "all" (`subset=None` / `[]` in `compare`, the "all" label of
        # `generate_all_figs`) means that slice, and every subset expression is evaluated within it
        # (`"classification"` is the scope's classification tasks).
        self.subset = self._normalize_scope_subset(subset)
        if self.subset:
            self._scope_to_subset(self.subset)
        self.fillna_method = fillna_method
        self.calibration_method = calibration_method
        assert backend in ["ray", "native"]
        self.backend = backend
        self.engine = "ray" if self.backend == "ray" else "sequential"

        # A string selects a named preset (resolved by the concrete arena); otherwise an
        # explicit list of MethodMetadata is used as-is.
        if isinstance(methods, str):
            method_metadata_lst = self._resolve_methods_preset(methods)
        else:
            method_metadata_lst = list(methods)
        self.method_metadata_collection: MethodMetadataCollection = MethodMetadataCollection(method_metadata_lst)

        # Names of the "new" methods registered on top of the baselines via `extra_methods=`
        # (and :meth:`register`). These define the valid-task scope for `only_valid_tasks`
        # (whether their results live in memory or are loaded from disk); `methods=` baselines
        # are the comparison set, not the scope.
        self._new_method_names: set[str] = set()

        # `only_valid_tasks=True` pre-filters the context's task_metadata down to the tasks the
        # registered "new" methods actually ran, so it becomes the single source of truth for
        # what is in scope — `compare` (which scopes results to `task_metadata` by default), the
        # runner, plotting, and per-dataset tables all inherit the restriction without the caller
        # repeating `only_valid_tasks=True` at each call site.
        self.only_valid_tasks = False
        if extra_methods:
            self._register_methods(list(extra_methods), scope_to_valid_tasks=only_valid_tasks)
        elif only_valid_tasks:
            # No new methods to define the scope — raise the standard, helpful error.
            self._scope_to_valid_tasks()

    @classmethod
    def from_new_methods(cls, new_methods: list[MethodMetadata], **kwargs) -> Self:
        """Build a context with ``new_methods`` registered and scoped to the tasks they ran.

        ``new_methods`` are the methods to register, typically the (in-memory) ones returned by
        :meth:`~tabarena.legacy.end_to_end.EndToEnd.from_raw_to_methods`, though any
        ``MethodMetadata`` works (in-memory or disk-backed). The baselines / task-metadata preset
        and any other settings (``backend``, ``fillna_method``, ...) come from ``**kwargs`` (and
        the concrete arena's constructor defaults).
        """
        return cls(extra_methods=new_methods, only_valid_tasks=True, **kwargs)

    def register(
        self,
        results: list[BaselineResult | dict] | list[MethodMetadata],
        *,
        new_result_prefix: str | None = None,
        scope_to_valid_tasks: bool = True,
    ) -> list[MethodMetadata]:
        """Register externally-produced results into this context as new methods.

        ``results`` is either:

        * raw results (``list[BaselineResult | dict]``, e.g. what
          :meth:`~tabarena.legacy.benchmark.experiment.ExperimentBatchRunner.run_jobs` returns) —
          converted to methods via :meth:`EndToEnd.from_raw_to_methods`, honoring
          ``new_result_prefix``; or
        * already-built methods (``list[MethodMetadata]``, e.g. from
          ``EndToEnd.from_path_raw(...).to_method_metadata_lst(...)`` or
          :meth:`EndToEnd.from_raw_to_methods`) — registered as-is. The prefix is baked in when
          the methods are built, so ``new_result_prefix`` must be ``None`` here (raises
          otherwise).

        Either way the methods are appended via :meth:`_register_methods` (which tracks them as
        "new" methods and, when ``scope_to_valid_tasks``, pre-filters ``task_metadata`` to their
        tasks). Returns the registered ``MethodMetadata`` list.
        """
        is_method = [isinstance(r, MethodMetadata) for r in results]
        if results and any(is_method):
            if not all(is_method):
                raise TypeError(
                    "register() received a mix of MethodMetadata and raw results; pass either a "
                    "list of raw results or a list of MethodMetadata, not both.",
                )
            if new_result_prefix is not None:
                raise ValueError(
                    "new_result_prefix only applies to raw results; it is baked into "
                    "MethodMetadata when they are built. Pass new_result_prefix to "
                    "to_method_metadata_lst / from_raw_to_methods instead.",
                )
            new_methods = list(results)
        else:
            # Deferred: keeps context imports cheap (the pipeline pulls in simulation machinery).
            from tabarena.legacy.end_to_end import EndToEnd

            new_methods = EndToEnd.from_raw_to_methods(
                results_lst=results,
                task_metadata=self.task_metadata_collection,
                new_result_prefix=new_result_prefix,
            )
        self._register_methods(new_methods, scope_to_valid_tasks=scope_to_valid_tasks)
        return new_methods

    @contextlib.contextmanager
    def _cache_scope(self) -> Iterator[None]:
        """Ensure the configured caches are active for the wrapped cache-touching operation.

        No-op when there is no ``cache_config`` or its ``apply_on_run`` is off. With
        ``cache_config.scope_openml=True`` the OpenML root is set only for the duration of the
        block and the prior location is restored afterwards (so an ambient ``openml.config`` is
        preserved); otherwise the config is applied to the process (re-applying covers a worker
        that reconstructed this context).
        """
        cfg = self.cache_config
        if cfg is None or not cfg.apply_on_run:
            yield
        elif cfg.scope_openml:
            with cfg.scoped_openml():
                yield
        else:
            cfg.apply()
            yield

    def build_jobs(
        self,
        experiments: list[Experiment],
        *,
        task_subset: TaskSubset | dict | None = None,
        pre_materialize: bool = False,
        **subset_kwargs,
    ) -> list[Job]:
        """Enumerate ``experiments`` x this context's task splits into a flat ``list[Job]``.

        This context's :attr:`task_metadata_collection` is first scoped by
        :meth:`TaskMetadataCollection.subset_tasks`. Express the scope with a typed
        :class:`~tabarena.legacy.benchmark.task.metadata.collection.TaskSubset` via ``task_subset=``
        (the source of truth for the available filters), or pass the same filters as loose
        keyword arguments (``subset``, ``dataset_names``, ``split_indices``, ``problem_types``,
        ``task_ids``, ``n_train_samples``, ``required_dtypes``, ...) — loose keywords override
        ``task_subset`` per field. ``subset`` predicate names resolve against this context's
        :attr:`subset_predicates` unless an explicit ``predicates=`` is passed. The scoped
        collection is then expanded by the shared
        :func:`~tabarena.legacy.benchmark.experiment.build_jobs` grid enumerator (each experiment x
        each ``(dataset, fold, repeat)`` split, with constraint-violating pairs dropped).

        Materialization (downloading + converting the scoped tasks for remote-backed suites
        like BeyondArena / Data Foundry; a no-op for already-local sources) is lazy by default
        — :meth:`run_jobs` does it right before running. Pass ``pre_materialize=True`` to do it
        here instead, front-loading the network I/O; the download is disk-cached, so a later
        :meth:`run_jobs` still re-materializes but hits the cache.

        Before any job exists, the context applies its validation protocol (see
        :meth:`_prepare_experiments`): the official protocol is stamped onto the bagged, holdout and
        full-predictor experiments that carry none, a bagged experiment carrying another protocol is
        refused unless ``official_validation_protocol=False``, and the scoped collection is checked to
        still carry the arena's official split structure (:meth:`_check_task_collection_structure`).

        The result is ready for :meth:`run_jobs` (or :meth:`run_job` for a single unit).
        """
        from tabarena.legacy.benchmark.experiment import build_jobs as build_jobs_grid

        predicates = subset_kwargs.pop("predicates", self.subset_predicates)
        collection = self.task_metadata_collection.subset_tasks(task_subset, predicates=predicates, **subset_kwargs)
        self._prepare_experiments(experiments, announce=True)
        self._check_task_collection_structure(collection)
        if pre_materialize:
            # Materializing downloads into the OpenML/HF caches; make sure this process is
            # pointed at the configured locations first (covers a context built/used on a worker).
            with self._cache_scope():
                collection.materialize()
        return build_jobs_grid(experiments, collection)

    def metadata_for_jobs(self, jobs: list[Job]) -> list[TabArenaTaskMetadata]:
        """The :class:`TabArenaTaskMetadata` for each job — one per job, in ``jobs`` order.

        Delegates to :meth:`TaskMetadataCollection.metadata_for_jobs`: each entry carries only
        that job's split in ``splits_metadata``, so one typed object exposes both the dataset-level
        fields (``num_features``, ``problem_type``, ...) and the per-split :class:`SplitMetadata`.
        Lets a caller derive a per-job quantity (e.g. a backend load-balancing cost
        ``split.num_instances_train * meta.num_features``); pair entries with jobs via
        ``zip(jobs, metas)``.
        """
        return self.task_metadata_collection.metadata_for_jobs(jobs)

    def run_jobs(
        self,
        jobs: list[Job],
        *,
        expname: str | Path | None = _EXPNAME_UNSET,
        register: bool = True,
        new_result_prefix: str | None = None,
        **runner_kwargs,
    ) -> list[dict[str, Any]]:
        """Run a ``list[Job]`` and register the results.

        Scopes this context's task metadata to the jobs' ``(dataset, fold, repeat)`` splits
        and materializes it (downloading + converting only those tasks for remote-backed
        sources), builds an :class:`ExperimentBatchRunner` over it, and dispatches the jobs
        via :meth:`ExperimentBatchRunner.run_jobs` in a single task-grouped pass (a task
        shared by several experiments is loaded once). When ``register`` (the default), the
        raw results are registered back into this context via :meth:`register` (pre-filtering
        ``task_metadata`` to the tasks just run, so a subsequent :meth:`compare` is scoped to
        them with nothing extra).

        ``expname`` is the runner's results-cache directory (a real path), or ``None`` to cache to
        a throwaway temp dir (cleaned up after) when you only want the returned results and don't
        need a persistent / resumable cache. It is required: pass a path or ``None`` — *unless*
        this context's ``cache_config.results`` is set, which is used as the default only when
        ``expname`` is omitted entirely. An explicit ``expname`` (including ``None``) always wins,
        so ``expname=None`` is still a throwaway temp dir even when ``cache_config.results`` is set.
        Extra ``**runner_kwargs`` (e.g. ``debug_mode``, ``cache_mode``) reach
        :class:`ExperimentBatchRunner`. Returns the raw per-split result dicts (also registered
        when ``register`` is True).

        The jobs' experiments go through the same validation-protocol preparation as in
        :meth:`build_jobs` (stamping, refusal of a foreign bagged protocol, split-structure check of
        the jobs' tasks), so hand-built or loaded jobs are covered too.
        """
        from tabarena.legacy.benchmark.experiment import ExperimentBatchRunner

        if not jobs:
            return []
        # Jobs from `build_jobs` share their experiment objects; prepare each object once.
        self._prepare_experiments(list({id(job.experiment): job.experiment for job in jobs}.values()), announce=False)
        if expname is _EXPNAME_UNSET:
            # Omitted entirely: fall back to the cache_config default, else preserve the original
            # "expname is required" contract with a clear error (rather than a missing-arg TypeError).
            if self.cache_config is not None and self.cache_config.results is not None:
                expname = self.cache_config.results
            else:
                raise TypeError(
                    "run_jobs() is missing required keyword 'expname': pass a path (a persistent, "
                    "resumable results cache) or None (a throwaway temp dir). Alternatively, set "
                    "`cache_config.results` to provide a default expname.",
                )
        # `_cache_scope` points this process at the configured caches for the materialize + fit
        # (a distributed worker may have reconstructed this context). `materialize()` downloads
        # into the OpenML cache, so the scope must wrap it. With `cache_config.scope_openml=True`
        # the OpenML root is restored to its prior value once the run finishes.
        with self._cache_scope():
            # Scope-then-materialize: only the tasks the jobs actually touch are downloaded, and
            # the collection itself is the single source of truth for what the runner resolves.
            collection = self.task_metadata_collection.subset_to_jobs(jobs)
            self._check_task_collection_structure(collection)
            collection = collection.materialize()
            # `expname=None` -> a throwaway cache: the returned result dicts are in memory, so the
            # cache dir is only needed while the runner runs and is discarded right after.
            tmp_expname = tempfile.TemporaryDirectory() if expname is None else None
            try:
                runner = ExperimentBatchRunner(
                    expname=str(tmp_expname.name if tmp_expname is not None else expname),
                    task_metadata=collection,
                    **runner_kwargs,
                )
                results = runner.run_jobs(jobs)
            finally:
                if tmp_expname is not None:
                    tmp_expname.cleanup()
        if register:
            self.register(results, new_result_prefix=new_result_prefix)
        return results

    def run_job(self, job: Job, **kwargs) -> list[dict[str, Any]]:
        """Run a single :class:`Job` — convenience for ``run_jobs([job], ...)``."""
        return self.run_jobs([job], **kwargs)

    def build_and_run_jobs(
        self,
        experiments: list[Experiment],
        *,
        expname: str | Path | None = _EXPNAME_UNSET,
        task_subset: TaskSubset | dict | None = None,
        subset: str | list[str] | None = None,
        register: bool = True,
        new_result_prefix: str | None = None,
        pre_materialize: bool = False,
        build_kwargs: dict | None = None,
        **runner_kwargs,
    ) -> list[dict[str, Any]]:
        """Build the jobs for ``experiments`` and run them — :meth:`build_jobs` then :meth:`run_jobs`.

        The one-call path that avoids the two-step. Scoping goes to :meth:`build_jobs`: pass a typed
        :class:`~tabarena.legacy.benchmark.task.metadata.collection.TaskSubset` via ``task_subset`` (the
        recommended way — the single source of truth for the available filters), and/or the
        conveniences ``subset`` (a predicate expression; names resolve against this context's
        :attr:`subset_predicates`) and ``build_kwargs`` (any other
        :meth:`TaskMetadataCollection.subset_tasks` filter, e.g.
        ``{"dataset_names": [...], "split_indices": "lite"}``). The conveniences are merged onto
        ``task_subset`` and win per field. Running goes to :meth:`run_jobs` — ``expname`` /
        ``register`` / ``new_result_prefix`` and ``**runner_kwargs`` (``debug_mode``,
        ``cache_mode``, ``user_tasks``, ...). To inspect or slice the jobs before running, call
        :meth:`build_jobs` and :meth:`run_jobs` separately.
        """
        jobs = self.build_jobs(
            experiments,
            task_subset=task_subset,
            pre_materialize=pre_materialize,
            **{"subset": subset, **(build_kwargs or {})},
        )
        return self.run_jobs(
            jobs,
            expname=expname,
            register=register,
            new_result_prefix=new_result_prefix,
            **runner_kwargs,
        )

    # ------------------------------------------------------------------ validation protocol
    def _resolve_validation_protocol(
        self,
        validation_protocol: ValidationProtocol | dict | None,
        *,
        official: bool,
    ) -> tuple[ValidationProtocol | None, bool]:
        """The protocol this context runs under and whether it enforces it.

        The arena's :attr:`OFFICIAL_VALIDATION_PROTOCOL` is the default. A different
        ``validation_protocol`` is refused while ``official`` is set; with ``official=False`` it replaces the
        declared one. A bare context (no declared protocol) enforces exactly the protocol it is given, so a
        downstream arena can opt in without subclassing. The returned protocol is labelled with this arena
        and the enforcement state; the second element is ``False`` when there is nothing to enforce.
        """
        declared = type(self).OFFICIAL_VALIDATION_PROTOCOL
        given = ValidationProtocol.from_config(validation_protocol)
        if official and declared is not None and given is not None and given != declared:
            raise ValueError(
                f"{type(self).__name__} enforces its official validation protocol {declared.describe()} "
                f"[{declared.key()}]; got {given.describe()} [{given.key()}]. To run experiments under another "
                "protocol pass official_validation_protocol=False (results are recorded and marked as a custom "
                "protocol) or drop validation_protocol= to use the official one.",
            )
        protocol = given if given is not None else declared
        enforced = official and protocol is not None
        if protocol is not None:
            protocol = protocol.with_origin(arena=self.benchmark_name, enforced=enforced)
        return protocol, enforced

    def _prepare_experiments(self, experiments: list[Experiment], *, announce: bool) -> None:
        """Apply this context's validation protocol to ``experiments`` (in place) before any job runs.

        Per :attr:`~tabarena.legacy.benchmark.experiment.experiment_constructor.Experiment.VALIDATION_FLAVOUR`:

        * ``bagged``: under enforcement a foreign protocol or a split-structure override
          (``method_kwargs["validation_metadata"]``) raises :class:`ValidationProtocolError` listing every
          offender, the pairing hint and the opt-out; otherwise the experiment keeps its own protocol. An
          unstamped experiment receives the context's. The stamp is labelled ``enforced=True`` only under
          enforcement.
        * ``holdout`` and ``predictor``: never refused (not official flavours), but they need the protocol
          for task-aware sizing and splits, so an unstamped one receives the context's with ``enforced=False``.
        * ``outer`` and ``system``: untouched (no inner validation to run the protocol on).

        Objects without a flavour and setter (test stand-ins) are skipped. A context without a protocol
        does nothing. With ``announce`` one notice line summarizes what was stamped.
        """
        protocol = self.validation_protocol
        if protocol is None:
            return
        arena = self.benchmark_name
        enforced = self.enforces_validation_protocol
        prepared = [
            e for e in experiments if hasattr(e, "VALIDATION_FLAVOUR") and hasattr(e, "set_validation_protocol")
        ]
        if enforced:
            violations: list[str] = []
            for experiment in prepared:
                violations += experiment_violations(
                    experiment, protocol=protocol, arena=arena, bundle_hint=type(self).OFFICIAL_BUNDLE_HINT
                )
            if violations:
                raise ValidationProtocolError(format_violations(violations, arena=arena))
        counts: Counter[str] = Counter()
        for experiment in prepared:
            flavour = experiment.VALIDATION_FLAVOUR
            if flavour == "bagged":
                own = experiment.validation_protocol
                stamp = protocol if enforced or own is None else own
                experiment.set_validation_protocol(stamp.with_origin(arena=arena, enforced=enforced))
            elif flavour in ("holdout", "predictor"):
                own = experiment.validation_protocol
                stamp = protocol if own is None else own
                experiment.set_validation_protocol(stamp.with_origin(arena=arena, enforced=False))
            counts[flavour or "custom"] += 1
        if announce and counts:
            print(self._validation_protocol_notice(counts))

    def _validation_protocol_notice(self, counts: Counter[str]) -> str:
        """One line saying what the protocol did to a set of experiments (see :meth:`_prepare_experiments`)."""
        protocol = self.validation_protocol
        label = f"{protocol.name or 'custom'} [{protocol.key()}]"
        mode = "enforced on" if self.enforces_validation_protocol else "applied (not enforced) to"
        segments = [f"Validation protocol: {label} {mode} {counts.get('bagged', 0)} bagged experiment(s)"]
        if counts.get("system"):
            segments.append(f"{counts['system']} system experiment(s) own their validation")
        for flavour, label_flavour in (
            ("holdout", "holdout"),
            ("predictor", "full-predictor"),
            ("outer", "outer"),
            ("none", "no-validation"),
        ):
            if counts.get(flavour):
                segments.append(
                    f"{counts[flavour]} {label_flavour} experiment(s) run outside the official protocol "
                    "(recorded as such)"
                )
        if counts.get("custom"):
            segments.append(f"{counts['custom']} experiment(s) without a validation flavour (recorded as custom)")
        return "; ".join(segments)

    def _official_task_metadata_collection(self) -> TaskMetadataCollection | None:
        """The arena's official task collection, the reference for :meth:`_check_task_collection_structure`.

        ``None`` for the base context (nothing to compare against); an arena subclass returns its committed
        suite, loaded offline.
        """
        return None

    def _check_task_collection_structure(self, collection: TaskMetadataCollection) -> None:
        """Refuse a task collection whose official datasets lost their official split structure.

        The protocol fixes whether the inner splits follow the task's structure; the structure itself
        (``group_on``, ``time_on``, ``stratify_on``, ...) comes from the collection. Under an enforced
        protocol every dataset of ``collection`` that the arena's official collection also has must carry
        the same split-structure fields and only official ``(fold, repeat)`` splits, else a run could read
        as official while validating differently. Datasets unknown to the arena (custom tasks) pass; their
        structure is recorded per result. A no-op without enforcement or without an official collection.
        """
        if not self.enforces_validation_protocol:
            return
        official = self._official_task_metadata_collection()
        if official is None:
            return
        official_by_name = {task.tabarena_task_name: task for task in official}
        official_splits = set(official.dataset_fold_repeats())
        problems: list[str] = []
        for task in collection:
            reference = official_by_name.get(task.tabarena_task_name)
            if reference is None:
                continue
            for field in _SPLIT_STRUCTURE_FIELDS:
                run_value = _structure_value(getattr(task, field, None))
                official_value = _structure_value(getattr(reference, field, None))
                if run_value != official_value:
                    problems.append(f"{task.tabarena_task_name}: {field}={run_value!r}, official {official_value!r}")
            for split in task.splits_metadata.values():
                if (task.tabarena_task_name, split.fold, split.repeat) not in official_splits:
                    problems.append(
                        f"{task.tabarena_task_name}: split (fold={split.fold}, repeat={split.repeat}) is not an "
                        "official split"
                    )
        if problems:
            listed = "\n  - ".join(problems[:20])
            more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
            raise ValidationProtocolError(
                f"[{self.benchmark_name} official validation protocol] the task collection deviates from the "
                f"official split structure in {len(problems)} place(s):\n  - {listed}{more}\n"
                "Fix: run on the arena's preset task collection, or pass official_validation_protocol=False to "
                "the context to run with this collection (results are recorded and marked as a custom protocol)."
            )

    # ------------------------------------------------------------------ arena-specific hooks
    def _resolve_task_metadata_preset(self, name: str) -> TaskMetadataCollection:
        """Resolve a named task-metadata preset to a collection. The base arena defines no
        presets — pass an explicit ``TaskMetadataCollection`` or override in a subclass.
        """
        raise ValueError(
            f"Unknown task_metadata preset {name!r}: {type(self).__name__} defines no presets. "
            f"Pass an explicit TaskMetadataCollection instead.",
        )

    def _resolve_methods_preset(self, name: str) -> list[MethodMetadata]:
        """Resolve a named methods preset to a ``list[MethodMetadata]``. The base arena defines
        no presets — pass an explicit list or override in a subclass.
        """
        raise ValueError(
            f"Unknown methods preset {name!r}: {type(self).__name__} defines no presets. "
            f"Pass an explicit list[MethodMetadata] instead.",
        )

    def load_results(
        self,
        methods: list[str] | None = None,
        download_results: str | bool = "auto",
        methods_drop: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load the cached results of this arena's methods (downloading on cache miss).

        These are the baseline/reference results ``compare`` compares new results against.
        A context constructed with no methods contributes none (empty DataFrame), so a
        self-contained arena's leaderboard is computed purely from ``new_results``.
        ``download_results`` is forwarded to each method's
        :meth:`~tabarena.models._method_metadata.MethodMetadata.load_results` as ``download``.
        """
        if methods is None:
            methods = self.methods
        if methods_drop is not None:
            for method in methods_drop:
                if method not in methods:
                    raise AssertionError(
                        f"Specified '{method}' in `methods_drop`, but '{method}' is not present in methods: {methods}",
                    )
            methods = [method for method in methods if method not in methods_drop]
        if not methods:
            return pd.DataFrame()

        df_results_lst = [
            self.method_metadata(method=method).load_results(download=download_results) for method in methods
        ]
        return pd.concat(df_results_lst, ignore_index=True)

    def load_model_results(
        self,
        methods: list[str] | None = None,
        *,
        configs: list[str] | None = None,
        download_results: str | bool = "auto",
    ) -> pd.DataFrame:
        """Load the raw per-config ``model_results`` of this arena's methods (downloading on miss).

        Unlike :meth:`load_results` — which returns each method's leaderboard-style rows (for a
        ``config`` method, the aggregated default / tuned / tuned+ensemble entries) — this returns
        the per-config rows from each method's ``model_results.parquet``: one row per
        ``(dataset, fold, config)`` carrying that individual config's own ``time_train_s`` /
        ``time_infer_s``. Useful for inspecting the configs a portfolio selected (whose ids live in
        the returned frame's ``method`` column, e.g. ``"CatBoost_r8_BAG_L1"``).

        Args:
            methods: methods to load (defaults to all of this context's methods).
            configs: if given, keep only rows whose config id (the ``method`` column) is in this
                set.
            download_results: ``"auto"`` (download on cache miss), ``True`` (download first), or
                ``False`` (never download — raise on a cache miss).
        """
        if methods is None:
            methods = self.methods
        if not methods:
            return pd.DataFrame()

        df_results_lst = [
            self.method_metadata(method=method).load_model_results(download=download_results) for method in methods
        ]
        df_model_results = pd.concat(df_results_lst, ignore_index=True)
        if configs is not None:
            df_model_results = df_model_results[df_model_results["method"].isin(set(configs))]
            df_model_results = df_model_results.reset_index(drop=True)
        return df_model_results

    # ------------------------------------------------------------------ metadata views
    def _resolve_task_metadata_collection(
        self,
        task_metadata: str | TaskMetadataCollection,
    ) -> TaskMetadataCollection:
        """Normalize the constructor input to a native ``TaskMetadataCollection``.

        Accepts an explicit ``TaskMetadataCollection`` or a named preset (delegated to
        :meth:`_resolve_task_metadata_preset`). A legacy DataFrame / ``list[TabArenaTaskMetadata]``
        is not accepted — wrap it before constructing the context
        (``TaskMetadataCollection.from_legacy_df(df)`` / ``TaskMetadataCollection(tasks)``) so the
        (lossy) legacy conversion stays an explicit, opt-in step at the call site.
        """
        if isinstance(task_metadata, TaskMetadataCollection):
            return task_metadata
        if isinstance(task_metadata, str):
            return self._resolve_task_metadata_preset(task_metadata)
        raise TypeError(
            f"task_metadata must be a preset name or a TaskMetadataCollection, got "
            f"{type(task_metadata).__name__}. Wrap a legacy DataFrame with "
            f"TaskMetadataCollection.from_legacy_df(df) or a list with TaskMetadataCollection(tasks).",
        )

    @functools.cached_property
    def task_metadata(self) -> pd.DataFrame:
        """Legacy one-row-per-dataset ``task_metadata`` DataFrame (back-compat bridge only).

        The sole remaining legacy-DataFrame surface on the context: nothing internal consumes
        it (the runner, ``compare``, and subset predicates all work off
        :attr:`task_metadata_collection` and its native :meth:`~TaskMetadataCollection.task_grid`).
        Kept as a convenience for external callers still on the legacy schema; derived from the
        collection via ``to_legacy_df()`` and cached (effectively immutable post-init).
        """
        return self.task_metadata_collection.to_legacy_df()

    @property
    def subset_predicates(self) -> dict[str, SubsetPredicate]:
        """Predicates available for subset filtering. Reads from
        ``type(self).SUBSET_PREDICATES`` so subclass overrides take effect.
        """
        return type(self).SUBSET_PREDICATES

    @property
    def subset_shortcuts(self) -> dict[str, list[str]]:
        """Named shortcuts for standard subslices (shortcut name -> list of subset expressions
        AND-ed together; atoms are subset-predicate names, ``!`` negates, ``|`` unions). Reads
        from ``type(self).SUBSET_SHORTCUTS`` so subclass overrides take effect.
        """
        return type(self).SUBSET_SHORTCUTS

    @classmethod
    def subset_shortcut_name(cls, subset: str | list[str] | None) -> str | None:
        """Reverse of :attr:`subset_shortcuts`: the shortcut name whose expression list
        matches ``subset`` (order-insensitive), or ``None`` if none does.

        ``subset`` takes the AND-list forms a single :class:`TaskSubset` view accepts — a lone
        expression (``"core"``), a list (``["core", "high-dim"]``, ``["core", "!large"]``), or
        ``None``/``[]`` — and is compared as a set of expression strings, so
        ``["high-dim", "core"]`` still resolves to ``"high_dim"``.
        """
        if subset is None:
            subset = []
        elif isinstance(subset, str):
            subset = [subset]
        key = tuple(sorted(subset))
        for name, shortcut in cls.SUBSET_SHORTCUTS.items():
            if tuple(sorted(shortcut)) == key:
                return name
        return None

    @property
    def _default_subsets(self):
        return [
            [],
            ["binary"],
            ["multiclass"],
            ["classification"],
            ["regression"],
        ]

    @property
    def methods(self) -> list[str]:
        return [m.method for m in self.method_metadata_collection.method_metadata_lst]

    @property
    def methods_with_leakage(self) -> list[str]:
        """This arena's methods that carry a leakage warning (:attr:`MethodMetadata.leakage_evidence`).

        Test data is proven to have leaked into their training; ``compare(exclude_leakage=True)``
        leaves them out of every number.
        """
        return [m.method for m in self.method_metadata_collection.method_metadata_lst if m.leakage_evidence]

    @property
    def systems(self) -> list[str]:
        """This arena's systems (``method_class="system"``), other than the new methods registered on top of them.

        ``compare(exclude_systems=True)`` leaves them out of every number, so the new methods are compared
        with individual models only. A system registered as a new method stays in.
        """
        return [
            m.method
            for m in self.method_metadata_collection.method_metadata_lst
            if m.method_class == "system" and m.method not in self._new_method_names
        ]

    @property
    def api_methods(self) -> list[str]:
        """This arena's models and systems behind a closed-source API, other than the new methods.

        ``compare(exclude_api=True)`` leaves them out of every number, as the leaderboard's pools without
        the API category do. A method registered as a new method stays in.
        """
        return [
            m.method
            for m in self.method_metadata_collection.method_metadata_lst
            if m.is_closed_api and m.method not in self._new_method_names
        ]

    def method_metadata(
        self,
        method: str,
        suite: str | None = None,
    ) -> MethodMetadata:
        return self.method_metadata_collection.get_method_metadata(
            method=method,
            suite=suite,
        )

    def get_method_rename_map(self) -> dict[str, str]:
        method_rename_map = dict()
        method_metadatas = self.method_metadata_collection.method_metadata_lst
        for m in method_metadatas:
            # A config-system's rows already carry its display name (`collapse_to_system_rows`).
            if m.method_type == "config" and not m.is_config_system:
                display_name = m.display_name
                if display_name is not None:
                    if m.config_type in method_rename_map:
                        print(
                            f"WARNING: Multiple display_name values detected for the same config_type={m.config_type!r}"
                            f"\n\tdisplay_name 1: {method_rename_map[m.config_type]!r}"
                            f"\n\tdisplay_name 2: {display_name!r}",
                        )
                    method_rename_map[m.config_type] = display_name
        return method_rename_map

    def _method_rename_map_to_display_names(self) -> dict[str, str]:
        """Build a mapping ``"<config_type> (<subtype>)" -> "<display_name>
        (<subtype>)"`` covering every config method in this collection plus
        the bare ``method -> display_name`` mapping for baseline/portfolio
        methods. Used to switch the rendered ``method`` column from
        ``config_type``/``ag_key``-based codes to friendlier display names.
        """
        rename_map: dict[str, str] = {}
        suffixes = [" (default)", " (tuned)", " (tuned + ensemble)"]
        for m in self.method_metadata_collection.method_metadata_lst:
            if not m.display_name:
                continue
            if m.is_config_system:
                continue  # its rows already carry the display name (`collapse_to_system_rows`)
            if m.method_type == "config" and m.config_type and m.config_type != m.display_name:
                for suffix in suffixes:
                    rename_map[f"{m.config_type}{suffix}"] = f"{m.display_name}{suffix}"
            elif m.method_type in ("baseline", "portfolio") and m.method != m.display_name:
                rename_map[m.method] = m.display_name
        return rename_map

    def leaderboard_to_website_format(
        self,
        leaderboard: pd.DataFrame,
        **kwargs,
    ) -> pd.DataFrame:
        method_metadata_info = self.method_metadata_collection.info()
        method_metadata_info = method_metadata_info.rename(
            columns={
                "method": "ta_name",
                "suite": "ta_suite",
            },
        )
        return format_leaderboard(
            df_leaderboard=leaderboard,
            method_metadata_info=method_metadata_info,
            **kwargs,
        )

    # ------------------------------------------------------------------ comparison / runner
    def _registered_new_results(self) -> pd.DataFrame | None:
        """Concatenated results of the registered "new" methods, or None.

        The "new" methods are those registered on top of the baselines via ``extra_methods=``,
        regardless of whether their results live in memory or are loaded from disk. ``methods=``
        baselines are the comparison set, not the scope. ``compare`` treats these as the "new"
        results, so ``only_valid_tasks=True`` can restrict the leaderboard to the tasks they ran
        without the caller having to pass ``new_results`` (or list out method names) again.
        """
        frames = [
            m.load_results()
            for m in self.method_metadata_collection.method_metadata_lst
            if m.method in self._new_method_names
        ]
        return pd.concat(frames, ignore_index=True) if frames else None

    def _registered_valid_task_triplets(self) -> list[tuple[str, int, int]]:
        """``(dataset, fold, repeat)`` triplets the registered new methods ran.

        The valid-task scope used by ``__init__(only_valid_tasks=True)`` to pre-filter
        :attr:`task_metadata_collection`. A results frame's ``fold`` column is the *split*
        index (``n_folds * repeat + fold``), which the task grid carries as ``split``; this
        maps each ``(dataset, split)`` the methods ran onto the collection's ``(fold, repeat)``.
        Pairs absent from the grid are dropped (a method that ran a task outside this context's
        universe does not widen it).
        """
        df_filter = self._registered_new_results()
        if df_filter is None:
            raise ValueError(
                "only_valid_tasks=True needs new methods registered via extra_methods= "
                "(e.g. extra_methods=EndToEnd.from_raw_to_methods(...)) to define the valid tasks.",
            )
        grid = self.task_metadata_collection.task_grid()
        split_to_fold_repeat = {
            (dataset, int(split)): (int(fold), int(repeat))
            for dataset, split, fold, repeat in zip(
                grid["dataset"], grid["split"], grid["fold"], grid["repeat"], strict=False
            )
        }
        triplets: list[tuple[str, int, int]] = []
        seen: set[tuple[str, int]] = set()
        for dataset, split in zip(df_filter["dataset"], df_filter["fold"], strict=False):
            key = (dataset, int(split))
            if key in seen or key not in split_to_fold_repeat:
                continue
            seen.add(key)
            fold, repeat = split_to_fold_repeat[key]
            triplets.append((dataset, fold, repeat))
        if not triplets:
            raise ValueError(
                "only_valid_tasks=True: the registered new methods share no (dataset, split) "
                "with this context's task_metadata, so there is nothing to scope to.",
            )
        return triplets

    def _task_metadata_results_filter(self) -> pd.DataFrame:
        """A ``(dataset, fold)`` frame of this context's task grid for ``filter_to_valid_tasks``.

        A results frame's ``fold`` column is the *split* index, carried by the grid as
        ``split`` — so the grid's ``split`` is renamed to ``fold`` here to line the two up.
        """
        grid = self.task_metadata_collection.task_grid()
        return grid[["dataset", "split"]].rename(columns={"split": "fold"})

    def _register_methods(self, new_methods: list[MethodMetadata], *, scope_to_valid_tasks: bool) -> None:
        """Append ``new_methods`` as "new" methods (shared by ``__init__`` and :meth:`register`).

        Validates name uniqueness, extends :attr:`method_metadata_collection` and
        :attr:`_new_method_names`, and — when ``scope_to_valid_tasks`` — pre-filters
        ``task_metadata`` to the tasks the registered new methods ran (see
        :meth:`_scope_to_valid_tasks`).
        """
        existing = {m.method for m in self.method_metadata_collection.method_metadata_lst}
        for m in new_methods:
            assert m.method not in existing, f"{m.method} already in methods..."
            existing.add(m.method)
        self.method_metadata_collection = MethodMetadataCollection(
            [*self.method_metadata_collection.method_metadata_lst, *new_methods],
        )
        self._new_method_names.update(m.method for m in new_methods)
        self._warn_on_custom_validation_protocol(new_methods)
        if scope_to_valid_tasks:
            self.only_valid_tasks = True
            self._scope_to_valid_tasks()

    def validation_protocol_status(
        self, method: MethodMetadata
    ) -> Literal["official", "custom", "system", "recorded", "unrecorded"]:
        """How a method's recorded validation protocol relates to this arena's official one.

        ``official`` (the arena's protocol key), ``custom`` (another recorded protocol, including the
        holdout / outer / full-predictor flavours and ``mixed``), ``system`` (systems own their
        validation), ``recorded`` (a protocol is recorded but this context has none to compare it
        with) or ``unrecorded`` (results that predate the record). The reference is the arena's
        declared protocol; a bare context has one only while it enforces the protocol it was given.
        """
        value = method.validation_protocol
        if value is None:
            return "unrecorded"
        if value == "system" or not method.follows_model_protocol:
            return "system"
        reference = self._reference_validation_protocol()
        if reference is None:
            return "recorded"
        return "official" if value == reference.key() else "custom"

    def _reference_validation_protocol(self) -> ValidationProtocol | None:
        """The protocol registered methods are judged against: the declared one, else an enforced given one."""
        declared = type(self).OFFICIAL_VALIDATION_PROTOCOL
        if declared is not None:
            return declared
        return self.validation_protocol if self.enforces_validation_protocol else None

    def _warn_on_custom_validation_protocol(self, methods: list[MethodMetadata]) -> None:
        """Warn once when registered methods ran outside this arena's official validation protocol."""
        custom = [m.method for m in methods if self.validation_protocol_status(m) == "custom"]
        if not custom:
            return
        reference = self._reference_validation_protocol()
        warnings.warn(
            f"{self.benchmark_name}: {len(custom)} registered method(s) ran outside the official validation protocol "
            f"[{reference.key()}] and count as custom: {custom}. Compare them with that in mind.",
            stacklevel=3,
        )

    def _normalize_scope_subset(self, subset: str | list[str] | None) -> list[str]:
        """``subset=`` as an AND-list of expressions: a lone expression becomes a one-item list and a
        :attr:`subset_shortcuts` name its expression list.
        """
        if subset is None:
            return []
        if isinstance(subset, str):
            return list(self.subset_shortcuts.get(subset, [subset]))
        return list(subset)

    def _scope_to_subset(self, subset: list[str]) -> None:
        """Pre-filter :attr:`task_metadata_collection` to the tasks matching ``subset``.

        The expressions are evaluated on the collection's task grid with the context's subset
        predicates, as ``compare(subset=...)`` evaluates them (items AND-ed, ``|`` a union, a leading
        ``!`` a negation); the collection keeps the surviving ``(dataset, fold, repeat)`` tasks and the
        derived :attr:`task_metadata` cache is invalidated. Raises if no task matches.
        """
        from tabarena.legacy.nips2025_utils.compare import _evaluate_subset_expression, _task_grid

        grid = _task_grid(self.task_metadata_collection)
        for expression in subset:
            grid = grid[_evaluate_subset_expression(expression, grid, predicates=self.subset_predicates).values]
        if grid.empty:
            raise ValueError(f"subset={subset!r} matches no task of this context's task metadata.")
        triplets = sorted(
            {(d, int(f), int(r)) for d, f, r in zip(grid["dataset"], grid["fold"], grid["repeat"], strict=False)}
        )
        self.task_metadata_collection = self.task_metadata_collection.subset(triplets)
        self.__dict__.pop("task_metadata", None)

    def _scope_to_valid_tasks(self) -> None:
        """Pre-filter :attr:`task_metadata_collection` to the registered new methods' tasks.

        Subsets the collection to :meth:`_registered_valid_task_triplets` (raising if no new
        methods define a scope) and invalidates the derived :attr:`task_metadata` cache.
        """
        self.task_metadata_collection = self.task_metadata_collection.subset(
            self._registered_valid_task_triplets(),
        )
        # The legacy `task_metadata` DataFrame is a cached_property derived from the collection;
        # drop it so it is recomputed from the now-filtered collection on next access.
        self.__dict__.pop("task_metadata", None)

    def _resolve_only_valid_tasks(
        self,
        only_valid_tasks: bool | str | list[str] | MethodMetadata | list[MethodMetadata],
        new_results: pd.DataFrame | None,
    ) -> tuple[pd.DataFrame | None, str | list[str] | None]:
        """Resolve ``only_valid_tasks`` (see :meth:`compare`) to a ``(df_filter, names)`` pair.

        Exactly one of the two is non-``None`` (or both ``None`` for "no restriction"):

        * ``df_filter`` — a results frame whose ``(dataset, fold)`` pairs are the valid tasks
          (applied here via ``filter_to_valid_tasks``). Used for ``True`` and ``MethodMetadata``.
        * ``names`` — a method-column name / list handed to the lower-level compare, which
          restricts to the tasks where each named method has results.
        """
        if isinstance(only_valid_tasks, (tuple, np.ndarray)):
            only_valid_tasks = list(only_valid_tasks)
        if isinstance(only_valid_tasks, MethodMetadata):
            only_valid_tasks = [only_valid_tasks]

        if isinstance(only_valid_tasks, list) and any(isinstance(m, MethodMetadata) for m in only_valid_tasks):
            if not all(isinstance(m, MethodMetadata) for m in only_valid_tasks):
                raise TypeError(
                    "only_valid_tasks list must be all method-column names or all MethodMetadata, not mixed.",
                )
            return pd.concat([m.load_results() for m in only_valid_tasks], ignore_index=True), None
        if isinstance(only_valid_tasks, (str, list)):
            return None, only_valid_tasks
        if only_valid_tasks is True:
            df_filter = new_results if new_results is not None else self._registered_new_results()
            if df_filter is None:
                raise ValueError(
                    "only_valid_tasks=True needs new_results or new methods registered via "
                    "extra_methods= (e.g. extra_methods=EndToEnd.from_raw_to_methods(...)) "
                    "to define the valid tasks.",
                )
            return df_filter, None
        return None, None  # False / None -> no restriction

    def compare(
        self,
        output_dir: str | Path | None,
        *,
        # what to score
        new_results: pd.DataFrame | None = None,
        subset: str | list[str] | None = None,
        # what to get back
        return_results: bool = False,
        new_methods_only: bool = False,
        return_single: bool = False,
        plot: bool = True,
        # what to score it against
        ta_results: pd.DataFrame | None = None,
        only_valid_tasks: bool | str | list[str] | MethodMetadata | list[MethodMetadata] = False,
        filter_to_task_metadata: bool = True,
        datasets: list[str] | None = None,
        folds: list[int] | None = None,
        tasks: list[tuple[str, int]] | None = None,
        # how to score it
        fillna: str | pd.DataFrame | None = "auto",
        calibration_method: str | None = "auto",
        average_seeds: bool = False,
        score_on_val: bool = False,
        remove_imputed: bool = False,
        exclude_leakage: bool = False,
        exclude_systems: bool = False,
        exclude_api: bool = False,
        leaderboard_kwargs: dict | None = None,
        # how the figures look
        figure_file_type: str = "pdf",
        plot_only: list[str] | None = None,
        method_color_overrides: dict[str, str] | None = None,
        pareto_focus_new_methods: bool = True,
        # extra analyses
        compute_fold_similarity: bool = False,
        fold_similarity_kwargs: dict | None = None,
        **kwargs,
    ) -> pd.DataFrame | pd.Series | tuple[pd.DataFrame | pd.Series, pd.DataFrame]:
        """Compute the leaderboard comparing ``new_results`` against this arena's baselines.

        The results scored are ``ta_results`` (by default this arena's, via :meth:`load_results`)
        with ``new_results`` concatenated on top. They are scoped to the tasks of interest, scored
        into a leaderboard, and, when an ``output_dir`` is given, written there together with the
        report figures.

        Args:
            output_dir: where the leaderboard CSVs and figures are written. ``None`` returns
                the leaderboard without writing or rendering anything, skipping the work
                that only feeds those artifacts; :meth:`leaderboard` is the named entry point for
                that mode.
            new_results: results to score alongside ``ta_results``, e.g. a model just fit. They
                are concatenated, so the arena's baselines stay in the comparison.
            subset: task-subset expression(s) to score on, resolved against this context's
                :attr:`subset_predicates` (e.g. ``"lite"``, ``["lite", "small"]``).
            return_results: also return the per-(method, dataset, fold) results frame the
                leaderboard was scored from (columns ``method``, ``dataset``, ``fold``,
                ``metric_error``, ...).
            new_methods_only: keep only the registered "new" methods in both the leaderboard and
                the returned results. Elo, rank and win-rate are still computed against every
                baseline and the rows are filtered afterwards, so the numbers stay comparable.
                Raises if no new methods are registered.
            return_single: like ``new_methods_only``, but requires exactly one matching row and
                returns it as a ``pd.Series``: the "I evaluated one model" case. Raises on zero
                or more than one new method.
            plot: render the report figures (default ``True``). With ``plot=False`` and an
                ``output_dir``, the CSVs are still written but no bar plot, win-rate matrix,
                Pareto figure, explorer page or LaTeX table is produced. The leaderboard is the
                same either way.
            ta_results: the results to compare against. Defaults to :meth:`load_results`, which
                covers this context's methods including any registered ones.
            only_valid_tasks: restrict the leaderboard to a subset of tasks:

                * ``False`` (default): no restriction.
                * ``True``: the tasks the "new" results ran, taken from ``new_results`` when
                  given, else from the methods registered via ``extra_methods=`` (so a context
                  built with ``extra_methods=EndToEnd.from_raw_to_methods(...)`` needs nothing
                  more here).
                * a ``MethodMetadata`` (or list of them): the tasks those registered methods ran.
                * a method-column name (or list of them): the tasks where each named method has
                  results.

            filter_to_task_metadata: drop rows whose ``(dataset, fold)`` is not a task of this
                context's :attr:`task_metadata_collection` (default ``True``). A no-op for a
                full-suite context, since its results are already within the suite; for a context
                built with ``only_valid_tasks=True`` it is what restricts the leaderboard to the
                registered new methods' tasks. ``False`` scores the results exactly as given.
            datasets: keep only these datasets.
            folds: keep only these folds.
            tasks: keep only these ``(dataset, fold)`` pairs.
            fillna: name of the method (or a frame of results) whose scores stand in for another
                method's missing tasks. ``"auto"`` (default) uses this context's
                ``fillna_method``; ``None`` leaves gaps unfilled.
            calibration_method: the method pinned to Elo 1000, also used as the leaderboard's
                baseline for improvability. ``"auto"`` (default) uses this context's
                ``calibration_method``.
            average_seeds: average each method's per-fold scores within a dataset before scoring,
                making the dataset rather than the split the unit of comparison.
            score_on_val: score on ``metric_error_val`` (validation error) rather than
                ``metric_error``.
            remove_imputed: drop every method that has at least one imputed result.
            exclude_leakage: leave out this arena's methods that carry a leakage warning
                (:attr:`methods_with_leakage`), so every number and figure is computed without
                them, as the leaderboard's own twins without them are.
            exclude_systems: leave out this arena's systems (:attr:`systems`), so every number and figure
                compares the new methods with individual models only, as the leaderboard's models-only pool
                does. A system registered as a new method stays in.
            exclude_api: leave out this arena's models and systems behind a closed-source API
                (:attr:`api_methods`), as the leaderboard's pools without the API category do. Combine with
                ``exclude_systems`` for the models-only pool. A method registered as a new method stays in.
            leaderboard_kwargs: forwarded to
                :meth:`bencheval.evaluator.BenchmarkEvaluator.leaderboard` (e.g. ``include_elo``,
                ``include_winrate``, ``elo_kwargs``).
            figure_file_type: figure format, e.g. ``"pdf"`` or ``"png"``.
            plot_only: restrict the figures to these methods without changing any number (the
                leaderboard, Elo and win-rates are always computed over the full method set).
                Takes method *display names*: the long config display name for config methods
                (e.g. ``"LightGBM"``, ``"TabM"``) and the method name for baselines (e.g.
                ``"TabPFN-3"``). Composes with a ``hidden_methods`` denylist, so anything hidden
                stays hidden.
            method_color_overrides: fixed color per method family in the Pareto plots, as a
                ``{display_name: color}`` map (e.g. ``{"TabPFN-3": "midnightblue"}``).
            pareto_focus_new_methods: emphasize the registered "new" methods (those added via
                ``extra_methods=`` / :meth:`register`) in every Pareto figure, in addition to the
                Pareto-front members: family color plus a boxed label instead of the muted grey
                the dominated methods get. On by default, so a TabArena and a BeyondArena eval of a
                new method render the same figures; ``False`` emphasizes the front alone.
                Plotting-only, like ``plot_only``. Forwarded as ``pareto_focus_methods`` to
                :meth:`LeaderboardReporter.eval`; a no-op when no new method is registered.
            compute_fold_similarity: rank the datasets by how consistently their folds/seeds
                agree and estimate the folds needed for a stable result, written to
                ``fold_similarity.csv``. Needs an ``output_dir``.
            fold_similarity_kwargs: forwarded to
                :meth:`bencheval.evaluator.BenchmarkEvaluator.rank_datasets_by_fold_similarity`
                (e.g. ``{"similarity": "pearson", "target_reliability": 0.95}``). Ignored unless
                ``compute_fold_similarity`` is set.
            **kwargs: forwarded to :func:`tabarena.legacy.nips2025_utils.compare.compare` and on to
                :meth:`LeaderboardReporter.eval`.

        Returns:
            The leaderboard, one row per method, as a ``pd.DataFrame`` (a single ``pd.Series`` row
            with ``return_single``). With ``return_results`` the return becomes
            ``(leaderboard, results)``.
        """
        # Deferred import: tabarena.legacy.nips2025_utils.compare imports TabArenaContext at module
        # level, which would be circular at import time.
        from tabarena.legacy.nips2025_utils.compare import compare, filter_to_valid_tasks

        if fillna == "auto":
            fillna = self.fillna_method
        if calibration_method == "auto":
            calibration_method = self.calibration_method

        if ta_results is None:
            ta_results = self.load_results(
                download_results="auto",
            )
        if exclude_leakage and not ta_results.empty:
            ta_results = ta_results[~ta_results["ta_name"].isin(self.methods_with_leakage)]
        if exclude_systems and not ta_results.empty:
            ta_results = ta_results[~ta_results["ta_name"].isin(self.systems)]
        if exclude_api and not ta_results.empty:
            ta_results = ta_results[~ta_results["ta_name"].isin(self.api_methods)]

        if new_results is not None:
            new_results = new_results.copy(deep=True)
            if "method_subtype" not in new_results.columns:
                new_results["method_subtype"] = np.nan

        df_results = pd.concat([ta_results, new_results], ignore_index=True) if new_results is not None else ta_results

        # Scope to the context's task_metadata (the single source of truth): the lower-level
        # `compare` builds the leaderboard from `df_results` alone and never drops rows by
        # task_metadata, so without this a pre-filtered task_metadata would not restrict the
        # leaderboard. No-op for a full-suite context (results already ⊆ the grid). Skipped for
        # an empty frame (no methods / new_results), which carries no dataset/fold columns.
        if filter_to_task_metadata and not df_results.empty:
            df_results = filter_to_valid_tasks(
                df_to_filter=df_results,
                df_filter=self._task_metadata_results_filter(),
            )

        kwargs = kwargs.copy()
        # Plotting-only method allowlist (forwarded to the lower-level compare -> LeaderboardReporter
        # .eval, which translates it into the hidden_methods complement). Does not affect scoring.
        if plot_only is not None:
            kwargs["plot_only"] = plot_only
        # Per-method Pareto colors (also plotting-only); forwarded to eval the same way.
        if method_color_overrides is not None:
            kwargs["method_color_overrides"] = method_color_overrides
        # Box-label the registered new methods in the Pareto figures (plotting-only). Unioned with
        # any explicit focus list so a caller can add further methods on top.
        if pareto_focus_new_methods and self._new_method_names:
            explicit = set(kwargs.get("pareto_focus_methods") or [])
            kwargs["pareto_focus_methods"] = sorted(explicit | self._new_method_names)
        df_filter, passthrough_names = self._resolve_only_valid_tasks(only_valid_tasks, new_results)
        if passthrough_names is not None:
            kwargs["only_valid_tasks"] = passthrough_names
        if df_filter is not None:
            df_results = filter_to_valid_tasks(df_to_filter=df_results, df_filter=df_filter)

        # Subset to the requested tasks here (with this context's subset predicates) — the
        # lower-level `compare` evaluates the results frame as-is.
        if isinstance(subset, str):
            subset = [subset]
        # Figure titles show "<benchmark_name>-<subset_label>" where one applies; default the
        # label from the subset expression so per-subset runs are labeled without extra plumbing.
        if subset is not None and "subset_label" not in kwargs:
            kwargs["subset_label"] = "_".join(str(s) for s in subset)
        n_results_before_scope = len(df_results)
        df_results = self.subset_results(
            df_results=df_results,
            subset=subset,
            tasks=tasks,
            datasets=datasets,
            folds=folds,
        )
        if df_results.empty and n_results_before_scope > 0:
            raise ValueError(
                f"[{self.benchmark_name}] No results remain after scoping to subset={subset!r}"
                f"{f', datasets={datasets!r}' if datasets is not None else ''}"
                f"{f', folds={folds!r}' if folds is not None else ''}"
                f"{f', tasks={tasks!r}' if tasks is not None else ''}: the scope matches none of the "
                f"{n_results_before_scope} results of the registered methods."
            )

        # TODO: only methods that exist in runs
        #  Pair with (method, suite)
        method_rename_map = self.get_method_rename_map()

        # `output_dir=None` means "I only want the leaderboard": the reporter then writes no file
        # and renders no figure
        leaderboard = compare(
            df_results=df_results,
            output_dir=Path(output_dir) if output_dir is not None else None,
            task_metadata=self.task_metadata_collection,
            tabarena_context=self,
            fillna=fillna,
            calibration_framework=calibration_method,
            score_on_val=score_on_val,
            average_seeds=average_seeds,
            remove_imputed=remove_imputed,
            leaderboard_kwargs=leaderboard_kwargs,
            method_rename_map=method_rename_map,
            figure_file_type=figure_file_type,
            compute_fold_similarity=compute_fold_similarity,
            fold_similarity_kwargs=fold_similarity_kwargs,
            benchmark_name=self.benchmark_name,
            plot=plot,
            **kwargs,
        )
        if new_methods_only or return_single:
            if not self._new_method_names:
                raise ValueError(
                    "new_methods_only/return_single=True but no new methods are registered; register "
                    "results first (e.g. via register() / extra_methods=).",
                )
            # The leaderboard was computed against all baselines; keep only the new method's row(s).
            # `df_results` is pre-rename (the rename map applies only inside scoring), so its
            # `method` column still holds the registered names tracked in `_new_method_names`.
            leaderboard = self._select_new_methods(leaderboard)
            df_results = self._select_new_methods(df_results)
        if return_single:
            if len(leaderboard) != 1:
                raise ValueError(
                    f"return_single=True but {len(leaderboard)} new-method row(s) matched the leaderboard "
                    f"(registered new methods: {sorted(self._new_method_names)}); register exactly one new method.",
                )
            leaderboard = leaderboard.iloc[0]
        if return_results:
            return leaderboard, df_results.reset_index(drop=True)
        return leaderboard

    def leaderboard(self, **kwargs) -> pd.DataFrame | pd.Series | tuple[pd.DataFrame | pd.Series, pd.DataFrame]:
        """Compute the leaderboard and return it — no files, no figures.

        The compute-only view of :meth:`compare`, which it takes every keyword of except
        ``output_dir`` / ``plot`` (``subset``, ``new_results``, ``return_results``,
        ``return_single``, ...) and returns the same thing. Use it when the leaderboard *is* the
        result.
        """
        return self.compare(output_dir=None, plot=False, **kwargs)

    def _select_new_methods(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rows of ``df`` whose method (a ``method`` column or the index) is a registered new method."""
        methods = df["method"] if "method" in df.columns else df.index.to_series()
        return df[methods.isin(self._new_method_names).to_numpy()]

    def compare_per_dataset(
        self,
        output_dir: str | Path,
        new_results: pd.DataFrame | None = None,
        ta_results: pd.DataFrame | None = None,
        **kwargs,
    ) -> dict[str, pd.DataFrame]:
        output_dir = Path(output_dir)
        if ta_results is None:
            ta_results = self.load_results(
                download_results="auto",
            )
        datasets = sorted(ta_results["dataset"].unique())
        if new_results is not None:
            new_datasets = sorted(new_results["dataset"].unique())
            datasets = sorted(datasets + [d for d in new_datasets if d not in datasets])

        outs = {}
        plot_tuning_kwargs = kwargs.pop("plot_tuning_kwargs", {})
        for dataset in datasets:
            plot_tuning_kwargs_dataset = copy.deepcopy(plot_tuning_kwargs)
            plot_tuning_kwargs_dataset["title"] = f"Dataset: {dataset}"
            outs[dataset] = self.compare(
                output_dir=output_dir / "per_dataset" / dataset,
                ta_results=ta_results,
                new_results=new_results,
                datasets=[dataset],
                plot_tuning_kwargs=plot_tuning_kwargs_dataset,
                **kwargs,
            )
        return outs

    def subset_results(
        self,
        df_results: pd.DataFrame,
        *,
        subset: list[str] | None = None,
        tasks: list[tuple[str, int]] | None = None,
        datasets: list[str] | None = None,
        folds: list[int] | None = None,
    ) -> pd.DataFrame:
        from tabarena.legacy.nips2025_utils.compare import subset_tasks

        if subset is not None or datasets is not None or folds is not None or tasks is not None:
            df_results = subset_tasks(
                df_results=df_results,
                subset=subset,
                tasks=tasks,
                datasets=datasets,
                folds=folds,
                task_metadata_og=self.task_metadata_collection,
                predicates=self.subset_predicates,
            )
        return df_results

    # ------------------------------------------------------------------ artifacts / simulation / plotting
    @staticmethod
    def _resolve_shared_task_scope(
        name: str,
        top_level: list | None,
        compare_kwargs: dict,
        tuning_trajectory_kwargs: dict,
    ) -> list | None:
        """Reduce a task-scoping argument given in up to three places to the one value both passes use.

        ``datasets`` and ``folds`` scope the compare pass and the tuning-trajectory pass alike, so
        they are accepted as top-level :meth:`generate_all_figs` arguments *and* inside either
        kwargs dict (where callers used to put them). Whichever spelling is used, the value is
        removed from the per-pass dicts and returned for both, which is what makes the two grids
        impossible to desynchronize. Disagreeing values are an error rather than a precedence rule:
        there is no reading of two different grids that keeps the outputs comparable.
        """
        sources: dict[str, list | None] = {}
        for source, kwargs in (
            ("compare_kwargs", compare_kwargs),
            ("tuning_trajectory_kwargs", tuning_trajectory_kwargs),
        ):
            if name in kwargs:
                sources[source] = kwargs.pop(name)
        if top_level is not None:
            sources[f"{name}="] = top_level

        specified = {k: v for k, v in sources.items() if v is not None}
        distinct = []
        for value in specified.values():
            if not any(value == seen for seen in distinct):
                distinct.append(value)
        if len(distinct) > 1:
            detail = ", ".join(f"{k}{v!r}" for k, v in specified.items())
            raise ValueError(
                f"Conflicting {name!r} for generate_all_figs: {detail}. The leaderboard and the "
                f"tuning trajectories must be computed over the same tasks; pass {name} once as a "
                f"generate_all_figs argument.",
            )
        return distinct[0] if distinct else None

    # FIXME: Finish this, it is WIP
    def generate_all_figs(
        self,
        output_dir,
        subsets: list[list[str] | tuple[str, list[str]]] | str = "auto",
        new_results=None,
        datasets: list[str] | None = None,
        folds: list[int] | None = None,
        compare_kwargs=None,
        tuning_trajectory_kwargs=None,
        plot_compare: bool = True,
        plot_runtime_per_method: bool = False,
        plot_tuning_trajectories: bool = False,
        save_website_leaderboard: bool = False,
        website_leaderboard_kwargs: dict | None = None,
        website_leaderboard_filename: str = "leaderboard_website.csv",
        save_composite_leaderboard: bool | None = None,
        composite_leaderboard_kwargs: dict | None = None,
        save_composite_pareto_explorer: bool | None = None,
        save_composite_trajectories_explorer: bool | None = None,
        save_explorer_hub: bool | None = None,
        save_per_dataset_explorer: bool | None = None,
        save_head_to_head_explorer: bool | None = None,
        head_to_head_methods: tuple[str, str] | None = None,
        trajectory_extra_results: pd.DataFrame | None = None,
        max_workers: int | None = None,
        static_figures: Literal["uncovered", "all"] = "uncovered",
    ) -> None:
        """Generate the compare / tuning-trajectory / runtime figures for each subset.

        ``new_results`` are the new methods compared in the leaderboard (``plot_compare``) and, by
        default, also the ``extra_results`` overlaid on the tuning-trajectory plots
        (``plot_tuning_trajectories``). Pass ``trajectory_extra_results`` to give the trajectory
        pass a *different* frame than the compare pass — e.g. show full per-config trajectories
        (multiple ``n_configs`` rows per method) on the trajectory plot while the leaderboard keeps
        the single-point method results — in one call instead of two.

        ``datasets`` and ``folds`` scope the tasks for the compare pass *and* the
        tuning-trajectory pass, which must always see the same grid. They may equivalently be
        given inside ``compare_kwargs`` / ``tuning_trajectory_kwargs``; wherever they appear they
        are hoisted and shared, and conflicting values raise. Sharing them is not cosmetic: the
        trajectory pass fills every task a method does not cover via ``fillna_metrics`` and then
        drops any method carrying an imputed row (``exclude_imputed=True``), so a trajectory grid
        wider than the leaderboard's silently deletes methods from the trajectory figures and CSVs
        while the leaderboard still reports them. ``compare``-only task scoping (``tasks``) has no
        trajectory counterpart and stays in ``compare_kwargs``.

        ``save_composite_leaderboard`` (``None`` by default: on whenever ``plot_compare`` is)
        additionally aggregates the per-subset leaderboards
        into a single composite table (rows = (method, metric), one column per subset) written to
        ``<output_dir>/composite_leaderboard.csv`` plus color-graded PNG renderings — see
        :func:`tabarena.plot.composite_leaderboard.generate_composite_leaderboard`, which
        ``composite_leaderboard_kwargs`` is forwarded to (e.g. ``sort_by``, ``top_n``,
        ``excluded_method_prefixes``, ``title``). Requires ``plot_compare=True``; the composite is
        built from the compact website format independently of ``save_website_leaderboard``.

        ``save_composite_pareto_explorer`` (``None`` by default: on whenever ``plot_compare`` is)
        additionally writes ``<output_dir>/pareto_front_explorer.html``, one interactive Pareto
        explorer over every subset with a selector for the subset to view, from the per-subset
        ``pareto_front_points.csv`` the compare pass wrote (a subset without them is left out).

        ``save_composite_trajectories_explorer`` (``None`` by default: on whenever ``plot_tuning_trajectories``
        is) likewise writes ``<output_dir>/tuning_trajectories_explorer.html``, one tuning-trajectories explorer
        over every subset, from the per-subset ``tuning_trajectories/tuning_trajectories.csv``, and
        ``<output_dir>/tuning_diagnostics_explorer.html`` from the per-subset ``tuning_diagnostics.csv``.

        ``save_explorer_hub`` (``None`` by default: on whenever ``plot_compare`` or
        ``plot_tuning_trajectories`` is) writes ``<output_dir>/explorers.html``, one page with a tab per
        explorer the run wrote: the composite pages, and per subset the per-dataset, head-to-head and
        win-rate pages with a subset picker (see
        :func:`tabarena.plot.interactive.explorer_hub.build_explorer_hub_html`). The composite leaderboard's
        interactive table, ``composite_leaderboard_explorer.html``, is written with the composite itself.

        ``static_figures`` (``"uncovered"`` by default) leaves out the static figures an interactive page
        shows and exports: each subset's four ``pareto_front_*`` figures (``pareto_front_explorer.html``), its
        win-rate matrix figure (``winrate_explorer.html``), and the tuning-trajectory figures
        (``tuning_trajectories_explorer.html`` and ``tuning_diagnostics_explorer.html``). ``"all"`` writes them
        too. Static figures with no interactive page (the tuning-impact bar plots, the composite leaderboard) are
        written either way.

        ``save_per_dataset_explorer`` (``None`` by default: on whenever ``plot_compare`` is) additionally writes
        each subset's ``<suffix>/per_dataset_explorer.html``, the leaderboard website's "Dataset by dataset"
        browser: one row per dataset with a contender's error, rank and improvability against the field (opening
        on the subset's leader), filters by task and size, and for a selected dataset its ranking. It is built
        from the ``results_per_split.csv`` and ``method_info.csv`` the compare pass wrote (methods of
        ``new_results`` appear under their own names); with ``plot_tuning_trajectories`` the trajectory pass also
        computes each dataset's tuning trajectories (``per_dataset_trajectories``), which the browser charts for
        the selected dataset. See :func:`tabarena.plot.interactive.per_dataset_explorer.build_per_dataset_explorer_html`.

        ``save_head_to_head_explorer`` (``None`` by default: on whenever ``plot_compare`` is) additionally writes each
        subset's ``<suffix>/head_to_head_explorer.html``: two methods the reader picks (opening on the subset's top
        two) compared dataset by dataset, with the margin between their errors, their rank difference and a
        signed-rank test over each dataset's splits, every one of them sortable. Built from the same files as the
        per-dataset browser. ``head_to_head_methods`` names the two methods (as the leaderboard names them) every
        subset's page opens on instead. See
        :func:`tabarena.plot.interactive.head_to_head_explorer.build_head_to_head_explorer_html`.

        ``max_workers`` parallelizes the per-subset passes across processes (capped at the subset
        count; 1 = sequential). ``None`` (the default) uses one process per available CPU less one,
        leaving a core for everything else. Each subset's compare/plots are independent and write to
        their own directory, so they compose freely; processes (not threads) because the passes are
        CPU-bound (Elo bootstrap, plotting) and matplotlib is not thread-safe. Requires the context
        (and any results frames passed in) to be picklable -- pass ``max_workers=1`` for a context
        that is not.
        """
        if compare_kwargs is None:
            compare_kwargs = {}
        if tuning_trajectory_kwargs is None:
            tuning_trajectory_kwargs = {}
        if static_figures not in ("uncovered", "all"):
            raise ValueError(f"static_figures must be 'uncovered' or 'all', not {static_figures!r}")
        # Explicit `compare_kwargs` / `tuning_trajectory_kwargs` entries win.
        compare_kwargs = {"static_figures": static_figures, **compare_kwargs}
        tuning_trajectory_kwargs = {"static_figures": static_figures, **tuning_trajectory_kwargs}
        if website_leaderboard_kwargs is None:
            website_leaderboard_kwargs = {}
        # Hoist the shared task scope out of either kwargs dict so both passes get the same grid.
        datasets = self._resolve_shared_task_scope(
            "datasets",
            datasets,
            compare_kwargs,
            tuning_trajectory_kwargs,
        )
        folds = self._resolve_shared_task_scope(
            "folds",
            folds,
            compare_kwargs,
            tuning_trajectory_kwargs,
        )
        if save_composite_leaderboard and not plot_compare:
            raise ValueError(
                "save_composite_leaderboard=True requires plot_compare=True: the composite is "
                "aggregated from the per-subset leaderboards computed by the compare pass.",
            )
        if save_per_dataset_explorer and not plot_compare:
            raise ValueError(
                "save_per_dataset_explorer=True requires plot_compare=True: the browser reads the per-split "
                "results the compare pass writes.",
            )
        if save_head_to_head_explorer and not plot_compare:
            raise ValueError(
                "save_head_to_head_explorer=True requires plot_compare=True: the browser reads the per-split "
                "results the compare pass writes.",
            )
        if save_per_dataset_explorer is None:
            save_per_dataset_explorer = plot_compare
        if save_head_to_head_explorer is None:
            save_head_to_head_explorer = plot_compare
        if save_per_dataset_explorer and plot_tuning_trajectories:
            tuning_trajectory_kwargs = {"per_dataset_trajectories": True, **tuning_trajectory_kwargs}
        # Default to writing it whenever the leaderboards it aggregates are being produced, rather
        # than making a trajectories-only run (`plot_compare=False`) fail on a default it never set.
        if save_composite_leaderboard is None:
            save_composite_leaderboard = plot_compare
        if save_composite_pareto_explorer is None:
            save_composite_pareto_explorer = plot_compare
        if save_composite_trajectories_explorer is None:
            save_composite_trajectories_explorer = plot_tuning_trajectories
        if save_explorer_hub is None:
            save_explorer_hub = plot_compare or plot_tuning_trajectories
        if subsets == "auto":
            subsets = self._default_subsets
        output_dir = Path(output_dir)

        subset_fig_kwargs = dict(
            output_dir=output_dir,
            new_results=new_results,
            datasets=datasets,
            folds=folds,
            compare_kwargs=compare_kwargs,
            tuning_trajectory_kwargs=tuning_trajectory_kwargs,
            plot_compare=plot_compare,
            plot_runtime_per_method=plot_runtime_per_method,
            plot_tuning_trajectories=plot_tuning_trajectories,
            save_website_leaderboard=save_website_leaderboard,
            website_leaderboard_kwargs=website_leaderboard_kwargs,
            website_leaderboard_filename=website_leaderboard_filename,
            collect_composite=save_composite_leaderboard,
            save_per_dataset_explorer=save_per_dataset_explorer,
            save_head_to_head_explorer=save_head_to_head_explorer,
            head_to_head_methods=head_to_head_methods,
            trajectory_extra_results=trajectory_extra_results,
        )
        if max_workers is None:
            max_workers = _default_max_workers()
        max_workers = max(1, min(max_workers, len(subsets)))
        if max_workers == 1:
            subset_results = [self._generate_subset_figs(subset, **subset_fig_kwargs) for subset in subsets]
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                subset_results = list(
                    executor.map(functools.partial(self._generate_subset_figs, **subset_fig_kwargs), subsets)
                )

        # Per-subset compact website-format leaderboards collected for the composite,
        # keyed by the subset's output suffix (= its column name in the composite).
        composite_inputs: dict[str, pd.DataFrame] = {
            output_suffix: lb_compact for output_suffix, lb_compact in subset_results if lb_compact is not None
        }
        if save_composite_leaderboard and composite_inputs:
            from tabarena.plot.composite_leaderboard import generate_composite_leaderboard

            # The title follows this context's benchmark unless the caller names one explicitly.
            composite_kwargs = dict(composite_leaderboard_kwargs or {})
            composite_kwargs.setdefault("title", f"{self.benchmark_name} Leaderboard")
            composite_kwargs.setdefault("system_names", system_display_names(self.method_metadata_collection.info()))
            generate_composite_leaderboard(
                leaderboards=composite_inputs,
                output_dir=output_dir,
                **composite_kwargs,
            )
        if save_composite_pareto_explorer:
            self._save_composite_pareto_explorer(output_dir, [suffix for suffix, _ in subset_results])
        if save_composite_trajectories_explorer:
            self._save_composite_trajectories_explorer(output_dir, [suffix for suffix, _ in subset_results])
            self._save_composite_diagnostics_explorer(output_dir, [suffix for suffix, _ in subset_results])
        if save_explorer_hub:
            from tabarena.plot.interactive.explorer_hub import build_explorer_hub_html

            build_explorer_hub_html(
                output_dir,
                subsets=[suffix for suffix, _ in subset_results],
                page_title=f"{self.benchmark_name} explorers",
                strip_lite=(composite_leaderboard_kwargs or {}).get("strip_lite"),
            )

    def _save_composite_pareto_explorer(self, output_dir: Path, suffixes: list[str]) -> Path | None:
        """``<output_dir>/pareto_front_explorer.html``: the subsets' Pareto points (each subset's
        ``<suffix>/pareto_front_points.csv``) on one explorer page, with a selector for the subset to
        view, in ``suffixes``' order. Returns the page, or ``None`` when no subset wrote points.
        """
        from tabarena.plot.interactive.pareto_explorer import build_pareto_explorer_html

        composite = _composite_points(output_dir, suffixes, "pareto_front_points.csv")
        if composite is None:
            return None
        points, subsets = composite
        return build_pareto_explorer_html(
            points=points,
            subsets=subsets,
            save_path=output_dir / "pareto_front_explorer.html",
            page_title=f"{self.benchmark_name} Pareto explorer",
        )

    def _save_composite_trajectories_explorer(self, output_dir: Path, suffixes: list[str]) -> Path | None:
        """``<output_dir>/tuning_trajectories_explorer.html``: the subsets' tuning trajectories (each subset's
        ``<suffix>/tuning_trajectories/tuning_trajectories.csv``) on one trajectories explorer page, with a selector
        for the subset to view, in ``suffixes``' order. Returns the page, or ``None`` when no subset wrote any.
        """
        from tabarena.plot.interactive.pareto_explorer import build_pareto_explorer_html

        composite = _composite_points(output_dir, suffixes, "tuning_trajectories/tuning_trajectories.csv")
        if composite is None:
            return None
        points, subsets = composite
        return build_pareto_explorer_html(
            points=points,
            mode="trajectory",
            subsets=subsets,
            # Mirrored against the Pareto explorer, as on the subsets' own pages.
            chips_side="right",
            save_path=output_dir / "tuning_trajectories_explorer.html",
            page_title=f"{self.benchmark_name} tuning trajectories",
        )

    def _save_composite_diagnostics_explorer(self, output_dir: Path, suffixes: list[str]) -> Path | None:
        """``<output_dir>/tuning_diagnostics_explorer.html``: the subsets' tuning diagnostics (each subset's
        ``<suffix>/tuning_trajectories/tuning_diagnostics.csv``) on one diagnostics explorer page, with a selector for
        the subset to view, in ``suffixes``' order. Returns the page, or ``None`` when no subset wrote any.
        """
        from tabarena.plot.tuning_trajectories.plot_pareto_over_tuning_time import build_tuning_diagnostics_explorer

        composite = _composite_points(output_dir, suffixes, "tuning_trajectories/tuning_diagnostics.csv")
        if composite is None:
            return None
        points, subsets = composite
        return build_tuning_diagnostics_explorer(
            points,
            subsets=subsets,
            save_path=output_dir / "tuning_diagnostics_explorer.html",
            page_title=f"{self.benchmark_name} tuning diagnostics",
        )

    def _generate_subset_figs(
        self,
        subset: list[str] | tuple[str, list[str]] | str | None,
        *,
        output_dir: Path,
        new_results,
        datasets: list[str] | None,
        folds: list[int] | None,
        compare_kwargs: dict,
        tuning_trajectory_kwargs: dict,
        plot_compare: bool,
        plot_runtime_per_method: bool,
        plot_tuning_trajectories: bool,
        save_website_leaderboard: bool,
        website_leaderboard_kwargs: dict,
        website_leaderboard_filename: str,
        collect_composite: bool,
        save_per_dataset_explorer: bool = False,
        save_head_to_head_explorer: bool = False,
        head_to_head_methods: tuple[str, str] | None = None,
        trajectory_extra_results: pd.DataFrame | None = None,
    ) -> tuple[str, pd.DataFrame | None]:
        """One subset's pass of :meth:`generate_all_figs` (compare + figures under
        ``output_dir/<suffix>/``). Returns ``(output_suffix, compact_leaderboard_or_None)`` —
        the subset's composite-leaderboard input when ``collect_composite`` and the compare
        pass produced a leaderboard. Self-contained so subsets can run in worker processes.
        """
        output_suffix = None
        if subset is None:
            subset = []
        if isinstance(subset, tuple):
            assert len(subset) == 2
            output_suffix, subset = subset
        if isinstance(subset, str):
            subset = [subset]
        if isinstance(subset, list):
            if output_suffix is None:
                output_suffix = "all" if not subset else "&".join(subset)
        else:
            raise ValueError(f"Unknown subset: {subset!r}")
        output_dir_subset = output_dir / output_suffix

        lb_compact = None
        lb_df = None
        # FIXME: new_results
        if plot_compare:
            lb_df = self.compare(
                output_dir=output_dir_subset,
                subset=subset,
                new_results=new_results,
                subset_label=output_suffix,
                datasets=datasets,
                folds=folds,
                **compare_kwargs,
            )
            if save_website_leaderboard and lb_df is not None:
                lb_website = self.leaderboard_to_website_format(
                    leaderboard=lb_df,
                    **website_leaderboard_kwargs,
                )
                output_dir_subset.mkdir(parents=True, exist_ok=True)
                lb_website.to_csv(
                    output_dir_subset / website_leaderboard_filename,
                    index=False,
                )
            if collect_composite and lb_df is not None:
                # Always the compact format — the composite reads its metric
                # columns (Elo / Impro%) from it, regardless of what format
                # `website_leaderboard_kwargs` chose for the saved CSVs. The
                # `[X% IMPUTED]` name suffix stays off: the composite aligns
                # subsets by method name, and the imputation rate differs per
                # subset, so a suffixed name fragments one method into
                # per-subset rows that never join.
                lb_compact = self.leaderboard_to_website_format(
                    leaderboard=lb_df,
                    compact=True,
                    include_imputed_in_name=False,
                )
        if plot_tuning_trajectories:
            self.plot_tuning_trajectories(
                save_path=output_dir_subset / "tuning_trajectories",
                subset=subset,
                extra_results=trajectory_extra_results if trajectory_extra_results is not None else new_results,
                datasets=datasets,
                folds=folds,
                **tuning_trajectory_kwargs,
            )
        if plot_runtime_per_method:
            self.plot_runtime_per_method(
                save_path=output_dir_subset / "ablation" / "all-runtimes",
                # new_results=new_results,
                subset=subset,
            )
        if save_per_dataset_explorer and plot_compare:
            # After the trajectory pass, whose per-dataset frame the browser charts.
            self._save_per_dataset_explorer(output_dir_subset, leaderboard=lb_df, subset_label=output_suffix)
        if save_head_to_head_explorer and plot_compare:
            self._save_head_to_head_explorer(
                output_dir_subset,
                leaderboard=lb_df,
                subset_label=output_suffix,
                methods=head_to_head_methods,
                average_seeds=bool(compare_kwargs.get("average_seeds", False)),
            )
        return output_suffix, lb_compact

    @property
    def _per_dataset_size_buckets(self) -> list[tuple[str, str, float]] | None:
        """The per-dataset browser's size filter, ``(key, label, max_train_rows)`` per size subset of this arena.

        See `build_per_dataset_explorer_html`; None: TabArena's small / medium / large.
        """
        return None

    def _save_per_dataset_explorer(
        self,
        output_dir_subset: Path,
        *,
        leaderboard: pd.DataFrame | None,
        subset_label: str,
    ) -> Path | None:
        """``<output_dir_subset>/per_dataset_explorer.html``, the dataset-by-dataset browser over the subset's
        ``results_per_split.csv`` and ``method_info.csv`` (see :meth:`generate_all_figs`), opening on
        ``leaderboard``'s leader. Returns the page, or ``None`` when the compare pass wrote neither file.
        """
        from tabarena.plot.interactive.per_dataset_explorer import (
            PER_DATASET_TRAJECTORIES_FILE,
            build_per_dataset_explorer_html,
        )
        from tabarena.website.process_artifacts_to_website import leader_name

        results_path = output_dir_subset / "results_per_split.csv"
        method_info_path = output_dir_subset / "method_info.csv"
        if not (results_path.is_file() and method_info_path.is_file()):
            return None
        method_info = pd.read_csv(method_info_path)
        # A method without metadata (one of `new_results`) is shown under its own name.
        unnamed = method_info["display_name"].isna() & method_info["config_type"].isna()
        method_info.loc[unnamed, "display_name"] = method_info.loc[unnamed, "method"]
        trajectories = sorted((output_dir_subset / "tuning_trajectories").rglob(PER_DATASET_TRAJECTORIES_FILE))
        contender = None
        if leaderboard is not None and not leaderboard.empty:
            contender = leader_name(self.leaderboard_to_website_format(leaderboard=leaderboard))
        return build_per_dataset_explorer_html(
            results_per_split=pd.read_csv(results_path, low_memory=False),
            method_info=method_info,
            trajectories=pd.read_csv(trajectories[0]) if trajectories else None,
            dataset_metadata=self.task_metadata_collection.per_dataset_frame(),
            default_contender=contender,
            size_buckets=self._per_dataset_size_buckets,
            save_path=output_dir_subset / "per_dataset_explorer.html",
            page_title=f"{self.benchmark_name} per-dataset results — {subset_label}",
        )

    def _save_head_to_head_explorer(
        self,
        output_dir_subset: Path,
        *,
        leaderboard: pd.DataFrame | None,
        subset_label: str,
        methods: tuple[str, str] | None = None,
        average_seeds: bool = False,
    ) -> Path | None:
        """``<output_dir_subset>/head_to_head_explorer.html``, two methods compared dataset by dataset over the
        subset's ``results_per_split.csv`` and ``method_info.csv`` (see :meth:`generate_all_figs`), opening on
        ``methods`` or else ``leaderboard``'s top two, its Elo, ranks, improvability and win rates averaging seeds per
        dataset when ``average_seeds`` (as the compare pass did). Returns the page, or ``None`` when the compare pass
        wrote neither file.
        """
        from tabarena.plot.interactive.head_to_head_explorer import build_head_to_head_explorer_html
        from tabarena.website.process_artifacts_to_website import leader_names

        results_path = output_dir_subset / "results_per_split.csv"
        method_info_path = output_dir_subset / "method_info.csv"
        if not (results_path.is_file() and method_info_path.is_file()):
            return None
        method_info = pd.read_csv(method_info_path)
        # A method without metadata (one of `new_results`) is shown under its own name.
        unnamed = method_info["display_name"].isna() & method_info["config_type"].isna()
        method_info.loc[unnamed, "display_name"] = method_info.loc[unnamed, "method"]
        leaders: list[str] = list(methods) if methods else []
        if not leaders and leaderboard is not None and not leaderboard.empty:
            leaders = leader_names(self.leaderboard_to_website_format(leaderboard=leaderboard), 2)
        return build_head_to_head_explorer_html(
            results_per_split=pd.read_csv(results_path, low_memory=False),
            method_info=method_info,
            dataset_metadata=self.task_metadata_collection.per_dataset_frame(),
            method_a=leaders[0] if leaders else None,
            method_b=leaders[1] if len(leaders) > 1 else None,
            size_buckets=self._per_dataset_size_buckets,
            save_path=output_dir_subset / "head_to_head_explorer.html",
            page_title=f"{self.benchmark_name} head-to-head — {subset_label}",
            # The page's Elo pins the method the leaderboard pins at 1000, and averages seeds when its compare did.
            elo_calibration=self.calibration_method,
            average_seeds=average_seeds,
        )

    def load_repo(
        self,
        methods: list[str | MethodMetadata] | None = None,
        config_fallback: str | None = None,
        max_workers: int | None = 16,
        download_processed: str | bool = "auto",
    ) -> EvaluationRepositoryCollection:
        """Load each method's processed artifacts and combine them into a collection.

        ``download_processed`` is forwarded to each method's
        :meth:`~tabarena.models._method_metadata.MethodMetadata.load_processed` as ``download``:
        ``"auto"`` (the default) fetches a method's processed artifacts from its remote store only
        when they are missing locally, ``True`` always fetches them first, ``False`` never
        downloads.

        Methods load in a thread pool of ``max_workers`` (capped at the method count; pass
        ``None`` or ``1`` to load sequentially). Loading is dominated by per-file filesystem
        round trips — predictions are memmapped, not read — so overlapping the I/O across
        methods gives a near-linear speedup on network filesystems (e.g. NFS).

        The per-task label files are the same in every method's artifact, so they are read
        through one :class:`~tabarena.simulation.label_cache.LabelFileCache`: the first method
        loads alone and parses them, the remaining methods (in the pool) only verify each
        file's zip content signature and reuse the parsed frames.
        """
        from tabarena.simulation.label_cache import shared_label_files

        if methods is None:
            methods = self.methods
        metadatas = [
            method if isinstance(method, MethodMetadata) else self.method_metadata(method=method) for method in methods
        ]
        max_workers = max(1, min(max_workers if max_workers is not None else 1, len(metadatas)))

        def load(metadata: MethodMetadata) -> EvaluationRepository:
            return metadata.load_processed(download=download_processed)

        with shared_label_files():
            if max_workers == 1:
                repos = [load(metadata) for metadata in metadatas]
            else:
                repos = [load(metadatas[0])]
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    repos += list(executor.map(load, metadatas[1:]))
        return EvaluationRepositoryCollection(repos=repos, config_fallback=config_fallback)

    # FIXME: This is a hacky approach, refactor
    def generate_hpo_trajectories(
        self,
        methods: list[str | MethodMetadata],
        n_configs: list[int | None] | str = "auto",
        seeds: int | list[int] = 20,
        n_iterations: int = 40,
        default_method: str | None = None,
        always_include_default: bool = True,
        fixed_configs: list[str] | None = None,
        fit_order: Literal["original", "random"] = "random",
        time_limit: float | None = None,
        backend: Literal["ray", "native"] = "ray",
        repo: EvaluationRepository | None = None,
        folds: list[int] | None = None,
        ta_name: str | None = None,
        ta_suite: str | None = None,
        display_name: str | None = None,
    ) -> pd.DataFrame:
        methods: list[MethodMetadata] = [
            m if isinstance(m, MethodMetadata) else self.method_metadata(m) for m in methods
        ]
        if repo is None:
            repo = self.load_repo(methods=methods)
            if folds is not None:
                repo = repo.subset(folds=folds)
        if not default_method:
            default_method = methods[0]
        else:
            for method in methods:
                if method.method == default_method:
                    default_method = method
                    break
        hpo_trajectory = MethodSimulator(default_method).generate_hpo_trajectories(
            n_configs=n_configs,
            repo=repo,
            seeds=seeds,
            n_iterations=n_iterations,
            always_include_default=always_include_default,
            fixed_configs=fixed_configs,
            fit_order=fit_order,
            time_limit=time_limit,
            backend=backend,
            config_type=repo.config_types(),
            cache=False,
        )

        hpo_trajectory["ta_name"] = ta_name
        hpo_trajectory["ta_suite"] = ta_suite
        hpo_trajectory["display_name"] = display_name
        return hpo_trajectory

    # TODO: Refine this
    def generate_portfolio_trajectories(
        self,
        configs: list[str],
        config_fallback: str | None = None,
        n_configs: list[int | None] | str = "auto",
        seeds: int | list[int] = 1,
        n_iterations: int = 40,
        fit_order: Literal["original", "random"] = "original",
        time_limit: float | None = None,
        methods: str | None = None,
        repo: EvaluationRepository | None = None,
        folds: list[int] | None = None,
        name: str | None = None,
        ta_name: str | None = None,
        ta_suite: str | None = None,
        display_name: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Given a list of configs, compute the tuning trajectories
        for the first N configs for each N in n_configs.
        """
        if n_configs == "auto":
            n_configs = [
                1,
                2,
                5,
                10,
                25,
                50,
                100,
                150,
                None,  # all configs
            ]
        if isinstance(seeds, int):
            seeds = list(range(seeds))

        if repo is None:
            if methods is not None:
                methods: list[MethodMetadata] = [
                    m if isinstance(m, MethodMetadata) else self.method_metadata(m) for m in methods
                ]
            repo = self.load_repo(methods=methods, config_fallback=config_fallback)

        # Keep the fallback config's data in the subset: without it, tasks where a
        # portfolio config is missing crash on the fallback runtime/metrics lookup.
        # When no explicit config_fallback is passed, the passed-in repo's own fallback
        # (set at construction) must survive the subset for the same reason.
        if config_fallback is None:
            config_fallback = repo._config_fallback
        configs_w_fallback = copy.deepcopy(configs)
        if config_fallback is not None:
            if config_fallback not in configs_w_fallback:
                configs_w_fallback.append(config_fallback)
            repo.set_config_fallback(config_fallback=config_fallback)
        repo = repo.subset(configs=configs_w_fallback, folds=folds)

        df_results_hpo_lst = []

        n_config_total = len(configs)

        n_configs = [n_config if n_config is not None else n_config_total for n_config in n_configs]
        n_configs = [n_config for n_config in n_configs if n_config <= n_config_total]
        n_configs = sorted(set(n_configs))

        for n_config in n_configs:
            print(f"Running n_config={n_config}")
            for seed in seeds:
                df_results_hpo = self.simulate_portfolio_from_configs(
                    n_iterations=n_iterations,
                    configs=configs[:n_config],
                    repo=repo,
                    folds=folds,
                    seed=seed,
                    fit_order=fit_order,
                    time_limit=time_limit,
                    **kwargs,
                )

                if name is not None:
                    df_results_hpo["method"] = f"HPO-N{n_config}-{name}"
                df_results_hpo["n_configs"] = n_config
                df_results_hpo["n_iterations"] = n_iterations
                df_results_hpo_lst.append(df_results_hpo)
        hpo_trajectory = pd.concat(df_results_hpo_lst, ignore_index=True)

        hpo_trajectory["ta_name"] = ta_name
        hpo_trajectory["ta_suite"] = ta_suite
        hpo_trajectory["display_name"] = display_name

        return hpo_trajectory

    def generate_portfolio_trajectories_per(
        self,
        portfolios: dict[str, list[str]],
        *,
        name: str,
        config_fallback: str | None = None,
        n_configs: list[int | None] | str = "auto",
        seeds: int | list[int] = 1,
        n_iterations: int = 40,
        fit_order: Literal["original", "random"] = "original",
        time_limit: float | None = None,
        repo: EvaluationRepository | None = None,
        folds: list[int] | None = None,
        ta_name: str | None = None,
        ta_suite: str | None = None,
        display_name: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Per-dataset analogue of :meth:`generate_portfolio_trajectories`.

        Where :meth:`generate_portfolio_trajectories` takes a single global ordered ``configs``
        list, this takes a per-dataset mapping ``portfolios`` (dataset -> ordered config list, e.g.
        the leave-one-out portfolio each dataset selected). For each ``N`` in ``n_configs`` it
        evaluates every dataset's *first ``N``* configs as an ensemble (via
        :meth:`simulate_portfolio_from_configs_per`) and tags the result with ``n_configs=N``.

        All ``N`` share the same ``method`` (== ``name``), so the rows form a single tuning
        trajectory under the ``extra_results`` convention consumed by ``plot_tuning_trajectories``
        (each point ensembles a prefix of the order — first config, first two, ...). Because the
        ensemble's ``time_train_s`` is the cumulative cost of the considered configs, the trajectory
        directly reflects the config *ordering* — which is what makes two orderings of the same set
        (identical final point, different anytime curve) comparable.
        """
        if n_configs == "auto":
            n_configs = [1, 2, 5, 10, 25, 50, 100, 150, None]
        if isinstance(seeds, int):
            seeds = list(range(seeds))

        datasets = list(portfolios)
        all_configs = sorted({config for configs in portfolios.values() for config in configs})

        if repo is None:
            repo = self.load_repo(config_fallback=config_fallback)

        configs_w_fallback = list(all_configs)
        if config_fallback is not None:
            if config_fallback not in configs_w_fallback:
                configs_w_fallback.append(config_fallback)
            repo.set_config_fallback(config_fallback=config_fallback)
        repo = repo.subset(configs=configs_w_fallback, datasets=datasets, folds=folds)

        max_n_configs = max(len(configs) for configs in portfolios.values())
        n_configs = [n_config if n_config is not None else max_n_configs for n_config in n_configs]
        n_configs = sorted({min(n_config, max_n_configs) for n_config in n_configs})

        # The (dataset, fold) tasks to evaluate, taken from the (subset) repo.
        dataset_folds = [(dataset, fold) for dataset in datasets for fold in repo.dataset_to_folds(dataset)]

        df_trajectory_lst = []
        for n_config in n_configs:
            print(f"Running n_config={n_config}")
            for seed in seeds:
                df_info = pd.DataFrame(
                    [
                        {"dataset": dataset, "fold": fold, "configs": portfolios[dataset][:n_config]}
                        for dataset, fold in dataset_folds
                    ]
                )
                df_results = self.simulate_portfolio_from_configs_per(
                    df_info=df_info,
                    repo=repo,
                    n_iterations=n_iterations,
                    fit_order=fit_order,
                    seed=seed,
                    time_limit=time_limit,
                    **kwargs,
                )
                df_results["n_configs"] = n_config
                df_results["n_iterations"] = n_iterations
                df_results["seed"] = seed
                df_trajectory_lst.append(df_results)

        trajectory = pd.concat(df_trajectory_lst, ignore_index=True)
        trajectory["method"] = name
        trajectory["ta_name"] = ta_name
        trajectory["ta_suite"] = ta_suite
        trajectory["display_name"] = display_name
        return trajectory

    def combine_hpo(
        self,
        methods: list[str],
        new_config_type: str,
        ta_name: str,
        ta_suite: str,
        method_default: str | None = None,
        repo: EvaluationRepository | None = None,
        n_configs: int | None = None,
        time_limit: float | None = None,
        fit_order: Literal["original", "random"] = "original",
        default_always_first: bool = True,
        seed: int = 0,
    ) -> InMemoryMethodMetadata:
        """Perform HPO across multiple methods, pooling all of their configs into one family.

        ``methods`` may be registered method names (resolved to their ``config_type``) and/or
        raw ``config_type`` strings; ``run_hpo`` selects the configs of every named family from
        ``repo`` (defaulting to ``self.load_repo(methods=methods)``) and tunes/ensembles over the
        union. ``method_default`` (the first method if unset) supplies the always-first default
        config.

        Returns the pooled family as an :class:`InMemoryMethodMetadata` (method/config_type
        ``new_config_type``, suite ``ta_suite``) whose in-memory results hold the default / tuned
        / tuned+ensemble rows. Register it via ``extra_methods=`` / :meth:`register` so it flows
        through :meth:`compare` and the leaderboard like any method (e.g.
        ``ContextCls(extra_methods=[combined], only_valid_tasks=True).compare(...)``); call
        ``.load_results()`` for the raw frame.
        """
        if method_default is None:
            method_default = methods[0]
        if repo is None:
            repo = self.load_repo(methods=methods)

        config_type_default = self.method_metadata(method_default).config_type
        simulator = RepoSimulator(repo=repo, backend=self.backend)
        config_default = simulator._config_default(config_type=config_type_default, use_first_if_missing=True)
        if config_default is not None:
            default = simulator.run_config_default(model_type=config_type_default)
            default = default.rename(columns={"framework": "method"})
            default["ta_name"] = ta_name
            default["ta_suite"] = ta_suite
            default["config_type"] = new_config_type
            default["method"] = f"{new_config_type} (default)"
        else:
            default = None

        fixed_configs = [config_default] if default_always_first and config_default else None

        tuned = self.run_hpo(
            method=methods,
            repo=repo,
            n_iterations=1,
            n_configs=n_configs,
            time_limit=time_limit,
            fit_order=fit_order,
            seed=seed,
            fixed_configs=fixed_configs,
        )

        tuned_ens = self.run_hpo(
            method=methods,
            repo=repo,
            n_iterations=40,
            n_configs=n_configs,
            time_limit=time_limit,
            fit_order=fit_order,
            seed=seed,
            fixed_configs=fixed_configs,
        )

        tuned["ta_name"] = ta_name
        tuned["ta_suite"] = ta_suite
        tuned["config_type"] = new_config_type
        tuned["method"] = f"{new_config_type} (tuned)"
        tuned_ens["ta_name"] = ta_name
        tuned_ens["ta_suite"] = ta_suite
        tuned_ens["config_type"] = new_config_type
        tuned_ens["method"] = f"{new_config_type} (tuned + ensemble)"

        results = pd.concat(
            [
                default,
                tuned,
                tuned_ens,
            ],
            ignore_index=True,
        )
        # `method_metadata` is a per-row dict of run knobs (n_iterations/n_configs/...) that the
        # leaderboard never reads and parquet can't serialize; drop it so the family's results
        # frame is a clean, persistable results artifact.
        results = results.drop(columns=["method_metadata"], errors="ignore")
        # No repo is attached: the pooled family's configs belong to the *constituent* families
        # (the config_types in `methods`), not to `new_config_type`, so there is no coherent
        # processed repo for it — it is a results-only method. Attaching the merged repo would
        # mislead repo-backed MethodMetadata logic (e.g. MethodSimulator.get_config_default keyed
        # on this family's config_type, which the merged repo does not contain).
        return InMemoryMethodMetadata.from_results_df(
            results,
            method=new_config_type,
            suite=ta_suite,
            config_type=new_config_type,
            # The pooled family ran under its constituents' protocol (`mixed` when they disagree).
            validation_protocol=infer_validation_protocol(
                self.method_metadata(m).validation_protocol if isinstance(m, str) else None for m in methods
            ),
        )

    def run_hpo(
        self,
        method: str | list[str],
        repo: EvaluationRepository = None,
        n_iterations: int = 40,
        n_configs: int | None = None,
        time_limit: float | None = None,
        fit_order: Literal["original", "random"] = "original",
        seed: int = 0,
        **kwargs,
    ) -> pd.DataFrame:
        if not isinstance(method, list):
            method = [method]
        valid_methods = self.methods
        if repo is None:
            repo = self.load_repo(methods=method)
        method_new = []
        for m in method:
            if m in valid_methods:
                method_metadata = self.method_metadata(method=m)
                config_type = method_metadata.config_type
            else:
                config_type = m
            method_new.append(config_type)
        method = method_new
        if len(method) == 1:
            method = method[0]
        simulator = RepoSimulator(repo=repo, backend=self.backend)
        df_results_family_hpo = simulator.run_ensemble_config_type(
            config_type=method,
            n_iterations=n_iterations,
            n_configs=n_configs,
            time_limit=time_limit,
            fit_order=fit_order,
            seed=seed,
            **kwargs,
        )
        df_results_family_hpo = df_results_family_hpo.rename(
            columns={
                "framework": "method",
            }
        )
        name = "HPO"
        if n_configs is not None:
            name += f"-N{n_configs}"
        name += f"-{method}"
        df_results_family_hpo["method"] = name
        return df_results_family_hpo

    # FIXME: WIP
    def _run_compare_pca(
        self,
        configs: list[str] | None = None,
        repo: EvaluationRepository | None = None,
        config_fallback: str | None = None,
    ):
        if repo is None:
            repo = self.load_repo(config_fallback=config_fallback)
        if configs is None:
            configs = [
                MethodSimulator(m).get_config_default()
                for m in self.method_metadata_collection.method_metadata_lst
                if m.method_type == "config"
            ]

        simulator = RepoSimulator(repo=repo, backend=self.backend)
        simulator.repo_metrics.compute_avg_config_prediction_delta(configs=configs)

    def simulate_portfolio_from_configs(
        self,
        configs: list[str],
        config_fallback: str | None = None,
        repo: EvaluationRepositoryCollection = None,
        **kwargs,
    ):
        if repo is None:
            repo = self.load_repo(config_fallback=config_fallback)
        simulator = RepoSimulator(repo=repo, backend=self.backend)

        results = simulator.evaluate_ensembles(
            configs=configs,
            **kwargs,
        )

        return results.rename(columns={"framework": "method"})

    def simulate_portfolio_from_configs_per(
        self,
        df_info: pd.DataFrame,
        config_fallback: str | None = None,
        repo: EvaluationRepositoryCollection = None,
        **kwargs,
    ):
        if repo is None:
            repo = self.load_repo(config_fallback=config_fallback)
        simulator = RepoSimulator(repo=repo, backend=self.backend)

        results = simulator.evaluate_ensembles_per(
            df_info=df_info,
            **kwargs,
        )

        return results.rename(columns={"framework": "method"})

    def simulate_portfolio_search(
        self,
        methods: list[str],
        config_fallback: str,
        result_baselines: pd.DataFrame,
        repo: EvaluationRepositoryCollection = None,
        config_types: list[str] | None = None,
        selected_types: list[str] | None = None,
        n_portfolio: int = 25,
        n_ensemble: int = 40,
        time_limit: float | None = 14400,
        average_seeds: bool = False,
    ):
        if repo is None:
            repo = self.load_repo(methods=methods, config_fallback=config_fallback)
        if config_types is None:
            config_types = repo.config_types()
        simulator = RepoSimulator(repo=repo, backend=self.backend)

        simulator.run_portfolio_search(
            model_types=config_types,
            selected_types=selected_types,
            result_baselines=result_baselines,
            n_portfolio=n_portfolio,
            n_ensemble=n_ensemble,
            time_limit=time_limit,
            average_seeds=average_seeds,
        )

    def run_portfolio(
        self,
        repo: AbstractRepository,
        configs: list[str],
        n_portfolio: int,
        n_ensemble: int | None = None,
        time_limit: int | None = 14400,
    ) -> pd.DataFrame:
        simulator = RepoSimulator(repo=repo, backend=self.backend)
        return simulator.run_zs(
            configs=configs,
            n_portfolios=n_portfolio,
            n_ensemble=n_ensemble,
            n_ensemble_in_name=True,
            time_limit=time_limit,
        )

    def simulate_portfolio(
        self, methods: list[str], config_fallback: str, repo: EvaluationRepositoryCollection = None, **kwargs
    ):
        if repo is None:
            repo = self.load_repo(methods=methods, config_fallback=config_fallback)
        simulator = RepoSimulator(repo=repo, backend=self.backend)

        df_results_n_portfolio = []
        n_portfolios = [200] if "n_portfolios" not in kwargs else kwargs.pop("n_portfolios")
        for n_portfolio in n_portfolios:
            df_results_n_portfolio.append(
                simulator.run_zs(n_portfolios=n_portfolio, n_ensemble=None, n_ensemble_in_name=False, **kwargs)
            )
        return pd.concat(df_results_n_portfolio, ignore_index=True)

    def run_portfolio_from_config_types(
        self,
        repo: AbstractRepository,
        config_types: list[str],
        n_portfolio: int,
        n_ensemble: int | None = None,
        time_limit: int | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        simulator = RepoSimulator(repo=repo, backend=self.backend)
        return simulator.run_zs_from_types(
            config_types=config_types,
            n_portfolios=n_portfolio,
            n_ensemble=n_ensemble,
            n_ensemble_in_name=True,
            time_limit=time_limit,
            **kwargs,
        )

    def load_configs_hyperparameters(
        self,
        methods: list[str] | None = None,
        download: bool | str = False,
    ) -> dict[str, dict]:
        if methods is None:
            methods = self.methods
            methods = [m for m in methods if self.method_metadata(m).method_type == "config"]
        configs_hyperparameters_lst = []
        for method in methods:
            metadata = self.method_metadata(method=method)
            configs_hyperparameters = metadata.load_configs_hyperparameters(download=download)
            configs_hyperparameters_lst.append(configs_hyperparameters)

        def merge_dicts_no_duplicates(dicts: list[dict]) -> dict:
            merged = {}
            for d in dicts:
                for key in d:
                    if key in merged:
                        raise KeyError(
                            f"Duplicate key found in configs_hyperparameters: {key}\n"
                            f"This should never happen and may mean that a given config name "
                            f"belongs to multiple different hyperparameters!",
                        )
                merged.update(d)
            return merged

        return merge_dicts_no_duplicates(configs_hyperparameters_lst)

    def plot_tuning_trajectories(
        self,
        save_path: str | Path,
        subset: list[str] | None = None,
        **kwargs,
    ):
        from tabarena.plot.tuning_trajectories.plot_pareto_over_tuning_time import plot_tuning_trajectories

        plot_tuning_trajectories(
            tabarena_context=self,
            fig_save_dir=save_path,
            subset_map=subset,
            **kwargs,
        )

    def plot_tuning_trajectories_per_dataset(
        self,
        save_path: str | Path,
        file_ext: str = ".pdf",
        to_grid: bool = False,
        **kwargs,
    ):
        if to_grid:
            assert file_ext == ".png", f"to_grid=True only works with file_ext={'.png'!r}"
        from tabarena.plot.tuning_trajectories.plot_pareto_over_tuning_time import plot_tuning_trajectories_per_dataset

        plot_tuning_trajectories_per_dataset(
            tabarena_context=self,
            fig_save_dir=save_path,
            file_ext=file_ext,
            **kwargs,
        )

        if to_grid:
            self._make_png_grid(
                save_path=save_path,
            )

    def _make_png_grid(
        self,
        save_path: str | Path,
        suffix: str | Path = "tuning_trajectories/pareto_n_configs_err_tot_train.png",
        output_suffix: str | Path = "per_dataset_train_vs_error.png",
        n_cols: int = 5,
        datasets: list[str] | None = None,
    ):
        from tabarena.plot.png_to_grid import make_png_grid

        if not datasets:
            datasets = sorted(self.task_metadata_collection.dataset_names())

        n_datasets = len(datasets)
        n_rows = (n_datasets + n_cols - 1) // n_cols

        prefix = save_path
        output_path = save_path.parent / output_suffix

        png_files = [prefix / dataset / suffix for dataset in datasets]
        make_png_grid(
            image_paths=png_files,
            output_path=output_path,
            n_rows=n_rows,
            n_cols=n_cols,
            padding=12,
            bg_color=(255, 255, 255, 255),
            resize_mode="fit",
            scale=0.33,
        )

    def plot_runtime_per_method(
        self,
        save_path: str | Path,
        df_results_configs: pd.DataFrame = None,
        subset: list[str] | None = None,
        **kwargs,
    ):
        if df_results_configs is None:
            df_results_configs = self.load_config_results_multi()
        else:
            df_results_configs = df_results_configs.copy()
        if "imputed" in df_results_configs.columns:
            # Remove imputed results
            df_results_configs["imputed"] = df_results_configs["imputed"].fillna(0)
            df_results_configs = df_results_configs[df_results_configs["imputed"] == 0]

        if subset:
            df_results_configs = self.subset_results(df_results=df_results_configs, subset=subset)

        # Group/legend by per-method display_name (falling back to the method name)
        # rather than config_type, so methods sharing a config_type (e.g. CPU/GPU
        # variants like RealMLP and RealMLP_GPU) get distinct lines.
        method_to_display_name = {
            m.method: m.display_name
            for m in self.method_metadata_collection.method_metadata_lst
            if m.method_type == "config"
        }
        df_results_configs["config_type"] = (
            df_results_configs["ta_name"].map(method_to_display_name).fillna(df_results_configs["ta_name"])
        )

        deep_dive_kwargs = dict(kwargs.pop("deep_dive_kwargs", None) or {})

        evaluator = LeaderboardReporter(output_dir=save_path, task_metadata=self.task_metadata_collection)
        evaluator.generate_runtime_plot(
            df_results=df_results_configs,
            deep_dive_kwargs=deep_dive_kwargs,
            **kwargs,
        )

    def generate_per_dataset_tables(
        self,
        save_path: str | Path,
        df_results: pd.DataFrame = None,
        fillna_method: str | None = "auto",  # FIXME: Don't hardcode
        per_dataset_dir: str | Path | None = None,
        method_order: list[str] | None = None,
        use_display_names: bool = False,
    ):
        if fillna_method == "auto":
            fillna_method = self.fillna_method
        if df_results is None:
            df_results = self.load_results(download_results="auto")

        if use_display_names:
            rename_map = self._method_rename_map_to_display_names()
            if rename_map:
                df_results = df_results.copy()
                df_results["method"] = df_results["method"].replace(rename_map)
                if fillna_method in rename_map:
                    fillna_method = rename_map[fillna_method]

        if fillna_method is not None:
            df_results = self.fillna_metrics(
                df_to_fill=df_results,
                df_fillna=df_results[df_results["method"] == fillna_method],
            )

        get_per_dataset_tables(
            df_results=df_results,
            save_path=Path(save_path),
            task_metadata=self.task_metadata_collection,
            per_dataset_dir=Path(per_dataset_dir) if per_dataset_dir is not None else None,
            method_order=method_order,
        )

    def load_config_results_multi(
        self,
        method_metadata_lst: list[MethodMetadata] | None = None,
    ) -> pd.DataFrame:
        if method_metadata_lst is None:
            method_metadata_lst = self.method_metadata_collection.method_metadata_lst
        df_results_configs_lst = []
        for method_metadata in method_metadata_lst:
            # A config-system is shown as one system result, so its configs are left out of per-config plots.
            if method_metadata.method_type == "config" and not method_metadata.is_config_system:
                df_results_configs_lst.append(method_metadata.load_model_results())
        return pd.concat(df_results_configs_lst, ignore_index=True)

    @classmethod
    def fillna_metrics(cls, df_to_fill: pd.DataFrame, df_fillna: pd.DataFrame) -> pd.DataFrame:
        """Fills missing (dataset, fold, method) rows in df_to_fill with the (dataset, fold) row in df_fillna.

        Thin wrapper over :func:`tabarena.evaluation._fillna.fillna_metrics` (keyed on ``method``),
        preserving the per-method descriptive columns (``method_type`` / ``method_subtype`` /
        ``config_type`` / ``ta_name`` / ``ta_suite``) so an imputed row keeps its own identity
        rather than the fallback method's.

        Parameters
        ----------
        df_to_fill
        df_fillna

        Returns:
        -------

        """
        from tabarena.evaluation._fillna import fillna_metrics

        return fillna_metrics(
            df_to_fill=df_to_fill,
            df_fillna=df_fillna,
            key_col="method",
            preserve_columns=["method_type", "method_subtype", "config_type", "ta_name", "ta_suite"],
        )
