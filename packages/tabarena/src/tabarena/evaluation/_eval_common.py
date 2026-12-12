"""Shared building blocks for the TabArena-v0.1 and BeyondArena evaluation runners.

Both runners follow the same skeleton — init caches/env, post-process each method's raw
artifacts into the cache (or load it), then run a per-subset compare/leaderboard loop. The
pieces that are identical across flavors live here so the two runners stay thin and consistent;
the *comparison* step differs (v0.1 registers the run's methods on a ``TabArenaContext`` via
``extra_methods=`` and compares against the paper baselines with ``TabArenaContext.compare``;
BeyondArena uses ``compare`` + data-foundry subset predicates) and is kept in each runner.

Heavy imports (``end_to_end*``, model registry) are deferred to call time so importing
``tabarena.evaluation`` stays cheap and free of the historical import cycle.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection
    from tabarena.legacy.end_to_end import EndToEndResults


@dataclass
class MethodArtifact:
    """One method's raw-result location + cache identity, for post-processing.

    A flat, runner-agnostic spec: the v0.1 runner builds one per ``EvalMethod`` (all sharing the
    config's ``path_raw``/``benchmark_name``); the BeyondArena runner builds one per (run, model),
    so a single method name can appear under multiple ``suite``s.
    """

    ag_name: str
    """The model's AutoGluon name — both the raw-folder prefix and the cache method name."""
    path_raw: Path
    """Directory holding the raw ``results.pkl`` artifacts (the run's ``<output_dir>/data``)."""
    suite: str
    """Cache artifact name (upper cache dir); distinct values disambiguate the same method
    across different runs."""
    result_suffix: str | None = None
    """Optional suffix appended to the method name in the leaderboard (baked in at post-process)."""
    only_load_cache: bool = False
    """If True, skip raw->cache post-processing and load the existing cache instead."""
    display_name: str | None = None
    """The label the leaderboard and figures show for the method (e.g. the registry's
    ``"Xiaomi-TabLDM"`` where the raw config type is ``TA-XIAOMI-TABLDM``), usually via
    :func:`resolve_display_name`. Recorded in the method's cached metadata at post-processing and
    applied to the metadata loaded from the cache (so ``only_load_cache`` and caches built without a
    display name get it too). ``None`` keeps the default label, the config type."""
    system: bool = False
    """True for a registered system. Its raw results are one baseline named after its config
    (``<System>_c1_default``); post-processing renames them to ``display_name``, so the leaderboard and
    the figures label each config the way the hosted systems are labelled."""

    @property
    def method_name(self) -> str:
        """Cache method identity: ``ag_name`` with ``result_suffix`` baked in.

        The suffix is part of the method's *identity*, not just its result rows: it names the
        cache dir (``{suite}/methods/{method_name}``), is stamped as ``ta_name``, and is the
        name the method registers under on an arena context — so a re-run of a method that is
        already a registered baseline (e.g. ``"ChimeraBoost"`` vs ``"ChimeraBoost [Rerun]"``)
        does not collide with it at registration.
        """
        return self.ag_name + (self.result_suffix or "")


def init_caches(
    tabarena_cache_path: str | None = None,
    openml_cache_path: str | None = None,
    huggingface_cache_path: str | None = None,
) -> None:
    """Point TabArena/OpenML/HuggingFace at the configured caches (order-independent).

    Thin wrapper over :meth:`tabarena.caching.CacheConfig.apply` kept for the evaluation
    runners' existing call sites; each ``None`` path leaves that cache untouched.
    """
    from tabarena.caching import CacheConfig

    if tabarena_cache_path is not None:
        print("Set TabArena cache root to:", tabarena_cache_path)
    if openml_cache_path is not None:
        print("Set OpenML cache root to:", openml_cache_path)
    if huggingface_cache_path is not None:
        print("Set HuggingFace cache root to:", huggingface_cache_path)
    CacheConfig(
        tabarena=tabarena_cache_path,
        openml=openml_cache_path,
        huggingface=huggingface_cache_path,
    ).apply()


def init_aux_metric_env(aux_metric_map: dict[str, str] | None) -> None:
    """Publish/clear the auxiliary problem_type->metric map consumed during post-processing.

    When set, an ``aux_metric_error`` column is added to per-config and HPO/ensemble result rows.
    Passing ``None`` clears the env var (auxiliary metric disabled).
    """
    import json
    import os

    from tabarena.utils.aux_metric import AUX_METRIC_ENV_VAR

    if aux_metric_map is None:
        os.environ.pop(AUX_METRIC_ENV_VAR, None)
        return
    os.environ[AUX_METRIC_ENV_VAR] = json.dumps(aux_metric_map)
    print(f"Set {AUX_METRIC_ENV_VAR} to: {os.environ[AUX_METRIC_ENV_VAR]}")


def _system_info(name: str):
    """The registered system whose method, display or generator name is ``name``, else ``None``."""
    from tabarena.systems import get_system_registry

    for info in get_system_registry().values():
        md = info.method_metadata
        if name in (md.method, md.display_name, info.config_generator.name):
            return info
    return None


def _system_info_of_run(ag_name: str):
    """The registered system a run's ``ag_name`` belongs to, else ``None``.

    A run evaluated by config carries the config's name (``<generator>_c<i>``, or ``<generator>_c<i>_default``
    as the raw results name it), which resolves to the system whose generator made it.
    """
    from tabarena.systems import get_system_registry

    if (info := _system_info(ag_name)) is not None:
        return info
    for info in get_system_registry().values():
        if re.fullmatch(rf"{re.escape(info.config_generator.name)}_c\d+(_default)?", ag_name):
            return info
    return None


def _config_system_metadata_of_run(ag_name: str):
    """The registered config-system metadata of the model a run's ``ag_name`` names, else ``None``.

    A config-system (``MethodMetadata.config_system``) is registered as a model and run config by config,
    so its raw results look like any model's; the registry entry says to report it as a system.
    """
    from tabarena.models import get_model_registry

    for info in get_model_registry().values():
        if info.model_cls.ag_name == ag_name and info.method_metadata.is_config_system:
            return info.method_metadata
    return None


def is_system(name: str) -> bool:
    """Whether ``name`` resolves to a registered system (by method, display or generator name)."""
    return _system_info(name) is not None


def resolve_ag_name(name: str, ag_name_override: str | None = None) -> str:
    """Resolve a registry name (e.g. ``"TabPFN-3"``, or a system's ``"AutoGluon"``) to its AutoGluon name.

    A model resolves to its wrapper's ``ag_name``; a system, which has none, to its config generator's
    ``name``, the prefix of its experiments. ``ag_name_override`` short-circuits the lookup (for custom
    methods registered in neither registry).
    """
    if ag_name_override is not None:
        return ag_name_override
    from tabarena.models.utils import get_configs_generator_from_name

    try:
        return get_configs_generator_from_name(name).model_cls.ag_name
    except ValueError:
        system = _system_info(name)
        if system is None:
            raise
        return system.config_generator.name


def resolve_display_name(
    name: str,
    display_name_override: str | None = None,
    *,
    result_suffix: str | None = None,
    ag_name_override: str | None = None,
) -> str | None:
    """Resolve the display name a run's method is labelled with in the leaderboard and figures.

    ``display_name_override`` wins verbatim. Otherwise the model (or system) registry's ``display_name``
    for ``name`` is used with ``result_suffix`` appended (a re-run labelled ``"TabPFN-3 [Rerun]"`` stays
    distinguishable from the hosted ``"TabPFN-3"``). A method the registry does not know (a custom
    method identified through ``ag_name_override``) resolves to ``None``, which keeps the default
    label, the config type.
    """
    if display_name_override is not None:
        return display_name_override
    from tabarena.models.utils import get_model_info_from_name

    try:
        display_name = get_model_info_from_name(name).method_metadata.display_name
    except ValueError:
        system = _system_info(name)
        if system is not None:
            display_name = system.method_metadata.display_name
        elif ag_name_override is None:
            raise
        else:
            return None
    return display_name + (result_suffix or "")


def post_process_to_results(
    method_artifacts: list[MethodArtifact],
    *,
    task_metadata: TaskMetadataCollection | None = None,
    num_cpus: int | None = None,
) -> EndToEndResults:
    """Post-process each method's raw artifacts into the cache, then re-load all from the cache.

    Two phases, matching the canonical eval flow:

    1. **Cache:** for each non-``only_load_cache`` method, ``EndToEnd.from_path_raw``
       processes the raw ``results.pkl`` files into per-task results and writes them to the cache
       (keyed by ``(suite, method_name)``). ``task_metadata`` is a native
       :class:`~tabarena.legacy.benchmark.task.metadata.TaskMetadataCollection`, forwarded so custom (e.g.
       BeyondArena) task sets match correctly; pass ``None`` to infer it from the results.
    2. **Load:** every method is (re-)loaded from the cache via ``EndToEndResults.from_cache`` — in
       all cases, including the ones just cached — so the in-memory results always come from the
       same code path (the cache), not from the transient post-processing return value.
    """
    from tabarena.legacy.end_to_end import EndToEnd, EndToEndResults

    # Phase 1: post-process raw -> cache for each method (skip the cache-only ones).
    for ma in method_artifacts:
        if ma.only_load_cache:
            continue
        print(f"Post-processing raw results for ag_name={ma.ag_name} (artifact={ma.suite})...")
        EndToEnd.from_path_raw(
            path_raw=ma.path_raw,
            name_prefix_raw=ma.ag_name,
            name=ma.display_name if ma.system else None,
            name_suffix=ma.result_suffix,
            method=ma.method_name,
            suite=ma.suite,
            display_name=ma.display_name,
            task_metadata=task_metadata,
            num_cpus=num_cpus,
        )

    # Phase 2: re-load every method from the cache (one (method_name, suite) per artifact).
    results = EndToEndResults.from_cache(methods=[(ma.method_name, ma.suite) for ma in method_artifacts])
    # The artifact's display name also applies to methods loaded from an existing cache (an
    # `only_load_cache` method, or a cache built before the name was recorded), so every method
    # of the run is labelled the way the leaderboard labels it.
    display_names = {(ma.method_name, ma.suite): ma.display_name for ma in method_artifacts if ma.display_name}
    # Raw results record a system as a plain baseline without its hardware. The registry entry adds
    # what the leaderboard and figures read off the metadata: that it is a system (family color and
    # entrant pools), its tags (shade), its compute, and whether it fits inside its prediction call.
    systems = {(ma.method_name, ma.suite): _system_info_of_run(ma.ag_name) for ma in method_artifacts if ma.system}
    config_systems = {
        (ma.method_name, ma.suite): md
        for ma in method_artifacts
        if not ma.system and (md := _config_system_metadata_of_run(ma.ag_name)) is not None
    }
    for method_results in results.method_results_lst:
        mm = method_results.method_metadata
        key = (mm.method, mm.suite)
        display_name = display_names.get(key)
        if display_name is not None:
            mm.display_name = display_name
        if key in systems:
            mm.method_class = "system"
            if (info := systems[key]) is not None:
                mm.tags = info.method_metadata.tags
                mm.compute = info.method_metadata.compute
                if info.method_metadata.fits_at_predict and not mm.fits_at_predict:
                    _set_fits_at_predict(method_results)
        elif (md := config_systems.get(key)) is not None and mm.can_hpo:
            # Reported as its tuned + ensemble rows only (`MethodResults.get_results`); a one-config run (a
            # smoke fit) has none and stays a model.
            mm.method_class = "system"
            mm.tags = md.tags
            mm.compute = md.compute
    return results


def _set_fits_at_predict(method_results) -> None:
    """Mark a method as fitting inside its prediction call and charge that call to its train time.

    The cache was loaded while the flag was off, so its tables hold the raw times; this applies what loading a hosted
    method with the flag on applies (:func:`~tabarena.models._method_metadata.charge_prediction_to_train_time`).
    """
    from tabarena.models._method_metadata import charge_prediction_to_train_time

    method_results.method_metadata.fits_at_predict = True
    for attr in ("model_results", "hpo_results"):
        frame = getattr(method_results, attr, None)
        if frame is not None:
            setattr(method_results, attr, charge_prediction_to_train_time(frame))


def subset_label(subset: list[str]) -> str:
    """Filesystem-friendly label for a subset spec (``[]`` -> ``"full"``)."""
    return "_".join(sorted(subset)) if subset else "full"


def save_leaderboard(
    leaderboard: pd.DataFrame,
    figure_output_dir: str | Path,
    label: str,
    *,
    subdir: str = "leaderboards",
) -> Path:
    """Write a subset's leaderboard CSV under ``figure_output_dir/<subdir>/<label>.csv``."""
    lb_dir = Path(figure_output_dir) / subdir
    lb_dir.mkdir(parents=True, exist_ok=True)
    path = lb_dir / f"{label}.csv"
    leaderboard.to_csv(path, index=False)
    print("Saved leaderboard to:", path)
    return path
