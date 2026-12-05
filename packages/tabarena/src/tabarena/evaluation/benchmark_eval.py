"""Native evaluation of a ``TabArenaBenchmarkPlan``'s results (TabArena v0.1 flow).

A benchmark run writes raw prediction artifacts to
``<output_dir>/data/<method>/<task>/<r{r}f{f}>/results/results.pkl``.
This module turns those raw artifacts into a TabArena leaderboard, reusing the same
``benchmark_name`` the plan was launched with to locate them.

It implements the TabArena-v0.1 flow: post-process the raw results into the TabArena cache
(shared with ``beyond_arena_eval`` via :mod:`tabarena.evaluation._eval_common`), then compare
against the TabArena-v0.1 paper baselines by registering the run's methods on a
``TabArenaContext`` (``extra_methods=``) and calling ``TabArenaContext.compare``. Each method
can be renamed in the leaderboard via its ``result_suffix`` (e.g. to distinguish a re-run).

For the data-foundry / BeyondArena flow (multiple runs, data-foundry subset predicates, no paper
baselines), see :mod:`tabarena.evaluation.beyond_arena_eval`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from tabarena.caching import CacheConfig


@dataclass
class EvalMethod:
    """A method to include in the leaderboard, identified like a ``ModelJob``."""

    name: str
    """Model-registry name (the same name used in `ModelJob`), e.g. "RandomForest"."""
    only_load_cache: bool = False
    """If True, skip raw->cache post-processing and just load the existing cache."""
    ag_name_override: str | None = None
    """Use this AG name instead of deriving it from the registry (for custom methods
    not in `tabarena.models.utils.get_configs_generator_from_name`)."""
    result_suffix: str | None = None
    """Optional suffix appended to this method's name in the leaderboard, e.g.
    `" [Rerun]"` renders ``TabPFN-3`` as ``TabPFN-3 [Rerun]``. Useful to distinguish
    a re-run from the original TabArena baseline. Part of the method's *identity*: it is
    baked into the cached result rows (via the engine's ``name_suffix``) and into the cache
    method name / ``ta_name`` (see ``MethodArtifact.method_name``), which is the name the
    method registers under on the context — required for a re-run, since registering the
    bare name of an existing baseline collides. For ``only_load_cache`` the cache must
    already have been built with the same suffix."""
    display_name_override: str | None = None
    """Use this label in the leaderboard and figures instead of the registry's ``display_name``
    (plus ``result_suffix``). Without it a method the registry does not know (``ag_name_override``)
    is labelled by its config type, e.g. ``TA-XIAOMI-TABLDM``."""

    @property
    def ag_name(self) -> str:
        """AG name used as the raw-folder prefix and the cache method name."""
        from tabarena.evaluation._eval_common import resolve_ag_name

        return resolve_ag_name(self.name, self.ag_name_override)

    @property
    def is_system(self) -> bool:
        """Whether ``name`` is a registered system (its result rows are renamed to ``display_name``)."""
        from tabarena.evaluation._eval_common import is_system

        return is_system(self.name)

    @property
    def display_name(self) -> str | None:
        """Label shown in the leaderboard and figures: the override, else the registry's
        ``display_name`` with ``result_suffix`` appended; ``None`` (config-type label) for a custom
        method without an override.
        """
        from tabarena.evaluation._eval_common import resolve_display_name

        return resolve_display_name(
            self.name,
            self.display_name_override,
            result_suffix=self.result_suffix,
            ag_name_override=self.ag_name_override,
        )


@dataclass
class TabArenaEvalConfig:
    """Inputs for `run_eval`. Use the SAME `benchmark_name` as the plan."""

    benchmark_name: str
    """Matches the plan's benchmark name; also used as the cache ``suite``."""
    output_dir: str | Path
    """The run's output dir of TabArena runs."""
    methods: list[EvalMethod]
    """Methods to include in the leaderboard (alongside the TabArena baselines)."""
    figure_output_dir: str | Path
    """Where figures/leaderboards are written."""
    subsets: list[list[str]] | None = None
    """Each entry is a subset spec (e.g. ``["regression"]``); ``[]`` means the full
    benchmark. ``None`` is treated as ``[[]]`` (full only)."""
    only_valid_tasks: bool = False
    """If True, restrict every leaderboard to the tasks the run's methods actually ran
    (forwarded to ``TabArenaContext(only_valid_tasks=...)``, which pre-filters the task
    metadata to those tasks). If False (default), score against the full TabArena-v0.1 suite,
    imputing tasks a method did not run via the context's ``fillna_method``."""
    num_cpus: int | None = None
    """CPUs for raw-result post-processing (None = all available)."""
    cache_config: CacheConfig | None = None
    """Cache locations (OpenML / HuggingFace / TabArena). Pass the SAME
    :class:`~tabarena.caching.CacheConfig` used to run the benchmark. When set it takes
    precedence over the ``*_cache_path`` fields below."""
    tabarena_cache_path: str | None = None
    """Legacy: TabArena cache root (via ``set_tabarena_cache_root``). Prefer ``cache_config``."""
    openml_cache_path: str | None = None
    """Legacy: OpenML root cache (for fetching task metadata). Prefer ``cache_config``."""
    save_leaderboards: bool = True
    """If True, save each subset's leaderboard CSV under ``figure_output_dir``."""
    figure_file_type: str | tuple[str, ...] = "pdf"
    """Figure format(s) written for each subset. A single extension (``"pdf"``) or several
    (e.g. ``("pdf", "png")`` to also emit PNGs alongside the PDFs — PNGs render inline, PDFs are
    for papers). Each extra format re-runs ``compare`` to re-emit the same figures in that format."""
    pareto_focus_new_methods: bool = True
    """If True (default), the run's ``methods`` are emphasized in every Pareto figure (family
    color plus a boxed label) in addition to the Pareto-front members, so a benchmarked method
    stays visible even when another method dominates it. Forwarded to
    :meth:`~tabarena.contexts.AbstractArenaContext.compare`'s ``pareto_focus_new_methods``;
    plotting-only, no leaderboard number changes."""
    exclude_systems: bool = True
    """If True (default), the arena's systems (AutoGluon, TabPFN-3.5-Thinking, ...) stay out of every
    number and figure, so the run's methods are compared with individual models only, as the
    leaderboard's default view does. A run's own method that is a system stays in. Forwarded to
    :meth:`~tabarena.contexts.AbstractArenaContext.compare`."""
    exclude_api: bool = True
    """If True (default), the arena's models and systems behind a closed-source API stay out of every
    number and figure, as the leaderboard's pools without the API category do. A run's own API
    method stays in. Forwarded to :meth:`~tabarena.contexts.AbstractArenaContext.compare`."""

    @property
    def path_raw(self) -> Path:
        """Directory holding the raw ``results.pkl`` artifacts."""
        return Path(self.output_dir) / "data"

    def subsets_to_run(self) -> list[list[str]]:
        """Subset specs to evaluate; defaults to the full benchmark only."""
        return self.subsets if self.subsets is not None else [[]]

    def figure_file_types(self) -> tuple[str, ...]:
        """Normalize ``figure_file_type`` to a tuple of extensions."""
        ft = self.figure_file_type
        return (ft,) if isinstance(ft, str) else tuple(ft)

    def init_caches(self) -> None:
        """Point TabArena/OpenML/HF at the configured caches (resolved lazily, order-independent).

        Prefers ``cache_config`` (the unified surface) when set; otherwise falls back to the
        legacy ``tabarena_cache_path`` / ``openml_cache_path`` fields.
        """
        if self.cache_config is not None:
            self.cache_config.apply()
            return
        from tabarena.evaluation._eval_common import init_caches

        init_caches(self.tabarena_cache_path, self.openml_cache_path)


def _compare_subset(
    context,
    subset: list[str],
    *,
    figure_output_dir: Path,
    figure_file_types: tuple[str, ...] = ("pdf",),
    pareto_focus_new_methods: bool = True,
    exclude_systems: bool = True,
    exclude_api: bool = True,
):
    """Leaderboard for one subset: the run's registered methods vs the TabArena-v0.1 baselines.

    The comparison seam that differs from the BeyondArena flow (which uses data-foundry subset
    predicates in :mod:`tabarena.evaluation.beyond_arena_eval`). ``context`` already has the run's
    methods registered via ``extra_methods=``, so they flow through ``compare`` like cached baselines.

    ``figure_file_types`` selects the figure format(s) to write into the subset dir; each extra
    format re-runs ``compare`` purely to re-emit the same figures in that extension. The leaderboard
    is identical across formats, so the first one computed is returned. ``pareto_focus_new_methods``
    box-labels the run's methods in the Pareto figures, and ``exclude_systems`` / ``exclude_api`` leave
    the arena's systems and API methods out of the field (see :class:`TabArenaEvalConfig`).
    """
    from tabarena.evaluation._eval_common import subset_label

    out_dir = figure_output_dir / "subsets" / subset_label(subset)
    leaderboard = None
    for figure_file_type in figure_file_types:
        result = context.compare(
            output_dir=out_dir,
            subset=subset or None,
            figure_file_type=figure_file_type,
            pareto_focus_new_methods=pareto_focus_new_methods,
            exclude_systems=exclude_systems,
            exclude_api=exclude_api,
        )
        if leaderboard is None:
            leaderboard = result
    return leaderboard


def _warn_on_duplicate_display_names(context, extra_methods: list) -> None:
    """Warn when a run's method shares its display name with another registered method.

    Figures label config methods by display name, so a re-run of a hosted method that carries the
    same label (no ``result_suffix``) renders indistinguishably from the original.
    """
    collection = getattr(context, "method_metadata_collection", None)
    if collection is None:
        return
    registered = collection.method_metadata_lst
    for method in extra_methods:
        same_label = [m for m in registered if m.display_name == method.display_name and m.method != method.method]
        if same_label:
            others = sorted({f"{m.method} (suite {m.suite})" for m in same_label})
            print(
                f"WARNING: display name {method.display_name!r} of {method.method!r} is also used by "
                f"{others}; figures will label both the same. Set `result_suffix` (e.g. ' [Rerun]') or "
                f"`display_name_override` on the EvalMethod to tell them apart."
            )


def run_eval(config: TabArenaEvalConfig) -> dict[str, pd.DataFrame]:
    """Build a TabArena leaderboard per subset from raw results.

    Post-processes each non-cache-only method's raw artifacts into the TabArena
    cache (keyed by ``benchmark_name``, with its ``result_suffix`` baked into the
    method name), compares against the TabArena-v0.1 baselines, prints each
    leaderboard, and (by default) saves it as CSV.

    Returns ``{subset_label: leaderboard_df}``.
    """
    from tabarena.evaluation._eval_common import (
        MethodArtifact,
        post_process_to_results,
        save_leaderboard,
        subset_label,
    )
    from tabarena.website.website_format import format_leaderboard

    config.init_caches()

    artifacts = [
        MethodArtifact(
            ag_name=method.ag_name,
            path_raw=config.path_raw,
            suite=config.benchmark_name,
            result_suffix=method.result_suffix,
            only_load_cache=method.only_load_cache,
            display_name=method.display_name,
            system=method.is_system,
        )
        for method in config.methods
    ]
    results = post_process_to_results(artifacts, task_metadata=None, num_cpus=config.num_cpus)

    # Register the run's methods on a TabArena-v0.1 context (extra_methods=), so they flow through
    # `compare` against the paper baselines exactly like cached methods (fill of missing tasks is
    # handled by the context's fillna_method, as the old compare_on_tabarena did via get_results).
    from tabarena.contexts import TabArenaContext

    extra_methods = results.to_method_metadata_lst()
    context = TabArenaContext(
        extra_methods=extra_methods,
        only_valid_tasks=config.only_valid_tasks,
    )
    _warn_on_duplicate_display_names(context, extra_methods)

    figure_output_dir = Path(config.figure_output_dir)
    leaderboards: dict[str, pd.DataFrame] = {}
    for subset in config.subsets_to_run():
        label = subset_label(subset)
        leaderboard = _compare_subset(
            context,
            subset,
            figure_output_dir=figure_output_dir,
            figure_file_types=config.figure_file_types(),
            pareto_focus_new_methods=config.pareto_focus_new_methods,
            exclude_systems=config.exclude_systems,
            exclude_api=config.exclude_api,
        )

        print(f"\n##### Leaderboard [{label}]")
        print(format_leaderboard(leaderboard).to_markdown(index=False))

        if config.save_leaderboards:
            save_leaderboard(leaderboard, figure_output_dir, label)
        leaderboards[label] = leaderboard

    return leaderboards
