"""The leaderboard of TabArena-v0.2 as the leaderboard Space reads a leaderboard: ``website_leaderboard.csv``.

A website row is a row of the leaderboard with the descriptor facts of its method next to the numbers. The numbers come
from an :class:`~tabarena.contexts.tabarena_v0pt2.evaluation.Evaluation`. The facts come from the registries
(``models/<key>/info.py``, ``systems/<key>/info.py``): the name a reader sees, who develops the method, its
license, its hardware and its entrant tags. Whether the data was checked is a fact of the upload, so it is
given by the caller (:meth:`tabarena.store.ResultStore.data_checked`). The table shows it in the column ``Verified``, the
name the layout of the Space has for it.

The columns and their rounding are those of the tables of TabArena-v0.1 and BeyondArena
(:func:`tabarena.website.website_format.format_columns`), so the Space reads a table of v0.2 with the code it has.

A method has five entries on the leaderboard of v0.2: its default, and a tuned and an ensembled entry for each of the
two tuning views. The Space and its explorer pages know three variants of a method: default, tuned, and tuned and
ensembled. A website table of one tuning view (``tuning``) holds the default entries and those of that view, named
as the Space names the variants (:data:`VARIANTS`), so every page of the Space reads it. Without a tuning view a
table holds every entry under its own name.

The Space filters a leaderboard by choosing a folder: one table per entrant pool and per cell of a grid of
dataset filters (:data:`GRID_AXES`). :func:`write_website_grid` writes that folder. Which datasets a cell holds is
read from the catalog of the release (``data_foundry.release.datasets_table``), so no dataset is named here.
"""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from tabarena.contexts.tabarena_v0pt2.evaluation import PER_1K

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation

LEADERBOARD_FILE = "website_leaderboard.csv"
FACTS = (
    "display_name",
    "family",
    "Hardware",
    "MethodClass",
    "Tags",
    "Commercial",
    "License",
    "FitsAtPredict",
    "Organization",
    "Leakage",
    "LeakageDatasets",
)
"""The columns of :func:`method_facts`."""
Cell = tuple[str, ...]
"""One key per axis of a grid, in the order of the axes."""


def _high_cardinality(catalog: pd.DataFrame) -> pd.Series:
    """The number of high-cardinality categorical features of every dataset; 0 where the catalog states none."""
    if "n_high_cardinality" not in catalog:
        return pd.Series(0, index=catalog.index)
    return catalog.n_high_cardinality.fillna(0)


GRID_AXES: dict[str, dict[str, Callable[[pd.DataFrame], pd.Series] | None]] = {
    "split": {
        "all": None,
        "random": lambda catalog: catalog.split_kind == "iid",
        "temporal": lambda catalog: catalog.split_kind == "temporal",
        "grouped": lambda catalog: catalog.split_kind == "grouped",
    },
    "size": {
        "all": None,
        "tiny": lambda catalog: catalog.n_train_max <= 1_000,
        "small": lambda catalog: catalog.n_train_max.between(1_001, 10_000),
        "medium": lambda catalog: catalog.n_train_max.between(10_001, 100_000),
        "large": lambda catalog: catalog.n_train_max > 100_000,
    },
    "features": {
        "all": None,
        "low-dim": lambda catalog: catalog.n_features <= 100,
        "high-dim": lambda catalog: catalog.n_features > 100,
        "text": lambda catalog: catalog.feature_kinds.str.contains(r"\btext:"),
        "high-cardinality": lambda catalog: _high_cardinality(catalog) > 0,
    },
    "tasks": {
        "all": None,
        "classification": lambda catalog: catalog.problem_type != "regression",
        "regression": lambda catalog: catalog.problem_type == "regression",
        "binary": lambda catalog: catalog.problem_type == "binary",
        "multiclass": lambda catalog: catalog.problem_type == "multiclass",
    },
}
"""The filters of the leaderboard: per axis, the keys a reader chooses from and the datasets of the catalog a key
keeps (every dataset for ``None``). The size is the largest number of rows a fit gets on a split of the dataset.
The axes, their keys and their order are those of the BeyondArena tab, so a folder of v0.2 has its layout, and
``tiny`` has no lower bound. ``high-cardinality`` keeps the datasets with a categorical feature of more than 50
values. The catalog knows that of a dataset built with its category counts, so the key keeps no dataset of an
earlier build."""
N_DATASETS_FILE = "n_datasets.json"
TUNING_VIEWS = ("configs", "time")
"""The tuning views a website table can be of: a method's tuned entries over its config count (``tuned@25``), or
those within the time budget (``tuned@T``)."""
VARIANTS = {"default": "default", "tuned": "tuned", "tuned_ensemble": "tuned + ensemble"}
"""Per variant of an entry, how a website row of one tuning view names it after the name of the method. The table
spells the last one ``tuned + ensembled``, as the tables of TabArena-v0.1 do
(:func:`tabarena.website.website_format.format_columns`)."""
WEBSITE_TIMES = {"time_to_deploy_s": "median_time_train_s_per_1K", "time_infer_s": "median_time_infer_s_per_1K"}
"""Per time column of a result, the column of a website table that holds its median seconds per 1,000 rows. The
Space reads the time to deploy under the name of the train time of the tables of TabArena-v0.1."""


def _metadata(name: str) -> Any | None:
    """The registry metadata of the model or the system ``name``; ``None`` when no registry holds it."""
    from tabarena.models.utils import get_model_info_from_name

    try:
        return get_model_info_from_name(name).method_metadata
    except (KeyError, ValueError):
        pass
    from tabarena.systems._registry import get_system_registry

    for info in get_system_registry().values():
        if info.config_generator.name == name:
            return info.method_metadata
    return None


def method_facts(methods: Iterable[str]) -> pd.DataFrame:
    """What the registries state about some methods, by method name: the descriptor columns of a website row.

    ``display_name`` is the name a reader sees and ``family`` the name the method's type is read from (the
    config type of a model). A method that no registry holds has its own name, the hardware ``Missing`` and no
    other fact, so a table of a method under development can still be written. Nothing states that such a
    method may be used commercially, so its row says it may not.
    """
    rows = {}
    for name in dict.fromkeys(methods):
        metadata = _metadata(name)
        if metadata is None:
            rows[name] = [name, name, "Missing", "model", "", False, "", False, "", "", ""]
            continue
        rows[name] = [
            metadata.display_name or name,
            metadata.config_type or name,
            str(metadata.compute).upper(),
            metadata.method_class,
            ";".join(metadata.tags),
            bool(metadata.commercial_use),
            metadata.license or "",
            bool(metadata.fits_at_predict),
            metadata.organization or "",
            metadata.leakage_evidence or "",
            ";".join(metadata.leakage_datasets or ()),
        ]
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(FACTS))


def view_entries(evaluation: Evaluation, tuning: str) -> list[str]:
    """The entries on a website of one tuning view: every default entry and the tuned entries of that view.

    A method tunes over its own number of configs, the arena's or the fewer it has, so the view ``configs``
    holds for every method the entries of its own count. A method without an entry under the time budget, such
    as a config-system with its one ensembled entry, is in the view ``time`` with the entries of its count.

    Args:
        evaluation: The evaluation.
        tuning: A name of :data:`TUNING_VIEWS`.

    Raises:
        ValueError: An unknown view, or a method with tuned entries of two config counts, which one table
            cannot name apart.
    """
    from tabarena.contexts.tabarena_v0pt2.tuning import entry_parts, view_name

    if tuning not in TUNING_VIEWS:
        raise ValueError(f"the tuning views of a website are {', '.join(TUNING_VIEWS)}, not {tuning!r}.")
    entries = evaluation.entries
    views = [entry_parts(entry, base)[1] for entry, base in zip(entries.method, entries.base_method, strict=True)]
    by_time = view_name(None)
    counts: dict[str, set[str]] = {}
    timed = set()
    for base, view in zip(entries.base_method, views, strict=True):
        if view == by_time:
            timed.add(base)
        elif view:
            counts.setdefault(base, set()).add(view)
    twice = sorted(base for base, held in counts.items() if len(held) > 1)
    if twice:
        raise ValueError(f"{twice} have tuned entries of two config counts; a website table holds one.")
    return [
        entry
        for entry, base, view in zip(entries.method, entries.base_method, views, strict=True)
        if not view or (view == by_time if tuning == "time" and base in timed else view != by_time)
    ]


def website_rows(
    evaluation: Evaluation,
    leaderboard: pd.DataFrame,
    *,
    data_checked: Mapping[str, bool] | None = None,
    facts: pd.DataFrame | None = None,
    tuning: str | None = None,
) -> pd.DataFrame:
    """The rows of a leaderboard with what a website says about each: its name, its type and the facts of its method.

    Args:
        evaluation: The evaluation the leaderboard was computed of.
        leaderboard: A leaderboard of the evaluation (:meth:`Evaluation.leaderboard`) with the reciprocal rank.
        data_checked: Per method, whether its upload was held against its records and rows; a method it does not name shows
            ``Unknown``.
        facts: The descriptor facts by method (:func:`method_facts`); read from the registries when ``None``.
        tuning: The tuning view the leaderboard holds, when it holds one: the tuned entries are then named without
            it (:data:`VARIANTS`).

    Returns:
        The leaderboard with the entry as ``entry``, and next to its numbers ``method`` (the name of the row),
        ``base_method``, ``model`` (the display name of its method), ``variant`` (``default``, ``tuned`` or
        ``tuned_ensemble``), ``Type``, ``TypeName``, ``Verified``, ``MethodClass``, the other facts, and the
        median seconds per 1,000 rows under the names of a website table.
    """
    from tabarena.contexts.tabarena_v0pt2.tuning import entry_parts
    from tabarena.website.website_format import Constants, get_model_family, model_type_emoji

    entries = evaluation.entries.set_index("method")
    base = entries.base_method.reindex(leaderboard.index)
    facts = method_facts(base.unique()) if facts is None else facts
    held = facts.reindex(base.to_numpy())
    rows = leaderboard.rename_axis("entry").reset_index()
    for seconds, column in WEBSITE_TIMES.items():
        median = f"median_{PER_1K[seconds][0]}"  # bencheval's median over the datasets, next to its mean
        rows[column] = rows[median] if median in rows else float("nan")
    system = (rows.kind == "system").to_numpy()
    families = [
        Constants.system if is_system else get_model_family(family)
        for is_system, family in zip(system, held.family, strict=True)
    ]
    variants = [entry_parts(entry, name)[0] for entry, name in zip(rows.entry, base, strict=True)]
    state = {True: "✔️", False: "➖"}
    described = {
        "method": [
            f"{shown} ({VARIANTS[variant]})" if tuning is not None else entry.replace(name, shown, 1)
            for entry, name, shown, variant in zip(rows.entry, base, held.display_name, variants, strict=True)
        ],
        "base_method": base.to_numpy(),
        "model": held.display_name.to_numpy(),
        "variant": variants,
        "Type": [model_type_emoji[family] for family in families],
        "TypeName": families,
        "Verified": [state.get((data_checked or {}).get(name), "Unknown") for name in base],
        "MethodClass": ["system" if is_system else "model" for is_system in system],
    }
    kept = [name for name in FACTS if name not in ("display_name", "family", "MethodClass")]
    return rows.assign(**described, **{name: held[name].to_numpy() for name in kept})


def _website(
    evaluation: Evaluation,
    view: str,
    *,
    data_checked: Mapping[str, bool] | None,
    facts: pd.DataFrame | None,
    include_type: bool,
    tuning: str | None,
    options: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows (:func:`website_rows`) and the table (:func:`website_leaderboard`) of one view."""
    from tabarena.website.website_format import format_columns, partial_tag

    if not options.get("include_elo", True):
        raise ValueError("a website table has the Elo of its entries: do not pass include_elo=False.")
    options = {**options, "include_mrr": True}
    if tuning is not None:
        shown = set(view_entries(evaluation, tuning))
        named = options.get("entries")
        options["entries"] = sorted(shown if named is None else shown & set(named))
    leaderboard = evaluation.leaderboard(view, **options)
    rows = website_rows(evaluation, leaderboard, data_checked=data_checked, facts=facts, tuning=tuning)
    n_datasets = int(leaderboard.n_datasets[~leaderboard.partial].max()) if (~leaderboard.partial).any() else 0
    of = n_datasets or evaluation.results.dataset.nunique()
    named = [
        f"{name} {partial_tag(int(n), of)}" if partial else name
        for name, partial, n in zip(rows.method, rows.partial, rows.n_datasets, strict=True)
    ]
    table = format_columns(rows.assign(method=named), include_type=include_type, include_imputed_in_name=True)
    table.attrs["n_datasets"] = n_datasets
    return rows, table


def website_leaderboard(
    evaluation: Evaluation,
    view: str = "headline",
    *,
    data_checked: Mapping[str, bool] | None = None,
    facts: pd.DataFrame | None = None,
    include_type: bool = True,
    tuning: str | None = None,
    **options: Any,
) -> pd.DataFrame:
    """The leaderboard of one view as a table of the website.

    The name of a row is the name of its entry with the display name of its method, such as
    ``RealMLP (tuned@25 + ensemble)``, or ``RealMLP (tuned + ensembled)`` in a table of one tuning view. A row is
    a system when the leaderboard says so, which holds for a config-system too. The row of a partial method has the
    numbers of the leaderboard it was computed on (:meth:`Evaluation.leaderboard`), and its name ends with the
    datasets of that leaderboard (:func:`tabarena.website.website_format.partial_tag`), which the table page shows
    as a mark.

    Args:
        evaluation: The evaluation.
        view: The view.
        data_checked: Per method, whether its upload was held against its records and rows; a method it does not name shows
            ``Unknown``.
        facts: The descriptor facts by method (:func:`method_facts`); read from the registries when ``None``.
        include_type: Whether the table has the descriptor columns the Space filters and labels by.
        tuning: The tuning view of the table, a name of :data:`TUNING_VIEWS`: the leaderboard is then the one of the
            default entries and the entries of that view (:func:`view_entries`). Every entry when ``None``.
        **options: Passed to :meth:`Evaluation.leaderboard`. The reciprocal rank is always computed, because
            the table shows the harmonic rank.

    Returns:
        The table, by Elo. ``attrs["n_datasets"]`` is the number of datasets of the view.

    Raises:
        ValueError: The leaderboard has no Elo, which a website table needs, or ``tuning`` is no tuning view.
    """
    return _website(
        evaluation,
        view,
        data_checked=data_checked,
        facts=facts,
        include_type=include_type,
        tuning=tuning,
        options=options,
    )[1]


def write_website_leaderboard(table: pd.DataFrame, folder: str | Path) -> Path:
    """Write a website table into ``folder`` under the name the Space reads; returns the file."""
    path = Path(folder) / LEADERBOARD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def cell_path(cell: Cell, axes: Mapping[str, Any] = GRID_AXES) -> Path:
    """The folder of one cell inside the folder of a pool, such as ``split_all/size_tiny/features_all/tasks_all``."""
    return Path(*(f"{axis}_{key}" for axis, key in zip(axes, cell, strict=True)))


def grid_cells(
    catalog: pd.DataFrame,
    axes: Mapping[str, Mapping[str, Callable[[pd.DataFrame], pd.Series] | None]] = GRID_AXES,
) -> dict[Cell, list[str]]:
    """The datasets of every cell of a grid, by cell, the unfiltered cell first.

    Args:
        catalog: One row per dataset with its ``name`` and the columns the filters read: the datasets table of
            the release, or the rows of it that are evaluated.
        axes: The grid.

    Returns:
        The names of the datasets that every key of a cell keeps, sorted. A cell without a dataset is left out.
    """
    kept = {
        (axis, key): pd.Series(True, index=catalog.index) if keep is None else keep(catalog).astype(bool)
        for axis, keys in axes.items()
        for key, keep in keys.items()
    }
    cells = {}
    for cell in itertools.product(*axes.values()):
        inside = pd.Series(True, index=catalog.index)
        for axis, key in zip(axes, cell, strict=True):
            inside &= kept[axis, key]
        if inside.any():
            cells[cell] = sorted(catalog.name[inside])
    return cells


def pool_entries(evaluation: Evaluation, facts: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """The entries of an evaluation that compete in each entrant pool, by the key of the pool.

    An entry competes as what the leaderboard calls it, so the entry of a config-system needs a pool with systems. Its
    tags and its leakage warning are those of its method in the registry.

    Args:
        evaluation: The evaluation.
        facts: The descriptor facts by method (:func:`method_facts`); read from the registries when ``None``.

    Returns:
        Per key of :data:`tabarena.evaluation.entrants.ENTRANT_POOLS`, in its order, the names of the entries.
    """
    from tabarena.evaluation.entrants import ENTRANT_POOLS, has_leakage_warning

    entries = evaluation.entries
    facts = method_facts(entries.base_method.unique()) if facts is None else facts
    unknown = sorted(set(entries.base_method) - set(facts.index))
    if unknown:
        raise ValueError(f"the facts have no row of {unknown}, so their entrant pools are not known.")
    tags = {name: [tag for tag in text.split(";") if tag] for name, text in facts.Tags.items()}
    leaks = {name: has_leakage_warning(text) for name, text in facts.Leakage.items()}
    return {
        pool.key: [
            entry.method
            for entry in entries.itertuples()
            if pool.admits(entry.kind, tags[entry.base_method], leakage=leaks[entry.base_method])
        ]
        for pool in ENTRANT_POOLS
    }


def write_website_grid(
    evaluation: Evaluation,
    catalog: pd.DataFrame,
    folder: str | Path,
    view: str = "headline",
    *,
    data_checked: Mapping[str, bool] | None = None,
    facts: pd.DataFrame | None = None,
    axes: Mapping[str, Mapping[str, Callable[[pd.DataFrame], pd.Series] | None]] = GRID_AXES,
    min_datasets: int = 1,
    tuning: str | None = None,
    pages: bool | None = None,
    trajectories: Evaluation | None = None,
    figures: bool | None = None,
    **options: Any,
) -> dict[Path, int]:
    """Write the leaderboard of every entrant pool and every cell of a grid, as the leaderboard Space reads them.

    The table of a pool and a cell is ``entrants_<pool>/<cell>/website_leaderboard.csv``
    (:func:`cell_path`). It is the leaderboard of the pool's entries on the cell's datasets
    (:meth:`Evaluation.on`), so the headline of a cell holds the entries with few enough imputed cells on its
    datasets. ``n_datasets.json`` states the datasets of every table written, by its folder. A cell is not
    written for a pool with fewer than two entries in the view, and a leaderboard is computed once for the pools with
    the same entries and the cells with the same datasets.

    With ``pages`` the folder also gets ``pages.sqlite``: the pages the Space embeds for every table
    (:func:`tabarena.contexts.tabarena_v0pt2.website.pages.website_pages`), each under the folder of its table
    and titled with its cell, packed into one file (:mod:`tabarena.website.page_pack`). The unfiltered cell of a
    pool also gets the per-dataset browser, which filters the datasets itself. With ``trajectories`` every table
    gets the page of the tuning trajectories of its methods, and the browser the trajectory of a method on each
    dataset. With ``figures`` every pool gets ``result_plots/``, its static overview figures across the filters
    (:func:`tabarena.contexts.tabarena_v0pt2.website.pages.overview_figures`): one column for the unfiltered
    table and one for every table with a single filter on the split, the size or the features.

    A table that cannot be computed does not stop the others. The folder is written without it, and the error
    is raised after the last table.

    Args:
        evaluation: The evaluation.
        catalog: The datasets table of the release (:meth:`TabArenaV0pt2Context.catalog`). Datasets that are
            not evaluated are ignored.
        folder: The folder to write into. Tables it holds from an earlier call are kept, also those of a cell
            this call does not write, so write a new grid into an empty folder.
        view: The view of every table.
        data_checked: Per method, whether its upload was held against its records and rows.
        facts: The descriptor facts by method; read from the registries when ``None``.
        axes: The grid.
        min_datasets: The fewest datasets of a cell that is written.
        tuning: The tuning view of every table (:func:`website_leaderboard`); every entry when ``None``.
        pages: Whether the pages are written. They know three variants of a method, so they need a tuning
            view: ``None`` writes them when ``tuning`` is given.
        trajectories: The evaluation of the tuning trajectories of the same methods
            (:meth:`TabArenaV0pt2Context.evaluate` with ``ks``). One leaderboard over every point is computed per
            table, without a bootstrap. A trajectory page on fewer datasets than its table says so in its title.
        figures: Whether the overview figures of every pool are written; ``None`` writes them with the pages.
        **options: Passed to :meth:`Evaluation.leaderboard`. ``entries`` keeps the named entries of every pool.

    Returns:
        The number of datasets of every table written, by its folder relative to ``folder``.

    Raises:
        ValueError: Pages are asked for without a tuning view.
        RuntimeError: Tables could not be computed; the message names them, and the first error is its cause.
    """
    from tabarena.contexts.tabarena_v0pt2.website import pages as built
    from tabarena.website.page_pack import PAGES_FILE, chunk_pages, write_page_pack
    from tabarena.website.process_artifacts_to_website import write_n_datasets_index

    pages = tuning is not None if pages is None else pages
    figures = pages if figures is None else figures
    if (pages or figures) and tuning is None:
        raise ValueError("the pages of a table know three variants of a method: name the tuning view they show.")
    folder = Path(folder)
    facts = method_facts(evaluation.entries.base_method.unique()) if facts is None else facts
    evaluated = catalog[catalog.name.isin(set(evaluation.results.dataset))]
    shown = set(evaluation.entries.method if tuning is None else view_entries(evaluation, tuning))
    if options.get("entries") is not None:
        shown &= set(options["entries"])
    by_entries: dict[tuple[str, ...], list[str]] = {}
    for pool, admitted in pool_entries(evaluation, facts).items():
        by_entries.setdefault(tuple(sorted(shown & set(admitted))), []).append(pool)
    by_datasets: dict[tuple[str, ...], list[Cell]] = {}
    for cell, names in grid_cells(evaluated, axes).items():
        if len(names) >= min_datasets:
            by_datasets.setdefault(tuple(names), []).append(cell)

    counts: dict[Path, int] = {}
    layout: dict[str, list[bytes]] = {}
    pieces: dict[bytes, bytes] = {}
    failed: dict[str, Exception] = {}
    overviews: dict[tuple[str, ...], dict[str, pd.DataFrame]] = {}
    for datasets, cells in by_datasets.items():
        on_cell = evaluation.on(datasets)
        for names, pools in by_entries.items():
            try:
                results = on_cell.view(view, entries=names, **_view_options(options))
                if results.method.nunique() < 2:
                    continue
                rows, table = _website(
                    on_cell,
                    view,
                    data_checked=data_checked,
                    facts=facts,
                    include_type=True,
                    tuning=tuning,
                    options={**options, "entries": list(names)},
                )
                whole = [
                    cell
                    for cell in cells
                    if all(axes[axis][key] is None for axis, key in zip(axes, cell, strict=False))
                ]
                points = curves = None
                if pages and trajectories is not None:
                    points, curves = _trajectories(
                        trajectories, rows, datasets, facts, view, options, curves=bool(whole)
                    )
                for cell in cells:
                    label = " · ".join(name for name in cell if name != "all") or "all"
                    column = built.overview_label(cell, axes) if figures else None
                    if column is not None:
                        frame = built.overview_frame(rows, table.attrs["n_datasets"])
                        overviews.setdefault(names, {})[column] = frame
                    of_table = built.website_pages(rows, table, results, label=label) if pages else {}
                    if points is not None:
                        on = points.attrs.get("n_datasets", table.attrs["n_datasets"])
                        fewer = (
                            f" · {on} of {table.attrs['n_datasets']} datasets" if on < table.attrs["n_datasets"] else ""
                        )
                        of_table[built.TRAJECTORY_PAGE] = built.trajectory_page(points, table, label=label + fewer)
                    if pages and cell in whole:
                        lacking = on_cell.results[on_cell.results.method.isin(set(rows.entry[rows.partial]))]
                        of_table[built.PER_DATASET_PAGE] = built.per_dataset_page(
                            rows,
                            table,
                            pd.concat([results, lacking], ignore_index=True),
                            evaluated,
                            trajectories=curves,
                            label=label,
                        )
                    of_table = {name: page for name, page in of_table.items() if page is not None}
                    for pool in pools:
                        path = Path(f"entrants_{pool}") / cell_path(cell, axes)
                        write_website_leaderboard(table, folder / path)
                        counts[path] = table.attrs["n_datasets"]
                        placed, cut = chunk_pages(
                            {f"{path.as_posix()}/{name}": page for name, page in of_table.items()}
                        )
                        layout.update(placed)
                        for digest, piece in cut.items():
                            pieces.setdefault(digest, piece)
            except Exception as error:
                failed[f"entrants_{pools[0]}/{cell_path(cells[0], axes).as_posix()}"] = error
    folder.mkdir(parents=True, exist_ok=True)
    for names, frames in overviews.items():
        first, *others = (folder / f"entrants_{pool}" / built.OVERVIEW_FOLDER for pool in by_entries[names])
        try:
            built.overview_figures(frames, first)
            for other in others:  # the pools that admit the same entries have the same figures
                shutil.copytree(first, other, dirs_exist_ok=True)
        except Exception as error:
            failed[first.relative_to(folder).as_posix()] = error
    write_n_datasets_index(folder, counts)
    if pages:
        write_page_pack(folder / PAGES_FILE, layout, pieces)
    if failed:
        lines = "\n".join(f"  {path}: {type(error).__name__}: {error}" for path, error in failed.items())
        raise RuntimeError(
            f"{len(failed)} leaderboards of the grid could not be computed, each named by its first table. The other "
            f"tables are written into {folder}.\n{lines}"
        ) from next(iter(failed.values()))
    return counts


def _trajectories(
    trajectories: Evaluation,
    rows: pd.DataFrame,
    datasets: Iterable[str],
    facts: pd.DataFrame,
    view: str,
    options: Mapping[str, Any],
    *,
    curves: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The trajectory points of the methods of some rows on some datasets, and their trajectory on each dataset.

    The points are those of :func:`~tabarena.contexts.tabarena_v0pt2.website.pages.trajectory_points` and the
    second frame, computed with ``curves``, the one of
    :func:`~tabarena.contexts.tabarena_v0pt2.website.pages.per_dataset_trajectories`. Both take the ``options``
    of the table, so a point is in the view and on the leaderboard of its table.
    """
    from tabarena.contexts.tabarena_v0pt2.website import pages as built

    held = built.trajectory_entries(trajectories)
    names = held.entry[held.base_method.isin(set(rows.base_method))]
    on_cell = trajectories.on(datasets)
    options = {name: value for name, value in options.items() if name != "entries"}
    points = built.trajectory_points(on_cell, facts=facts, view=view, entries=names, **options)
    chosen = _view_options(options)
    by_dataset = None
    if curves:
        by_dataset = built.per_dataset_trajectories(on_cell, facts=facts, view=view, entries=names, **chosen)
    return points, by_dataset


def _view_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """The options of a leaderboard that choose its view (:meth:`Evaluation.view`)."""
    return {name: options[name] for name in ("methods", "kinds", "eligible_for") if name in options}
