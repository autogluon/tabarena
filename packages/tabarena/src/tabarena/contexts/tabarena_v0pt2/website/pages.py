"""The pages the leaderboard Space embeds for a leaderboard of TabArena-v0.2.

The Space shows a leaderboard as self-contained HTML pages: the table, an overview chart of it, the Pareto front
of error against time, and the matrix of win rates. They are the pages of TabArena-v0.1 and BeyondArena
(:mod:`tabarena.plot.interactive`), built here from a leaderboard of v0.2. The pages know three variants of a method,
so they are built for a table of one tuning view
(:func:`tabarena.contexts.tabarena_v0pt2.website.leaderboard.website_rows`).

Two more pages read a second evaluation, the one of the tuning trajectories
(:meth:`TabArenaV0pt2Context.evaluate` with ``ks``): the trajectory page, and the trajectory chart of the
per-dataset browser. The trajectory of a method is its ensembled entry over the config counts, from its default.

An entrant pool also has static figures across the filters of the grid (:func:`overview_figures`): the best
model of every family and every model, one column per filter.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation

ARENA = "TabArena-v0.2"
TABLE_PAGE = "leaderboard_table.html"
OVERVIEW_PAGE = "leaderboard_overview_explorer.html"
PARETO_PAGE = "pareto_front_explorer.html"
WINRATE_PAGE = "winrate_explorer.html"
PAGES = (TABLE_PAGE, OVERVIEW_PAGE, PARETO_PAGE, WINRATE_PAGE)
"""The file names of the pages of every table, as the Space asks for them."""
TRAJECTORY_PAGE = "tuning_trajectories_explorer.html"
PER_DATASET_PAGE = "per_dataset_explorer.html"
SPLIT_NAMES = {"iid": "random"}
"""How the per-dataset browser names a regime of splits that the catalog names otherwise."""
VARIANT_LABELS = {"default": "Default", "tuned": "Tuned", "tuned_ensemble": "Tuned + Ens."}
"""Per variant of an entry, how the charts label it."""
API_TAG = "closed-source-api"
OVERVIEW_FOLDER = "result_plots"
"""The folder of an entrant pool that holds its overview figures."""
OVERVIEW_AXES = ("split", "size", "features")
"""The axes of the grid that an overview figure walks, one filter at a time."""
PARETO_MEASURES = {
    "end_to_end": ("time_end_to_end_s", ("End-to-end time", "End-to-end (deploy + infer) time", "End to end")),
    "deploy": ("time_to_deploy_s", ("Time to deploy", "Time to deploy", "Deploy")),
    "infer": ("time_infer_s", ("Inference time", "Inference time", "Inference")),
    "model_fit": ("time_model_fit_s", ("Model fit time", "Model fit time", "Model fit")),
    "final_fit": ("time_final_fit_s", ("Final fit time", "Final model fit time", "Final fit")),
    "features_fit": ("time_features_fit_s", ("Feature time, train", "Feature time on the train rows", "Features")),
    "model_predict": ("time_model_predict_s", ("Model predict time", "Model predict time", "Model predict")),
    "features_predict": (
        "time_features_predict_s",
        ("Feature time, test", "Feature time on the test rows", "Features (test)"),
    ),
    "cost_end_to_end": ("cost_end_to_end_usd", ("End-to-end cost", "End-to-end cost", "End-to-end cost")),
    "cost_deploy": ("cost_to_deploy_usd", ("Cost to deploy", "Cost to deploy", "Deploy cost")),
    "cost_infer": ("cost_infer_usd", ("Inference cost", "Inference cost", "Inference cost")),
}
"""The x-axes of the Pareto and trajectory pages of v0.2, by measure: the column of a result, and the labels.
The first, the end-to-end time per 1,000 rows, is the one a page shows at load. The machine time is no axis."""


def pareto_axes() -> dict[str, dict]:
    """The specs of the x-axes of :data:`PARETO_MEASURES`, for the explorer's ``axis_specs``."""
    from tabarena.plot.interactive.pareto_explorer import x_axis_specs

    kinds = {kind: labels for kind, (_, labels) in PARETO_MEASURES.items()}
    return x_axis_specs(kinds, usd=[kind for kind, (column, _) in PARETO_MEASURES.items() if column.endswith("_usd")])


def pareto_points(rows: pd.DataFrame) -> pd.DataFrame:
    """The points of the Pareto page: one per row of a leaderboard, with its Elo, its improvability, its times and
    costs.

    The x-axes are those of :data:`PARETO_MEASURES` the leaderboard has, per 1,000 rows and per task, as the median
    and the mean over the datasets (:func:`pareto_axes`).

    Args:
        rows: The rows of a leaderboard (:func:`~tabarena.contexts.tabarena_v0pt2.website.leaderboard.website_rows`).
    """
    from tabarena.website.website_format import system_shade

    points = pd.DataFrame(
        {
            "method": rows.model,
            "variant": rows.variant.map(VARIANT_LABELS),
            "family": rows.TypeName,
            "shade": [
                system_shade(str(tags)) if kind == "system" else None
                for kind, tags in zip(rows.MethodClass, rows.Tags, strict=True)
            ],
            "api": [API_TAG in str(tags).split(";") for tags in rows.Tags],
            "imp": rows.improvability * 100,
            "elo": rows.elo,
            "imputed": rows.imputed.fillna(0.0) > 0,
            "imputed_pct": rows.imputed.fillna(0.0) * 100,
        }
    )
    for kind, (column, _) in PARETO_MEASURES.items():
        for per_task in (False, True):
            for mean in (False, True):
                name = ("" if mean else "median_") + column + ("" if per_task else "_per_1k")
                if name in rows:
                    key = f"x_{kind}" + ("_task" if per_task else "") + ("_mean" if mean else "")
                    points[key] = rows[name].to_numpy()
    return points


def winrate_matrix(rows: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """The share of cells on which a row of a leaderboard beats another, by the names of the rows.

    Args:
        rows: The rows of a leaderboard (:func:`~tabarena.contexts.tabarena_v0pt2.website.leaderboard.website_rows`).
        results: The rows of the view the leaderboard was computed of (:meth:`Evaluation.view`). An entry of the
            leaderboard that is not in the view, such as the entry of a partial method, is in no comparison.
    """
    from bencheval.evaluator import BenchmarkEvaluator
    from tabarena.contexts.tabarena_v0pt2.evaluation import CELL

    names = dict(zip(rows.entry, rows.method, strict=True))
    held = results[results.method.isin(names)]
    held = held.assign(method=held.method.map(names))[["method", *CELL, "metric_error"]]
    evaluator = BenchmarkEvaluator(method_col="method", task_col="dataset", seed_column="fold")
    return evaluator.compute_winrate_matrix(results_per_task=held)


def website_pages(
    rows: pd.DataFrame,
    table: pd.DataFrame,
    results: pd.DataFrame,
    *,
    label: str | None = None,
    arena: str = ARENA,
) -> dict[str, bytes]:
    """The pages of one leaderboard, by file name.

    Args:
        rows: The rows of the leaderboard of one tuning view
            (:func:`~tabarena.contexts.tabarena_v0pt2.website.leaderboard.website_rows`).
        table: The website table of the same leaderboard.
        results: The rows of the view the leaderboard was computed of.
        label: What the leaderboard is of, such as ``temporal · small``; it ends the title of a page.
        arena: The name that starts the title of a page.

    Returns:
        The pages that could be built: the Pareto page needs a row with a time, and the win rates two rows.
        A row is on every axis of the Pareto page it has a positive time on.
        A method with a leakage warning is marked on every page.
    """
    from tabarena.plot.interactive._explorer_shared import inject_leakage
    from tabarena.plot.interactive.leaderboard_explorer import build_leaderboard_explorer_html
    from tabarena.plot.interactive.leaderboard_table import build_leaderboard_table_html
    from tabarena.plot.interactive.pareto_explorer import build_pareto_explorer_html
    from tabarena.plot.interactive.winrate_explorer import build_winrate_explorer_html
    from tabarena.website.process_artifacts_to_website import leakage_map

    def title(page: str) -> str:
        return f"{arena} {page}" + (f" — {label}" if label else "")

    points = pareto_points(rows)
    axes = [key for key in points.columns if key.startswith("x_") and (points[key] > 0).any()]
    matrix = winrate_matrix(rows, results)
    systems = frozenset(rows.model[rows.MethodClass == "system"])
    with tempfile.TemporaryDirectory(prefix="tabarena_v0pt2_pages_") as tmp:
        folder = Path(tmp)
        build_leaderboard_table_html(table, save_path=folder / TABLE_PAGE, page_title=title("leaderboard table"))
        build_leaderboard_explorer_html(
            table, save_path=folder / OVERVIEW_PAGE, page_title=title("leaderboard explorer")
        )
        if axes:
            build_pareto_explorer_html(
                points,
                x_keys=axes,
                save_path=folder / PARETO_PAGE,
                title=label,
                page_title=title("Pareto explorer"),
                drop_incomplete=False,  # a row without one of the times is on the axes of the times it has
                axis_specs=pareto_axes(),
            )
        build_winrate_explorer_html(
            matrix,
            save_path=folder / WINRATE_PAGE,
            title=label,
            page_title=title("win-rate matrix"),
            system_names=systems,
        )
        flagged = leakage_map(table)
        pages = {}
        for name in PAGES:
            if (folder / name).is_file():
                page = (folder / name).read_text(encoding="utf-8")
                pages[name] = inject_leakage(page, flagged).encode("utf-8")
    return pages


def trajectory_entries(evaluation: Evaluation) -> pd.DataFrame:
    """The points of the tuning trajectories of an evaluation: ``entry``, ``base_method`` and ``n_configs``.

    The trajectory of a method is its ensembled entry over the config counts the evaluation holds. It starts at
    the default, the entry of one config. A tuned entry without an ensemble and an entry under the time budget
    are no points.
    """
    from tabarena.contexts.tabarena_v0pt2.tuning import entry_parts, view_name

    points = []
    for entry, base in zip(evaluation.entries.method, evaluation.entries.base_method, strict=True):
        variant, view = entry_parts(entry, base)
        if variant == "default":
            points.append((entry, base, 1))
        elif variant == "tuned_ensemble" and view != view_name(None):
            points.append((entry, base, int(view)))
    return pd.DataFrame(points, columns=["entry", "base_method", "n_configs"])


def _chosen(trajectories: Evaluation, entries: Iterable[str] | None) -> pd.DataFrame:
    """The trajectory points of an evaluation, or those among some entries."""
    points = trajectory_entries(trajectories)
    return points if entries is None else points[points.entry.isin(set(entries))]


def trajectory_points(
    trajectories: Evaluation,
    *,
    facts: pd.DataFrame | None = None,
    view: str = "headline",
    entries: Iterable[str] | None = None,
    **options: Any,
) -> pd.DataFrame:
    """The points of the trajectory page: one per method and config count, with its Elo and its times.

    Every point is an entry of one leaderboard, so the Elo of a point is against every other point. The leaderboard has
    no bootstrap, because the page shows no interval. The entries of a partial method are on no trajectory. The
    common support of a trajectory is over its points, so it leaves out a dataset where a method has an imputed
    value at a low config count, also when the table of the method holds the dataset.

    Args:
        trajectories: The evaluation of the tuning trajectories.
        facts: The descriptor facts by method; read from the registries when ``None``.
        view: The view of the leaderboard.
        entries: The points to keep, by entry; every point when ``None``.
        **options: Passed to :meth:`Evaluation.leaderboard`, such as ``eligible_for`` of the ``eligible`` view.

    Returns:
        The columns of :func:`pareto_points` without the variant, and ``n_configs``. Empty when the view holds
        fewer than two points. ``attrs["n_datasets"]`` is the number of datasets of the leaderboard.
    """
    from tabarena.contexts.tabarena_v0pt2.website.leaderboard import _view_options, website_rows

    chosen = _chosen(trajectories, entries)
    if trajectories.view(view, entries=chosen.entry, **_view_options(options)).method.nunique() < 2:
        return pd.DataFrame(columns=["method", "family", "n_configs"])
    elo = {**(options.get("elo_kwargs") or {}), "BOOTSTRAP_ROUNDS": 1}
    leaderboard = trajectories.leaderboard(
        view, partial=False, **{**options, "entries": list(chosen.entry), "elo_kwargs": elo}
    )
    rows = website_rows(trajectories, leaderboard, facts=facts)
    points = pareto_points(rows).drop(columns="variant")
    points["n_configs"] = rows.entry.map(chosen.set_index("entry").n_configs).to_numpy()
    points = points.sort_values(["method", "n_configs"], ignore_index=True)
    points.attrs["n_datasets"] = int(leaderboard.n_datasets.max())
    return points


def per_dataset_trajectories(
    trajectories: Evaluation,
    *,
    facts: pd.DataFrame | None = None,
    view: str = "headline",
    entries: Iterable[str] | None = None,
    **options: Any,
) -> pd.DataFrame:
    """The trajectory of every method on every dataset, for the per-dataset browser.

    Args:
        trajectories: The evaluation of the tuning trajectories.
        facts: The descriptor facts by method; read from the registries when ``None``.
        view: The view the points are read from.
        entries: The points to keep, by entry; every point when ``None``.
        **options: ``methods``, ``kinds`` and ``eligible_for`` of :meth:`Evaluation.view`.

    Returns:
        Per ``dataset``, ``method`` (the display name) and ``n_configs``: ``err``, the mean error over the
        splits, ``imp``, the mean improvability in percent against the best point of a split, and ``train_s``,
        the median time to deploy in seconds. A point without an own result on a dataset has no row there.
    """
    from bencheval.metrics import improvability_per_task
    from tabarena.contexts.tabarena_v0pt2.website.leaderboard import method_facts

    chosen = _chosen(trajectories, entries).set_index("entry")
    results = trajectories.view(view, entries=chosen.index, **options)
    results = results[~results.imputed.astype(bool)].reset_index(drop=True)
    facts = method_facts(chosen.base_method.unique()) if facts is None else facts
    held = results.assign(
        imp=improvability_per_task(results, ["dataset", "fold"]).to_numpy() * 100,
        name=results.method.map(chosen.base_method).map(facts.display_name),
        n_configs=results.method.map(chosen.n_configs),
    )
    by_point = held.groupby(["dataset", "name", "n_configs"], as_index=False).agg(
        err=("metric_error", "mean"), imp=("imp", "mean"), train_s=("time_to_deploy_s", "median")
    )
    return by_point.rename(columns={"name": "method"}).sort_values(
        ["dataset", "method", "n_configs"], ignore_index=True
    )


def _page(build: Any, name: str, table: pd.DataFrame, **options: Any) -> bytes | None:
    """The page ``build`` writes, with the leakage warnings of ``table``; ``None`` when it writes none."""
    from tabarena.plot.interactive._explorer_shared import inject_leakage
    from tabarena.website.process_artifacts_to_website import leakage_map

    with tempfile.TemporaryDirectory(prefix="tabarena_v0pt2_pages_") as tmp:
        path = Path(tmp) / name
        build(save_path=path, **options)
        if not path.is_file():
            return None
        return inject_leakage(path.read_text(encoding="utf-8"), leakage_map(table)).encode("utf-8")


def trajectory_page(
    points: pd.DataFrame, table: pd.DataFrame, *, label: str | None = None, arena: str = ARENA
) -> bytes | None:
    """The page of the tuning trajectories: a line per method over its config counts, error against time.

    Args:
        points: The points (:func:`trajectory_points`).
        table: The website table of the same leaderboard; a method with a leakage warning there is marked.
        label: What the leaderboard is of; it ends the title of the page.
        arena: The name that starts the title of the page.

    Returns:
        The page, or ``None`` without a point that has a time.
    """
    from tabarena.plot.interactive.pareto_explorer import build_pareto_explorer_html

    axes = [key for key in points.columns if key.startswith("x_") and (points[key] > 0).any()]
    if points.empty or not axes:
        return None
    return _page(
        build_pareto_explorer_html,
        TRAJECTORY_PAGE,
        table,
        points=points,
        mode="trajectory",
        x_keys=axes,
        chips_side="right",
        title=label,
        page_title=f"{arena} tuning trajectories" + (f" — {label}" if label else ""),
        drop_incomplete=False,
        axis_specs=pareto_axes(),
    )


def per_dataset_page(
    rows: pd.DataFrame,
    table: pd.DataFrame,
    results: pd.DataFrame,
    catalog: pd.DataFrame,
    *,
    trajectories: pd.DataFrame | None = None,
    label: str | None = None,
    arena: str = ARENA,
) -> bytes | None:
    """The per-dataset browser of one leaderboard: the entries of the leaderboard on each of its datasets.

    Args:
        rows: The rows of the leaderboard of one tuning view
            (:func:`~tabarena.contexts.tabarena_v0pt2.website.leaderboard.website_rows`).
        table: The website table of the same leaderboard. The page opens on its first row.
        results: The rows the leaderboard was computed of: those of its view and, for a partial row, the own rows of
            its entry (``Evaluation.results``). An entry is left out on a dataset where it holds an imputed
            value.
        catalog: The datasets table of the release; the page filters and describes a dataset by it.
        trajectories: The trajectory of every method on every dataset (:func:`per_dataset_trajectories`).
            Without it a dataset shows its ranking and no trajectory chart.
        label: What the leaderboard is of; it ends the title of the page.
        arena: The name that starts the title of the page.

    Returns:
        The page, or ``None`` when no entry has an own result.
    """
    from tabarena.plot.interactive.per_dataset_explorer import (
        BEYONDARENA_SIZE_BUCKETS,
        build_per_dataset_explorer_html,
    )
    from tabarena.website.process_artifacts_to_website import leader_name

    of = catalog.set_index("name")
    held = results[results.method.isin(set(rows.entry))]
    held = held.assign(
        problem_type=held.dataset.map(of.problem_type),
        metric=held.dataset.map(of.metric),
        time_train_s=held.time_to_deploy_s,  # the browser of TabArena-v0.1 reads the time to deploy as train time
    )
    methods = pd.DataFrame(
        {
            "method": rows.entry,
            "method_type": "config",
            "method_subtype": rows.variant,
            "config_type": rows.model,
            "display_name": rows.model,
            "method_class": rows.MethodClass,
            "tags": rows.Tags,
        }
    )
    described = pd.DataFrame(
        {
            "dataset": catalog.name,
            "dataset_name": catalog.name,
            "num_instances": catalog.n_rows,
            "num_features": catalog.n_features,
            "num_classes": catalog.n_classes,
            "max_train_rows": catalog.n_train_max,
            "task_type": catalog.split_kind.replace(SPLIT_NAMES),
            **({"domain": catalog.domain} if "domain" in catalog else {}),
        }
    )
    return _page(
        build_per_dataset_explorer_html,
        PER_DATASET_PAGE,
        table,
        results_per_split=held,
        method_info=methods,
        trajectories=trajectories,
        dataset_metadata=described,
        default_contender=leader_name(table),
        size_buckets=BEYONDARENA_SIZE_BUCKETS,  # the sizes of GRID_AXES
        page_title=f"{arena} per-dataset results" + (f" — {label}" if label else ""),
    )


def overview_label(cell: Sequence[str], axes: Iterable[str]) -> str | None:
    """The column of the overview figures that a cell of the grid is.

    Returns:
        ``full`` for the cell without a filter, the key of a cell with one filter on an axis of
        :data:`OVERVIEW_AXES`, such as ``temporal``, and ``None`` for every other cell.
    """
    filtered = [(axis, key) for axis, key in zip(axes, cell, strict=True) if key != "all"]
    if not filtered:
        return "full"
    (axis, key), *more = filtered
    return key if not more and axis in OVERVIEW_AXES else None


def overview_frame(rows: pd.DataFrame, n_datasets: int) -> pd.DataFrame:
    """The rows of one table as a column of the overview figures.

    A method is named by its display name. A model has its variant as ``method_subtype``. A system has no
    subtype and one row, the one of its strongest variant, because a figure draws a system once. The rows of
    partial methods are left out: their numbers are of another leaderboard.

    Args:
        rows: The rows of the leaderboard of one tuning view
            (:func:`~tabarena.contexts.tabarena_v0pt2.website.leaderboard.website_rows`).
        n_datasets: The datasets of the table.
    """
    strength = {"tuned_ensemble": 0, "tuned": 1, "default": 2}
    kept = rows[~rows.partial.astype(bool)]
    system = kept.MethodClass == "system"
    strongest = kept[system].assign(rank=kept.variant.map(strength)).sort_values("rank", kind="stable")
    kept = pd.concat([kept[~system], strongest.drop_duplicates("model").drop(columns="rank")], ignore_index=True)
    system = kept.MethodClass == "system"
    frame = pd.DataFrame(
        {
            "method": kept.model.to_numpy(),
            "method_subtype": kept.variant.where(~system, None).to_numpy(),
            "family": kept.TypeName.to_numpy(),
            "n_datasets_total": n_datasets,
        }
    )
    numbers = ("elo", "elo+", "elo-", "improvability", "improvability+", "improvability-", "imputed")
    return frame.assign(**{name: kept[name].to_numpy() for name in numbers if name in kept})


def overview_figures(frames: Mapping[str, pd.DataFrame], folder: str | Path) -> list[Path]:
    """Write the overview figures of one entrant pool: its Elo and its improvability across the filters of the grid.

    Per metric there are two figures (:func:`tabarena.plot.subset_results.plot_subset_results`): one line per
    family and variant with the best model of the family, and one marker per model. The families are those of
    the registries, so every model of the leaderboard is in a figure.

    Args:
        frames: Per column (:func:`overview_label`), the frame of its table (:func:`overview_frame`).
        folder: The folder to write into, :data:`OVERVIEW_FOLDER` of the pool.

    Returns:
        The files written, ``<kind>_<metric>.png.zip`` each: the Space unzips a figure when it is asked for.
    """
    from tabarena.plot.subset_results import SYSTEM_SUBTYPE, plot_subset_results
    from tabarena.website.process_pngs import process_png
    from tabarena.website.website_format import Constants

    drawn = {
        Constants.foundational: ("TFM", "X"),
        Constants.neural_network: ("MLP", "v"),
        Constants.tree: ("GBDT", "^"),
        Constants.baseline: ("Baseline", "o"),
        Constants.other: ("Other", "D"),
    }
    every = pd.concat(list(frames.values()), ignore_index=True)
    models = every[every.method_subtype.notna()]
    systems = sorted(set(every.method[every.method_subtype.isna()]))
    lines: dict[str, dict] = {}
    markers: dict[str, dict] = {}
    for family, (line, marker) in drawn.items():
        names = sorted(set(models.method[models.family == family]))
        if not names:
            continue
        if family == Constants.foundational:  # one line: the strongest variant a foundation model has
            lines[line] = {"family": line, "subtype": "ICL", "methods": names}
            markers[family] = {"methods": names, "marker": marker, "zboost": 1000}
            continue
        tuned, default = ([(name, variant) for name in names] for variant in ("tuned_ensemble", "default"))
        lines[f"{line} (T+E)"] = {"family": line, "subtype": "T+E", "methods": tuned}
        lines[f"{line} (D)"] = {"family": line, "subtype": "D", "methods": default}
        markers[family] = {"methods": names, "marker": marker}
    if systems:
        of_systems = [(name, SYSTEM_SUBTYPE) for name in systems]
        lines["System"] = {"family": "System", "subtype": "S", "methods": of_systems}
        markers["System"] = {"methods": systems, "marker": "P"}
    folder = Path(folder)
    plot_subset_results(
        dict(frames),
        folder,
        metrics=("elo", "improvability"),
        systems=systems,
        family_groups=lines,
        marker_groups=markers,
    )
    for pdf in folder.glob("*.pdf"):
        pdf.unlink()
    for png in sorted(folder.glob("*.png")):
        process_png(str(png))
    return sorted(folder.glob("*.png.zip"))
