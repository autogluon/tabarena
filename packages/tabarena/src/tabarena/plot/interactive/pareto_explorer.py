"""Build the self-contained interactive Pareto explorer HTML.

The explorer is a single dependency-free HTML file (inline SVG + vanilla JS)
rendered from a points DataFrame. The leaderboard website embeds one such file
per subset in place of the static Pareto PNG; because the file is fully
self-contained it also works as a local artifact anyone can open in a browser.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from tabarena.plot.interactive._explorer_shared import render_explorer_html
from tabarena.plot.interactive._explorer_template import EXPLORER_TEMPLATE

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import pandas as pd

#: Variant display order used to sort each method's points so the connector
#: line runs default -> tuned -> tuned + ensembled.
_VARIANT_ORDER = ["Default", "Tuned", "Tuned + Ens.", "End-to-end", "Best"]

#: Metric definitions the explorer's y-axis selector can offer, keyed by the
#: column name expected in ``points``.
_METRIC_SPECS: dict[str, dict] = {
    "imp": {
        "key": "imp",
        "label": "Improvability (%)",
        "axisLabel": "Improvability (%) — lower is better",
        "lowerBetter": True,
        "fromZero": True,
        "decimals": 1,
        "suffix": "%",
    },
    "elo": {
        "key": "elo",
        "label": "Elo",
        "axisLabel": "Elo — higher is better",
        "lowerBetter": False,
        "fromZero": False,
        "decimals": 0,
        "suffix": "",
    },
    # The tuning diagnostics (`plot_tuning_trajectories_from_leaderboard`): a gap has no Pareto front (`front`).
    "err": {
        "key": "err",
        "label": "Metric error",
        "axisLabel": "Metric error, mean over datasets — lower is better",
        "lowerBetter": True,
        "fromZero": True,
        "decimals": 3,
        "suffix": "",
    },
    "elo_val": {
        "key": "elo_val",
        "label": "Elo (validation)",
        "axisLabel": "Elo on validation — higher is better",
        "lowerBetter": False,
        "fromZero": False,
        "decimals": 0,
        "suffix": "",
    },
    "adv": {
        "key": "adv",
        "label": "Baseline advantage (%)",
        "axisLabel": "Baseline advantage (%) — higher is better",
        "lowerBetter": False,
        "fromZero": False,
        "decimals": 1,
        "suffix": "%",
    },
    "adv_gap": {
        "key": "adv_gap",
        "label": "Baseline advantage, test - validation (%)",
        "axisLabel": "Baseline advantage (%), test - validation — higher is better",
        "lowerBetter": False,
        "fromZero": False,
        "decimals": 1,
        "suffix": "%",
        "front": False,
    },
    "elo_gap": {
        "key": "elo_gap",
        "label": "Elo, test - validation",
        "axisLabel": "Elo, test - validation — higher is better",
        "lowerBetter": False,
        "fromZero": False,
        "decimals": 0,
        "suffix": "",
        "front": False,
    },
    "imp_gap": {
        "key": "imp_gap",
        "label": "Improvability, test - validation (%)",
        "axisLabel": "Improvability (%), test - validation — lower is better",
        "lowerBetter": True,
        "fromZero": False,
        "decimals": 1,
        "suffix": "%",
        "front": False,
    },
}

#: The explorer's time measures: column stem, selector label, axis-label stem, short (tooltip / table) stem.
_TIME_KINDS = {
    "total": ("Total time", "Total (train + inference) time", "Total"),
    "infer": ("Inference time", "Inference time", "Inference"),
    "train": ("Train time", "Train time", "Train"),
}


def _x_axis_spec(
    kind: str, per_task: bool, mean: bool, kinds: Mapping[str, tuple[str, str, str]] = _TIME_KINDS, usd: bool = False
) -> dict:
    """The spec of one time axis: ``kind`` of `_TIME_KINDS`, per task or per 1K samples, mean or median over datasets.

    Keys are ``x_<kind>`` (median per 1K samples) plus ``_task`` (per task) and ``_mean`` (mean over datasets).
    ``kinds`` holds the stems of ``kind``; ``usd`` makes the axis a cost in dollars, which the spec states as
    ``usd`` and the page shows in dollars.
    """
    label, axis_stem, short_stem = kinds[kind]
    stat = "mean" if mean else "median"
    unit, unit_short = ("per task", "s/task") if per_task else ("per 1K samples", "s/1K")
    if usd:
        unit_short = unit_short.replace("s/", "USD/")
    spec = {
        "key": f"x_{kind}" + ("_task" if per_task else "") + ("_mean" if mean else ""),
        "label": f"{label} ({unit}, {stat})",  # the closed selector shows the option alone, not its group
        "group": f"{stat.capitalize()}, {unit}",
        "axisLabel": f"{axis_stem} {unit} ({'USD' if usd else 's'}), {stat} over datasets — log scale",
        "short": f"{short_stem} ({unit_short}, {stat})",
    }
    return {**spec, "usd": True} if usd else spec


def x_axis_specs(kinds: Mapping[str, tuple[str, str, str]], *, usd: Collection[str] = ()) -> dict[str, dict]:
    """Time axes of other measures than the built-in ones, for ``axis_specs`` of :func:`build_pareto_explorer_html`.

    Args:
        kinds: Per measure, its selector label, axis-label stem and short stem, as in `_TIME_KINDS`.
        usd: The measures that are costs in dollars.

    Returns:
        The specs by key, ``x_<measure>`` with ``_task`` and ``_mean`` as the built-in axes have them, in their
        order: per 1K samples before per task, the median before the mean, the measures in the order of
        ``kinds``.
    """
    return {
        spec["key"]: spec
        for per_task in (False, True)
        for mean in (False, True)
        for kind in kinds
        for spec in [_x_axis_spec(kind, per_task, mean, kinds, kind in usd)]
    }


#: Time-axis definitions the explorer's x-axis selector can offer, keyed by the column name expected in ``points``: the
#: inference, train and total (train + inference) time of a task, per 1K samples or per task, its median or mean over
#: datasets (a dataset's splits averaged first), all on a log scale. The first, ``x_total`` (total time per 1K
#: samples, median), is what a page shows at load when every axis is offered.
_X_AXIS_SPECS: dict[str, dict] = {
    spec["key"]: spec
    for per_task in (False, True)
    for mean in (False, True)
    for kind in _TIME_KINDS
    for spec in [_x_axis_spec(kind, per_task, mean)]
}
#: The time-axis keys in the selector's order.
X_AXIS_KEYS: tuple[str, ...] = tuple(_X_AXIS_SPECS)


def _metric_x_axis_spec(key: str, label: str, short: str, diagonal_with: str | None = None) -> dict:
    """The spec of an x-axis that is a metric (``scale`` linear): no Pareto front or optimal arrow is drawn on it, and
    a y = x line when the y-axis shows the metric ``diagonal_with``.
    """
    return {
        "key": key,
        "label": label,
        "group": "Validation and test",
        "axisLabel": label,
        "short": short,
        "scale": "linear",
        "diagonalWith": diagonal_with,
    }


#: Metric x-axes, for the tuning diagnostics: a metric on validation against itself on test (the y-axis), and a
#: metric on test against its test - validation gap.
_METRIC_X_AXIS_SPECS: dict[str, dict] = {
    spec["key"]: spec
    for spec in (
        _metric_x_axis_spec("x_elo_val", "Elo on validation", "Elo (val)", diagonal_with="elo"),
        _metric_x_axis_spec("x_imp_val", "Improvability on validation (%)", "Imp. (val)", diagonal_with="imp"),
        _metric_x_axis_spec("x_adv_val", "Baseline advantage on validation (%)", "Adv. (val)", diagonal_with="adv"),
        _metric_x_axis_spec("x_elo", "Elo on test", "Elo (test)"),
        _metric_x_axis_spec("x_adv", "Baseline advantage on test (%)", "Adv. (test)"),
    )
}


def leaderboard_time_columns(columns) -> dict[str, str]:
    """The leaderboard column behind each time axis of `X_AXIS_KEYS` that ``columns`` holds, in that order.

    A leaderboard aggregates a task's ``time_<kind>_s`` (per task) and ``time_<kind>_s_per_1K`` (per 1K samples)
    into a mean over datasets, named as the column, and a median, prefixed ``median_``; a leaderboard scored without
    some of them (e.g. no total) offers the axes it has.
    """
    columns = set(columns)
    candidates = {
        key: ("" if key.endswith("_mean") else "median_")
        + f"time_{key.split('_')[1]}_s"
        + ("" if "_task" in key else "_per_1K")
        for key in X_AXIS_KEYS
    }
    return {key: col for key, col in candidates.items() if col in columns}


def build_pareto_explorer_html(
    points: pd.DataFrame,
    *,
    save_path: str | Path,
    mode: str = "scatter",
    title: str | None = None,
    metric_keys: list[str] | None = None,
    x_keys: list[str] | None = None,
    subsets: list[tuple[str, str]] | None = None,
    chips_side: str = "left",
    dim_off_front: bool = False,
    hide_unselected: bool = False,
    method_names: dict[str, str] | None = None,
    drop_incomplete: bool = True,
    page_title: str = "TabArena Pareto explorer",
    axis_specs: Mapping[str, dict] | None = None,
) -> Path:
    """Render the interactive explorer HTML for a set of method points.

    Parameters
    ----------
    points
        One row per plotted point. Required columns: ``method`` (display
        name), ``family`` (model family, e.g. "Foundation Model"), at least
        one x column (a time axis of :data:`_X_AXIS_SPECS`, e.g. ``x_infer``
        or ``x_train``, positive and plotted on a log axis; or a metric axis of
        :data:`_METRIC_X_AXIS_SPECS`, on a linear axis) and at least one metric
        column (a key of :data:`_METRIC_SPECS`, e.g. ``imp`` and/or ``elo``).
        Optional columns: ``variant`` (scatter mode:
        "Default"/"Tuned"/"Tuned + Ens."), ``n_configs`` (trajectory mode),
        ``imputed`` (bool), ``imputed_pct`` (0-100), ``shade`` (a system's
        shade, see :func:`tabarena.website.website_format.system_shade`) and
        ``api`` (bool, a model or system behind a closed-source API; drawn with
        a dashed outline).
    mode
        ``"scatter"`` (one point per method-variant, connectors link a
        method's variants) or ``"trajectory"`` (one line per method over
        ``n_configs``).
    title
        The figure title drawn above the chart, joined with the shown
        subset's label when the page holds ``subsets``; the page's title box
        edits it per subset, and an emptied box draws none. ``None`` (the
        default) leaves only the subset label, or no title.
    metric_keys
        Which metrics of :data:`_METRIC_SPECS` to offer on the y-axis
        selector; defaults to every metric whose column is present.
    x_keys
        Which axes of :data:`_X_AXIS_SPECS` and :data:`_METRIC_X_AXIS_SPECS`
        the page's x-axis selector offers, the first shown at load (one axis
        hides the selector); defaults to every axis whose column is present.
    subsets
        ``(key, label)`` pairs of the task subsets ``points`` holds (its
        ``subset`` column names each point's key): the page's subset
        selector shows one at a time, the first at load. ``None`` (the
        default): ``points`` is one subset and the page has no selector.
    chips_side
        ``"left"`` places the controls + method chips left of the chart,
        ``"right"`` mirrors the columns.
    dim_off_front
        Draw the active points that are not vertices of the current Pareto front
        smaller and fainter, so the front members stand out among a large selection.
    hide_unselected
        Open with the unselected methods hidden rather than greyed out, and the
        dashed front drawn through the shown points only; the page's "Hide
        unselected" button toggles it.
    method_names
        Display names by ``method``, for the chart's labels, the chips, the
        tooltips and the data table; the page's rename buttons edit them, and
        a method without one shows its own name.
    drop_incomplete
        Drop the points that lack a value on any offered axis (the default).
        ``False`` keeps them: each view then draws the points that have a value
        on both of its axes, so a method missing one metric still shows on
        the others.
    axis_specs
        Further x-axes by key (:func:`x_axis_specs`), offered next to the
        built-in ones; a key of a built-in axis takes its place. ``None``
        (the default) offers the built-in axes alone.
    """
    if chips_side not in ("left", "right"):
        raise ValueError(f"Unknown chips_side: {chips_side!r}")
    if mode not in ("scatter", "trajectory"):
        raise ValueError(f"Unknown mode: {mode!r}")

    if metric_keys is None:
        metric_keys = [k for k in _METRIC_SPECS if k in points.columns]
    missing = [k for k in metric_keys if k not in points.columns]
    if not metric_keys or missing:
        raise ValueError(f"points must contain at least one metric column; missing={missing}, available={metric_keys}")
    x_specs = {**_X_AXIS_SPECS, **_METRIC_X_AXIS_SPECS, **(axis_specs or {})}
    if x_keys is None:
        x_keys = [k for k in x_specs if k in points.columns]
    missing_x = [k for k in x_keys if k not in points.columns]
    if not x_keys or missing_x:
        raise ValueError(f"points must contain at least one x column; missing={missing_x}, available={x_keys}")
    for col in ("method", "family", *(["subset"] if subsets else [])):
        if col not in points.columns:
            raise ValueError(f"points is missing required column {col!r}")
    if subsets:
        unknown = set(points["subset"]) - {key for key, _ in subsets}
        if unknown:
            raise ValueError(f"points name subsets the `subsets` list lacks: {sorted(unknown)}")

    data = points.copy()
    if "imputed" not in data.columns:
        data["imputed"] = False
    if "imputed_pct" not in data.columns:
        data["imputed_pct"] = 0.0
    data["imputed"] = data["imputed"].fillna(False).astype(bool)
    data["imputed_pct"] = data["imputed_pct"].fillna(0.0).astype(float)

    # The time axes are logarithmic: a time that is not positive cannot be placed.
    log_keys = [k for k in x_keys if x_specs[k].get("scale", "log") == "log"]
    for x_key in log_keys:
        data[x_key] = data[x_key].where(data[x_key] > 0)
    if drop_incomplete:
        data = data.dropna(subset=[*x_keys, *metric_keys])
    else:
        data = data.dropna(subset=x_keys, how="all").dropna(subset=metric_keys, how="all")

    # Point order per method defines the connector/trajectory line direction.
    if mode == "scatter":
        variant_rank = {v: i for i, v in enumerate(_VARIANT_ORDER)}
        if "variant" in data.columns:
            data["_rank"] = data["variant"].map(variant_rank).fillna(len(variant_rank))
        else:
            data["_rank"] = len(variant_rank)
    else:
        data["_rank"] = data["n_configs"] if "n_configs" in data.columns else data[x_keys[0]]
    data = data.sort_values(["method", "_rank"]).drop(columns=["_rank"]).reset_index(drop=True)

    keep_cols = ["method", "family", *x_keys, *metric_keys, "imputed", "imputed_pct"]
    for opt in ("variant", "n_configs", "shade", "api", *(["subset"] if subsets else [])):
        if opt in data.columns:
            keep_cols.append(opt)
    data = data[keep_cols]

    config = {
        "mode": mode,
        "title": title,
        "metrics": [_METRIC_SPECS[k] for k in metric_keys],
        "xAxes": [x_specs[k] for k in x_keys],
        "subsets": [{"key": key, "label": label} for key, label in subsets] if subsets else None,
        "chipsSide": chips_side,
        "dimOffFront": dim_off_front,
        "hideUnselected": hide_unselected,
        "methodNames": dict(method_names or {}),
    }

    html = render_explorer_html(EXPLORER_TEMPLATE, page_title=page_title, config=config, points=data)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(html, encoding="utf-8")
    return save_path
