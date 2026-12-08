"""Focus-style Pareto-front scatter used by the website figures.

Design: color encodes the *model family* (few hues) instead of one hue per
method; only Pareto-front members plus an explicit ``focus_methods`` list are
emphasized (family color, direct label, full opacity) while every other method
recedes into a grey field. Thin connectors tie a method's variants (default /
tuned / tuned + ensembled) together, and the legend collapses to a single strip
above the axes.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from tabarena.plot.plot_pareto_frontier import get_pareto_frontier, plot_optimal_arrow

if TYPE_CHECKING:
    import pandas as pd

#: Family display name (see ``tabarena.website.website_format.Constants``) -> color.
#: Mirrors the leaderboard website's ``model_type_color`` (the Space repo's
#: ``constants.py``), which colors model names in the tables — every surface
#: speaks the same family color language. Family identity is always backed by
#: a direct text label on emphasized methods, never color alone.
FAMILY_COLORS: dict[str, str] = {
    "Foundation Model": "#b07cf0",  # purple
    "Neural Network": "#5aa9e6",  # blue
    "Tree-based": "#5cb85c",  # green
    "System": "#f0a35a",  # orange
    "Baseline": "#9e9e9e",  # gray
    "Other": "#9e9e9e",  # gray
}

#: A system's color by the tag that shades it (see ``website_format.system_shade``): a darker
#: System orange. A system without a shade keeps ``FAMILY_COLORS["System"]``; a closed-source
#: API keeps its color and gets a dashed outline instead.
SYSTEM_SHADE_COLORS: dict[str, str] = {
    "with-llm": "#dc8540",  # darker orange
}

#: Legend label of each system shade.
SYSTEM_SHADE_LABELS: dict[str, str] = {
    "with-llm": "System with LLMs",
}


def color_of(key: str | None) -> str:
    """Color of a family or a system shade; anything else gets the "Other" color."""
    return SYSTEM_SHADE_COLORS.get(key) or FAMILY_COLORS.get(key, FAMILY_COLORS["Other"])


def legend_swatches(keys: set[str]) -> list[tuple[str, str]]:
    """``(color, label)`` of each family and system shade in ``keys``, in legend order.

    Families follow :data:`FAMILY_COLORS`, with each system shade right after the plain System.
    """
    swatches = []
    for family, color in FAMILY_COLORS.items():
        swatches.append((family, color, family))
        if family == "System":
            swatches += [(key, shade, SYSTEM_SHADE_LABELS[key]) for key, shade in SYSTEM_SHADE_COLORS.items()]
    return [(color, label) for key, color, label in swatches if key in keys]


#: Grey used for non-emphasized ("field") methods.
MUTED_COLOR = "#b9b8b1"

#: How far an emphasized marker's edge is blended from its family color toward black.
EDGE_DARKEN = 0.4

#: Variant ("Type") -> matplotlib marker; mirrors ``LeaderboardReporter.style_markers``.
DEFAULT_VARIANT_MARKERS: dict[str, str] = {
    "Default": "o",
    "Tuned": "s",
    "Tuned + Ens.": "X",
    "End-to-end": "D",
    "Best": "*",
    "Default, Holdout": "^",
    "Tuned, Holdout": "<",
    "Tuned + Ens., Holdout": ">",
}


def compute_front_methods(
    data: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    method_col: str,
    max_X: bool = False,
    max_Y: bool = False,
) -> tuple[list[tuple[float, float]], set[str]]:
    """Pareto-front vertices over all points + the set of methods that define the front."""
    front, names = get_pareto_frontier(
        Xs=list(data[x_col]),
        Ys=list(data[y_col]),
        names=list(data[method_col]),
        max_X=max_X,
        max_Y=max_Y,
        include_boundary_edges=False,
    )
    return front, {n for n in names if n is not None}


def marker_edge_color(family_color: str) -> str:
    """Edge color of an emphasized marker: its family color, darkened.

    The face already carries the family color, so the edge is a darker shade of it rather
    than black. ``family_color`` is ``#rrggbb`` (the :data:`FAMILY_COLORS` form) and so is
    the result, which the interactive explorers emit into their CSS.
    """
    channels = (int(family_color[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c * (1 - EDGE_DARKEN)):02x}" for c in channels)


def plot_pareto_focus(
    data: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    method_col: str = "Method",
    variant_col: str = "Type",
    family_col: str = "Family",
    shade_col: str = "Shade",
    api_col: str = "API",
    max_X: bool = False,
    max_Y: bool = False,
    xlog: bool = True,
    focus_methods: list[str] | None = None,
    emphasize_all: bool = False,
    label_halo: bool = True,
    imputed_col: str | None = None,
    y_margin: float = 0.1,
    muted_size: float = 70,
    muted_alpha: float = 0.55,
    x_label: str | None = None,
    y_label: str | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
    add_optimal_arrow: bool = True,
    variant_markers: dict[str, str] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    figsize: tuple[float, float] = (10.5, 7.4),
):
    """Render the focus-style Pareto scatter.

    Parameters
    ----------
    data
        One row per (method, variant) point. Must contain ``x_col``, ``y_col``,
        ``method_col`` (method display name, e.g. "CatBoost"), ``variant_col``
        (e.g. "Default"/"Tuned"/"Tuned + Ens.") and ``family_col`` (a key of
        :data:`FAMILY_COLORS`).
    shade_col
        Optional column naming a system's shade (a key of :data:`SYSTEM_SHADE_COLORS`), which
        replaces its family color; empty for everything else.
    api_col
        Optional boolean column marking a method behind a closed-source API, model or system.
        Its emphasized markers get a dashed edge and the legend explains it.
    focus_methods
        Methods to emphasize *in addition to* the Pareto-front members. Focused
        methods get a boxed label; front members a plain colored label.
    emphasize_all
        Emphasize (family colors + a plain label) *every* method instead of muting
        the Pareto-dominated ones. ``focus_methods`` still controls which labels
        are boxed.
    label_halo
        Draw the white stroke behind each label. Matplotlib writes text that carries
        path effects as glyph outlines, so pass False to keep the labels as text in
        an SVG.
    imputed_col
        Optional column holding each point's imputed-task fraction (0 to 1). A labeled
        method whose labeled point has a positive fraction gets it in its label, e.g.
        ``"FirePFN (31% imputed)"``, so a partly imputed score is not read as a measured one.
    y_margin
        Autoscale margin of the y axis, as a fraction of the data range on each side:
        room for the labels above the top points and below the bottom ones.
    muted_size, muted_alpha
        Marker area and opacity of the muted (Pareto-dominated, unfocused) methods.
        Emphasized markers are drawn at 130 and 0.95; smaller and fainter values push
        the field further into the background.
    max_X, max_Y
        Direction of "better" per axis (both False = lower-left is optimal).
    """
    import matplotlib.patheffects as PathEffects
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    try:
        from adjustText import adjust_text

        has_adjust_text = True
    except ImportError:
        has_adjust_text = False

    if variant_markers is None:
        variant_markers = DEFAULT_VARIANT_MARKERS
    if focus_methods is None:
        focus_methods = []

    data = data.dropna(subset=[x_col, y_col]).copy()
    variant_rank = {v: i for i, v in enumerate(variant_markers)}
    data["_variant_rank"] = data[variant_col].map(variant_rank).fillna(len(variant_rank))

    front, front_methods = compute_front_methods(
        data, x_col=x_col, y_col=y_col, method_col=method_col, max_X=max_X, max_Y=max_Y
    )
    emphasized = front_methods | {m for m in focus_methods if m in set(data[method_col])}
    if emphasize_all:
        emphasized = set(data[method_col])

    fig, ax = plt.subplots(figsize=figsize)
    if xlog:
        ax.set_xscale("log")

    method_family = data.groupby(method_col)[family_col].first().to_dict()
    method_shade = data.groupby(method_col)[shade_col].first().dropna().to_dict() if shade_col in data else {}
    api_methods = set(data.loc[data[api_col].fillna(False).astype(bool), method_col]) if api_col in data else set()

    def _color_key(method: str) -> str:
        return method_shade.get(method) or method_family.get(method)

    def _family_color(method: str) -> str:
        return color_of(_color_key(method))

    def _color(method: str) -> str:
        return _family_color(method) if method in emphasized else MUTED_COLOR

    # Connectors linking a method's variants (default -> tuned -> tuned + ensembled).
    for method, g in data.groupby(method_col):
        g = g.sort_values("_variant_rank")
        if len(g) < 2:
            continue
        emph = method in emphasized
        ax.plot(
            g[x_col],
            g[y_col],
            "-",
            color=_color(method),
            lw=1.4 if emph else 0.9,
            alpha=0.65 if emph else 0.45,
            zorder=2 if emph else 1,
        )

    # Points. An emphasized marker's edge is a darker shade of its family color; a muted
    # marker keeps a white hairline so the grey field stays easy to ignore.
    for _, p in data.iterrows():
        method = p[method_col]
        emph = method in emphasized
        dashed = emph and method in api_methods
        ax.scatter(
            p[x_col],
            p[y_col],
            marker=variant_markers.get(p[variant_col], "o"),
            s=130 if emph else muted_size,
            facecolor=to_rgba(_color(method), 0.95 if emph else muted_alpha),
            edgecolor="#0b0b0b" if dashed else marker_edge_color(_family_color(method)) if emph else "white",
            linewidth=1.6 if dashed else 1.0 if emph else 0.4,
            linestyles=(0, (2.0, 1.4)) if dashed else "solid",
            zorder=4 if emph else 3,
        )

    ax.margins(y=y_margin)
    if ylim is not None:
        ax.set_ylim(ylim)

    # Pareto-front staircase, extended to the axis edges. ``get_pareto_frontier``
    # orders vertices starting at the better-X end, so the vertical extension
    # (toward the worst Y) attaches to the first vertex and the horizontal
    # extension (toward the worst X) to the last one.
    ax.autoscale_view()
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    y_worst_edge = y_min if max_Y else y_max
    x_worst_edge = x_min if max_X else x_max
    fx = [front[0][0], *[v[0] for v in front], x_worst_edge]
    fy = [y_worst_edge, *[v[1] for v in front], front[-1][1]]
    ax.plot(fx, fy, "--", color="#0b0b0b", lw=1.5, zorder=2)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    if add_optimal_arrow:
        plot_optimal_arrow(ax=ax, max_X=max_X, max_Y=max_Y, size=0.45, scale=1.2)

    # Direct labels: one per emphasized method, anchored at its best-Y point.
    texts = []
    for method in sorted(emphasized):
        g = data[data[method_col] == method]
        if g.empty:
            continue
        p = g.loc[g[y_col].idxmax() if max_Y else g[y_col].idxmin()]
        is_focus = method in focus_methods
        label = method
        if imputed_col is not None and imputed_col in g.columns and p[imputed_col] > 0:
            label = f"{method} ({p[imputed_col] * 100:.0f}% imputed)"
        txt = ax.text(
            p[x_col],
            p[y_col],
            label,
            fontsize=10.5 if is_focus else 9.5,
            color=_family_color(method),
            fontweight="bold",
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#0b0b0b", linewidth=1.2, alpha=0.9)
            if is_focus
            else None,
            zorder=6,
        )
        if label_halo:
            txt.set_path_effects([PathEffects.withStroke(linewidth=3, foreground="white")])
        texts.append(txt)
    if has_adjust_text and texts:
        adjust_text(
            texts,
            x=data[x_col].tolist(),
            y=data[y_col].tolist(),
            ax=ax,
            force_text=(0.35, 0.5),
            force_static=(0.6, 0.8),
            expand=(1.15, 1.3),
            arrowprops=dict(arrowstyle="-", color="#898781", lw=0.6, alpha=0.7),
            iter_lim=120,
        )

    # Single legend strip above the axes: family swatches, variant markers,
    # front line, grey "other methods" swatch.
    variants_present = [v for v in variant_markers if v in set(data[variant_col])]
    handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for color, label in legend_swatches({_color_key(m) for m in emphasized})
    ]
    handles += [
        Line2D(
            [0],
            [0],
            marker=variant_markers[v],
            ls="None",
            markerfacecolor="white",
            markeredgecolor="#0b0b0b",
            markersize=8,
            label=v,
        )
        for v in variants_present
    ]
    handles.append(Line2D([0], [0], ls="--", color="#0b0b0b", lw=1.5, label="Pareto front"))
    if api_methods & emphasized:
        handles.append(
            Patch(facecolor="white", edgecolor="#0b0b0b", linestyle=(0, (2.0, 1.4)), lw=1.4, label="Closed-source API")
        )
    if len(emphasized) < data[method_col].nunique():
        handles.append(Patch(facecolor=MUTED_COLOR, edgecolor="none", label="Other methods"))
    legend = ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=4,
        frameon=False,
        fontsize=10,
        handletextpad=0.5,
        columnspacing=1.2,
        borderaxespad=0.0,
    )

    ax.set_xlabel(x_label if x_label is not None else x_col, fontsize=13)
    ax.set_ylabel(y_label if y_label is not None else y_col, fontsize=13)
    ax.grid(True, color="#e1e0d9", lw=0.7)
    ax.tick_params(labelsize=10, color="#c3c2b7")
    for spine in ax.spines.values():
        spine.set_color("#c3c2b7")
    if title is not None:
        # The legend strip sits just above the axes; pad the title past it
        # (one legend row ≈ 22pt at this font size).
        legend_rows = math.ceil(len(handles) / 4)
        ax.set_title(title, fontsize=15, pad=14 + 22 * legend_rows)

    fig.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(str(save_path)), exist_ok=True)
        fig.savefig(str(save_path), dpi=300, bbox_inches="tight", bbox_extra_artists=[legend])
    if show:
        plt.show()
    plt.close(fig)
