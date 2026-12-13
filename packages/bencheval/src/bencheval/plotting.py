"""Plots of a results table: the win-rate matrix, a critical-difference diagram, and one task's distribution.

The plotting packages are optional. ``pip install "bencheval[plot]"`` adds matplotlib and plotly, and
``pip install "bencheval[plot,critical-diagrams]"`` adds autorank for :func:`plot_critical_diagram`. Each
function imports what it needs when it is called, and says which extra is missing.

:class:`~bencheval.evaluator.BenchmarkEvaluator` has the same plots as methods that fill in its column names.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

if TYPE_CHECKING:
    from types import ModuleType


def _require(module: str, *, extra: str = "plot") -> ModuleType:
    """Import an optional plotting package.

    Raises:
        ImportError: The package is not installed; the message names the extra that has it.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        package = module.split(".", maxsplit=1)[0]
        raise ImportError(
            f'{package} is not installed and this plot needs it. Fix: pip install "bencheval[{extra}]".'
        ) from error


def _make_parent(save_path: str | os.PathLike) -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)


def plot_winrate_matrix(winrate_matrix: pd.DataFrame, save_path: str | None = None, title: str | None = None) -> None:
    """Draw a pairwise win-rate matrix as a heatmap with the rate of every cell in percent.

    Args:
        winrate_matrix: A square frame with methods as index and columns; cell (i, j) is the share of comparisons
            method i wins against method j, between 0 and 1 (:func:`bencheval.winrate_utils.compute_winrate_matrix`).
        save_path: Where the figure is written; the format follows the file extension. ``None`` draws without
            writing.
        title: A title above the matrix.

    Raises:
        ImportError: matplotlib is not installed.
    """
    plt = _require("matplotlib.pyplot")
    ticker = _require("matplotlib.ticker")

    z = (winrate_matrix * 100).round().astype("Int64")
    n_rows, n_cols = z.shape

    # the figure grows with the matrix, from a minimum that fits a small one
    fig, ax = plt.subplots(figsize=(max(11.1, 0.55 * n_cols + 3), max(9.0, 0.45 * n_rows + 2)), constrained_layout=True)
    im = ax.imshow(z.astype(float).to_numpy(), cmap="PRGn", vmin=0, vmax=100)

    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xticklabels(z.columns, fontsize=16, rotation=330, ha="right", va="bottom", rotation_mode="anchor")
    ax.set_yticklabels(z.index, fontsize=16)
    ax.tick_params(axis="x", pad=-2)
    ax.tick_params(axis="x", which="both", length=0)
    ax.tick_params(axis="y", which="both", length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Model B: Loser", fontsize=18)
    ax.set_ylabel("Model A: Winner", fontsize=18)

    cmap = plt.get_cmap("PRGn")
    norm = plt.Normalize(vmin=0, vmax=100)
    values = z.to_numpy()
    for i in range(n_rows):
        for j in range(n_cols):
            val = values[i, j]
            if pd.isna(val):
                text, text_color = "", "black"
            else:
                text = f"{int(val)}"
                r, g, b, _ = cmap(norm(float(val)))
                # dark text on a light cell and light text on a dark one
                text_color = "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "white"
            ax.text(j, i, text, ha="center", va="center", fontsize=16, color=text_color)

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.set_title("Win Rate", fontsize=18, pad=12, loc="left")
    cbar.ax.tick_params(labelsize=16)
    cbar.ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{int(x)}%"))

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.set_ylim(n_rows - 0.5, -0.5)

    if title is not None:
        # centred on the matrix and not on the figure, which the colorbar widens to the right
        fig.canvas.draw()
        box = ax.get_position()
        fig.suptitle(title, fontsize=20, fontweight="bold", x=(box.x0 + box.x1) / 2)

    if save_path is not None:
        _make_parent(save_path)
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_critical_diagram(
    results_per_task: pd.DataFrame,
    save_path: str | None = None,
    *,
    task: str = "task",
    method: str = "method",
    rank: str = "rank",
    show: bool = False,
    reverse: bool = False,
) -> None:
    """Draw a critical-difference diagram of the methods' mean ranks.

    The ranks are averaged per task and method and compared with autorank's nonparametric tests at a
    significance level of 0.05: a Friedman test and the Nemenyi post-hoc test for three or more methods.
    Methods joined by a bar do not differ significantly. autorank needs at least five tasks.

    Args:
        results_per_task: One row per task and method (or task, seed and method) with a rank column.
        save_path: Where the figure is written; ``None`` draws without writing.
        task: The task column.
        method: The method column.
        rank: The rank column; 1 is best.
        show: Open the figure in a window.
        reverse: Draw the best rank on the right.

    Raises:
        ImportError: matplotlib or autorank is not installed.
    """
    plt = _require("matplotlib.pyplot")
    autorank = _require("autorank", extra="critical-diagrams")
    cd_diagram = _require("autorank._util", extra="critical-diagrams").cd_diagram

    with plt.rc_context({"text.usetex": False, "font.size": 12}):
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot(1, 1, 1)

        data = results_per_task.pivot_table(index=task, columns=method, values=rank)
        result = autorank.autorank(data, alpha=0.05, verbose=False, order="ascending", force_mode="nonparametric")

        try:
            cd_diagram(result, reverse=reverse, ax=ax, width=6)
        except KeyError:
            print("Not enough methods to generate cd_diagram, skipping...")
            return

        if save_path is not None:
            _make_parent(save_path)
            plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1)
        if show:
            plt.show()


def plot_metric_distribution(
    results_per_task: pd.DataFrame,
    task_name: str,
    *,
    task: str = "task",
    method: str = "method",
    metric: str = "metric_error",
    sort_by: Literal["median", "mean"] = "median",
    ascending: bool = True,
    kind: Literal["violin", "box", "bar"] = "violin",
    show_points: str | bool = "outliers",
    log_y: bool = False,
    max_methods: int | None = 50,
    save_path: str | None = None,
    title: str | None = None,
) -> tuple[Any, pd.DataFrame]:
    """Plot how one column is distributed over the runs of each method on a single task.

    Args:
        results_per_task: One row per task and method, or per task, seed and method.
        task_name: The task to plot, a value of the task column.
        task: The task column.
        method: The method column.
        metric: The column to plot, such as the error, ``rank`` or ``improvability``.
        sort_by: Order the methods by their median or their mean.
        ascending: Lowest first, which puts the best method first for an error.
        kind: The plot type. Violin and box plots need more than one row per method; with one row per method
            the plot is a bar chart.
        show_points: Which single runs a violin or box plot shows: ``True``, ``False``, ``"all"`` or ``"outliers"``.
        log_y: Use a logarithmic y axis.
        max_methods: Keep this many methods, counted from the first in the order; ``None`` keeps all.
        save_path: Where the figure is written. A path that ends in ``.html`` is written as a page; any other
            format is an image and needs the ``kaleido`` package.
        title: The title; the task and the column when ``None``.

    Returns:
        The plotly figure and the rows it shows.

    Raises:
        ImportError: plotly is not installed.
        ValueError: A column is missing, the task has no row, or ``sort_by`` or ``kind`` is not one of its
            values.
    """
    px = _require("plotly.express")

    missing = [column for column in (task, method, metric) if column not in results_per_task.columns]
    if missing:
        raise ValueError(
            f"results_per_task is missing required columns: {missing}\n"
            f"Available columns: {list(results_per_task.columns)}",
        )
    df = results_per_task.loc[results_per_task[task] == task_name].copy()
    if df.empty:
        raise ValueError(
            f"No rows found for {task} == {task_name!r}.\n"
            f"Available datasets: {sorted(results_per_task[task].unique())[:50]}",
        )
    df = df.dropna(subset=[metric])

    if sort_by not in {"median", "mean"}:
        raise ValueError(f"Invalid sort_by={sort_by!r}. Expected 'median' or 'mean'.")
    per_method = df.groupby(method)[metric]
    has_distribution = bool((per_method.size() > 1).any())
    sorter = (per_method.median() if sort_by == "median" else per_method.mean()).sort_values(ascending=ascending)
    if max_methods is not None and len(sorter) > max_methods:
        sorter = sorter.iloc[:max_methods]
        df = df[df[method].isin(sorter.index)].copy()
    order = {method: list(sorter.index)}

    plot_kind = "bar" if kind in {"violin", "box"} and not has_distribution else kind
    if title is None:
        title = f"{task_name}: {metric} across methods"
    if plot_kind == "violin":
        fig = px.violin(df, x=method, y=metric, category_orders=order, box=True, points=show_points, title=title)
    elif plot_kind == "box":
        fig = px.box(df, x=method, y=metric, category_orders=order, points=show_points, title=title)
    elif plot_kind == "bar":
        fig = px.bar(sorter.rename(metric).reset_index(), x=method, y=metric, category_orders=order, title=title)
    else:
        raise ValueError(f"Invalid kind={kind!r}. Expected 'violin', 'box', or 'bar'.")

    fig.update_layout(
        xaxis_title="Method",
        yaxis_title=metric,
        xaxis_tickangle=45,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True)
    if log_y:
        fig.update_yaxes(type="log")

    if save_path is not None:
        _make_parent(save_path)
        if str(save_path).lower().endswith(".html"):
            fig.write_html(save_path)
        else:
            fig.write_image(save_path)
    return fig, df
