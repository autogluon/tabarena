"""The plots of :mod:`bencheval.plotting` as methods of the evaluator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import plotting

if TYPE_CHECKING:
    import pandas as pd


class PlottingMixin:
    """Plots of a results table (mixed into :class:`~bencheval.evaluator.BenchmarkEvaluator`).

    Each method calls the function of the same purpose in :mod:`bencheval.plotting` with the evaluator's column
    names. The plotting packages are optional; see that module for the extras.
    """

    @staticmethod
    def plot_winrate_matrix(
        winrate_matrix: pd.DataFrame,
        save_path: str | None,
        title: str | None = None,
    ) -> None:
        """Draw a pairwise win-rate matrix as a heatmap (:func:`bencheval.plotting.plot_winrate_matrix`).

        Args:
            winrate_matrix: The output of :meth:`~bencheval.evaluator.BenchmarkEvaluator.compute_winrate_matrix`.
            save_path: Where the figure is written; ``None`` draws without writing.
            title: A title above the matrix.
        """
        plotting.plot_winrate_matrix(winrate_matrix, save_path=save_path, title=title)

    def plot_critical_diagrams(
        self, results_per_task: pd.DataFrame, save_path: str | None = None, show: bool = False, reverse: bool = False
    ) -> None:
        """Draw a critical-difference diagram of the methods' mean ranks
        (:func:`bencheval.plotting.plot_critical_diagram`).

        Args:
            results_per_task: The output of :meth:`~bencheval.evaluator.BenchmarkEvaluator.compute_results_per_task`.
            save_path: Where the figure is written; ``None`` draws without writing.
            show: Open the figure in a window.
            reverse: Draw the best rank on the right.
        """
        plotting.plot_critical_diagram(
            results_per_task, save_path, task=self.task_col, method=self.method_col, show=show, reverse=reverse
        )

    def plot_dataset_metric_distribution(
        self,
        results_per_task: pd.DataFrame,
        dataset: str,
        metric_col: str | None = None,
        *,
        sort_by: str = "median",
        ascending: bool = True,
        kind: str = "violin",
        show_points: str | bool = "outliers",
        log_y: bool = False,
        max_methods: int | None = 50,
        save_path: str | None = None,
        title: str | None = None,
    ) -> tuple[Any, pd.DataFrame]:
        """Plot how one column is distributed over the runs of each method on a single task
        (:func:`bencheval.plotting.plot_metric_distribution`).

        Args:
            results_per_task: The output of :meth:`~bencheval.evaluator.BenchmarkEvaluator.compute_results_per_task`,
                with one row per seed for a violin or box plot.
            dataset: The task to plot, a value of the task column.
            metric_col: The column to plot; the error column when ``None``.
            sort_by: Order the methods by their ``"median"`` or their ``"mean"``.
            ascending: Lowest first.
            kind: ``"violin"``, ``"box"`` or ``"bar"``.
            show_points: Which single runs a violin or box plot shows.
            log_y: Use a logarithmic y axis.
            max_methods: Keep this many methods, counted from the first in the order; ``None`` keeps all.
            save_path: Where the figure is written; ``.html`` for a page, any other format needs ``kaleido``.
            title: The title; the task and the column when ``None``.

        Returns:
            The plotly figure and the rows it shows.
        """
        return plotting.plot_metric_distribution(
            results_per_task,
            dataset,
            task=self.task_col,
            method=self.method_col,
            metric=self.error_col if metric_col is None else metric_col,
            sort_by=sort_by,
            ascending=ascending,
            kind=kind,
            show_points=show_points,
            log_y=log_y,
            max_methods=max_methods,
            save_path=save_path,
            title=title,
        )
