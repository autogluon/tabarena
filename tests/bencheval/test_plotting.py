"""The plots of :mod:`bencheval.plotting`."""

from __future__ import annotations

import importlib
import os

import pandas as pd
import pytest

from bencheval import BenchmarkEvaluator, load_example_results, plotting

os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(scope="module")
def per_task() -> pd.DataFrame:
    evaluator = BenchmarkEvaluator(seed_column="seed")
    return evaluator.compute_results_per_task(load_example_results(), include_seed_col=True)


def _without(monkeypatch, package: str) -> None:
    real = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name.split(".")[0] == package:
            raise ImportError(f"No module named {package!r}")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(plotting.importlib, "import_module", import_module)


def test_a_plot_names_the_extra_of_the_package_it_lacks(monkeypatch, per_task):
    _without(monkeypatch, "matplotlib")
    with pytest.raises(ImportError, match=r'matplotlib is not installed.*pip install "bencheval\[plot\]"'):
        plotting.plot_winrate_matrix(pd.DataFrame([[None, 0.5], [0.5, None]], index=list("ab"), columns=list("ab")))

    _without(monkeypatch, "plotly")
    with pytest.raises(ImportError, match=r'plotly is not installed.*pip install "bencheval\[plot\]"'):
        plotting.plot_metric_distribution(per_task, "credit-g")


def test_the_critical_diagram_names_its_own_extra(monkeypatch, per_task):
    pytest.importorskip("matplotlib")
    _without(monkeypatch, "autorank")

    with pytest.raises(ImportError, match=r'autorank is not installed.*"bencheval\[critical-diagrams\]"'):
        plotting.plot_critical_diagram(per_task)


def test_the_winrate_matrix_is_written_with_its_folders(per_task, tmp_path):
    pytest.importorskip("matplotlib")
    matrix = BenchmarkEvaluator(seed_column="seed").compute_winrate_matrix(per_task)

    plotting.plot_winrate_matrix(matrix, save_path=str(tmp_path / "figures" / "winrate.png"), title="Example")

    assert (tmp_path / "figures" / "winrate.png").stat().st_size > 0


def test_the_distribution_of_one_task(per_task, tmp_path):
    pytest.importorskip("plotly")

    figure, shown = plotting.plot_metric_distribution(
        per_task, "credit-g", max_methods=3, save_path=str(tmp_path / "pages" / "credit-g.html")
    )

    assert "<html>" in (tmp_path / "pages" / "credit-g.html").read_text()
    assert figure.data[0].type == "violin"
    best = per_task[per_task.task == "credit-g"].groupby("method").metric_error.median().nsmallest(3)
    assert sorted(shown.method.unique()) == sorted(best.index)
    assert set(shown.task) == {"credit-g"}


def test_one_row_per_method_is_drawn_as_bars(per_task):
    pytest.importorskip("plotly")
    one_seed = per_task[per_task.seed == 0]

    figure, _ = plotting.plot_metric_distribution(one_seed, "credit-g", metric="rank", sort_by="mean")

    assert figure.data[0].type == "bar"
    assert list(figure.data[0].y) == sorted(one_seed[one_seed.task == "credit-g"]["rank"])


def test_what_the_distribution_plot_refuses(per_task):
    pytest.importorskip("plotly")

    with pytest.raises(ValueError, match="missing required columns: \\['score'\\]"):
        plotting.plot_metric_distribution(per_task, "credit-g", metric="score")
    with pytest.raises(ValueError, match="No rows found for task == 'no-such-task'"):
        plotting.plot_metric_distribution(per_task, "no-such-task")
    with pytest.raises(ValueError, match="Invalid kind='pie'"):
        plotting.plot_metric_distribution(per_task, "credit-g", kind="pie")
    with pytest.raises(ValueError, match="Invalid sort_by='max'"):
        plotting.plot_metric_distribution(per_task, "credit-g", sort_by="max")


def test_the_evaluator_plots_with_its_own_column_names(tmp_path):
    pytest.importorskip("plotly")
    renamed = load_example_results().rename(columns={"method": "model", "task": "dataset", "seed": "fold"})
    evaluator = BenchmarkEvaluator(method_col="model", task_col="dataset", seed_column="fold")
    per_task = evaluator.compute_results_per_task(renamed, include_seed_col=True)

    figure, shown = evaluator.plot_dataset_metric_distribution(per_task, dataset="diabetes", kind="box")

    assert figure.data[0].type == "box"
    assert shown.model.nunique() == 8
