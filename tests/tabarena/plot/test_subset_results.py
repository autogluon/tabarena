"""Tests for the per-family / per-model subset-overview plots.

Renders against small synthetic leaderboards (Agg backend, tmp_path output) — the goal is to
exercise the full draw path for both plot kinds × both default metrics, including the contender
line, imputed hatching, and graceful skipping when no configured methods are present.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg", force=True)

from tabarena.plot.subset_results import MetricSpec, plot_subset_results

_SUBTYPE_SUFFIX = {"tuned_ensemble": "tuned + ensemble", "default": "default"}


def _leaderboard(seed: int) -> pd.DataFrame:
    """One synthetic subset leaderboard with the columns the plots consume."""
    rng = np.random.default_rng(seed)
    rows = []
    methods = [
        ("RealMLP", "tuned_ensemble"),
        ("RealMLP", "default"),
        ("CatBoost", "tuned_ensemble"),
        ("CatBoost", "default"),
        ("RandomForest", "default"),
        ("TabPFN-2.6", "default"),  # TFM family; flagged imputed below
        ("TabPFN-3", "default"),  # the contender
    ]
    for name, subtype in methods:
        elo = float(rng.uniform(1000, 1400))
        improvability = float(rng.uniform(0.02, 0.3))
        rows.append(
            {
                "method": f"{name} ({_SUBTYPE_SUFFIX[subtype]})",
                "method_subtype": subtype,
                "elo": elo,
                "elo+": 25.0,
                "elo-": 20.0,
                "improvability": improvability,
                "improvability+": 0.02,
                "improvability-": 0.015,
                "imputed": 0.3 if name == "TabPFN-2.6" else 0.0,
                "n_datasets_total": 42,
            },
        )
    return pd.DataFrame(rows)


@pytest.fixture
def leaderboards() -> dict[str, pd.DataFrame]:
    return {label: _leaderboard(seed) for seed, label in enumerate(["random", "tiny", "full"])}


def test_renders_all_kinds_and_metrics_with_contender(leaderboards, tmp_path):
    saved = plot_subset_results(leaderboards, tmp_path, contenders=["TabPFN-3"])
    assert sorted(saved) == [
        "per_family_elo",
        "per_family_improvability",
        "per_model_elo",
        "per_model_improvability",
    ]
    for path in saved.values():
        assert path.exists()
        assert path.with_suffix(".png").exists()


def test_unknown_metric_raises(leaderboards, tmp_path):
    with pytest.raises(ValueError, match="Unknown metric"):
        plot_subset_results(leaderboards, tmp_path, metrics=["winrate"])


def test_custom_metric_spec(leaderboards, tmp_path):
    spec = MetricSpec(
        name="winrate",
        column="elo",  # reuse an existing column; only the spec plumbing is under test
        higher_is_better=True,
        ylabel="Elo",
        ylabel_family="Elo (Best Model)",
        tick_step=100,
    )
    saved = plot_subset_results(leaderboards, tmp_path, plot_kinds=["per_model"], metrics=[spec])
    assert list(saved) == ["per_model_winrate"]


def test_per_family_skipped_when_no_known_methods(leaderboards, tmp_path):
    renamed = {label: lb.assign(method="Mystery-" + lb["method"]) for label, lb in leaderboards.items()}
    saved = plot_subset_results(renamed, tmp_path, metrics=["elo"])
    # per_family has nothing to draw (no family contains Mystery-* methods); per_model plots any method.
    assert list(saved) == ["per_model_elo"]


def test_unlisted_foundation_model_joins_the_tfm_family(leaderboards):
    from matplotlib.text import Text

    from tabarena.plot import subset_results as sr

    # TabPFN-3.5 is in no default group but is typed a foundation model; it beats every listed TFM.
    boosted = {
        label: pd.concat([lb, lb[lb["method"] == "TabPFN-3 (default)"].assign(method="TabPFN-3.5 (default)", elo=2e3)])
        for label, lb in leaderboards.items()
    }
    order = list(boosted)
    df = sr._prepare_frame(boosted, order)
    groups = sr._with_extra_methods(sr.DEFAULT_FAMILY_GROUPS, "TFM", sr._foundation_models(df))
    assert "TabPFN-3.5" in groups["TFM"]["methods"]
    assert "TabPFN-3.5" not in sr.DEFAULT_FAMILY_GROUPS["TFM"]["methods"]

    fig = sr._per_family_figure(df, order, sr.METRIC_SPECS["elo"], groups, [])
    labels = [t.get_text() for t in fig.findobj(Text)]
    assert any("TabPFN-3.5" in label for label in labels), labels


def test_a_system_keeps_its_name_and_gets_the_system_line(leaderboards, tmp_path):
    from matplotlib.text import Text

    from tabarena.plot import subset_results as sr

    # A system row has no subtype; its name starts like a foundation model's, and its parentheses are part of it.
    system = "TabPFN-3.5-Thinking (max)"
    with_system = {
        label: pd.concat([lb, lb.iloc[[0]].assign(method=system, method_subtype=np.nan, elo=2e3)])
        for label, lb in leaderboards.items()
    }
    order = list(with_system)
    df = sr._prepare_frame(with_system, order, frozenset({system}))
    assert set(df.loc[df["method"] == system, "method_subtype"]) == {sr.SYSTEM_SUBTYPE}
    assert system not in sr._foundation_models(df, frozenset({system}))
    # Without the system list, "(max)" is stripped like a model's subtype suffix.
    assert system not in set(sr._prepare_frame(with_system, order)["method"])

    groups = {**sr.DEFAULT_FAMILY_GROUPS, "System": {"family": "System", "subtype": "S", "methods": [system]}}
    fig = sr._per_family_figure(df, order, sr.METRIC_SPECS["elo"], groups, [])
    labels = [t.get_text() for t in fig.findobj(Text)]
    assert any(system in label for label in labels), labels
    for contenders in ([], [system]):
        saved = plot_subset_results(
            with_system, tmp_path / str(len(contenders)), contenders=contenders, systems=[system]
        )
        assert len(saved) == 4


def test_per_model_width_grows_with_the_number_of_methods(leaderboards):
    from tabarena.plot import subset_results as sr

    def width(lbs):
        order = list(lbs)
        fig = sr._per_model_figure(sr._prepare_frame(lbs, order), order, sr.METRIC_SPECS["elo"], {}, [], None)
        return fig.get_size_inches()[0]

    many = {
        label: pd.concat([lb, *(lb.assign(method=lb["method"] + f" {i}") for i in range(4))])
        for label, lb in leaderboards.items()
    }
    assert width(many) > width(leaderboards)


@pytest.mark.parametrize(("legend_members", "expected"), [("best", "(CatBoost, ...)"), ("all", "(CatBoost, XGBoost)")])
def test_family_legend_names_the_best_member_or_all_members(leaderboards, legend_members, expected):
    from matplotlib.text import Text

    from tabarena.plot import subset_results as sr

    # Two GBDT members: "best" names only the best one, "all" lists both in their group's order.
    lbs = {
        k: pd.concat([lb, lb[lb["method"] == "RandomForest (default)"].assign(method="XGBoost (default)", elo=1.0)])
        for k, lb in leaderboards.items()
    }
    order = list(lbs)
    fig = sr._per_family_figure(
        sr._prepare_frame(lbs, order),
        order,
        sr.METRIC_SPECS["elo"],
        sr.DEFAULT_FAMILY_GROUPS,
        [],
        legend_members=legend_members,
    )
    labels = [t.get_text() for t in fig.findobj(Text)]
    assert expected in labels, labels


def test_family_legend_skips_a_member_that_is_only_on_the_easy_subsets(leaderboards):
    from matplotlib.text import Text

    from tabarena.plot import subset_results as sr

    # XGBoost has the higher average, but a value on one of the three subsets only.
    lbs = dict(leaderboards)
    xgb = lbs["tiny"][lbs["tiny"]["method"] == "RandomForest (default)"].assign(method="XGBoost (default)", elo=1900.0)
    lbs["tiny"] = pd.concat([lbs["tiny"], xgb])
    order = list(lbs)
    fig = sr._per_family_figure(
        sr._prepare_frame(lbs, order), order, sr.METRIC_SPECS["elo"], sr.DEFAULT_FAMILY_GROUPS, []
    )
    labels = [t.get_text() for t in fig.findobj(Text)]
    assert "(CatBoost, ...)" in labels, labels


def test_figsize_sets_the_figure_size_and_keeps_the_dataset_counts_under_the_axis(leaderboards):
    from tabarena.plot import subset_results as sr

    def counts_gap(figsize):
        order = list(leaderboards)
        fig = sr._per_family_figure(
            sr._prepare_frame(leaderboards, order),
            order,
            sr.METRIC_SPECS["elo"],
            sr.DEFAULT_FAMILY_GROUPS,
            [],
            figsize=figsize,
        )
        assert tuple(fig.get_size_inches()) == figsize
        renderer = fig.canvas.get_renderer()
        n_label = next(t for t in fig.axes[0].texts if t.get_text().startswith("N="))
        return fig.axes[0].get_window_extent(renderer).y0 - n_label.get_window_extent(renderer).y1

    # The "N=" row keeps its distance below the axes when the figure gets taller.
    assert counts_gap((6.0, 8.0)) == pytest.approx(counts_gap((6.0, 4.2)), abs=1.0)


@pytest.mark.parametrize(
    ("low", "high", "step"),
    [
        (1000.0, 1600.0, 100.0),  # the usual Elo range keeps the metric's own step
        (-1000.0, 3500.0, 500.0),  # the wide interval of a subset with few datasets gets a wider one
        (-40_000.0, 60_000.0, 10_000.0),
    ],
)
def test_the_y_axis_widens_its_step_instead_of_crowding_the_labels(low, high, step):
    from matplotlib.figure import Figure

    from tabarena.plot import subset_results as sr

    ax = Figure().subplots()
    sr._y_axis(ax, sr.METRIC_SPECS["elo"], low, high)
    ticks = ax.get_yticks()

    assert np.allclose(np.diff(ticks), step)
    assert len(ticks) <= sr._MAX_Y_TICKS + 3
    assert ticks[0] <= low
    assert ticks[-1] >= high
