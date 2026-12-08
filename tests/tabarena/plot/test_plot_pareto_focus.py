from __future__ import annotations

import matplotlib
import pandas as pd
from matplotlib.colors import to_rgb

matplotlib.use("Agg", force=True)

from tabarena.plot.plot_pareto_focus import (
    FAMILY_COLORS,
    SYSTEM_SHADE_COLORS,
    compute_front_methods,
    marker_edge_color,
    plot_pareto_focus,
)


def _toy_points() -> pd.DataFrame:
    """Four points, three methods; method C is dominated by A's default."""
    return pd.DataFrame(
        {
            "Method": ["A", "A", "B", "C"],
            "Type": ["Default", "Tuned", "Default", "Default"],
            "Family": ["Tree-based", "Tree-based", "Foundation Model", "Neural Network"],
            "x": [0.1, 0.5, 1.0, 0.2],
            "y": [10.0, 8.0, 5.0, 30.0],
        }
    )


def test_compute_front_methods_min_min():
    front, methods = compute_front_methods(
        _toy_points(), x_col="x", y_col="y", method_col="Method", max_X=False, max_Y=False
    )
    assert methods == {"A", "B"}
    # Staircase runs from the best-x end toward the best-y end.
    assert front[0] == (0.1, 10.0)
    assert front[-1] == (1.0, 5.0)


def test_compute_front_methods_max_y():
    _, methods = compute_front_methods(
        _toy_points(), x_col="x", y_col="y", method_col="Method", max_X=False, max_Y=True
    )
    # Higher-is-better on y: A's default (leftmost) and C's higher value define the front.
    assert methods == {"A", "C"}


def test_plot_pareto_focus_writes_figure(tmp_path):
    save_path = tmp_path / "pareto_focus.png"
    plot_pareto_focus(
        data=_toy_points(),
        x_col="x",
        y_col="y",
        focus_methods=["C"],
        x_label="Time (s)",
        y_label="Improvability (%)",
        title="Toy",
        muted_size=40,
        muted_alpha=0.3,
        save_path=save_path,
    )
    assert save_path.is_file()
    assert save_path.stat().st_size > 0


def test_marker_edge_color_darkens_the_family_color():
    family = "#5cb85c"
    edge = to_rgb(marker_edge_color(family))
    assert all(e < f for e, f in zip(edge, to_rgb(family), strict=True))


def test_label_halo_off_keeps_svg_labels_as_text(tmp_path):
    """A haloed label is written as glyph outlines; without the halo it stays a text node."""
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        for halo in (True, False):
            plot_pareto_focus(
                data=_toy_points(),
                x_col="x",
                y_col="y",
                focus_methods=["C"],
                label_halo=halo,
                save_path=tmp_path / f"halo_{halo}.svg",
            )
    assert ">C<" not in (tmp_path / "halo_True.svg").read_text()
    assert ">C<" in (tmp_path / "halo_False.svg").read_text()


def test_a_shaded_system_is_drawn_and_named_in_its_shade(tmp_path):
    data = _toy_points().assign(
        Family=["System", "System", "Foundation Model", "Neural Network"],
        Shade=["with-llm", "with-llm", None, None],
    )
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        plot_pareto_focus(data=data, x_col="x", y_col="y", label_halo=False, save_path=tmp_path / "shade.svg")
    svg = (tmp_path / "shade.svg").read_text()
    assert SYSTEM_SHADE_COLORS["with-llm"] in svg
    assert "System with LLMs" in svg
    # No unshaded system is on show, so the plain System color has nothing to mark.
    assert FAMILY_COLORS["System"] not in svg


def test_imputed_col_adds_the_imputed_share_to_the_label(tmp_path):
    """A labeled method with imputed tasks shows its share; a fully measured one keeps its name."""
    data = _toy_points().assign(imputed=[0.0, 0.0, 0.31, 0.0])
    save_path = tmp_path / "pareto_focus.svg"
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        plot_pareto_focus(
            data=data,
            x_col="x",
            y_col="y",
            focus_methods=["B", "C"],
            label_halo=False,
            imputed_col="imputed",
            save_path=save_path,
        )
    svg = save_path.read_text()
    assert "B (31% imputed)" in svg
    assert ">C<" in svg or "C</text>" in svg
    assert "C (" not in svg
