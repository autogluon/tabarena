"""The bridge panel: the order of the same methods under a legacy arena and under v0.2, on the shared datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.contexts.tabarena_v0pt2 import bridge_agreement, bridge_panel, shared_datasets
from tabarena.contexts.tabarena_v0pt2.bridge import AGREEMENT_COLUMNS, ALL_SHARED, PANEL_COLUMNS


def _results(errors: dict[tuple[str, str], list[float]]) -> pd.DataFrame:
    """A results table from ``{(dataset, method): the error of every split}``."""
    rows = [
        {"dataset": dataset, "fold": fold, "method": method, "metric_error": error}
        for (dataset, method), per_split in errors.items()
        for fold, error in enumerate(per_split)
    ]
    return pd.DataFrame(rows)


NEW = _results(
    {
        ("credit_g", "A"): [0.10, 0.12],
        ("credit_g", "B"): [0.20, 0.22],
        ("credit_g", "C"): [0.30, 0.32],
        ("wine_quality", "A"): [0.5],
        ("wine_quality", "B"): [0.4],
        ("wine_quality", "C"): [0.6],
        ("only_new", "A"): [0.1],
        ("only_new", "B"): [0.2],
    }
)
# The legacy arena scores on other splits and another scale, and names one dataset with a hyphen.
LEGACY = _results(
    {
        ("credit-g", "A"): [10.0, 11.0, 12.0],
        ("credit-g", "B"): [20.0, 21.0, 22.0],
        ("credit-g", "C"): [15.0, 16.0, 17.0],
        ("wine_quality", "A"): [5.0],
        ("wine_quality", "B"): [4.0],
        ("wine_quality", "C"): [6.0],
        ("only_legacy", "A"): [1.0],
    }
)


def test_a_dataset_is_shared_by_its_name_apart_from_punctuation_or_by_an_alias():
    new, legacy = ["credit_g", "coil_2000", "only_new"], ["credit-g", "coil2000_insurance_policies", "only_legacy"]

    by_name = shared_datasets(new, legacy)
    with_alias = shared_datasets(new, legacy, aliases={"coil_2000": "coil2000_insurance_policies"})

    assert by_name.to_dict("records") == [{"dataset": "credit_g", "legacy_dataset": "credit-g"}]
    assert dict(zip(with_alias.dataset, with_alias.legacy_dataset, strict=True)) == {
        "coil_2000": "coil2000_insurance_policies",
        "credit_g": "credit-g",
    }
    assert shared_datasets(["a"], ["b"]).empty
    # The results of BeyondArena name a dataset with the build of its container.
    built = shared_datasets(new, ["credit_g-6ced9fa4ef3f", "coil_2000-d498c6d7849f", "only_new-notabuildid"])
    assert built.legacy_dataset.tolist() == ["coil_2000-d498c6d7849f", "credit_g-6ced9fa4ef3f"]


def test_a_match_that_is_not_one_to_one_is_refused():
    with pytest.raises(ValueError, match="do not hold"):
        shared_datasets(["a"], ["b"], aliases={"a": "missing"})
    with pytest.raises(ValueError, match="case or punctuation only"):
        shared_datasets(["credit_g"], ["credit-g", "Credit_G"])
    with pytest.raises(ValueError, match="same legacy dataset"):
        shared_datasets(["a", "b"], ["c"], aliases={"a": "c", "b": "c"})
    # An alias takes its legacy dataset out of the match by name.
    taken = shared_datasets(["a", "c"], ["c", "d"], aliases={"a": "c"})
    assert taken.to_dict("records") == [{"dataset": "a", "legacy_dataset": "c"}]


def test_the_panel_ranks_the_same_methods_within_each_arena_on_the_shared_datasets():
    panel = bridge_panel(NEW, LEGACY)

    assert tuple(panel.columns) == PANEL_COLUMNS
    assert set(panel.dataset) == {"credit_g", "wine_quality"}
    credit = panel[panel.dataset == "credit_g"].set_index("method")
    assert set(credit.legacy_dataset) == {"credit-g"}
    assert credit.error.to_dict() == pytest.approx({"A": 0.11, "B": 0.21, "C": 0.31})
    assert credit.legacy_error.to_dict() == pytest.approx({"A": 11.0, "B": 21.0, "C": 16.0})
    assert credit.n_splits.to_dict() == {"A": 2, "B": 2, "C": 2}
    assert credit.legacy_n_splits.to_dict() == {"A": 3, "B": 3, "C": 3}
    assert credit["rank"].to_dict() == {"A": 1.0, "B": 2.0, "C": 3.0}
    assert credit.legacy_rank.to_dict() == {"A": 1.0, "B": 3.0, "C": 2.0}


def test_the_agreement_counts_the_pairs_both_arenas_order_the_same_way():
    agreement = bridge_agreement(bridge_panel(NEW, LEGACY)).set_index("dataset")

    assert tuple(agreement.reset_index().columns) == AGREEMENT_COLUMNS
    assert list(agreement.index) == ["credit_g", "wine_quality", ALL_SHARED]
    # credit_g: A<B and A<C hold in both arenas, B<C in v0.2 only. wine_quality: the same order.
    assert agreement.loc["credit_g", ["n_methods", "n_pairs", "n_same_order"]].tolist() == [3, 3, 2]
    assert agreement.loc["credit_g", "spearman"] == pytest.approx(0.5)
    assert agreement.loc["wine_quality", ["n_pairs", "n_same_order", "same_order", "spearman"]].tolist() == [3, 3, 1, 1]
    assert agreement.loc[ALL_SHARED, ["n_methods", "n_pairs", "n_same_order"]].tolist() == [3, 6, 5]
    assert agreement.loc[ALL_SHARED, "same_order"] == pytest.approx(5 / 6)
    assert agreement.loc[ALL_SHARED, "spearman"] == pytest.approx(0.75)


def test_methods_are_mapped_by_name_and_a_method_needs_a_value_in_both_arenas():
    legacy = LEGACY.assign(method=LEGACY.method.map({"A": "A (legacy)", "B": "B (legacy)", "C": "C"}))
    legacy.loc[(legacy.dataset == "wine_quality") & (legacy.method == "B (legacy)"), "metric_error"] = np.nan

    panel = bridge_panel(NEW, legacy, methods={"A": "A (legacy)", "B": "B (legacy)"})

    assert set(panel.method) == {"A", "B"}
    assert set(panel.legacy_method) == {"A (legacy)", "B (legacy)"}
    # B has no legacy value on wine_quality, so the dataset holds A alone and orders nothing.
    wine = panel[panel.dataset == "wine_quality"]
    assert wine.method.tolist() == ["A"]
    agreement = bridge_agreement(panel).set_index("dataset")
    assert agreement.loc["wine_quality", ["n_methods", "n_pairs"]].tolist() == [1, 0]
    assert np.isnan(agreement.loc["wine_quality", "same_order"])
    assert np.isnan(agreement.loc["wine_quality", "spearman"])
    assert agreement.loc[ALL_SHARED, ["n_pairs", "n_same_order"]].tolist() == [1, 1]
    # A list of names is the panel of the methods both arenas name alike.
    assert set(bridge_panel(NEW, LEGACY, methods=["A", "C"]).method) == {"A", "C"}


def test_a_tie_orders_nothing_and_no_shared_dataset_gives_an_empty_panel():
    tied = LEGACY.copy()
    tied.loc[(tied.dataset == "wine_quality") & tied.method.isin(["A", "B"]), "metric_error"] = 4.0

    agreement = bridge_agreement(bridge_panel(NEW, tied)).set_index("dataset")
    nothing = bridge_panel(NEW[NEW.dataset == "only_new"], LEGACY)

    # A and B tie in the legacy arena: the pair is left out, the two pairs with C stay.
    assert agreement.loc["wine_quality", ["n_pairs", "n_same_order"]].tolist() == [2, 2]
    assert nothing.empty
    assert tuple(nothing.columns) == PANEL_COLUMNS
    empty = bridge_agreement(nothing)
    assert empty.dataset.tolist() == [ALL_SHARED]
    assert empty.n_pairs.tolist() == [0]
