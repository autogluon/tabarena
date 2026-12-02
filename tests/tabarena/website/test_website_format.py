from __future__ import annotations

import pandas as pd
import pytest

from tabarena.website.website_format import (
    Constants,
    add_metadata,
    get_model_family,
    system_display_names,
    system_shade,
    system_shades,
)


@pytest.mark.parametrize(
    ("model_name", "family"),
    [
        # Raw config-type keys.
        ("GBM", Constants.tree),
        ("TA-TABSWIFT", Constants.foundational),
        ("TA-ORION-MSP", Constants.foundational),
        ("LIGHTPFN", Constants.foundational),
        ("MNCA", Constants.neural_network),
        # Display names (used by the Pareto/trajectory plotting paths).
        ("LightGBM", Constants.tree),
        ("RandomForest", Constants.tree),
        ("ExtraTrees", Constants.tree),
        ("PerpetualBooster", Constants.tree),
        ("APLR", Constants.other),
        ("ModernNCA", Constants.neural_network),
        ("TorchMLP", Constants.neural_network),
        ("OrionMSP", Constants.foundational),
        ("RealTabPFN-2.5", Constants.foundational),
        ("TabDPT-Turbo", Constants.foundational),
        ("TabPFN-3.5", Constants.foundational),
        ("TabPFN-3.5-Fast", Constants.foundational),
        ("TabDPT-1.3", Constants.foundational),
        ("TabSTAR-v1.1", Constants.foundational),
        ("FTFM", Constants.foundational),
        ("iLTM", Constants.foundational),
        ("Nori-30M", Constants.foundational),
        ("Linear", Constants.baseline),
        ("xRFM", Constants.other),
    ],
)
def test_get_model_family(model_name: str, family: str):
    assert get_model_family(model_name) == family


# -- systems ------------------------------------------------------------------------------


def test_systems_are_classified_from_the_declared_set_not_the_name():
    """The whole point of the ``system_names`` argument: no name prefix table to maintain.

    "AutoGluon" and "PORTFOLIO" used to be hardcoded prefixes, which meant every new system
    landed in "❓ Other" until someone remembered to add it.
    """
    systems = frozenset({"AutoGluon 1.5 (extreme, 4h)", "SomeBrandNewSystem"})
    assert get_model_family("AutoGluon 1.5 (extreme, 4h)", system_names=systems) == Constants.system
    assert get_model_family("SomeBrandNewSystem", system_names=systems) == Constants.system
    # Undeclared, so it falls through to name classification and lands in Other.
    assert get_model_family("SomeBrandNewSystem") == Constants.other


def test_system_display_names_reads_the_metadata_frame():
    info = pd.DataFrame(
        [
            {"display_name": "TabM", "method_class": "model"},
            {"display_name": "AutoGluon 1.5 (extreme, 4h)", "method_class": "system"},
            {"display_name": "TabFM+", "method_class": "system"},
        ]
    )
    assert system_display_names(info) == frozenset({"AutoGluon 1.5 (extreme, 4h)", "TabFM+"})


@pytest.mark.parametrize("info", [None, pd.DataFrame([{"display_name": "TabM"}])])
def test_system_display_names_without_the_column_is_empty(info):
    # An older collection has no method_class column; nothing is a system then.
    assert system_display_names(info) == frozenset()


@pytest.mark.parametrize(
    ("tags", "shade"),
    [
        (("with-llm", "closed-source-api"), "with-llm"),
        (("with-llm",), "with-llm"),
        # A closed-source API is no shade: the dashed outline marks it instead.
        (("closed-source-api",), None),
        ((), None),
        # The two CSV forms: a website frame's Tags cell and a method_info.csv tuple repr.
        ("with-llm;closed-source-api", "with-llm"),
        ("('closed-source-api',)", None),
        (float("nan"), None),
        (None, None),
    ],
)
def test_system_shade_comes_from_llm_use_only(tags, shade):
    assert system_shade(tags) == shade


def test_system_shades_maps_only_the_shaded_systems():
    info = pd.DataFrame(
        [
            {"display_name": "TabM", "method_class": "model", "tags": ()},
            {"display_name": "TabFM+", "method_class": "system", "tags": ()},
            {"display_name": "Chakra-Tab (full)", "method_class": "system", "tags": ("closed-source-api",)},
            {"display_name": "Agent", "method_class": "system", "tags": ("with-llm",)},
        ]
    )
    assert system_shades(info) == {"Agent": "with-llm"}
    assert system_shades(info.drop(columns="tags")) == {}


def _metadata_frame(**overrides) -> pd.DataFrame:
    row = {
        "method": "M",
        "config_type": None,
        "method_type": "baseline",
        "method_subtype": None,
        "display_name": "My System",
        "verified": True,
        "compute": "gpu",
        "reference_url": None,
        "method_class": "system",
        "tags": ("closed-source-api", "with-llm"),
    }
    row.update(overrides)
    return pd.DataFrame([row]).set_index("method")


def test_add_metadata_types_a_system_and_emits_its_tags():
    out = add_metadata(pd.Series({"method": "M"}), metadata_df=_metadata_frame())
    assert out["TypeName"] == Constants.system
    assert out["MethodClass"] == "system"
    assert out["Tags"] == "closed-source-api;with-llm"


def test_add_metadata_leaves_models_to_name_classification():
    out = add_metadata(
        pd.Series({"method": "M"}),
        metadata_df=_metadata_frame(config_type="GBM", method_type="config", method_class="model", tags=()),
    )
    assert out["TypeName"] == Constants.tree
    assert out["MethodClass"] == "model"
    assert out["Tags"] == ""


def test_add_metadata_returns_the_same_keys_when_the_method_is_missing():
    """The caller assigns the result to a fixed column list, so both branches must agree."""
    metadata = _metadata_frame()
    present = add_metadata(pd.Series({"method": "M"}), metadata_df=metadata)
    missing = add_metadata(pd.Series({"method": "Unknown"}), metadata_df=metadata)
    assert set(present.index) == set(missing.index)


def test_add_metadata_emits_the_license_columns():
    out = add_metadata(
        pd.Series({"method": "M"}),
        metadata_df=_metadata_frame(commercial_use=False, license="CC-BY-NC-4.0"),
    )
    assert out["Commercial"] is False or out["Commercial"] == False  # noqa: E712
    assert out["License"] == "CC-BY-NC-4.0"


def test_add_metadata_treats_missing_license_columns_as_commercial():
    """Metadata frames written before the license fields existed carry neither column, and a
    method that never declared them round-trips through the CSV as NaN; both mean unrestricted.
    """
    without_columns = add_metadata(pd.Series({"method": "M"}), metadata_df=_metadata_frame())
    assert bool(without_columns["Commercial"]) is True
    assert without_columns["License"] == ""
    with_nan = add_metadata(
        pd.Series({"method": "M"}),
        metadata_df=_metadata_frame(commercial_use=float("nan"), license=float("nan")),
    )
    assert bool(with_nan["Commercial"]) is True
    assert with_nan["License"] == ""


def test_add_metadata_emits_the_organization():
    """A declared organization is passed on; an absent or NaN one (frames written before the
    field existed, or a method that never declared it) becomes an empty cell.
    """
    declared = add_metadata(pd.Series({"method": "M"}), metadata_df=_metadata_frame(organization="Amazon"))
    assert declared["Organization"] == "Amazon"
    assert add_metadata(pd.Series({"method": "M"}), metadata_df=_metadata_frame())["Organization"] == ""
    with_nan = add_metadata(pd.Series({"method": "M"}), metadata_df=_metadata_frame(organization=float("nan")))
    assert with_nan["Organization"] == ""


def test_add_metadata_emits_the_leakage_columns():
    """The evidence and the proven datasets (semicolon-joined) of a method with a leakage warning;
    empty cells for one without, including frames written before the fields existed and NaN cells.
    """
    url = "https://github.com/autogluon/tabarena/issues/648"
    flagged = add_metadata(
        pd.Series({"method": "M"}),
        metadata_df=_metadata_frame(leakage_evidence=url, leakage_datasets=("blood", "diabetes")),
    )
    assert (flagged["Leakage"], flagged["LeakageDatasets"]) == (url, "blood;diabetes")
    for metadata in (_metadata_frame(), _metadata_frame(leakage_evidence=float("nan"), leakage_datasets=float("nan"))):
        out = add_metadata(pd.Series({"method": "M"}), metadata_df=metadata)
        assert (out["Leakage"], out["LeakageDatasets"]) == ("", "")


def test_add_metadata_emits_fits_at_predict():
    declared = add_metadata(pd.Series({"method": "M"}), metadata_df=_metadata_frame(fits_at_predict=True))
    assert bool(declared["FitsAtPredict"]) is True
    # Frames written before the field existed, and NaN cells, read as a separate fit and predict.
    for metadata in (_metadata_frame(), _metadata_frame(fits_at_predict=float("nan"))):
        assert bool(add_metadata(pd.Series({"method": "M"}), metadata_df=metadata)["FitsAtPredict"]) is False
