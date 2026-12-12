"""``compare(exclude_systems=True)`` scores the new methods against individual models only."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

import tabarena.legacy.nips2025_utils.compare as compare_module
from tabarena.contexts import BeyondArenaContext
from tabarena.contexts.beyondarena.methods import beyond_tabpfn35_metadata
from tabarena.systems.tabpfn_thinking.info import tabpfn_3_5_thinking_max_metadata


@pytest.fixture
def ctx() -> BeyondArenaContext:
    return BeyondArenaContext(
        task_metadata="BeyondArena", methods=[beyond_tabpfn35_metadata, tabpfn_3_5_thinking_max_metadata]
    )


def _new_system():
    system = copy.copy(tabpfn_3_5_thinking_max_metadata)
    system.method = "New-System"
    return system


def _scored_methods(ctx, monkeypatch, **compare_kwargs) -> set[str]:
    """The ``ta_name`` values ``compare`` hands to the scorer, which is stubbed out."""
    seen = {}

    def fake_compare(df_results, **kwargs):
        seen["df"] = df_results
        return pd.DataFrame({"method": sorted(df_results["method"].unique())})

    monkeypatch.setattr(compare_module, "compare", fake_compare)
    names = [m.method for m in ctx.method_metadata_collection.method_metadata_lst]
    ta_results = pd.DataFrame(
        {"dataset": "d", "fold": 0, "method": names, "ta_name": names, "metric_error": range(len(names))}
    )
    ctx.compare(output_dir=None, ta_results=ta_results, filter_to_task_metadata=False, **compare_kwargs)
    return set(seen["df"]["ta_name"])


def test_systems_lists_the_roster_systems_only(ctx):
    assert ctx.systems == ["TabPFN-3.5-Thinking_max"]


def test_exclude_systems_scores_the_models_only(ctx, monkeypatch):
    assert _scored_methods(ctx, monkeypatch) == {"TA-TabPFN-3.5", "TabPFN-3.5-Thinking_max"}
    assert _scored_methods(ctx, monkeypatch, exclude_systems=True) == {"TA-TabPFN-3.5"}


def test_a_system_registered_as_a_new_method_stays_in(ctx, monkeypatch):
    ctx.register([_new_system()], scope_to_valid_tasks=False)
    assert ctx.systems == ["TabPFN-3.5-Thinking_max"]
    assert _scored_methods(ctx, monkeypatch, exclude_systems=True) == {"TA-TabPFN-3.5", "New-System"}


def _config_system():
    """A config-system with in-memory default / tuned / tuned + ensemble rows on one split."""
    from tabarena.legacy.benchmark.validation_protocol import BEYONDARENA_VALIDATION_PROTOCOL
    from tabarena.models._in_memory_method_metadata import InMemoryMethodMetadata

    subtypes = {"default": "config", "tuned": "hpo", "tuned_ensemble": "hpo"}
    results = pd.DataFrame(
        {
            "dataset": "d",
            "fold": 0,
            "method": ["TA-PORT (default)", "TA-PORT (tuned)", "TA-PORT (tuned + ensemble)"],
            "metric_error": [0.3, 0.2, 0.1],
            "method_type": list(subtypes.values()),
            "method_subtype": list(subtypes),
            "config_type": "TA-PORT",
            "ta_name": "Port",
            "ta_suite": "s",
        }
    )
    return InMemoryMethodMetadata(
        results=results,
        method="Port",
        suite="s",
        method_type="config",
        method_class="system",
        ag_key="TA-PORT",
        name="Port-FTE",
        has_raw=False,
        has_processed=False,
        validation_protocol=BEYONDARENA_VALIDATION_PROTOCOL.key(),
    )


def test_a_config_system_competes_as_one_system_row(ctx):
    ctx.register([_config_system()], scope_to_valid_tasks=False)
    port = ctx.method_metadata("Port")

    results = ctx.load_results(methods=["Port"])
    assert results[["method", "method_type", "metric_error"]].values.tolist() == [["Port-FTE", "baseline", 0.1]]
    # A registered config-system is a system for `exclude_systems`, and keeps the arena's model protocol.
    ctx_roster = BeyondArenaContext(task_metadata="BeyondArena", methods=[port])
    assert ctx_roster.systems == ["Port"]
    assert ctx_roster.validation_protocol_status(port) == "official"
    # Its rows already carry the display name, so no "(tuned)"-style renames are derived for it.
    assert not any(k.startswith("TA-PORT") for k in ctx_roster._method_rename_map_to_display_names())
    assert "TA-PORT" not in ctx_roster.get_method_rename_map()
