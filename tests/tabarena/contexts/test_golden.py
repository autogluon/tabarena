"""The goldens of the pinned arenas (:mod:`tabarena.contexts.golden`).

Three tiers, by what a test needs:

- Offline and in the default run: the panel leaderboard, the subsets, the split tables against the
  committed task metadata, and the comparison functions themselves.
- ``network``: the leaderboards from the hosted results, and the split hashes of a few small
  datasets from the task data.
- ``task_data``: the split hashes of every task, from the full task data of an arena.

A failure lists every difference. When the change is intended, rewrite the golden with
``python -P -m tabarena.tools.golden <part> --refresh`` and put what it prints into the pull request.
"""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tabarena.contexts import golden
from tabarena.contexts.golden import GOLDEN_ARENAS, compare_leaderboards, compare_tables

ARENAS = list(GOLDEN_ARENAS.values())
arenas = pytest.mark.parametrize("arena", ARENAS, ids=[arena.key for arena in ARENAS])


def _assert_holds(problems: list[str], part: str) -> None:
    hint = f"If this change is intended: python -P -m tabarena.tools.golden {part} --refresh"
    assert not problems, "\n".join([f"{len(problems)} differences from the golden.", *problems, hint])


# ------------------------------------------------------------------------- offline, on every pull request


@arenas
def test_manifest_and_snapshots_agree(arena):
    manifest = golden.load_manifest(arena)
    methods = manifest["methods"]
    assert methods == sorted(set(methods))
    assert set(methods) <= set(arena.context().methods), "a pinned method is no longer registered in the arena"
    assert list(manifest["leaderboards"]) == list(arena.leaderboards)

    columns = None
    for name, subset in arena.leaderboards.items():
        assert manifest["leaderboards"][name]["subset"] == list(subset)
        snapshot = golden.read_leaderboard(arena.path(f"leaderboard_{name}.csv"))
        assert snapshot["method"].is_unique
        assert snapshot["method"].is_monotonic_increasing
        assert set(snapshot["ta_name"]) <= set(methods)
        columns = columns or list(snapshot.columns)
        assert list(snapshot.columns) == columns
    full = golden.read_leaderboard(arena.path("leaderboard_full.csv"))
    assert set(full["ta_name"]) == set(methods), "every pinned method is on the leaderboard of all tasks"


@arenas
def test_panel_leaderboard(arena):
    assert set(arena.panel_methods) <= set(golden.pinned_methods(arena))
    _assert_holds(golden.check_panel(arena), "leaderboards")


def test_panel_leaderboard_notices_a_changed_result():
    """One result that is 1% worse has to show up, or the golden would not guard the computation."""
    arena = GOLDEN_ARENAS["tabarena"]
    results = golden.read_panel_results(arena)
    pinned = golden.read_leaderboard(arena.path("leaderboard_panel.csv"))
    row = results.index[(results["method"] == "XGB (default)") & ~results["metric_error"].eq(0)][0]
    results.loc[row, "metric_error"] *= 1.01

    problems = compare_leaderboards(pinned, golden.compute_leaderboard(arena, results, arena.panel_subset), what="p")

    assert any("'improvability'" in line for line in problems), problems


@arenas
def test_subsets(arena):
    _assert_holds(golden.check_subsets(arena), "subsets")


@arenas
def test_split_tables_match_the_task_metadata(arena):
    datasets = golden.read_table(arena.path("datasets.csv"))
    splits = golden.read_table(arena.path("splits.csv"))
    for table, hashes in ((datasets, ["target_hash", "columns_hash"]), (splits, ["train_hash", "test_hash"])):
        for column in hashes:
            assert table[column].str.fullmatch("[0-9a-f]{16}").all()
    assert not splits.duplicated(["dataset", "repeat", "fold"]).any()
    rows = splits.merge(datasets, on="dataset", validate="many_to_one")
    assert (rows["n_train"] + rows["n_test"] <= rows["n_rows"]).all()
    _assert_holds(golden.check_splits_against_metadata(arena), "splits")


def test_refresh_rewrites_a_table_and_reports_what_changed(tmp_path):
    committed = GOLDEN_ARENAS["tabarena"]
    arena = replace(committed, directory=tmp_path)
    stale = golden.read_table(committed.path("subsets.csv"))
    stale.loc[stale["subset"] == "lite", "n_tasks"] = 50
    golden.write_table(arena.path("subsets.csv"), stale, keys=["kind", "subset"])
    changes = [
        "TabArena-v0.1 subset differs (kind=predicate, subset=lite): n_tasks: 51 != pinned 50",
        "TabArena-v0.1 subset differs (kind=shortcut, subset=lite): n_tasks: 51 != pinned 50",
    ]
    assert golden.check_subsets(arena) == changes

    assert golden.refresh_subsets(arena) == changes

    assert arena.path("subsets.csv").read_bytes() == committed.path("subsets.csv").read_bytes()
    assert golden.check_subsets(arena) == []


def test_refresh_of_the_panel_reproduces_the_committed_files(tmp_path):
    committed = GOLDEN_ARENAS["tabarena"]
    arena = replace(committed, directory=tmp_path)

    assert golden.refresh_panel(arena, golden.read_panel_results(committed)) == []

    assert arena.path("panel_results.csv").read_bytes() == committed.path("panel_results.csv").read_bytes()
    _assert_holds(
        compare_leaderboards(
            golden.read_leaderboard(committed.path("leaderboard_panel.csv")),
            golden.read_leaderboard(arena.path("leaderboard_panel.csv")),
            what="panel",
        ),
        "leaderboards",
    )


def _leaderboard() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "method": ["A", "B", "NA"],
            "elo": [1000.0, 1234.5, 987.6],
            "rank": [2.0, 1.0, 3.0],
            "imputed": [0.0, np.nan, 0.25],
            "config_type": ["X", None, "Z"],
        }
    )


def test_compare_leaderboards_accepts_the_same_numbers():
    pinned, actual = _leaderboard(), _leaderboard().iloc[::-1]
    actual["elo"] *= 1 + 1e-12
    assert compare_leaderboards(pinned, actual, what="lb") == []


def test_compare_leaderboards_names_the_column_and_the_method():
    actual = _leaderboard()
    actual.loc[1, "elo"] += 0.1
    actual.loc[2, "rank"] = np.nan
    actual.loc[0, "config_type"] = "Y"
    assert compare_leaderboards(_leaderboard(), actual, what="lb") == [
        "lb: column 'elo' differs for 1 of 3 methods, most for 'B': 1234.6 != pinned 1234.5",
        "lb: column 'rank' differs for 1 of 3 methods, most for 'NA': nan != pinned 3.0",
        "lb: column 'config_type' differs for 1 of 3 methods, most for 'A': 'Y' != pinned 'X'",
    ]


def test_compare_leaderboards_reports_methods_and_columns():
    actual = _leaderboard().iloc[:2].assign(new=1.0).drop(columns="rank")
    actual.loc[1, "method"] = "C"
    assert compare_leaderboards(_leaderboard(), actual, what="lb") == [
        "lb: columns differ (missing ['rank'], not pinned ['new'])",
        "lb: pinned methods missing from the leaderboard: ['B', 'NA']",
        "lb: methods on the leaderboard that are not pinned: ['C']",
    ]
    reordered = _leaderboard()[["method", "rank", "elo", "imputed", "config_type"]]
    assert compare_leaderboards(_leaderboard(), reordered, what="lb") == [
        "lb: columns differ (same columns in another order)"
    ]
    twice = pd.concat([_leaderboard(), _leaderboard().iloc[:1]])
    assert compare_leaderboards(_leaderboard(), twice, what="lb") == [
        "lb: the recomputed leaderboard lists a method twice"
    ]


def test_leaderboard_snapshot_round_trip(tmp_path):
    leaderboard = _leaderboard()
    leaderboard["elo"] = [1000.0, 1234.5678901234567, 1 / 3]
    path = tmp_path / "golden" / "leaderboard_x.csv"
    golden.write_leaderboard(path, leaderboard)

    assert path.read_bytes().startswith(b"method,elo,rank,imputed,config_type\nA,1000,2,0,X\nB,1234.56789012,1,,\n")
    read = golden.read_leaderboard(path)
    assert read["method"].tolist() == ["A", "B", "NA"]
    assert compare_leaderboards(read, leaderboard, what="lb") == []


def _table() -> pd.DataFrame:
    return pd.DataFrame({"dataset": ["a", "a", "b"], "fold": [0, 1, 0], "test_hash": ["00", "11", "22"]})


def test_compare_tables():
    keys = ["dataset", "fold"]
    assert compare_tables(_table(), _table().iloc[::-1], keys=keys, what="split") == []

    actual = _table().iloc[1:].copy()
    actual.loc[2, "test_hash"] = "ff"
    actual.loc[3] = ["c", 0, "33"]
    assert compare_tables(_table(), actual, keys=keys, what="split") == [
        "split not pinned: dataset=c, fold=0",
        "pinned split missing: dataset=a, fold=0",
        "split differs (dataset=b, fold=0): test_hash: ff != pinned 22",
    ]
    assert compare_tables(_table(), actual, keys=keys, what="split", partial=True) == [
        "split not pinned: dataset=c, fold=0",
        "split differs (dataset=b, fold=0): test_hash: ff != pinned 22",
    ]


def test_compare_tables_cuts_a_long_list_off():
    pinned = pd.DataFrame({"dataset": [f"d{i:02d}" for i in range(30)], "test_hash": ["00"] * 30})
    problems = compare_tables(pinned, pinned.assign(test_hash="11"), keys=["dataset"], what="split")
    assert len(problems) == 21
    assert problems[-1] == "... and 10 more lines like the one above"


def test_pinned_table_round_trip_keeps_hashes_as_text(tmp_path):
    table = pd.DataFrame({"dataset": ["b", "1"], "fold": [0, 1], "test_hash": ["0012345678901234", "1e00000000000005"]})
    path = tmp_path / "golden" / "splits.csv"
    golden.write_table(path, table, keys=["dataset", "fold"])

    read = golden.read_table(path)
    assert read.to_dict("list") == {
        "dataset": ["1", "b"],
        "fold": [1, 0],
        "test_hash": ["1e00000000000005", "0012345678901234"],
    }


# --------------------------------------------------------------------------------- with downloads, nightly


@pytest.mark.network
@arenas
def test_leaderboards_from_the_hosted_results(arena):
    """Every pinned leaderboard, recomputed from the results tier (about 150 MB for both arenas)."""
    _assert_holds(golden.check_leaderboards(arena), "leaderboards")


@pytest.mark.network
@arenas
def test_split_hashes_of_the_smallest_datasets(arena):
    """Five small datasets per arena, loaded the way a run loads them (a few MB of task data)."""
    if arena.key == "beyondarena":
        pytest.importorskip("data_foundry")
    _assert_holds(golden.check_splits(arena, datasets=golden.smallest_datasets(arena, 5)), "splits")


@pytest.mark.task_data
@arenas
def test_split_hashes_of_every_task(arena):
    """Every dataset and outer split of the arena, from its full task data."""
    if arena.key == "beyondarena":
        pytest.importorskip("data_foundry")
    workers = min(8, os.cpu_count() or 1)
    _assert_holds(golden.check_splits(arena, workers=workers), "splits")
