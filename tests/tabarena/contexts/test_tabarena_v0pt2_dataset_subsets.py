"""The dataset subsets of TabArena-v0.2: rules over the facts of a dataset, and a leaderboard per subset."""

from __future__ import annotations

import pandas as pd
import pytest

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings, SplitSet, TabArenaV0pt2Alpha
from tabarena.contexts.tabarena_v0pt2.arena.dataset_subsets import CROSSES, DATASET_SUBSETS, SIZE_LIMITS, SPLIT, TASK
from tabarena.contexts.tabarena_v0pt2.dataset_subsets import (
    FACTS,
    MEASURED,
    DatasetSubset,
    SubsetCatalog,
    SubsetError,
    build_facts,
    cross,
    dataset_facts,
    differences,
    main,
    measure_release,
    subset_leaderboards,
    write_facts,
)
from tabarena.store import ResultStore, write_references
from tests.tabarena.store.conftest import host
from tests.tabarena.store.helpers import ARENA, RELEASE, register_toys, release, run

# The datasets of each subset on TabArena-v0.2-dev-hub@2026.12.0-rc8. A release that moves a dataset changes the
# committed facts and these counts with them, so the change is seen and not only made.
COUNTS = {
    "task-binary": 84, "task-multiclass": 22, "task-regression": 87,
    "split-iid": 57, "grouped": 56, "temporal": 80,
    "grouped-label-per-group": 6, "grouped-label-per-row": 50, "grouped-context": 10,
    "temporal-gap": 35, "temporal-no-gap": 45,
    "temporal-ahead-month": 27, "temporal-ahead-months": 21, "temporal-ahead-long": 22,
    "rows-tiny": 37, "rows-small": 41, "rows-medium": 60, "rows-large": 55,
    "cols-tiny": 20, "cols-small": 99, "cols-medium": 48, "cols-large": 26,
    "features-numerical": 22, "features-categorical": 45, "features-binary": 11,
    "features-high-cardinality": 60, "features-datetime": 58, "features-missing": 63,
    "modality-text": 22, "modality-molecules": 12, "modality-spectra": 3,
    "clf-balanced": 28, "clf-imbalanced": 49, "clf-many-classes": 10, "reg-skewed": 19, "reg-zero-inflated": 18,
    "metric-proba": 26, "metric-decision": 6, "metric-dataset-specific": 37, "metric-weighted": 14,
    "metric-per-group": 15,
    "domain-business": 41, "domain-medical": 39, "domain-finance": 25, "domain-insurance": 15,
    "domain-chemistry": 16, "domain-biology": 13, "domain-environment": 10, "domain-industry": 15,
    "domain-other": 19, "domain-science": 42,
    "small-data": 58, "large-data": 55,
    "small-data-iid": 30, "small-data-grouped": 14, "small-data-temporal": 14,
    "small-data-binary": 28, "small-data-multiclass": 11, "small-data-regression": 19,
    "large-data-iid": 11, "large-data-grouped": 7, "large-data-temporal": 37,
    "large-data-binary": 23, "large-data-multiclass": 6, "large-data-regression": 26,
}  # fmt: skip
NEED_DATA = {
    "grouped-label-per-group",
    "modality-spectra",
    "metric-decision",
    "large-data-grouped",
    "large-data-multiclass",
}


NO_BOARD = {"can-calibrate": 28, "can-threshold": 1}
"""The subsets that only say which tasks a step can change."""


def _facts(**columns) -> pd.DataFrame:
    return pd.DataFrame(columns, index=pd.Index([f"d{i}" for i in range(len(next(iter(columns.values()))))]))


def test_the_subsets_of_the_arena_on_its_release():
    facts = dataset_facts(release=TabArenaV0pt2Alpha.release)
    table = DATASET_SUBSETS.table(facts)
    assert TabArenaV0pt2Alpha.dataset_subsets is DATASET_SUBSETS
    assert list(facts.columns) == list(FACTS)
    assert len(facts) == 193

    assert dict(zip(table.key, table.datasets, strict=True)) == COUNTS | NO_BOARD
    assert set(table.key[~table.official]) == NEED_DATA | set(NO_BOARD), "no leaderboard, however many datasets"
    assert {subset.key for subset in DATASET_SUBSETS.official(facts)} == set(COUNTS) - NEED_DATA
    assert all(key.count("-") >= 1 or key in ("grouped", "temporal") for key in table.key)

    # the levels of one quantity split the datasets, and a cross is the datasets of both of its subsets
    members = DATASET_SUBSETS.members(facts)
    for section in ("task-", "rows-", "cols-"):
        levels = [names for key, names in members.items() if key.startswith(section)]
        assert sorted(name for names in levels for name in names) == sorted(facts.index)
    assert sorted(members["split-iid"] + members["grouped"] + members["temporal"]) == sorted(facts.index)
    assert sorted(members["temporal-gap"] + members["temporal-no-gap"]) == members["temporal"]
    assert len(CROSSES) == len(SIZE_LIMITS) * (len(SPLIT) + len(TASK))
    assert members["small-data-temporal"] == sorted(set(members["small-data"]) & set(members["temporal"]))
    assert DATASET_SUBSETS["small-data-temporal"].label == "Small data × Temporal splits"


def test_a_subset_is_a_rule_over_facts():
    facts = _facts(rows=[500.0, 5_000.0, float("nan")], kind=["a", "b", "a"])
    small = DatasetSubset("rows-small", "Up to 1k rows", "Size", lambda f: f.rows <= 1_000)
    of_a = DatasetSubset("kind-a", "Kind a", "Kind", lambda f: f.kind == "a")
    both = cross(small, of_a, key="rows-small-a")
    catalog = SubsetCatalog((small, of_a, both), official_at=2)

    assert small.members(facts) == ["d0"]  # a dataset without the fact is in no subset that reads it
    assert of_a.members(facts) == ["d0", "d2"]
    assert both.members(facts) == ["d0"]
    assert catalog.members(facts) == {"rows-small": ["d0"], "kind-a": ["d0", "d2"], "rows-small-a": ["d0"]}
    table = catalog.table(facts)
    assert list(table.datasets) == [1, 2, 1]
    assert list(table.official) == [False, True, False]
    assert [subset.key for subset in catalog.official(facts)] == ["kind-a"]
    assert catalog["kind-a"] is of_a

    with pytest.raises(KeyError, match="no dataset subset 'kind-b'"):
        catalog["kind-b"]
    with pytest.raises(SubsetError, match="more than once"):
        SubsetCatalog((small, small))
    with pytest.raises(SubsetError, match="the subset 'rows-small' reads"):
        small.members(facts.drop(columns="rows"))


def test_the_facts_of_a_release_are_built_written_and_checked(tmp_path, monkeypatch, capsys):
    register_toys()
    release(tmp_path, monkeypatch, temporal=True, grouped=True)
    context = TabArenaV0pt2Context(RELEASE)
    measured = measure_release(context)
    facts = build_facts(context, measured)

    assert list(facts.columns) == list(FACTS)
    assert sorted(facts.index) == ["toy_binary", "toy_group", "toy_multi", "toy_reg", "toy_time", "toy_time_gap"]
    assert facts.loc["toy_binary", "n_columns"] == 3
    assert facts.loc["toy_binary", "n_numeric"] == 3
    assert facts.loc["toy_binary", "minority_share"] + facts.loc["toy_binary", "majority_share"] == pytest.approx(1.0)
    assert pd.isna(facts.loc["toy_binary", "target_skew"])
    assert pd.isna(facts.loc["toy_reg", "minority_share"])
    assert facts.loc["toy_reg", "target_zero_share"] == 0.0
    assert facts.loc["toy_reg", "missing_cell_share"] == 0.0
    assert facts.loc["toy_time_gap", "time_step_days"] == 1.0
    assert bool(facts.loc["toy_time_gap", "has_gap"])
    assert not facts.loc["toy_time", "has_gap"]
    assert facts.loc["toy_time_gap", "reach_days"] >= 5.0
    assert pd.isna(facts.loc["toy_reg", "reach_days"])
    # every rule of the arena reads only facts that the table holds
    assert set(DATASET_SUBSETS.members(facts)) == set(COUNTS) | set(NO_BOARD)
    assert DATASET_SUBSETS["temporal-gap"].members(facts) == ["toy_time_gap"]
    assert DATASET_SUBSETS["grouped"].members(facts) == ["toy_group"]

    path = write_facts(facts, RELEASE, tmp_path / "facts.json")
    held = dataset_facts(path, release=RELEASE)
    assert differences(facts, held) == []
    assert held.attrs["release"] == RELEASE
    assert len(path.read_text().splitlines()) == len(facts) + 6  # one line per dataset
    with pytest.raises(SubsetError, match="not of Other@1"):
        dataset_facts(path, release="Other@1")
    with pytest.raises(SubsetError, match="have no measured facts, such as toy_binary"):
        build_facts(context, {})

    moved = facts.assign(n_rows=facts.n_rows + 1).drop(index="toy_reg")
    found = differences(moved, held)
    assert "toy_reg: only in the file" in found
    assert any(line.startswith("toy_binary: n_rows is 241") for line in found)

    monkeypatch.setattr(TabArenaV0pt2Alpha, "release", RELEASE)
    assert main(["--check", "--path", str(path)]) == 0
    write_facts(moved, RELEASE, path)
    assert main(["--check", "--path", str(path)]) == 1
    assert "toy_reg: only in the release" in capsys.readouterr().out
    held_measured = dataset_facts(path)[list(MEASURED)]
    write_facts(facts.assign(width=0), RELEASE, path)
    assert main(["--write", "--path", str(path)]) == 0  # rebuilt from the release, the measured facts kept
    assert differences(facts, dataset_facts(path)) == []
    assert set(held_measured.columns) == set(MEASURED)
    assert main(["--key", "task-regression", "--path", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[-3:] == ["toy_reg", "toy_time", "toy_time_gap"]


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    """Two toy methods on two splits of three tasks, evaluated, with the facts of the release."""
    tmp = tmp_path_factory.mktemp("subsets")
    datasets = ("toy_binary", "toy_multi", "toy_reg")
    with pytest.MonkeyPatch.context() as monkeypatch:
        register_toys()
        release(tmp, monkeypatch)
        for method in ("ToySystem", "ToyTuned"):
            for dataset in datasets:
                for fold in (0, 1):
                    run(tmp, method, dataset, fold=fold)
            host(tmp, method, name=method)
        write_references(RELEASE, tmp / "bucket", datasets=list(datasets))
        context = TabArenaV0pt2Context(RELEASE, n_configs=1)
        two = SplitSet("two", tasks=lambda spec: spec.name in datasets, splits=lambda spec: [(0, 0), (0, 1)])
        evaluation = context.evaluate(
            ResultStore(tmp / "bucket", ARENA),
            ["ToySystem", "ToyTuned"],
            splits=two,
            settings=EvaluationSettings(reference=("ToySystem (default)",)),
        )
        yield context, evaluation, build_facts(context, measure_release(context))


def test_every_subset_gets_a_leaderboard_of_its_own(evaluated):
    context, evaluation, facts = evaluated
    catalog = SubsetCatalog((*TASK, SPLIT[0]), official_at=1)

    boards = subset_leaderboards(evaluation, catalog, facts)

    assert list(boards.columns[:3]) == ["subset", "datasets", "method"]
    assert list(boards.subset.unique()) == ["all", "task-binary", "task-multiclass", "task-regression", "split-iid"]
    assert dict(zip(boards.subset, boards.datasets, strict=True)) == {
        "all": 3,
        "task-binary": 1,
        "task-multiclass": 1,
        "task-regression": 1,
        "split-iid": 3,
    }
    assert set(boards.method) == {"ToySystem (default)", "ToyTuned (default)"}
    # each subset is anchored at the reference entry, and the subset of all datasets is the leaderboard
    assert (boards[boards.method == "ToySystem (default)"].elo == 1000).all()
    whole = evaluation.leaderboard("headline")
    of_all = boards[boards.subset == "all"].set_index("method")
    assert of_all.elo.to_dict() == whole.elo.to_dict()
    iid = boards[boards.subset == "split-iid"].set_index("method")
    assert iid.elo.to_dict() == whole.elo.to_dict()

    one = subset_leaderboards(evaluation, catalog, facts, keys=["task-regression"], workers=2)
    assert list(one.subset.unique()) == ["all", "task-regression"]
    pd.testing.assert_frame_equal(
        one[one.subset == "task-regression"].reset_index(drop=True),
        boards[boards.subset == "task-regression"].reset_index(drop=True),
    )
    # a subset below the catalog's size gets no leaderboard unless it is named
    assert list(subset_leaderboards(evaluation, SubsetCatalog(TASK, official_at=2), facts).subset.unique()) == ["all"]
    assert set(context.subset_leaderboards(evaluation, facts=facts, keys=["task-binary"]).subset) == {
        "all",
        "task-binary",
    }

    with pytest.raises(SubsetError, match=r"\['grouped'\] hold no evaluated dataset"):
        subset_leaderboards(evaluation, SubsetCatalog(SPLIT), facts, keys=["grouped"])
    with pytest.raises(SubsetError, match="evaluated datasets have no facts, such as toy_binary"):
        subset_leaderboards(evaluation, catalog, facts.drop(index="toy_binary"))
