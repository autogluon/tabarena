"""A study next to the leaderboard: its entries, its difference to the leaderboard, and the spread over seeds."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from tabarena.contexts.tabarena_v0pt2 import (
    SplitSet,
    TabArenaV0pt2Alpha,
    TabArenaV0pt2Context,
    against_leaderboard,
    evaluation,
    post_effect,
    seed_spread,
)
from tabarena.contexts.tabarena_v0pt2.evaluation import scored_other_rows
from tabarena.contexts.tabarena_v0pt2.studies import study_entries
from tabarena.store import RecordSource, ResultStore, pack, upload, write_references
from tabarena.store.folder import folder_bucket
from tests.tabarena.store.conftest import TUNED_DATASETS, tuned_run
from tests.tabarena.store.helpers import ARENA, RELEASE, TUNED_CONFIGS, register_toys, release, run


@pytest.fixture(autouse=True)
def _every_split(monkeypatch):
    """The toy tasks have no core split count, so a call that names no splits is on all of them."""
    monkeypatch.setattr(TabArenaV0pt2Alpha, "splits", "full")


HASH = "test_labels_hash"


@pytest.fixture(scope="module")
def hosted(tmp_path_factory):
    """ToyTuned on the leaderboard, and the same plan under two more seeds in the study ``seeds``."""
    tmp = tmp_path_factory.mktemp("study")
    with pytest.MonkeyPatch.context() as monkeypatch:
        leaderboard = tuned_run(tmp, monkeypatch)
        for dataset in TUNED_DATASETS:
            for config in range(len(TUNED_CONFIGS)):
                for replicate in (1, 2):
                    run(tmp, "ToyTuned", dataset, config=config, seed_replicate=replicate, study_name="seeds")
        pack(tmp / "items" / "ToyTuned", tmp / "packed-seeds", study="seeds")
        upload(tmp / "packed-seeds", arena=ARENA, method="ToyTuned", bucket=folder_bucket(tmp / "bucket"))
        yield leaderboard


@pytest.fixture(scope="module")
def entries(hosted) -> pd.DataFrame:
    return TabArenaV0pt2Context(RELEASE).study(
        hosted.store(), "seeds", ["ToyTuned"], seed_replicates=(1, 2), splits="full"
    )


def test_a_study_is_read_next_to_the_leaderboard_and_changes_nothing_of_it(hosted, entries):
    context, store = TabArenaV0pt2Context(RELEASE), hosted.store()
    leaderboard = context.entries(store, "ToyTuned")

    assert set(zip(entries.study, entries.seed_replicate, strict=True)) == {("", 0), ("seeds", 1), ("seeds", 2)}
    own = entries[entries.study == ""].drop(columns=["study", "seed_replicate"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(own, leaderboard)
    for replicate in (1, 2):
        rows = entries[entries.seed_replicate == replicate]
        assert list(rows.method) == list(leaderboard.method) and list(rows.dataset) == list(leaderboard.dataset)
        assert list(rows.n_tried) == list(leaderboard.n_tried) and list(rows.status) == list(leaderboard.status)
    seeds = store.of_study("seeds")
    assert context.state(seeds, "ToyTuned", seed_replicate=1).state == context.state(store, "ToyTuned").state
    assert context.state(seeds, "ToyTuned").why.startswith(f"{len(context.planned('ToyTuned')):,} planned items")
    assert context.study(store, "none", ["ToyTuned"]).study.eq("").all()


def test_a_seed_study_gives_the_spread_of_an_entry_over_the_seeds(entries):
    spread = seed_spread(entries)
    done = entries[(entries.study == "") & (entries.status == "ok")]

    assert list(spread.columns) == ["method", "base_method", "dataset", "n_replicates", "error_mean", "error_std"]
    assert set(spread.n_replicates) == {3} and len(spread) == len(done)
    assert (spread.error_std >= 0).all() and spread.error_std.max() > 0
    one = spread.iloc[0]
    rows = entries[(entries.method == one.method) & (entries.dataset == one.dataset)]
    assert one.error_mean == pytest.approx(rows.metric_error.astype(float).mean())
    assert one.error_std == pytest.approx(rows.metric_error.astype(float).std(ddof=1))
    assert seed_spread(entries[entries.seed_replicate == 0]).empty


def test_a_study_is_held_against_the_leaderboard_on_the_splits_both_have(entries):
    table = against_leaderboard(entries)
    done = entries[(entries.study == "") & (entries.status == "ok")]

    assert len(table) == len(done) and set(table.n_splits) == {1}
    one = table.iloc[-1]
    rows = entries[(entries.method == one.method) & (entries.dataset == one.dataset)]
    assert one.error_leaderboard == pytest.approx(float(rows[rows.study == ""].metric_error.iloc[0]))
    assert one.error_study == pytest.approx(rows[rows.study == "seeds"].metric_error.astype(float).mean())
    assert one.difference == pytest.approx(one.error_study - one.error_leaderboard)
    assert against_leaderboard(entries[entries.study == ""]).empty


def test_the_effect_of_calibration_and_the_decision_rule_is_read_from_the_two_errors_of_a_record(hosted):
    made = pd.DataFrame(
        {
            "method": ["A", "A", "A", "B", "B"],
            "dataset": ["x", "x", "y", "x", "x"],
            "metric_error": [0.20, 0.30, 0.50, 0.40, None],
            "metric_error_raw": [0.30, 0.30, 0.40, 0.40, None],
        }
    )

    table = post_effect(made).set_index(["method", "dataset"])

    assert table.loc[("A", "x")].tolist() == pytest.approx([2, 1, 0.30, 0.25, -0.05])
    assert table.loc[("A", "y"), "difference"] == pytest.approx(0.10), "above zero: the raw output scored better"
    assert table.loc[("B", "x"), ["n_records", "n_changed"]].tolist() == [1, 0], "a record without errors is no row"
    assert post_effect(made.iloc[:0]).empty

    results = RecordSource(hosted.store(), "ToyTuned").results()
    stored = post_effect(results)
    assert set(stored.dataset) == set(results.dataset)
    assert stored.n_records.sum() == len(results)


def test_methods_that_scored_other_test_rows_of_a_split_are_not_evaluated_together(tmp_path, monkeypatch):
    """Two plans under one study name, each with a sample of its own: their errors are of other rows."""
    register_toys()
    release(tmp_path, monkeypatch)
    bucket = folder_bucket(tmp_path / "bucket")
    for method, rows in (("ToyCalibrated", 60), ("ToySystem", 60), ("ToyTuned", 50)):
        sample = {"max_rows": rows, "max_cells": None, "min_rows": 1}
        run(tmp_path, method, "toy_multi", study_name="small", test_sample=sample)
        pack(tmp_path / "items" / method, tmp_path / f"packed-{method}", study="small")
        upload(tmp_path / f"packed-{method}", arena=ARENA, method=method, bucket=bucket)
    write_references(RELEASE, tmp_path / "bucket", datasets=["toy_multi"])
    store = ResultStore(tmp_path / "bucket", ARENA).of_study("small")

    assert scored_other_rows(store, ["ToyCalibrated", "ToySystem", "NoUpload"]) == []
    apart = ["toy_multi r0_f0: ToyTuned scored other test rows than ToyCalibrated, ToySystem."]
    assert scored_other_rows(store, ["ToyCalibrated", "ToySystem", "ToyTuned"]) == apart
    assert scored_other_rows(store, ["ToySystem", "ToyTuned"], datasets=["toy_binary"]) == []
    with monkeypatch.context() as patch:  # the sentence names the records that differ, and how many agree
        key = {"dataset": "x", "fit_key": "k", "repeat": 0, "fold": 1}
        hashes = {f"M{n}": ["a"] for n in range(7)} | {"Odd": ["b"], "Own": ["a", "b"], "Two": ["a", "b"]}
        hashes |= {"Apart": ["b", "c"]}
        held = {m: pd.DataFrame([key | {HASH: h} for h in found]) for m, found in hashes.items()}
        patch.setattr(evaluation, "_test_label_hashes", lambda _, method: held[method])
        assert scored_other_rows(store, [*(f"M{n}" for n in range(7)), "Odd"]) == [
            "x r0_f1: Odd scored other test rows than M0, M1, M2, M3, M4 and 2 more."
        ]
        assert scored_other_rows(store, ["Own"]) == ["x r0_f1: Own, in records of its own, scored other test rows."]
        assert scored_other_rows(store, ["M0", "M1", "Own"]) == [
            "x r0_f1: Own, in records of its own, scored other test rows."
        ], "the methods that agree are not named for the two samples of another"
        assert scored_other_rows(store, ["M0", "Odd", "Own", "Two"]) == [
            "x r0_f1: Odd scored other test rows than M0, Own, Two; Own, Two, each in records of its own, scored "
            "other test rows."
        ]
        late = [f"L{n}" for n in range(6)]
        held |= {name: pd.DataFrame([key | {HASH: "b"}]) for name in late}
        assert scored_other_rows(store, [*(f"M{n}" for n in range(7)), *late]) == [
            f"x r0_f1: {', '.join(late)} scored other test rows than M0, M1, M2, M3, M4 and 2 more."
        ], "every method that differs is named, however many"
        held |= {name: pd.DataFrame([key | {HASH: h} for h in ("a", "b")]) for name in late}
        assert scored_other_rows(store, ["M0", *late]) == [
            f"x r0_f1: {', '.join(late)}, each in records of its own, scored other test rows."
        ], "every method with two samples is named, however many"
        assert scored_other_rows(store, ["M0", "M1", "Apart"]) == [
            "x r0_f1: Apart scored other test rows than M0, M1; Apart, in records of its own, scored other test rows."
        ], "two samples in one upload are named also when neither is the common one"
    assert evaluation.first_apart(["s1.", "s2."]) == "s1.\n  s2."
    assert evaluation.first_apart([f"s{n}." for n in range(12)]).endswith("s9.\n  and 2 more.")

    # an upload packed before the records table had the column states the hash in its records
    tables = store._tables
    with monkeypatch.context() as patch:
        patch.setattr(store, "_tables", lambda ref, dataset=None: tables(ref, dataset).drop(columns=HASH))
        assert store.records("ToySystem")[HASH].notna().all()
        assert scored_other_rows(store, ["ToyCalibrated", "ToySystem", "ToyTuned"]) == apart

    # the methods no view shows are not held against the others, and a study is not read next to the leaderboard
    context, complete = TabArenaV0pt2Context(RELEASE), SimpleNamespace(state="complete")
    assert len(context.evaluate(store, ["ToySystem", "ToyTuned"]).results) == 0, "both are incomplete"
    with monkeypatch.context() as patch:
        patch.setattr(TabArenaV0pt2Context, "state", lambda *_, **__: complete)
        with pytest.raises(ValueError, match="scored on the same test rows:\\n  toy_multi r0_f0"):
            context.evaluate(store, ["ToySystem", "ToyTuned"])
    run(tmp_path, "ToySystem", "toy_multi")
    pack(tmp_path / "items" / "ToySystem", tmp_path / "packed-leaderboard", study="")
    upload(tmp_path / "packed-leaderboard", arena=ARENA, method="ToySystem", bucket=bucket)
    with pytest.raises(ValueError, match="The study small is not read next to the leaderboard"):
        context.study(store.of_study(""), "small", ["ToySystem"])
    # a split set without the dataset is read: the rows of a dataset outside it are not looked at
    binary = SplitSet("binary", tasks=lambda spec: spec.name == "toy_binary", splits=lambda spec: [(0, 0)])
    assert (
        scored_other_rows(
            store, ["ToySystem"], datasets=set(context.cells(binary).dataset), leaderboard=store.of_study("")
        )
        == []
    )
    with monkeypatch.context() as patch:  # both refusals name the first ten and count the rest
        patch.setattr(evaluation, "scored_other_rows", lambda *_, **__: [f"s{n}." for n in range(12)])
        patch.setattr(TabArenaV0pt2Context, "state", lambda *_, **__: complete)
        with pytest.raises(ValueError, match="s9\\.\n  and 2 more\\.$"):
            context.evaluate(store, ["ToySystem", "ToyTuned"])
        with pytest.raises(ValueError, match="s9\\.\n  and 2 more\\.$"):
            study_entries(context, store.of_study(""), "small", ["ToySystem"], splits=binary)
    held = []
    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "scored_other_rows", lambda *_, **given: held.append(given) or [])
        study_entries(context, store.of_study(""), "small", ["ToySystem"], splits=binary)
    assert held[0]["datasets"] == {"toy_binary"} and held[0]["leaderboard"] is not None
