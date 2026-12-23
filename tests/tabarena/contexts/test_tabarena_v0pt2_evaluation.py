"""Evaluation: the state of a method against its plan, what stands in for a cell without a result, the views."""

from __future__ import annotations

import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from data_foundry.release import RELEASE_STORE_ENV, build_release
from data_foundry.task import TaskRef

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import (
    EvaluationSettings,
    SplitSet,
    evaluation as evaluation_module,
)
from tabarena.contexts.tabarena_v0pt2.evaluation import impute, method_state, signed_off
from tabarena.contexts.tabarena_v0pt2.website.leaderboard import website_leaderboard
from tabarena.contexts.tabarena_v0pt2.website.pages import PER_DATASET_PAGE
from tabarena.plot.interactive.leaderboard_table import leaderboard_table_points
from tabarena.run import Budget, WorkItem, record_failure
from tabarena.store import ResultStore, layout, write_references
from tabarena.website.page_pack import PAGES_FILE, read_page_pack
from tests.tabarena.store.conftest import host
from tests.tabarena.store.helpers import ARENA, RELEASE, _source, register_toys, release, run

DATASETS = ("toy_binary", "toy_reg")
TWO_SPLITS = SplitSet("two", tasks=lambda spec: spec.name in DATASETS, splits=lambda spec: [(0, 0), (0, 1)])
REFERENCE = "ToySystem (default)"
LIMITED = EvaluationSettings(reference=(REFERENCE,), max_imputed_share=0.05, max_failed_share_of_dataset=1 / 3)
"""The reference with limits on the imputed share of an entry and the failed share of a dataset."""


def _lost(tmp, method: str, dataset: str, *, config: int, fold: int) -> str:
    """Write the failure of an item its machine ran out of memory on, and return the failure's signature."""
    item = WorkItem(
        method=method,
        config=config,
        task=TaskRef(name=dataset, release=RELEASE),
        repeat=0,
        fold=fold,
        budget=Budget(fit_s=60.0, predict_s=60.0, setup_s=60.0),
    )
    return record_failure(item, "oom_host", -9, "Killed", store=tmp / "items").signature


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Two configs of two methods on two splits of two tasks. ToyTuned ran out of memory on one split of
    ``toy_reg`` with both configs; ToySystem finished everything.
    """
    tmp = tmp_path_factory.mktemp("evaluation")
    with pytest.MonkeyPatch.context() as monkeypatch:
        register_toys()
        release(tmp, monkeypatch)
        signatures = set()
        for dataset in DATASETS:
            for fold in (0, 1):
                for config in (0, 1):
                    run(tmp, "ToySystem", dataset, config=config, fold=fold)
                    if (dataset, fold) == ("toy_reg", 1):
                        signatures.add(_lost(tmp, "ToyTuned", dataset, config=config, fold=fold))
                    else:
                        run(tmp, "ToyTuned", dataset, config=config, fold=fold)
        write_references(RELEASE, tmp / "bucket", datasets=list(DATASETS))
        host(tmp, "ToySystem", name="system")
        (signature,) = signatures
        yield tmp, signature


def _context() -> TabArenaV0pt2Context:
    return TabArenaV0pt2Context(RELEASE, n_configs=2)


def _worklist(tmp, signature: str, name: str, **decided) -> str:
    entry = {"signature": signature, "count": 2, "exit_cause": "oom_host", "status": "open", **decided}
    path = tmp / f"{name}.yaml"
    path.write_text(yaml.safe_dump([entry], sort_keys=False))
    return str(path)


def _store(tmp, name: str, **options) -> ResultStore:
    """The bucket with the upload of ToyTuned packed under ``name``, as its live upload."""
    host(tmp, "ToyTuned", name=name, **options)
    return ResultStore(tmp / "bucket", ARENA)


def test_a_method_with_an_open_failure_or_a_planned_item_without_a_record_is_incomplete(ran):
    tmp, signature = ran
    context = _context()
    assert len(context.planned("ToyTuned", TWO_SPLITS)) == 2 * 2 * 2
    assert context.cells(TWO_SPLITS).to_dict("list") == {
        "dataset": ["toy_binary", "toy_binary", "toy_reg", "toy_reg"],
        "repeat": [0, 0, 0, 0],
        "outer_fold": [0, 1, 0, 1],
        "fold": [0, 1, 0, 1],
        "n_train": [160, 160, 120, 120],
        "n_test": [80, 80, 60, 60],
    }

    untriaged = context.state(_store(tmp, "untriaged"), "ToyTuned", splits=TWO_SPLITS)
    assert (untriaged.state, untriaged.missing, untriaged.open) == ("incomplete", 0, 2)
    assert untriaged.why == "2 failures have no signed-off triage entry"

    decided = {"class": "too_much_memory", "status": "fixed_in_version_2", "decided_by": "maintainer"}
    fixed = _worklist(tmp, signature, "fixed", **decided)
    not_rerun = context.state(_store(tmp, "fixed", triage=fixed), "ToyTuned", splits=TWO_SPLITS)
    assert (not_rerun.state, not_rerun.open) == ("incomplete", 2), "a fix that was not run again closes nothing"

    store = _store(tmp, "untriaged-again")
    system = context.state(store, "ToySystem", splits=TWO_SPLITS)
    assert (system.state, system.planned, system.why) == ("complete", 8, "every planned item finished")
    three = TabArenaV0pt2Context(RELEASE, n_configs=3).state(store, "ToySystem", splits=TWO_SPLITS)
    assert (three.state, three.missing, three.why) == ("incomplete", 4, "4 planned items have no record")
    assert context.state(store, "ToyCalibrated", splits=TWO_SPLITS).missing == 8, "a method without an upload"

    evaluation = context.evaluate(store, ["ToySystem", "ToyTuned"], splits=TWO_SPLITS)
    assert set(evaluation.results.base_method) == {"ToySystem"}, "an incomplete method is in no view"
    assert evaluation.states["ToyTuned"].state == "incomplete"
    assert evaluation.entries.headline.all() and not evaluation.results.imputed.any()

    nothing = context.evaluate(store, ["ToyTuned"], splits=TWO_SPLITS)
    with pytest.raises(ValueError, match="no method is on the leaderboard.*ToyTuned: 2 failures have no signed-off"):
        nothing.leaderboard()

    assert not signed_off({"status": "unfixable", "class": "infra"}), "a sign-off has a name"
    assert not signed_off({"status": "unfixable", "decided_by": "maintainer"})
    assert signed_off({"status": "unfixable", "class": "infra", "decided_by": "maintainer"})


def test_a_record_that_ran_past_the_time_limits_of_the_arena_is_no_record_of_its_item(ran, monkeypatch):
    tmp, _ = ran
    context, store = _context(), _store(tmp, "limits")
    assert context.state(store, "ToySystem", splits=TWO_SPLITS).over_limit == 0
    read = ResultStore.records

    def with_a_long_fit(self, method, **where):
        """One finished record states a fit clock no budget of the arena allows, as a run under another budget would."""
        records = read(self, method, **where)
        slow = (records.dataset == "toy_binary") & (records.fold == 1) & (records.config == 0)
        return records.assign(fit_s=records.fit_s.where(~slow, 1e7))

    monkeypatch.setattr(ResultStore, "records", with_a_long_fit)
    state = context.state(store, "ToySystem", splits=TWO_SPLITS)

    assert (state.state, state.missing, state.over_limit) == ("incomplete", 1, 1)
    assert state.why == (
        "1 planned items have no record within the time limits of the arena (1 have one that ran past them)"
    )
    # Without the budgets of an arena, every finished record counts.
    planned = context.planned("ToySystem", TWO_SPLITS)
    assert method_state(store, "ToySystem", planned, specs=context.specs()).state == "complete"
    # A study may run under its own budget, so its store is not held against the arena's.
    handed = {}
    monkeypatch.setattr(evaluation_module, "method_state", lambda *args, **options: handed.update(options))
    context.state(store.of_study("long-budget"), "ToySystem", splits=TWO_SPLITS)
    assert handed["limits"] is None
    context.state(store, "ToySystem", splits=TWO_SPLITS)
    assert set(handed["limits"]) == set(DATASETS)


def test_a_signed_off_failure_is_imputed_and_decides_the_views(ran):
    tmp, signature = ran
    context = _context()
    decided = {"class": "intrinsic_over_hardware", "status": "unfixable", "decided_by": "maintainer"}
    store = _store(tmp, "unfixable", triage=_worklist(tmp, signature, "unfixable", **decided))
    assert store.triage("ToyTuned")[0]["class"] == "intrinsic_over_hardware" and store.triage("ToySystem") == []

    state = context.state(store, "ToyTuned", splits=TWO_SPLITS)
    assert (state.state, state.open, state.why) == (
        "complete_with_exclusions",
        0,
        "2 failures are signed off as unfixable",
    )
    assert state.excluded[["dataset", "fold", "class"]].drop_duplicates().to_numpy().tolist() == [
        ["toy_reg", 1, "intrinsic_over_hardware"]
    ]

    one_split = EvaluationSettings(reference=(REFERENCE,), max_imputed_share=0.3, max_failed_share_of_dataset=0.5)
    evaluation = context.evaluate(store, ["ToySystem", "ToyTuned"], splits=TWO_SPLITS, settings=one_split)
    results = evaluation.results.set_index(["method", "dataset", "fold"])
    cell = results.loc[("ToyTuned (default)", "toy_reg", 1)]
    reference, own = (
        results.loc[(name, "toy_reg", fold)] for name, fold in ((REFERENCE, 1), ("ToyTuned (default)", 0))
    )
    assert (cell.imputed, cell.impute_method) == (True, REFERENCE)
    assert cell.metric_error == max(reference.metric_error, own.metric_error), "never better than the split that ran"
    assert cell.time_infer_s == reference.time_infer_s
    assert not own.imputed and int(results.imputed.sum()) == 5, "one cell of each of the five ToyTuned entries"
    entries = evaluation.entries.set_index("method")
    assert entries.loc["ToyTuned (tuned@2)", ["state", "imputed", "imputed_share", "headline"]].tolist() == [
        "complete_with_exclusions",
        1,
        0.25,
        True,
    ]
    assert entries.loc[REFERENCE, ["state", "imputed", "headline"]].tolist() == ["complete", 0, True]
    assert len(evaluation.view("headline")) == 10 * 4, "five entries per method on four cells"
    for limit, headline in ((0.2, False), (None, True)):
        settings = dataclasses.replace(one_split, max_imputed_share=limit)
        held = context.evaluate(store, ["ToySystem", "ToyTuned"], splits=TWO_SPLITS, settings=settings)
        assert held.entries.set_index("method").loc["ToyTuned (tuned@2)", "headline"] == headline

    assert entries.loc[REFERENCE, ["kind", "tags"]].tolist() == ["system", ""]
    assert set(entries[entries.base_method == "ToyTuned"].tags) == {"calibration: temperature"}
    assert len(evaluation.view("headline", kinds=["system"])) == 10 * 4 and evaluation.view(kinds=["model"]).empty
    rows = context.cells(TWO_SPLITS).set_index(["dataset", "fold"])
    at = pd.MultiIndex.from_frame(evaluation.results[["dataset", "fold"]])
    rows = rows.assign(n_rows=rows.n_train + rows.n_test)
    for seconds, count in (
        ("time_to_deploy_s", "n_train"),
        ("time_infer_s", "n_test"),
        ("time_end_to_end_s", "n_rows"),
    ):
        per_1k = evaluation.results[seconds].to_numpy() / rows[count].reindex(at).to_numpy() * 1000
        assert evaluation.results[f"{seconds}_per_1k"].to_numpy() == pytest.approx(per_1k)
    assert cell.time_infer_s_per_1k == reference.time_infer_s_per_1k, "an imputed cell has the reference's seconds"
    measured = evaluation.results
    assert np.allclose(measured.time_end_to_end_s, measured.time_to_deploy_s + measured.time_infer_s)
    assert "time_machine_s" not in measured, "the machine time is on no leaderboard"
    leaderboard = evaluation.leaderboard(include_elo=False)
    named = {"time_to_deploy_s", "time_to_deploy_s_per_1k", "median_time_infer_s_per_1k", "median_time_final_fit_s"}
    assert named | {"time_model_fit_s", "median_time_end_to_end_s_per_1k"} <= set(leaderboard.columns)
    assert measured.cost_to_deploy_usd.isna().all(), "a toy machine has no price"
    assert not any(column.startswith(("cost", "median_cost")) for column in leaderboard.columns), (
        "nor a cost on a leaderboard"
    )
    assert not any("machine" in column or "time_train" in column for column in leaderboard.columns)
    assert leaderboard.loc[REFERENCE, ["kind", "tags"]].tolist() == ["system", ""]
    assert leaderboard.loc["ToyTuned (tuned@2)", "tags"] == "calibration: temperature"
    assert leaderboard.loc[[REFERENCE, "ToyTuned (default)"], "imputed"].tolist() == [0.0, 0.25], "one of four cells"
    by_dataset = evaluation.view("headline").groupby(["method", "dataset"]).metric_error.mean().unstack("method")
    low, middle = by_dataset.min(axis=1), by_dataset.median(axis=1)
    normalized = ((by_dataset[REFERENCE] - low) / (middle - low)).clip(0, 1).mean()
    assert leaderboard.loc[REFERENCE, "normalized-error"] == pytest.approx(normalized)
    assert set(evaluation.leaderboard(include_elo=False, kinds=["system"]).index) == set(leaderboard.index)

    working = context.evaluate(store, ["ToySystem", "ToyTuned"], splits=TWO_SPLITS, settings=LIMITED)
    tuned = working.results[working.results.method == "ToyTuned (default)"].set_index(["dataset", "fold"])
    assert tuned.imputed.to_dict() == {
        ("toy_binary", 0): False,
        ("toy_binary", 1): False,
        ("toy_reg", 0): True,
        ("toy_reg", 1): True,
    }, "half of the splits of a dataset failed, so the whole dataset is imputed"
    assert tuned.loc[("toy_reg", 0)].metric_error >= own.metric_error
    shares = working.entries.set_index("method")
    assert shares.loc["ToyTuned (default)", ["imputed_share", "headline"]].tolist() == [0.5, False]
    assert set(working.view("headline").base_method) == {"ToySystem"}, "half of the cells are above the allowed share"
    on_binary = working.on(["toy_binary"])
    assert set(on_binary.results.dataset) == {"toy_binary"}
    described = on_binary.entries.set_index("method")
    assert described.loc["ToyTuned (default)", ["cells", "imputed_share", "headline"]].tolist() == [2, 0.0, True]
    assert set(on_binary.view("headline").base_method) == {"ToySystem", "ToyTuned"}, "nothing failed on this dataset"
    assert working.on(["toy_reg"]).entries.set_index("method").loc["ToyTuned (default)", "imputed_share"] == 1.0
    with pytest.raises(ValueError, match="none of the datasets"):
        working.on(["no_such_dataset"])
    assert set(working.view("headline", entries=[REFERENCE, "ToyTuned (default)"]).method) == {REFERENCE}
    common = working.view("common_support")
    assert set(common.dataset) == {"toy_binary"} and set(common.base_method) == {"ToySystem", "ToyTuned"}
    assert not common.imputed.any()
    assert set(working.view("common_support", methods=["ToySystem"]).dataset) == set(DATASETS)

    leaderboard = working.leaderboard("common_support", include_elo=False)
    assert sorted(leaderboard.index) == sorted(common.method.unique()) and {"rank", "improvability"} <= set(
        leaderboard.columns
    )
    with pytest.raises(ValueError, match="the views are"):
        working.view("everything")


def test_the_eligible_view_holds_the_tasks_inside_the_declared_limits_of_a_method(ran):
    tmp, signature = ran
    context = _context()
    decided = {"class": "unsupported_input", "status": "unfixable", "decided_by": "maintainer"}
    store = _store(tmp, "unsupported", triage=_worklist(tmp, signature, "unsupported", **decided))

    evaluation = context.evaluate(store, ["ToySystem", "ToyTuned"], splits=TWO_SPLITS, settings=LIMITED)
    assert evaluation.unsupported.to_dict("records") == [{"base_method": "ToyTuned", "dataset": "toy_reg"}]
    eligible = evaluation.view("eligible", eligible_for=["ToyTuned"])
    assert set(eligible.dataset) == {"toy_binary"} and set(eligible.base_method) == {"ToySystem", "ToyTuned"}
    assert set(evaluation.view("eligible", eligible_for=["ToySystem"]).base_method) == {"ToySystem"}
    with pytest.raises(ValueError, match="name them in eligible_for"):
        evaluation.view("eligible")


NEW = "Toy-v1@2026.12.2"
FIRST = SplitSet("first", tasks=lambda spec: True, splits=lambda spec: [(0, 0)])


@pytest.fixture
def grown(tmp_path, monkeypatch) -> ResultStore:
    """A release with two datasets and a later one that built ``toy_reg`` again and added ``toy_multi``.

    ToyCalibrated ran on the earlier release. ToySystem ran on the later one, and so did ToyTuned, which left
    out the added dataset.
    """
    register_toys()
    folder = tmp_path / "released"
    binary = _source("toy_binary", "binary", "roc_auc", 240)
    build_release(RELEASE, [binary, _source("toy_reg", "regression", "rmse", 180)], folder)
    later = [binary, _source("toy_multi", "multiclass", "log_loss", 600), _source("toy_reg", "regression", "rmse", 183)]
    build_release(NEW, later, folder)
    monkeypatch.setenv(RELEASE_STORE_ENV, str(folder))
    for config in (0, 1):
        for dataset in ("toy_binary", "toy_reg"):
            run(tmp_path, "ToyCalibrated", dataset, config=config)
            run(tmp_path, "ToyTuned", dataset, config=config, release=NEW)
        for dataset in ("toy_binary", "toy_multi", "toy_reg"):
            run(tmp_path, "ToySystem", dataset, config=config, release=NEW)
    write_references(RELEASE, tmp_path / "bucket")
    write_references(NEW, tmp_path / "bucket")
    for method in ("ToyCalibrated", "ToyTuned", "ToySystem"):
        host(tmp_path, method, name=method)
    return ResultStore(tmp_path / "bucket", ARENA)


def test_a_method_is_partial_on_a_release_that_holds_datasets_its_own_release_does_not(grown, tmp_path):
    context = TabArenaV0pt2Context(NEW, n_configs=2)
    assert context.builds_of(RELEASE).keys() == {"toy_binary", "toy_reg"}
    assert context.builds_of(RELEASE)["toy_reg"] != context.builds_of(NEW)["toy_reg"]

    earlier = context.state(grown, "ToyCalibrated", splits=FIRST)
    assert (earlier.state, earlier.partial, earlier.missing, earlier.stale) == ("complete", True, 0, 0)
    assert earlier.lacks == ("toy_multi", "toy_reg"), "one was added and one was built again"
    assert earlier.why == "every planned item finished, and 2 datasets are not in the release its upload ran on"
    skipped = context.state(grown, "ToyTuned", splits=FIRST)
    assert (skipped.state, skipped.partial, skipped.lacks, skipped.missing) == ("incomplete", False, (), 2), (
        "a method that ran on the release and left a dataset out is incomplete"
    )
    whole = context.state(grown, "ToySystem", splits=FIRST)
    assert (whole.state, whole.partial, whole.lacks) == ("complete", False, ())
    before = TabArenaV0pt2Context(RELEASE, n_configs=2)
    assert not before.state(grown, "ToyCalibrated", splits=FIRST).partial
    later = before.state(grown, "ToySystem", splits=FIRST)
    assert (later.state, later.lacks) == ("complete", ("toy_reg",)), "the build of the earlier release, seen from it"

    settings = EvaluationSettings(reference=(REFERENCE,))
    evaluation = context.evaluate(grown, ["ToySystem", "ToyCalibrated", "ToyTuned"], splits=FIRST, settings=settings)
    assert set(evaluation.results.base_method) == {"ToySystem", "ToyCalibrated"}
    own = evaluation.results[evaluation.results.base_method == "ToyCalibrated"]
    assert set(own.dataset) == {"toy_binary"} and not own.imputed.any(), "no value is imputed on what it lacks"
    entries = evaluation.entries.set_index("method")
    assert entries.loc["ToyCalibrated (default)", ["partial", "headline", "cells"]].tolist() == [True, False, 1]
    assert entries.loc[REFERENCE, ["partial", "headline", "cells"]].tolist() == [False, True, 3]
    assert set(evaluation.view("headline").base_method) == {"ToySystem"}
    common = evaluation.view("common_support")
    assert set(common.dataset) == {"toy_binary"} and set(common.base_method) == {"ToySystem", "ToyCalibrated"}
    assert set(evaluation.view("common_support", methods=["ToySystem"]).dataset) == {
        "toy_binary",
        "toy_multi",
        "toy_reg",
    }
    eligible = evaluation.view("eligible", eligible_for=["ToyCalibrated"])
    assert set(eligible.dataset) == {"toy_binary"} and set(eligible.base_method) == {"ToySystem", "ToyCalibrated"}

    leaderboard = evaluation.leaderboard()
    assert leaderboard.attrs["elo_anchor"] == REFERENCE and leaderboard.loc[REFERENCE, "elo"] == pytest.approx(1000)
    marked = leaderboard[leaderboard.partial]
    assert set(marked.index) == set(entries.index[entries.partial]) and set(marked.n_datasets) == {1}
    assert set(leaderboard[~leaderboard.partial].index) == set(entries.index[entries.headline])
    assert set(leaderboard[~leaderboard.partial].n_datasets) == {3}
    headline = evaluation.leaderboard(partial=False)
    assert list(headline.index) == list(leaderboard.index[~leaderboard.partial]) and not headline.partial.any()
    assert headline["rank"].tolist() == leaderboard.loc[~leaderboard.partial, "rank"].tolist(), (
        "a partial method changes no row of a headline entry"
    )
    alone = evaluation.leaderboard(methods=["ToyCalibrated"])
    assert alone.partial.all() and alone.attrs["elo_anchor"] is None, (
        "a leaderboard without the reference has no anchor"
    )
    shared = evaluation.leaderboard("common_support")
    assert not shared.partial.any() and set(shared.n_datasets) == {1}
    assert shared.loc[REFERENCE, "elo"] == pytest.approx(1000)

    table = website_leaderboard(evaluation, tuning="configs")
    assert table.attrs["n_datasets"] == 3
    assert "ToyCalibrated (default) [1 OF 3 DATASETS]" in set(table.Model), "a website row names its datasets"
    assert REFERENCE in set(table.Model)
    on_page = leaderboard_table_points(table).set_index(["method", "variant"]).datasets
    assert on_page["ToyCalibrated", "Default"] == "1 of 3" and on_page["ToySystem", "Default"] is None
    alone = website_leaderboard(evaluation, tuning="configs", methods=["ToyCalibrated"])
    assert "ToyCalibrated (default) [1 OF 3 DATASETS]" in set(alone.Model), "the datasets are those of the evaluation"

    context.write_website_grid(grown, evaluation, tmp_path / "site", axes={"tasks": {"all": None}})
    _, pages = read_page_pack(tmp_path / "site" / PAGES_FILE)
    browser = pages[f"entrants_open/tasks_all/{PER_DATASET_PAGE}"].decode()
    assert "ToyCalibrated" in browser and "ToySystem" in browser, "the browser has the partial rows of its table"


def test_a_cell_no_reference_has_keeps_its_entry_out_of_the_views_that_hold_it():
    cells = pd.DataFrame({"dataset": ["d", "d", "d", "e"], "fold": [0, 1, 2, 0]})

    def entry(method: str, errors: list[float | None]) -> pd.DataFrame:
        frame = cells.assign(
            method=method, base_method=method, metric_error=errors, time_to_deploy_s=1.0, time_infer_s=0.1
        )
        return frame.assign(status=np.where(frame.metric_error.isna(), "failed", "ok"))

    entries = pd.concat([entry("A", [0.2, 0.4, None, None]), entry("R", [0.5, 0.1, 0.3, None])], ignore_index=True)
    filled = impute(entries, cells, EvaluationSettings(reference=("R", "missing"))).set_index(
        ["method", "dataset", "fold"]
    )

    assert filled.loc[("A", "d", 2)].metric_error == pytest.approx(0.3), "the reference is worse than the own mean"
    assert filled.loc[("A", "d", 2), "impute_method"] == "R" and not filled.loc[("A", "d", 0), "imputed"]
    assert np.isnan(filled.loc[("A", "e", 0)].metric_error) and filled.loc[("A", "e", 0), "imputed"]
    assert np.isnan(filled.loc[("R", "e", 0)].metric_error), "a reference is not imputed with itself"
    lenient = impute(entries.replace({"metric_error": {0.5: 0.05}}), cells, EvaluationSettings(reference=("R",)))
    lenient = lenient.set_index(["method", "dataset", "fold"])
    assert lenient.loc[("A", "d", 2)].metric_error == pytest.approx(0.3), "0.3 of the reference against a mean of 0.3"


def test_a_dataset_is_imputed_whole_only_under_a_limit_on_its_failed_share():
    cells = pd.DataFrame({"dataset": ["d", "d", "d"], "fold": [0, 1, 2]})
    errors = {"A": [0.2, None, None], "R": [0.5, 0.1, 0.3]}
    entries = pd.concat(
        [
            cells.assign(method=m, base_method=m, metric_error=e, time_to_deploy_s=1.0, time_infer_s=0.1)
            for m, e in errors.items()
        ],
        ignore_index=True,
    )
    entries["status"] = np.where(entries.metric_error.isna(), "failed", "ok")

    def imputed(settings: EvaluationSettings) -> list[bool]:
        return impute(entries, cells, settings).set_index(["method", "fold"]).loc["A"].sort_index().imputed.tolist()

    assert EvaluationSettings().max_failed_share_of_dataset is None
    assert imputed(EvaluationSettings(reference=("R",))) == [False, True, True], "the split that ran keeps its value"
    assert imputed(EvaluationSettings(reference=("R",), max_failed_share_of_dataset=1 / 3)) == [True, True, True]


def test_an_evaluation_of_tuned_entries_fails_first_on_a_store_without_reference_files(ran, tmp_path):
    tmp, _ = ran
    store = _store(tmp, "no-references")
    bare = tmp_path / "bucket"
    shutil.copytree(store.root, bare, ignore=shutil.ignore_patterns(layout.REFERENCE))
    with pytest.raises(FileNotFoundError, match=r"no reference file for 4 of the 4 splits the tuned entries score"):
        _context().evaluate(ResultStore(bare, ARENA), ["ToySystem"], splits=TWO_SPLITS)
    single = TabArenaV0pt2Context(RELEASE, n_configs=1).evaluate(
        ResultStore(bare, ARENA), ["ToySystem"], splits=TWO_SPLITS
    )
    assert set(single.results.base_method) == {"ToySystem"}, "a default entry is the score its record states"
