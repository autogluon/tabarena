"""tuned@K and tuned@T: which configs a view tries, and the entries a method gets from its stored records."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha
from tabarena.contexts.tabarena_v0pt2.arena.prices import feature_usd_per_hour
from tabarena.contexts.tabarena_v0pt2.tuning import (
    COLUMNS,
    Tuner,
    _predicting,
    _trained,
    arena_pipeline,
    entry_name,
    entry_parts,
    split_tags,
    tried,
    tune,
)
from tabarena.method import MethodEntry, method_entry, register_method
from tabarena.pipeline import (
    DEFAULT_PIPELINE,
    GAP_DROPPED,
    SAMPLE_BOUND,
    SYSTEM_PIPELINE,
    DefaultValidation,
    NoValidation,
    Temperature,
    departures,
)
from tabarena.store import RecordSource
from tests.tabarena.store.conftest import TUNED_DATASETS, tuned_run
from tests.tabarena.store.helpers import RELEASE, TUNED_CONFIGS

PLANNED = len(TUNED_CONFIGS)


ENSEMBLE_CLOCKED = [
    "time_post_s",
    "time_to_deploy_s",
    "time_end_to_end_s",
    "cost_to_deploy_usd",
    "cost_end_to_end_usd",
]
"""The columns that hold the seconds of an ensemble, which are measured whenever its entry is computed."""


def _repeatable(entries: pd.DataFrame) -> pd.DataFrame:
    """Entries without the times and costs of their ensembled rows, which two evaluations measure anew."""
    ensembled = entries.variant == "tuned_ensemble"
    kept = entries.assign(**{column: entries[column].mask(ensembled) for column in ENSEMBLE_CLOCKED})
    return kept.reset_index(drop=True)


def _attempts(charged: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame({"config": list(charged), "charged_s": list(charged.values())})


def test_the_name_of_an_entry_states_its_variant_and_its_tuning_view():
    for variant, view in (("default", ""), ("tuned", "25"), ("tuned_ensemble", "25"), ("tuned", "T")):
        assert entry_parts(entry_name("Real (MLP)", variant, view), "Real (MLP)") == (variant, view)
    assert entry_name("RealMLP", "tuned_ensemble", "T") == "RealMLP (tuned@T + ensemble)"
    for other in ("RealMLP", "RealMLP (tuned)", "TabM (default)"):
        with pytest.raises(ValueError, match="not an entry"):
            entry_parts(other, "RealMLP")


def test_a_view_tries_configs_by_count_or_within_a_time_budget():
    attempts = _attempts({0: 10.0, 1: 20.0, 2: 30.0, 3: 40.0, 4: 50.0})

    def configs(**view) -> tuple[list[int], list[int]]:
        rows, missing = tried(view.pop("attempts", attempts), 5, **view)
        return rows.config.tolist(), missing

    assert configs(k=3) == ([0, 1, 2], [])
    assert configs(k=25) == ([0, 1, 2, 3, 4], []), "a method with a shorter list runs all of it"
    assert configs(budget_s=60.0) == ([0, 1, 2], []), "a config that ends at the budget is tried"
    assert configs(budget_s=59.0) == ([0, 1], [])
    assert configs(budget_s=5.0) == ([0], []), "the default is always tried"
    assert configs(budget_s=1e9) == ([0, 1, 2, 3, 4], [])

    partly = _attempts({0: 10.0, 2: 30.0, 3: 40.0})
    assert configs(attempts=partly, k=4) == ([0, 2, 3], [1])
    assert configs(attempts=partly, budget_s=1e9) == ([0], [1]), "what config 1 would be charged is not known"
    for view in ({}, {"k": 2, "budget_s": 60.0}):
        with pytest.raises(ValueError, match="a config count or a time budget"):
            tried(attempts, 5, **view)


def _timed(**columns) -> pd.DataFrame:
    """Three trained configs with 10 s of features of 50 s on the fit clock, 2 s of 5 s on the predict clock."""
    rows = {
        "config": [0, 1, 2],
        "fit_charged_s": [50.0, 50.0, 50.0],
        "predict_s": [5.0, 5.0, 5.0],
        "time_features_fit_s": [10.0, 10.0, 10.0],
        "time_model_fit_s": [38.0, 38.0, 38.0],
        "time_model_fit_sequential_s": [76.0, 76.0, 76.0],
        "time_final_fit_s": [12.0, 20.0, 30.0],
        "time_post_s": [2.0, 2.0, 2.0],
        "time_features_predict_s": [2.0, 2.0, 2.0],
        "time_model_predict_s": [3.0, 3.0, 3.0],
        "time_machine_s": [70.0, 70.0, 70.0],
        "usd_per_hour": [3600.0, 3600.0, 3600.0],  # one dollar a second
        **{f"cached_{clock}_{kind}_s": [0.0] * 3 for clock in ("fit", "predict") for kind in ("cpu", "gpu")},
    }
    return pd.DataFrame(rows | columns)


def test_the_features_count_once_per_entry_on_either_side():
    trained = _trained(_timed())
    assert trained["time_to_deploy_s"] == 10.0 + 3 * 40.0, "the features once, the rest of every fit clock"
    assert (trained["time_features_fit_s"], trained["time_model_fit_s"]) == (10.0, 3 * 38.0)
    assert (trained["time_model_fit_sequential_s"], trained["time_post_s"]) == (3 * 76.0, 3 * 2.0)
    assert trained["cost_to_deploy_usd"] == 130.0
    assert np.isnan(_trained(_timed().iloc[:0])["time_to_deploy_s"]), "an entry without a record has no time"

    chosen, members = _predicting(_timed().iloc[[1]]), _predicting(_timed().iloc[[0, 2]])
    assert (chosen["time_infer_s"], chosen["time_final_fit_s"]) == (5.0, 20.0)
    assert members["time_infer_s"] == 2.0 + 2 * 3.0, "the members share the features of the test rows"
    assert (members["time_model_predict_s"], members["time_final_fit_s"]) == (6.0, 42.0)
    assert members["cost_infer_usd"] == 8.0


def test_a_record_of_an_unknown_machine_leaves_the_cost_missing():
    unknown = _timed(usd_per_hour=[3600.0, float("nan"), 3600.0])
    assert np.isnan(_trained(unknown)["cost_to_deploy_usd"])
    assert _trained(unknown)["time_to_deploy_s"] == 130.0, "the time stays"
    assert _predicting(unknown.iloc[[0]])["cost_infer_usd"] == 5.0
    assert np.isnan(_predicting(unknown.iloc[[1]])["cost_infer_usd"])


def test_a_cached_feature_step_costs_what_the_machine_that_computed_it_costs():
    """Of the 10 s of features, 6 s were computed on a GPU machine and 3 s on a CPU machine; 1 s is the item's own."""
    cached = _timed(cached_fit_gpu_s=[6.0] * 3, cached_fit_cpu_s=[3.0] * 3, cached_predict_gpu_s=[2.0] * 3)
    of_cache = (6.0 * feature_usd_per_hour("gpu") + 3.0 * feature_usd_per_hour("cpu")) / 3600.0
    assert _trained(cached)["cost_to_deploy_usd"] == pytest.approx(of_cache + 1.0 + 120.0)
    assert _trained(cached)["time_to_deploy_s"] == 130.0, "the price changes, the time does not"
    in_infer = 2.0 * feature_usd_per_hour("gpu") / 3600.0
    assert _predicting(cached.iloc[[0]])["cost_infer_usd"] == pytest.approx(in_infer + 3.0)

    other_machine = cached.assign(usd_per_hour=360.0)
    assert _trained(other_machine)["cost_to_deploy_usd"] == pytest.approx(of_cache + 12.1)


@pytest.fixture(scope="module")
def hosted(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield tuned_run(tmp_path_factory.mktemp("tuned"), monkeypatch)


@pytest.fixture(scope="module")
def context(hosted) -> TabArenaV0pt2Context:
    return TabArenaV0pt2Context(RELEASE, n_configs=PLANNED)


def test_a_method_gets_its_default_its_tuned_and_its_ensembled_entry_per_split(hosted, context):
    source = RecordSource(hosted.store(), "ToyTuned")
    attempts = source.attempts().set_index(["dataset", "config"])
    tuner = Tuner(source, context.specs(), planned=PLANNED)
    entries = tuner.entries(k=PLANNED)

    assert list(entries.columns) == list(COLUMNS) and len(entries) == 3 * len(TUNED_DATASETS)
    assert set(entries.method) == {"ToyTuned (default)", "ToyTuned (tuned@7)", "ToyTuned (tuned@7 + ensemble)"}
    assert (entries.fold == 0).all() and (entries.status == "ok").all() and entries.complete.all()
    for dataset in TUNED_DATASETS:
        default, tuned, mixed = (
            entries[(entries.dataset == dataset) & (entries.variant == variant)].iloc[0]
            for variant in ("default", "tuned", "tuned_ensemble")
        )
        first, best, records = attempts.loc[(dataset, 0)], attempts.loc[(dataset, 3)], attempts.loc[dataset]
        assert (default.metric_error, default.metric_error_val) == (first.test_error, first.val_error)
        assert (default.config, default.n_tried, default.n_failed, default.n_other_group) == (0, 1, 0, 0)
        assert default.time_to_deploy_s == pytest.approx(first.fit_charged_s)
        assert default.time_infer_s == pytest.approx(first.predict_s)
        assert default.time_end_to_end_s == pytest.approx(first.charged_s)
        assert default.charged_s == first.charged_s

        assert tuned.config == 3, "the config that reads every column validates best"
        assert (tuned.metric_error, tuned.metric_error_val) == (best.test_error, best.val_error)
        assert (tuned.n_tried, tuned.n_failed, tuned.n_missing, tuned.exit_causes) == (PLANNED, 1, 0, "exception")
        assert tuned.n_other_group == 1, "the config that validated a part of the rows is not compared"
        assert tuned.charged_s == pytest.approx(records.charged_s.sum()), "the failed config stays in with its time"
        features = first.time_features_fit_s
        trained = (records.fit_charged_s - records.time_features_fit_s.fillna(0.0)).sum()
        assert tuned.time_to_deploy_s == pytest.approx(features + trained), "the features count once"
        assert tuned.time_infer_s == pytest.approx(best.predict_s)
        assert tuned.time_final_fit_s == best.time_final_fit_s, "the final fit of the chosen config"

        assert mixed.metric_error_val <= tuned.metric_error_val + 1e-9
        assert 1 <= mixed.n_members <= 5
        ensembling = mixed.time_post_s - tuned.time_post_s
        assert ensembling > 0, "the seconds that chose the ensemble and fitted its post-processing"
        assert mixed.time_to_deploy_s == pytest.approx(tuned.time_to_deploy_s + ensembling)
        assert mixed.time_end_to_end_s == pytest.approx(mixed.time_to_deploy_s + mixed.time_infer_s)
        assert mixed.charged_s == tuned.charged_s, "the budget is what the runs were charged"
        assert 0 < mixed.time_infer_s <= records.predict_s.sum()
    binary = entries[(entries.dataset == "toy_binary") & (entries.variant == "tuned_ensemble")].iloc[0]
    assert binary.n_members >= 2

    two = tuner.entries(k=2)
    assert set(two[two.variant == "tuned"].config) == {0}, "column a says more than column b"
    assert set(two.n_tried[two.variant != "default"]) == {2} and (two.n_failed == 0).all()
    assert _repeatable(tune(source, context.specs(), planned=PLANNED, k=2)).equals(_repeatable(two))


def test_a_time_budget_decides_how_many_configs_a_view_tries(hosted, context):
    tuner = Tuner(RecordSource(hosted.store(), "ToyTuned"), context.specs(), planned=PLANNED)
    by_count = tuner.entries(k=PLANNED)

    wide = tuner.entries(budget_s=dict.fromkeys(TUNED_DATASETS, 1e9))
    assert set(wide.method) == {"ToyTuned (default)", "ToyTuned (tuned@T)", "ToyTuned (tuned@T + ensemble)"}
    assert wide.drop(columns=["method", "view"]).equals(by_count.drop(columns=["method", "view"]))

    none = tuner.entries(budget_s=dict.fromkeys(TUNED_DATASETS, 1e-9))
    default, tuned = none[none.variant == "default"], none[none.variant == "tuned"]
    assert (tuned.n_tried == 1).all() and (tuned.config == 0).all()
    assert tuned.metric_error.tolist() == default.metric_error.tolist()
    mixed = none[none.variant == "tuned_ensemble"]
    assert mixed.metric_error.tolist() == default.metric_error.tolist(), "an ensemble of the default is the default"

    charged = RecordSource(hosted.store(), "ToyTuned", dataset="toy_reg").attempts().charged_s
    three = tuner.entries(budget_s=dict.fromkeys(TUNED_DATASETS, 1e9) | {"toy_reg": float(charged[:3].sum())})
    reg = three[(three.dataset == "toy_reg") & (three.variant == "tuned")].iloc[0]
    assert (reg.n_tried, reg.n_failed, reg.config) == (3, 1, 0), "the failed config used a part of the budget"


def test_a_method_with_one_config_has_its_default_entry_only(hosted, context):
    source = RecordSource(hosted.store(), "ToyTuned", dataset="toy_multi")
    entries = Tuner(source, context.specs(), planned=1).entries(k=1)
    assert entries.method.tolist() == ["ToyTuned (default)"] and entries.status.tolist() == ["ok"]


def test_a_split_without_a_finished_config_is_failed_and_one_without_a_record_is_missing(hosted, context):
    only_failed = RecordSource(hosted.store(), "ToyTuned", dataset="toy_reg", config=2)
    entries = Tuner(only_failed, context.specs(), planned=PLANNED).entries(k=PLANNED).set_index("variant")
    assert entries.status.to_dict() == {"default": "missing", "tuned": "failed", "tuned_ensemble": "failed"}
    assert not entries.complete.any() and entries.metric_error.isna().all()
    assert (entries.loc["tuned"].n_tried, entries.loc["tuned"].n_missing) == (1, PLANNED - 1)
    assert entries.loc["tuned"].exit_causes == "exception" and entries.loc["tuned"].config == -1


def test_a_view_with_a_config_that_has_no_record_is_not_complete(tmp_path, monkeypatch):
    hosted = tuned_run(tmp_path, monkeypatch, leave_out=(1,))
    context = TabArenaV0pt2Context(RELEASE, n_configs=PLANNED)
    tuner = Tuner(RecordSource(hosted.store(), "ToyTuned", dataset="toy_binary"), context.specs(), planned=PLANNED)

    by_count = tuner.entries(k=PLANNED).set_index("variant")
    assert by_count.complete.to_dict() == {"default": True, "tuned": False, "tuned_ensemble": False}
    assert (by_count.loc["tuned"].n_missing, by_count.loc["tuned"].n_tried, by_count.loc["tuned"].config) == (1, 6, 3)
    by_time = tuner.entries(budget_s={"toy_binary": 1e9}).set_index("variant")
    assert (by_time.loc["tuned"].n_tried, by_time.loc["tuned"].config, by_time.loc["tuned"].complete) == (1, 0, False)


def test_the_context_gives_the_five_entries_of_a_method(hosted, context):
    entries = context.entries(hosted.store(), "ToyTuned")

    names = [entry_name("ToyTuned", "default")]
    names += [entry_name("ToyTuned", variant, view) for view in ("7", "T") for variant in ("tuned", "tuned_ensemble")]
    assert sorted(entries.method.unique()) == sorted(names) and len(entries) == 5 * len(TUNED_DATASETS)
    assert context.configs_of("ToyTuned") == PLANNED
    by_time = entries[entries.view == "T"]
    assert (by_time.n_tried == PLANNED).all(), "the budget of a system covers every toy config"
    assert not np.isnan(entries.metric_error).any()
    one = context.entries(hosted.store(), "ToyTuned", datasets=["toy_f1"])
    assert set(one.dataset) == {"toy_f1"} and len(one) == 5
    threaded = context.entries(hosted.store(), "ToyTuned", workers=4)
    pd.testing.assert_frame_equal(_repeatable(threaded), _repeatable(entries))


def test_an_entry_names_its_kind_and_the_elements_that_are_not_the_default_ones(hosted, context, monkeypatch):
    source, entry = RecordSource(hosted.store(), "ToyTuned"), method_entry("ToyTuned")
    assert (entry.kind, entry.leaderboard_kind, entry.default_pipeline) == ("system", "system", SYSTEM_PIPELINE)

    how = {"kind": entry.leaderboard_kind, "default": entry.default_pipeline}
    entries = Tuner(source, context.specs(), planned=PLANNED, **how).entries(k=PLANNED)
    assert set(entries.kind) == {"system"}
    assert set(entries.tags) == {"calibration: temperature"}, "the toy calibrates, which no system does by default"
    assert set(source.attempts(SYSTEM_PIPELINE).tags) == {("calibration: temperature",)}, "the failed config too"

    as_model = Tuner(source, context.specs(), planned=PLANNED).entries(k=PLANNED)
    assert set(as_model.kind) == {"model"}
    tags = split_tags(as_model.tags.iloc[0])
    assert {"decision: none", "features.types: none"} <= set(tags) and tags == sorted(tags)
    of_context = context.entries(hosted.store(), "ToyTuned")
    assert set(of_context.kind) == {"system"} and set(of_context.tags) == {"calibration: temperature"}

    record_of = source._record

    def without_gap(row):
        record = record_of(row)
        method = record.method.model_copy(update={"size_rules_fired": [GAP_DROPPED]})
        return record.model_copy(update={"method": method})

    monkeypatch.setattr(source, "_record", without_gap)
    assert set(source.attempts(SYSTEM_PIPELINE).tags) == {("calibration: temperature", "gap dropped")}, (
        "folds that were cut without the gap of the task are named on the leaderboard"
    )

    def bounded(row):
        record = record_of(row)
        method = record.method.model_copy(update={"size_rules_fired": [SAMPLE_BOUND, GAP_DROPPED]})
        return record.model_copy(update={"method": method})

    monkeypatch.setattr(source, "_record", bounded)
    assert set(source.attempts(SYSTEM_PIPELINE).tags) == {
        ("calibration: temperature", "gap dropped", "sample bound")
    }, "a fit on fewer rows than the container drew is named on the leaderboard"


def test_a_model_is_tagged_with_what_differs_from_the_config_of_the_arena():
    usual = arena_pipeline(TabArenaV0pt2Alpha)

    def tags(**elements) -> tuple[str, ...]:
        return departures(usual.replace(**elements).refs(), usual)

    ran = DEFAULT_PIPELINE.replace(
        features=TabArenaV0pt2Alpha.features,
        sampler=TabArenaV0pt2Alpha.sampler,
        validation=DefaultValidation(folds=5),
        calibration=None,
        decision=TabArenaV0pt2Alpha.post_hoc["decision"],
    )
    assert departures(ran.refs(), usual) == (), "five folds and the threshold on read are the arena's own"
    (folds,) = tags(validation=DefaultValidation(folds=8))
    assert folds.startswith("validation: ") and "folds" in folds
    assert tags(calibration=Temperature()) == ("calibration: temperature",)
    assert tags(decision=None) == ("decision: none",)
    (without,) = tags(validation=NoValidation())
    assert without.startswith("validation: ")


def test_a_config_system_has_one_entry_the_ensemble_of_its_first_configs_as_a_system(hosted, context):
    portfolio = MethodEntry(name="Portfolio", cls=object, configs=({}, {}), config_system=True)
    assert (portfolio.kind, portfolio.leaderboard_kind, portfolio.default_pipeline) == (
        "model",
        "system",
        DEFAULT_PIPELINE,
    )
    assert MethodEntry(name="Model", cls=object).leaderboard_kind == "model"

    five, registered = context.entries(hosted.store(), "ToyTuned"), method_entry("ToyTuned")
    register_method(dataclasses.replace(registered, config_system=True), replace=True)
    try:
        one = context.entries(hosted.store(), "ToyTuned")
        assert context.configs_of("ToyTuned") == PLANNED, "it runs the configs of a model"
    finally:
        register_method(registered, replace=True)

    assert set(one.method) == {entry_name("ToyTuned", "tuned_ensemble", "7")} and len(one) == len(TUNED_DATASETS)
    assert set(one.kind) == {"system"}
    by_count = five[(five.variant == "tuned_ensemble") & (five.view == "7")]
    pd.testing.assert_frame_equal(_repeatable(one), _repeatable(by_count))
