"""The config of a TabArena-v0.2 run and its settings: the leaderboard's config, its parts, what a run plans."""

from __future__ import annotations

import dataclasses

import pytest

from tabarena.contexts.tabarena_v0pt2 import (
    AS_METHOD,
    LEADERBOARD,
    MACHINES,
    POLICY,
    RTX_PRO_6000,
    SAME_AS_FIT,
    VALIDATION,
    Hardware,
    Method,
    RunConfig,
    RunSettings,
    ScaledLimit,
    TabArenaV0pt2Alpha,
    TabArenaV0pt2Context,
    TimesFit,
    hours,
)
from tabarena.contexts.tabarena_v0pt2.arena import config
from tabarena.contexts.tabarena_v0pt2.arena.prices import PRICES
from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.contexts.tabarena_v0pt2.run_config import SeedPolicy
from tabarena.method import MethodEntry, register_method
from tabarena.pipeline import (
    DEFAULT_FEATURES,
    DEFAULT_PIPELINE,
    DefaultValidation,
    NoValidation,
    Refit,
    StratifiedSubsample,
    TfidfText,
)
from tabarena.run import BudgetPolicy
from tabarena.run.seeds import Seeds
from tests.tabarena.run.helpers import ToySystem
from tests.tabarena.store.helpers import RELEASE, register_toys, release

SHIPPED = [
    value
    for value in vars(config).values()
    if isinstance(value, type) and issubclass(value, RunConfig) and value.__module__ == config.__name__
]
FIVE = DefaultValidation(folds=5)
FIVE_FOLDS = {"XGBoost", "Linear", "RandomForest", "ExtraTrees", "RealMLP", "LightGBM", "CatBoost", "TabM", "TabPack"}


def test_a_machine_with_a_gpu_names_its_card_and_asks_for_its_whole_host():
    with pytest.raises(ValueError, match="names its accelerator"):
        Hardware(cpus=16, memory_gb=64, gpus=1)
    assert RTX_PRO_6000.launch_flags() == "--instance-type g4-standard-48 --gpus 1 --accelerator RTXPRO6000"
    machines = TabArenaV0pt2Alpha.hardware()
    assert machines[("cpu", "default")].launch_flags() == "--instance-type t2d-standard-16"
    assert machines[("gpu", "large")] == machines[("gpu", "default")] == RTX_PRO_6000


def test_the_leaderboards_config_states_the_arenas_limits_and_the_context_plans_it():
    assert TabArenaV0pt2Alpha.policy() == POLICY
    context = TabArenaV0pt2Context()
    assert (context.release, context.policy, context.certify_tiers) == (TabArenaV0pt2Alpha.release, POLICY, ("fast",))
    assert context.n_configs == TabArenaV0pt2Alpha.configs()
    assert context.configs_of("XGBoost") == 1


@pytest.mark.parametrize("run", SHIPPED, ids=lambda run: run.__name__)
def test_every_shipped_run_sets_every_required_field(run):
    assert run.missing() == []
    run.check()


def test_a_run_that_leaves_a_required_field_unset_names_it():
    class Unfinished(TabArenaV0pt2Alpha):
        rating = RunConfig.rating
        fit_limit = RunConfig.fit_limit

    assert Unfinished.missing() == ["fit_limit", "rating"]
    for use in (Unfinished.policy, Unfinished.context, Unfinished.configs, Unfinished.evaluation):
        with pytest.raises(TypeError, match="leaves required fields unset: fit_limit, rating"):
            use()

    class UnfinishedArena(TabArenaV0pt2Context):
        config = Unfinished

    with pytest.raises(TypeError, match="Unfinished leaves required fields unset"):
        UnfinishedArena()


def test_the_leaderboard_fits_under_beyondarenas_limits():
    beyondarena = BudgetPolicy(
        a=0.0,
        b=1.0,
        fit_min_s=4 * 3600,
        fit_max_s=4 * 3600,
        predict=4 * 3600.0,
        system_multiple=2.0,
        large_above_cells=4_000_000,
        features=DEFAULT_FEATURES,
    )
    assert TabArenaV0pt2Alpha.policy() == beyondarena
    assert TabArenaV0pt2Alpha.pipeline() == {"calibration": None, "decision": None}
    assert TabArenaV0pt2Alpha.evaluation().reference == ("XGBoost (default)",)
    assert (TabArenaV0pt2Alpha.name, TabArenaV0pt2Alpha.splits) == ("tabarena-v0pt2-alpha", "core")


def test_the_leaderboard_states_the_default_pipeline_of_a_model_and_cannot_change_it():
    assert {name: getattr(TabArenaV0pt2Alpha, name) for name in ("sampler", "features", "weighting")} == {
        name: getattr(DEFAULT_PIPELINE, name) for name in ("sampler", "features", "weighting")
    }
    assert TabArenaV0pt2Alpha.refit == DEFAULT_PIPELINE.final
    assert TabArenaV0pt2Alpha.features.names == ["types", "text", "datetime", "smiles", "spectrum", "group_context"]

    class OtherText(TabArenaV0pt2Alpha):
        features = DEFAULT_FEATURES.swap("text", TfidfText(n_components=16))

    with pytest.raises(ValueError, match="another features than the default pipeline"):
        OtherText.check()
    for name, element in (("sampler", StratifiedSubsample(max_rows=100)), ("refit", Refit())):
        with pytest.raises(ValueError, match=f"another {name} than the default pipeline"):
            type("Other", (TabArenaV0pt2Alpha,), {name: element}).check()
    with pytest.raises(ValueError, match="names elements of"):
        Method(configs=1, pipeline={"sampler": StratifiedSubsample(max_rows=100)})


def test_the_leaderboard_states_the_configs_and_validation_of_every_method():
    roster = TabArenaV0pt2Alpha.methods()
    assert TabArenaV0pt2Alpha.validation == DefaultValidation(folds=5)
    five = {name for name, method in roster.items() if method.validation == DefaultValidation(folds=5)}
    assert five == FIVE_FOLDS | {"EBM"}
    assert all(roster[name].validation is None for name in set(roster) - five)
    assert set(TabArenaV0pt2Alpha.configs().values()) == {1}, "the default config of every method"
    assert list(roster) == list(TabArenaV0pt2Alpha.ledger.roster()), "the chosen entrants of the ledger"
    assert "KNN" in roster
    assert TabArenaV0pt2Alpha.method_pipeline("XGBoost") == {
        "calibration": None,
        "decision": None,
        "validation": DefaultValidation(folds=5),
    }
    assert TabArenaV0pt2Alpha.method_pipeline("Not-In-The-Roster") == {"calibration": None, "decision": None}


def test_the_leaderboard_states_what_the_code_runs_with_and_cannot_change_it():
    alpha = TabArenaV0pt2Alpha
    assert (alpha.run_until_pass, alpha.per_model_pipeline, alpha.seeds.derive) == (True, True, Seeds.derive)
    assert alpha.prices["g4-standard-48"].usd_per_hour == PRICES["g4-standard-48"].usd_per_hour
    changes = {
        "run_until_pass": False,
        "per_model_pipeline": False,
        "seeds": SeedPolicy(derive=lambda *args: None),
        "prices": {**PRICES, "t2d-standard-16": dataclasses.replace(PRICES["t2d-standard-16"], usd_per_hour=0.1)},
    }
    for name, value in changes.items():
        other = type("Other", (alpha,), {name: value})
        with pytest.raises(ValueError, match=f"another {name} than the code runs with"):
            other.check()


def test_a_method_states_what_the_run_replaces():
    assert Method(configs=1).validation is VALIDATION
    assert Method(configs=1).resolved(DefaultValidation(folds=5)).overrides() == {
        "validation": DefaultValidation(folds=5)
    }
    with pytest.raises(ValueError, match="Resolve the config's validation"):
        Method(configs=1).overrides()
    assert Method(configs=1, validation=None).overrides() == {"validation": NoValidation()}
    assert Method(configs=2, validation=AS_METHOD).overrides() == {}
    with pytest.raises(ValueError, match="at least its default config"):
        Method(configs=0, validation=None)


def test_a_fixed_and_a_scaled_limit_compile_to_a_budget_policy():
    class Fixed(TabArenaV0pt2Alpha):
        fit_limit = hours(2)
        predict_limit = None
        system_fit_limit = TimesFit(3)

    policy = Fixed.policy()
    assert (policy.a, policy.b, policy.fit_min_s, policy.fit_max_s) == (0.0, 1.0, 7200.0, 7200.0)
    assert (policy.predict, policy.system_multiple, policy.setup_s) == (None, 3.0, 900.0)

    class Scaled(TabArenaV0pt2Alpha):
        fit_limit = ScaledLimit(seconds_per_sqrt_cell=5, at_least=hours(1), at_most=hours(10))
        predict_limit = SAME_AS_FIT

    scaled = Scaled.policy()
    assert (scaled.a, scaled.b, scaled.fit_min_s, scaled.fit_max_s, scaled.predict) == (5.0, 0.5, 3600, 36000, "fit")


def test_a_context_that_names_another_run_is_the_arena_under_it(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)

    class Shorter(TabArenaV0pt2Alpha):
        name = "shorter"
        release = RELEASE
        roster = {"ToySystem": Method(configs=2, validation=None)}
        fit_limit = hours(1)

    class ShorterArena(TabArenaV0pt2Context):
        config = Shorter

    arena = ShorterArena()
    assert (arena.release, arena.policy, arena.certify_tiers) == (RELEASE, Shorter.policy(), ("fast",))
    assert isinstance(arena.of_study("smoke"), ShorterArena)
    context = Shorter.context(certificates=tmp_path / "certificates")
    assert (context.release, context.n_configs) == (RELEASE, {"ToySystem": 2})
    assert Shorter.policy().fit_max_s == 3600.0


# ------------------------------------------------------------------------------------------- the run settings
@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"roster": {}}, "at least one method"),
        ({"roster": {"LightGBM": 1}}, "names a Method"),
        ({"seed_replicates": (1,)}, "seed replicate 0"),
        ({"hardware": {("cpu", "default"): Hardware(cpus=16, memory_gb=64)}}, "lacks"),
    ],
)
def test_run_settings_refuse_what_would_make_them_no_run(changes, match):
    with pytest.raises((ValueError, TypeError), match=match):
        LEADERBOARD.replace(**changes)


def test_the_settings_of_the_leaderboard_are_its_config_and_plan_no_study():
    run = TabArenaV0pt2Alpha
    assert (LEADERBOARD.name, LEADERBOARD.splits, LEADERBOARD.study) == ("tabarena-v0pt2-alpha", "core", "")
    assert (LEADERBOARD.policy, LEADERBOARD.hardware, LEADERBOARD.configs()) == (
        run.policy(),
        run.hardware(),
        run.configs(),
    )
    assert LEADERBOARD.evaluation == EvaluationSettings(reference=("XGBoost (default)",))
    assert LEADERBOARD.overrides("XGBoost") == run.method_pipeline("XGBoost")
    assert LEADERBOARD.overrides("TabPFN-3.5")["validation"] == NoValidation()
    assert LEADERBOARD.hardware == MACHINES
    assert LEADERBOARD.replace(splits="full").study == "", "every split of the same config is still the leaderboard"
    assert "features" in run.roster["Causilo-1.5"].pipeline, "chosen with another text encoder, so"
    assert "features" not in LEADERBOARD.roster["Causilo-1.5"].pipeline, "it is planned with its run, not here"


def test_a_run_that_departs_from_the_leaderboard_plans_as_a_study_named_after_it(tmp_path, monkeypatch):
    from tabarena.pipeline import Holdout

    register_toys()
    release(tmp_path, monkeypatch)
    same = RunSettings(name="toy", release=RELEASE, roster={"ToySystem": Method(configs=1, validation=AS_METHOD)})
    assert same.study == "", "a method the leaderboard does not name runs with the elements of every method"
    certificates = tmp_path / "certificates"
    batch = same.plan(same.context(certificates=certificates), uncertified="a test")
    assert {item.study_name for item in batch.items} == {""}
    assert all(item.study == {"calibration": None, "decision": None} for item in batch.items)

    for run in (
        same.replace(name="toy-budget", policy=BudgetPolicy(a=1.0, b=0.5)),
        same.replace(name="toy-pipeline", pipeline={"validation": Holdout(fraction=0.25)}),
        same.replace(name="toy-validation", roster={"ToySystem": Method(configs=1, validation=None)}),
        same.replace(name="toy-seeds", seed_replicates=(0, 1)),
    ):
        assert run.study == run.name
        batch = run.plan(run.context(certificates=certificates), uncertified="a test")
        assert {item.study_name for item in batch.items} == {run.name}


def test_a_run_plans_each_method_with_its_own_validation_under_one_study(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)
    register_method(MethodEntry("Generated", ToySystem, lambda position: {"folds": 3 + position}), replace=True)
    roster = {"ToySystem": Method(configs=2, validation=None), "Generated": Method(configs=3, validation=FIVE)}
    run = RunSettings(name="toy", release=RELEASE, roster=roster, pipeline={"calibration": None})

    batch = run.plan(run.context(certificates=tmp_path / "certificates"), uncertified="a test")

    counts = {method: {item.config for item in batch.items if item.method == method} for method in run.roster}
    assert counts == {"ToySystem": {0, 1}, "Generated": {0, 1, 2}}
    assert len(batch.items) == 3 * 3 * (2 + 3), "three tasks, three splits each"
    assert {item.study_name for item in batch.items} == {"toy"}
    studies = {item.method: item.study for item in batch.items}
    assert {method: study["calibration"] for method, study in studies.items()} == {"ToySystem": None, "Generated": None}
    assert studies["ToySystem"]["validation"]["id"] == "no_validation"
    assert (studies["Generated"]["validation"]["id"], studies["Generated"]["validation"]["params"]["folds"]) == (
        "default_validation",
        5,
    )
    assert set(batch.uncertified) == {"ToySystem", "Generated"}
    lines = run.launch_commands(batch, "gs://bucket/run", "/mirror")
    assert len(lines) == 2
    assert all("--instance-type t2d-standard-16" in line and "--require-features" in line for line in lines)
    assert lines[0].endswith("# 27 items") and "--method Generated" in lines[0]


def test_a_model_without_validation_holds_out_rows_where_a_decision_threshold_can_change_the_error(
    tmp_path, monkeypatch
):
    from tabarena.pipeline import Holdout

    register_toys()
    release(tmp_path, monkeypatch, label_metric=True)
    roster = {
        "Linear": Method(configs=1, validation=None),
        "KNN": Method(configs=1, validation=None, decision_validation=None),
        "ToySystem": Method(configs=1, validation=None),
    }
    run = RunSettings(name="toy", release=RELEASE, roster=roster)
    assert run.decision_validation("Linear") == TabArenaV0pt2Alpha.decision_validation == Holdout(fraction=0.2)
    assert run.decision_validation("KNN") is None

    batch = run.plan(run.context(certificates=tmp_path / "certificates"), uncertified="a test")
    validation = {(item.method, item.task.name): item.study["validation"]["id"] for item in batch.items}
    assert validation.pop(("Linear", "toy_f1")) == "holdout", "a binary task whose metric takes labels"
    assert set(validation.values()) == {"no_validation"}, "other tasks, a model that states none, and a system"
    assert {item.study_name for item in batch.items} == {"toy"}


def test_the_leaderboard_reads_results_with_a_threshold_and_four_lines_with_a_temperature_too():
    from tabarena.pipeline import Temperature, Threshold

    register_toys()
    run = TabArenaV0pt2Alpha
    assert (run.calibration, run.decision) == (None, None), "candidates run without them"
    both = {"calibration": Temperature(), "decision": Threshold()}
    for method in ("RandomForest", "ExtraTrees", "Linear", "RealMLP"):
        assert run.post_hoc_of(method) == both
    for method in ("XGBoost", "CatBoost", "TabPFN-3.5", "KNN"):
        assert run.post_hoc_of(method) == {"decision": Threshold()}
    assert run.post_hoc_of("ToySystem") == {}, "a system does its own post-processing"
    assert run.post_hoc_of("RealMLP", "RealMLP@2026-12-21") == {}, "an entrant that fitted both in its run"
