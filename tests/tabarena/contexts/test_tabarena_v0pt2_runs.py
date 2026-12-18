"""The config of a TabArena-v0.2 run and its settings: the board's limits, the shipped runs, what a run plans."""

from __future__ import annotations

import pytest

from tabarena.contexts.tabarena_v0pt2 import (
    AS_METHOD,
    FIRST_RUN,
    FIRST_RUN_ALL_SPLITS,
    FIRST_TRIAL,
    MACHINES,
    POLICY,
    RTX_PRO_6000,
    Board,
    FirstRun,
    FirstRunAllSplits,
    FirstTrial,
    Hardware,
    Method,
    RunConfig,
    RunSettings,
    TabArenaV0pt2Context,
    TimesFit,
    config,
    hours,
)
from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.method import MethodEntry, register_method
from tabarena.pipeline import DEFAULT_FEATURES, DefaultValidation, NoValidation
from tabarena.run import BudgetPolicy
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
    assert RTX_PRO_6000.launch_flags() == "--cpus 48 --memory-gb 180 --gpus 1 --accelerator RTXPRO6000"
    machines = FirstRun.hardware()
    assert machines[("cpu", "default")].launch_flags() == "--instance-type t2d-standard-16"
    assert machines[("gpu", "large")] == machines[("gpu", "default")] == RTX_PRO_6000


def test_the_board_states_the_arenas_limits_and_the_context_plans_the_current_run():
    assert Board.policy() == POLICY
    assert BudgetPolicy(a=5.0, b=0.5, large_above_cells=4_000_000, features=DEFAULT_FEATURES) == POLICY
    context = TabArenaV0pt2Context()
    assert (context.release, context.policy, context.certify_tiers) == (FirstRun.release, POLICY, ("fast",))
    assert context.n_configs == FirstRun.configs()
    assert context.configs_of("XGBoost") == 20


@pytest.mark.parametrize("run", SHIPPED, ids=lambda run: run.__name__)
def test_every_shipped_run_sets_every_required_field(run):
    assert run.missing() == []
    run.check()


def test_a_run_that_leaves_a_required_field_unset_names_it():
    class Unfinished(FirstRun):
        reference = RunConfig.reference
        fit_limit = RunConfig.fit_limit

    assert Unfinished.missing() == ["fit_limit", "reference"]
    for use in (Unfinished.policy, Unfinished.context, Unfinished.configs, Unfinished.evaluation):
        with pytest.raises(TypeError, match="leaves required fields unset: fit_limit, reference"):
            use()

    class UnfinishedArena(TabArenaV0pt2Context):
        config = Unfinished

    with pytest.raises(TypeError, match="Unfinished leaves required fields unset"):
        UnfinishedArena()


def test_the_first_trial_and_run_fit_under_beyondarenas_limits():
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
    for run in (FirstTrial, FirstRun, FirstRunAllSplits):
        assert run.policy() == beyondarena
        assert run.pipeline() == {"calibration": None, "decision": None}
        assert run.evaluation().reference == ("XGBoost (default)",)
    assert [(run.name, run.subset) for run in (FirstTrial, FirstRun, FirstRunAllSplits)] == [
        ("first-trial", "lite"),
        ("first-run", "lite"),
        ("first-run", "full"),
    ]
    assert {method.overrides()["validation"] for method in FirstTrial.roster.values()} == {NoValidation()}
    assert len(FirstTrial.roster) == 14
    assert set(FirstTrial.configs().values()) == {1}


def test_the_first_run_states_the_configs_and_validation_of_every_method():
    five = {name for name, method in FirstRun.roster.items() if method.validation == DefaultValidation(folds=5)}
    assert five == FIVE_FOLDS | {"EBM"}
    assert all(FirstRun.roster[name].validation is None for name in set(FirstRun.roster) - five)
    tuned = {name: count for name, count in FirstRun.configs().items() if count > 1}
    assert tuned == dict.fromkeys(["XGBoost", "Linear", "RandomForest", "ExtraTrees"], 20)
    assert "KNN" in FirstRun.roster


def test_a_method_states_what_the_run_replaces():
    assert Method(configs=1, validation=None).overrides() == {"validation": NoValidation()}
    assert Method(configs=2, validation=AS_METHOD).overrides() == {}
    with pytest.raises(ValueError, match="at least its default config"):
        Method(configs=0, validation=None)


def test_a_fixed_and_a_scaled_limit_compile_to_a_budget_policy():
    class Fixed(Board):
        fit_limit = hours(2)
        predict_limit = None
        system_fit_limit = TimesFit(3)

    policy = Fixed.policy()
    assert (policy.a, policy.b, policy.fit_min_s, policy.fit_max_s) == (0.0, 1.0, 7200.0, 7200.0)
    assert (policy.predict, policy.system_multiple, policy.setup_s) == (None, 3.0, 900.0)
    assert (POLICY.a, POLICY.b, POLICY.fit_min_s, POLICY.fit_max_s, POLICY.predict) == (5.0, 0.5, 3600, 36000, "fit")


def test_a_context_that_names_another_run_is_the_arena_under_it(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)

    class Shorter(FirstTrial):
        name = "shorter"
        release = RELEASE
        roster = {"ToySystem": Method(configs=2, validation=None)}
        fit_limit = hours(1)

    class ShorterArena(TabArenaV0pt2Context):
        config = Shorter

    arena = ShorterArena()
    assert (arena.release, arena.policy, arena.certify_tiers) == (RELEASE, POLICY, ("fast",))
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
def test_run_settings_refuse_what_would_make_them_no_run_of_the_board(changes, match):
    with pytest.raises((ValueError, TypeError), match=match):
        FIRST_RUN.replace(**changes)


def test_the_settings_of_the_shipped_runs_are_their_configs():
    assert (FIRST_TRIAL.name, FIRST_RUN.name, FIRST_RUN_ALL_SPLITS.name) == ("first-trial", "first-run", "first-run")
    assert (FIRST_RUN.subset, FIRST_RUN_ALL_SPLITS.subset) == ("lite", "full")
    for run, settings in ((FirstTrial, FIRST_TRIAL), (FirstRun, FIRST_RUN)):
        assert settings.study == run.name
        assert (settings.policy, settings.hardware, settings.configs()) == (run.policy(), run.hardware(), run.configs())
        assert settings.evaluation == EvaluationSettings(reference=("XGBoost (default)",))
    assert FIRST_RUN.overrides("XGBoost") == {
        "calibration": None,
        "decision": None,
        "validation": DefaultValidation(folds=5),
    }
    assert FIRST_RUN.overrides("TabPFN-3.5")["validation"] == NoValidation()
    assert FIRST_RUN.hardware == MACHINES


def test_a_run_that_changes_the_limits_or_the_pipeline_plans_as_a_study_named_after_it(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)
    board = RunSettings(name="toy", release=RELEASE, roster={"ToySystem": Method(configs=1, validation=AS_METHOD)})
    assert board.study == ""
    certificates = tmp_path / "certificates"
    batch = board.plan(board.context(certificates=certificates), uncertified="a test")
    assert {(item.study_name, item.study) for item in batch.items} == {("", None)}

    for run in (
        board.replace(name="toy-budget", policy=BudgetPolicy(a=1.0, b=0.5)),
        board.replace(name="toy-pipeline", pipeline={"calibration": None}),
        board.replace(name="toy-validation", roster={"ToySystem": Method(configs=1, validation=None)}),
    ):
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
