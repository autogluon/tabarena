"""The settings of a TabArena-v0.2 run: what they refuse, what they plan, and the launches they print."""

from __future__ import annotations

import dataclasses

import pytest

from tabarena.contexts.tabarena_v0pt2 import (
    ALPHA,
    BEYONDARENA_POLICY,
    FIRST_RUN,
    FIRST_TRIAL,
    HARDWARE,
    POLICY,
    RUNS,
    TRIAL_HARDWARE,
    Hardware,
    RunSettings,
    TabArenaV0pt2Alpha,
    TabArenaV0pt2Config,
    TabArenaV0pt2Context,
)
from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.method import MethodEntry, register_method
from tabarena.pipeline import DEFAULT_FEATURES, NoValidation
from tabarena.run import BudgetPolicy
from tests.tabarena.run.helpers import ToySystem
from tests.tabarena.store.helpers import RELEASE, register_toys, release


def test_the_first_trial_and_run_are_studies_under_beyondarenas_limit_without_validation():
    assert RUNS["first-trial"] is FIRST_TRIAL and RUNS["first-run"] is FIRST_RUN
    assert (FIRST_TRIAL.subset, FIRST_RUN.subset) == ("pilot", "full")
    for run in (FIRST_TRIAL, FIRST_RUN):
        assert run.study == run.name
        assert run.policy.fit_min_s == run.policy.fit_max_s == 4 * 3600
        assert run.pipeline["validation"].__class__.__name__ == "NoValidation"
        assert set(run.roster.values()) == {1}
        assert run.evaluation.reference[0] == "XGBoost (default)"
        assert set(run.hardware) == set(HARDWARE)
    assert BEYONDARENA_POLICY.features == POLICY.features


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"roster": {}}, "at least one method"),
        ({"roster": {"LightGBM": 0}}, "at least its default"),
        ({"seed_replicates": (1,)}, "seed replicate 0"),
        ({"hardware": {("cpu", "default"): Hardware(cpus=16, memory_gb=64)}}, "lacks"),
    ],
)
def test_a_run_refuses_what_would_make_it_no_run_of_the_board(changes, match):
    with pytest.raises(ValueError, match=match):
        FIRST_RUN.replace(**changes)


def test_a_machine_with_a_gpu_names_its_card_and_asks_for_it():
    with pytest.raises(ValueError, match="names its accelerator"):
        Hardware(cpus=16, memory_gb=64, gpus=1)
    assert HARDWARE[("gpu", "large")].launch_flags() == "--cpus 16 --memory-gb 128 --gpus 1 --accelerator RTXPRO6000"
    assert HARDWARE[("cpu", "default")].launch_flags() == "--cpus 16 --memory-gb 64"
    assert TRIAL_HARDWARE[("cpu", "default")].launch_flags() == "--instance-type t2d-standard-16"


def test_a_run_that_changes_the_budget_or_the_pipeline_plans_as_a_study_named_after_it(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)
    board = RunSettings(name="toy", release=RELEASE, roster={"ToySystem": 1})
    assert board.study == ""
    certificates = tmp_path / "certificates"
    assert {
        item.study_name for item in board.plan(board.context(certificates=certificates), uncertified="t").items
    } == {""}

    for run in (
        board.replace(name="toy-budget", policy=BudgetPolicy(a=1.0, b=0.5)),
        board.replace(name="toy-pipeline", pipeline={"calibration": None}),
    ):
        batch = run.plan(run.context(certificates=certificates), uncertified="a test")
        assert {item.study_name for item in batch.items} == {run.name}


def test_a_run_plans_its_roster_with_its_config_counts_and_prints_one_launch_per_group(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)
    register_method(MethodEntry("Generated", ToySystem, lambda position: {"folds": 3 + position}), replace=True)
    run = RunSettings(name="toy", release=RELEASE, roster={"ToySystem": 2, "Generated": 3})

    batch = run.plan(run.context(certificates=tmp_path / "certificates"), uncertified="a test")

    counts = {method: {item.config for item in batch.items if item.method == method} for method in run.roster}
    assert counts == {"ToySystem": {0, 1}, "Generated": {0, 1, 2}}
    assert len(batch.items) == 3 * 3 * (2 + 3), "three tasks, three splits each"
    lines = run.launch_commands(batch, "gs://bucket/run", "/mirror")
    assert len(lines) == 2
    assert all("--cpus 16 --memory-gb 64" in line and "--require-features" in line for line in lines)
    assert lines[0].endswith("# 27 items") and "--method Generated" in lines[0]


ALPHA_ROSTER = [
    "Causilo-1.5",
    "Kumo-Tabular",
    "Kumo-Tabular-Medium",
    "TabPFN-3.5",
    "Seldon",
    "LimiX-2-1016",
    "Causilo",
    "Kumo-Tabular-Small",
    "TabPFN-3.5-Fast",
    "Seldon-Mini",
    "LightPFN-2",
    "RealMLP",
    "XGBoost",
    "Linear",
]


def test_the_alpha_config_states_the_run_the_first_trial_was_planned_as():
    """The values the first trial was defined with in code, before the config held them."""
    before = RunSettings(
        name="first-trial",
        release="TabArena-v0.2-dev-hub@2026.12.0-rc8",
        roster=dict.fromkeys(ALPHA_ROSTER, 1),
        subset="pilot",
        policy=BudgetPolicy(
            a=0.0,
            b=1.0,
            fit_min_s=4 * 3600,
            fit_max_s=4 * 3600,
            system_multiple=2.0,
            large_above_cells=4_000_000,
            features=DEFAULT_FEATURES,
        ),
        pipeline={"validation": NoValidation(), "calibration": None, "decision": None},
        hardware={
            ("cpu", "default"): Hardware(cpus=16, memory_gb=64, instance_type="t2d-standard-16"),
            ("cpu", "large"): Hardware(cpus=32, memory_gb=128, instance_type="t2d-standard-32"),
            ("gpu", "default"): Hardware(cpus=16, memory_gb=64, gpus=1, accelerator="RTXPRO6000"),
            ("gpu", "large"): Hardware(cpus=16, memory_gb=128, gpus=1, accelerator="RTXPRO6000"),
        },
        certify_tiers=("fast", "large"),
        evaluation=EvaluationSettings(reference=("XGBoost (default)",)),
    )
    assert FIRST_TRIAL is ALPHA and ALPHA.study == "first-trial"
    # the prediction had the fit's limit of 4 hours; the config states the 4 hours themselves
    assert ALPHA.policy == dataclasses.replace(before.policy, predict=4 * 3600.0)
    assert ALPHA.replace(policy=before.policy) == before
    assert before.replace(name="first-run", subset="full", policy=ALPHA.policy) == FIRST_RUN


def test_the_board_config_holds_the_arenas_rules():
    assert TabArenaV0pt2Config.policy() == POLICY
    assert BudgetPolicy(a=5.0, b=0.5, large_above_cells=4_000_000, features=DEFAULT_FEATURES) == POLICY
    assert dict(TabArenaV0pt2Config.hardware) == HARDWARE
    context = TabArenaV0pt2Context()
    assert (context.release, context.policy, context.n_configs) == (TabArenaV0pt2Config.release, POLICY, 25)
    assert context.certify_tiers == ("fast",)


def test_a_run_with_other_choices_is_a_subclass_and_plans_under_them(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)

    class Shorter(TabArenaV0pt2Alpha):
        name = "shorter"
        release = RELEASE
        subset = "full"
        roster = {"ToySystem": 1}
        fit_min_s = fit_max_s = 600.0
        predict_s = 300.0
        system_multiple = 1.0
        pipeline = {"calibration": None}

    run = Shorter.settings()
    batch = run.plan(Shorter.context(certificates=tmp_path / "certificates"), uncertified="a test")
    assert {(item.budget.fit_s, item.budget.predict_s) for item in batch.items} == {(600.0, 300.0)}
    assert {item.study_name for item in batch.items} == {"shorter"}
    assert all(item.study == {"calibration": None} for item in batch.items)
    assert run.hardware == TRIAL_HARDWARE, "what a subclass does not override is the alpha run's"

    class ShorterArena(TabArenaV0pt2Context):
        config = Shorter

    arena = ShorterArena()
    assert (arena.release, arena.policy, arena.certify_tiers) == (RELEASE, Shorter.policy(), ("fast", "large"))
    assert isinstance(arena.of_study("smoke"), ShorterArena)
