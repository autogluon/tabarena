"""The config of a TabArena-v0.2 run: the board's rules, the alpha run, and a run with other choices."""

from __future__ import annotations

import pytest

from tabarena.contexts.tabarena_v0pt2 import (
    POLICY,
    Hardware,
    TabArenaV0pt2Alpha,
    TabArenaV0pt2AlphaFull,
    TabArenaV0pt2Config,
    TabArenaV0pt2Context,
)
from tabarena.pipeline import DEFAULT_FEATURES, NoValidation
from tabarena.run import BudgetPolicy
from tests.tabarena.store.helpers import RELEASE, register_toys, release


def test_a_machine_with_a_gpu_names_its_card_and_asks_for_it():
    with pytest.raises(ValueError, match="names its accelerator"):
        Hardware(cpus=16, memory_gb=64, gpus=1)
    board, alpha = TabArenaV0pt2Config.hardware, TabArenaV0pt2Alpha.hardware
    assert board[("gpu", "large")].launch_flags() == "--cpus 16 --memory-gb 128 --gpus 1 --accelerator RTXPRO6000"
    assert board[("cpu", "default")].launch_flags() == "--cpus 16 --memory-gb 64"
    assert alpha[("cpu", "default")].launch_flags() == "--instance-type t2d-standard-16"


def test_the_board_config_holds_the_arenas_rules():
    assert TabArenaV0pt2Config.policy() == POLICY
    assert BudgetPolicy(a=5.0, b=0.5, large_above_cells=4_000_000, features=DEFAULT_FEATURES) == POLICY
    context = TabArenaV0pt2Context()
    assert (context.release, context.policy, context.n_configs) == (TabArenaV0pt2Config.release, POLICY, 25)
    assert context.certify_tiers == ("fast",)


def test_the_alpha_config_fits_once_on_all_rows_under_beyondarenas_limits():
    for config in (TabArenaV0pt2Alpha, TabArenaV0pt2AlphaFull):
        policy = config.policy()
        assert policy.fit_min_s == policy.fit_max_s == policy.predict == 4 * 3600
        assert policy.features == POLICY.features
        assert isinstance(config.pipeline["validation"], NoValidation)
        assert set(config.roster.values()) == {1}
        assert config.evaluation.reference[0] == "XGBoost (default)"
        assert set(config.hardware) == set(TabArenaV0pt2Config.hardware)
    assert (TabArenaV0pt2Alpha.subset, TabArenaV0pt2AlphaFull.subset) == ("pilot", "full")
    assert (TabArenaV0pt2Alpha.name, TabArenaV0pt2AlphaFull.name) == ("first-trial", "first-run")


def test_a_context_that_names_another_config_is_the_arena_under_it(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)

    class Shorter(TabArenaV0pt2Alpha):
        name = "shorter"
        release = RELEASE
        roster = {"ToySystem": 1}
        fit_min_s = fit_max_s = 600.0
        predict_s = 300.0
        system_multiple = 1.0

    class ShorterArena(TabArenaV0pt2Context):
        config = Shorter

    arena = ShorterArena()
    assert (arena.release, arena.policy, arena.certify_tiers) == (RELEASE, Shorter.policy(), ("fast",))
    assert isinstance(arena.of_study("smoke"), ShorterArena)
    context = Shorter.context(certificates=tmp_path / "certificates")
    assert (context.release, context.n_configs) == (RELEASE, {"ToySystem": 1})
