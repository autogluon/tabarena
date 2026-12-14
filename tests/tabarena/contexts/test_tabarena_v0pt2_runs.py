"""The settings of a TabArena-v0.2 run: what they refuse, what they plan, and the launches they print."""

from __future__ import annotations

import pytest

from tabarena.contexts.tabarena_v0pt2 import FIRST_RUN, HARDWARE, POLICY, RUNS, Hardware, RunSettings
from tabarena.method import MethodEntry, register_method
from tabarena.run import BudgetPolicy
from tests.tabarena.run.helpers import ToySystem
from tests.tabarena.store.helpers import RELEASE, register_toys, release


def test_the_first_run_is_a_run_of_the_board():
    assert RUNS["first-run"] is FIRST_RUN
    assert FIRST_RUN.policy == POLICY
    assert FIRST_RUN.subset == "full"
    assert FIRST_RUN.seed_replicates == (0,)
    assert set(FIRST_RUN.hardware) == set(HARDWARE)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"roster": {}}, "at least one method"),
        ({"roster": {"LightGBM": 0}}, "at least its default"),
        ({"policy": BudgetPolicy(a=1.0, b=0.5)}, "is a study"),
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
