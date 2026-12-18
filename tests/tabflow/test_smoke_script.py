"""The smoke script's check that every planned item finished, over a run and its reruns."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

from tabarena.contexts.tabarena_v0pt2 import FEATURE_CACHE
from tabarena.run import RunEnv, WorkBatch, record_failure, run_item
from tests.tabarena.run.helpers import register_toy, toy_item, toy_task

SCRIPT = Path(__file__).parents[2] / "scripts" / "run_v0pt2_smoke.py"


def _script():
    spec = importlib.util.spec_from_file_location("run_v0pt2_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _batch(*items) -> WorkBatch:
    return WorkBatch(items=items, release="none", lock_hash="", code_sha="")


def test_a_run_is_finished_when_the_latest_planned_attempt_of_every_item_is(tmp_path):
    smoke = _script()
    register_toy()
    task = toy_task(tmp_path)
    done, crashed = (toy_item(task, fold=fold, study_name=smoke.STUDY) for fold in (0, 1))
    run, rerun = tmp_path / "run", tmp_path / "rerun"
    _batch(done, crashed).save(run / "batch.json")
    assert smoke._unfinished([run], "ToySystem") == [  # nothing ran yet: no record anywhere is no error
        "ToySystem toy r0_f0 c0: no record",
        "ToySystem toy r0_f1 c0: no record",
    ]

    env = RunEnv(out=run / "items", scratch=tmp_path / "scratch")
    assert run_item(done, env=env).status == "ok"
    record_failure(crashed, "exception", 1, "a bug in the wrapper", store=run / "items")
    assert smoke._unfinished([run], "ToySystem") == ["ToySystem toy r0_f1 c0 a0: exception in setup"]

    # the rerun after the fix is planned and has not run: the failed attempt of the run is not the last word,
    again = crashed.retry()
    _batch(again).save(rerun / "batch.json")
    assert smoke._unfinished([run, rerun], "ToySystem") == [
        "ToySystem toy r0_f1 c0: attempt a1 is planned and has no record"
    ]
    # and an older ok attempt would not be one either
    _batch(done.retry(), again).save(rerun / "batch.json")
    assert len(smoke._unfinished([run, rerun], "ToySystem")) == 2
    _batch(again).save(rerun / "batch.json")
    assert run_item(again, env=RunEnv(out=rerun / "items", scratch=tmp_path / "scratch")).status == "ok"
    assert smoke._unfinished([run, rerun], "ToySystem") == []


def test_a_plan_of_some_tasks_is_evaluated_on_those_tasks(tmp_path):
    """``plan --dataset`` names some tasks: on the whole subset every method would lack what nobody planned."""
    from types import SimpleNamespace

    from tabarena.contexts.tabarena_v0pt2.subsets import SUBSETS

    smoke = _script()
    task = toy_task(tmp_path)
    run, rerun = tmp_path / "run", tmp_path / "rerun"
    _batch(toy_item(task), toy_item(task, fold=1)).save(run / "batch.json")
    _batch(toy_item(task, fold=1).retry()).save(rerun / "batch.json")
    pilot = SUBSETS["pilot"]
    subset, planned = smoke._planned_subset(pilot, [run, rerun])
    assert planned == 1 and (subset.name, subset.splits, subset.published) == ("pilot", pilot.splits, False)
    assert subset.tasks(SimpleNamespace(name="toy")) and not subset.tasks(SimpleNamespace(name="another"))
    nothing = dataclasses.replace(pilot, tasks=lambda spec: False)  # the subset's own rule still holds
    assert not smoke._planned_subset(nothing, [run])[0].tasks(SimpleNamespace(name="toy"))


def test_the_script_plans_some_tasks_and_evaluates_them(tmp_path, monkeypatch, capsys):
    """From ``plan --dataset`` to a leaderboard of those tasks; one entry alone gives its results and no leaderboard."""
    import pandas as pd

    from tests.tabarena.store.helpers import RELEASE, register_toys, release

    smoke = _script()
    register_toys()
    release(tmp_path, monkeypatch)

    def ran(name, *methods, failing=None, flags=()):
        stores, out = tmp_path / name / "stores", tmp_path / name / "out"
        plan = ["plan", "--release", RELEASE, "--store", str(stores), "--uncertified", "a test of the script"]
        for method in methods:
            plan += ["--method", method]
        assert smoke.main([*plan, "--dataset", "toy_binary", "--dataset", "toy_reg"]) == 0
        assert f"--features {FEATURE_CACHE}" in capsys.readouterr().out, "the plan names the cache of the arena"
        run = stores / "cpu"
        env = RunEnv(out=run / "items", scratch=tmp_path / name / "scratch")
        items = WorkBatch.load(run / "batch.json").items
        failing = failing or {}
        unrun = {name for names in failing.values() for name in names}
        assert {item.task.name for item in items} == {"toy_binary", "toy_reg"}
        assert {run_item(item, env=env).status for item in items if item.method not in unrun} <= {"ok"}
        for item in items:
            if item.method in failing.get("crashed", ()):
                record_failure(item, "exception", 1, "a crash", store=run / "items")
            if item.method in failing.get("cut_off", ()):  # a heartbeat and no record: the item never ended
                folder = run / "items" / item.method / item.key
                folder.mkdir(parents=True)
                (folder / "heartbeat.json").write_text("{}")
        capsys.readouterr()
        evaluated = ["evaluate", "--release", RELEASE, "--run", str(run), "--out", str(out), "--no-website"]
        code = smoke.main([*evaluated, *flags])
        said = capsys.readouterr()
        return code, said.out + said.err, out

    code, said, out = ran("two", "ToySystem", "ToyTuned=2")
    assert code == 0, said
    assert "The run stores planned 2 of the 3 tasks of the release: the evaluation is of those." in said
    assert "The smoke run passed" in said
    leaderboard = pd.read_csv(out / "leaderboard.csv", index_col=0)
    assert set(leaderboard.n_datasets) == {2} and "ToySystem (default)" in leaderboard.index and len(leaderboard) == 6

    code, said, out = ran("one", "ToySystem")
    assert code == 0, said
    assert "One entry (ToySystem (default)) is no leaderboard." in said and "The smoke run passed" in said
    assert "plan a second config (--method NAME=2) or a second method" in said
    assert not (out / "leaderboard.csv").exists()
    results = pd.read_csv(out / "results.csv")
    assert sorted(results.dataset) == ["toy_binary", "toy_reg"] and results.metric_error.notna().all()

    # a second method was planned and has no result: the words are of what happened, and the run did not pass
    for name in ("crashed", "unrun", "cut_off"):
        failing = {name: ["ToyCalibrated"]}
        code, said, out = ran(name, "ToySystem", "ToyCalibrated", failing=failing, flags=("--allow-failures",))
        assert code == 1, said
        assert (
            "One entry (ToySystem (default)) is no leaderboard." in said
            and "no other planned method is complete" in said
        )
        assert ("Left out, as none of its items has a record: ToyCalibrated." in said) == (name != "crashed")
        assert "Planned items did not finish: this is no result of a smoke run." in said
        assert "plan a second config" not in said and "imputed cells" not in said and "smoke run passed" not in said
        assert sorted(pd.read_csv(out / "results.csv").dataset) == ["toy_binary", "toy_reg"]

    # with a leaderboard left: the method with a failed item is not on it, and no cell of the others is imputed
    failing = {"crashed": ["ToyCalibrated"]}
    code, said, out = ran(
        "left_out", "ToySystem", "ToyTuned=2", "ToyCalibrated", failing=failing, flags=("--allow-failures",)
    )
    assert code == 1 and "Planned items did not finish: this is no result of a smoke run." in said
    leaderboard = pd.read_csv(out / "leaderboard.csv", index_col=0)
    assert len(leaderboard) == 6 and not any("ToyCalibrated" in entry for entry in leaderboard.index)
    assert (leaderboard.imputed == 0).all()

    # without the flag a run with a failed item is not evaluated: the words name the remedies and the flag
    code, said, out = ran("refused", "ToySystem", "ToyCalibrated", failing=failing)
    assert code == 1 and "Fix what failed and run it again" in said
    assert "--allow-failures evaluates the methods that are complete." in said
    assert not (out / "results.csv").exists() and not (out / "leaderboard.csv").exists()

    code, said, out = ran("nothing", "ToySystem", failing={"unrun": ["ToySystem"]}, flags=("--allow-failures",))
    assert code == 1 and "No leaderboard: no planned item has a record." in said and not (out / "results.csv").exists()


def test_the_plan_prints_a_launch_per_method_and_machine_tier(tmp_path):
    """Workers take the items of their tier, so the tasks of the large machine need a launch of their own."""
    smoke = _script()
    task = toy_task(tmp_path)
    small, large = toy_item(task, method="A"), dataclasses.replace(toy_item(task, method="A", fold=1), machine="large")
    other = toy_item(task, method="B")
    lines = smoke._launch_commands("gs://run/gpu", "gpu", ["A", "B"], [small, large, other])
    assert [line.split("--ship")[1] for line in lines] == [
        " --gpus 1 --require-features --method A --workers <n> --hours 4  # 1 items",
        " --gpus 1 --require-features --method B --workers <n> --hours 4  # 1 items",
        " --gpus 1 --machine large --accelerator RTXPRO6000 --require-features --method A --workers <n> --hours 4  # 1 items",
    ]
    (cpu,) = smoke._launch_commands("gs://run/cpu", "cpu", ["A"], [large])
    assert "--machine large --require-features --method A" in cpu and "--accelerator" not in cpu and "--gpus" not in cpu
