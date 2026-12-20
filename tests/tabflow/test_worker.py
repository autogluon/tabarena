"""The queue and the worker: claims, stale items, retries, and what ends a worker."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
from data_foundry.task import TaskRef

from tabarena.run import code_sha, lock_hash, record_failure
from tabarena.run.recorder import STALE_S
from tabflow import (
    EnvironmentMismatchError,
    Queue,
    check_environment,
    launcher as launcher_module,
    work,
)
from tabflow.progress import progress
from tabflow.worker import (
    GPU_PROBE,
    check_gpus,
    cloud_machine_type,
    fork_certified,
    gpu_lost,
    has_scheduler_id,
    hold_machine,
    machine_lock_path,
    machine_profile,
    preload,
    same_worker,
    slurm_job_state,
    wait_for_machine,
    worker_id,
)
from tests.tabflow.conftest import FAST


def _work(flow, queue, **options):
    defaults = {"local": flow.tmp / "local", "verify_environment": False, "benchmark_s": 0.02, "handle_signals": False}
    return work(queue, None, **{**defaults, **FAST, **options})


def _failed(flow, item, cause: str) -> None:
    """Commit a failure record of an attempt, as a launcher that killed it would."""
    folder = flow.tmp / f"failed-{item.config}-{item.attempt}"
    record_failure(item, cause, -9, "", store=folder)
    flow.store.commit(item, folder / item.method / item.key)


def test_two_workers_share_a_queue_without_running_an_item_twice(flow):
    items = [flow.item(fold=fold) for fold in range(3)]
    batch = flow.batch(*items)
    one = Queue(flow.store, batch, owner="one")
    two = Queue(flow.store, batch, owner="two", rank=1)

    taken = [next(iter(one)), next(iter(two)), next(iter(one))]

    assert sorted(item.key for item in taken) == sorted(item.key for item in items)
    assert list(two) == []
    assert one.methods == ["ForkToy"]
    owners = {flow.store.read_json(flow.store.key(item, "heartbeat.json"))["owner"] for item in items}
    assert owners == {"one", "two"}


def test_a_queue_can_be_narrowed_to_methods_and_to_machines(flow):
    cheap, long = flow.item(), dataclasses.replace(flow.item(method="FlowToy"), preemptible=False)
    batch = flow.batch(cheap, long)

    assert [item.method for item in Queue(flow.store, batch, owner="w", methods=["FlowToy"])] == ["FlowToy"]
    assert Queue(flow.store, batch, owner="w", preemptible=False).items == [long]
    assert Queue(flow.store, batch, owner="w", preemptible=True).items == [cheap]
    assert Queue(flow.store, batch, owner="w", preemptible=None).items == [cheap, long]
    assert Queue(flow.store, batch, owner="w", datasets=[cheap.task.name]).items == [cheap, long]
    assert Queue(flow.store, batch, owner="w", datasets=["another_task"]).items == []


def test_a_worker_of_a_machine_tier_takes_the_items_planned_for_it(flow):
    usual, big = flow.item(), dataclasses.replace(flow.item(method="FlowToy"), machine="large")
    batch = flow.batch(usual, big)

    assert Queue(flow.store, batch, owner="w").items == [usual, big]  # a worker that names no tier
    assert Queue(flow.store, batch, owner="w", machine="default").items == [usual]
    assert Queue(flow.store, batch, owner="w", machine="large").items == [big]


def test_a_stale_item_gets_its_failure_record_and_runs_again_as_the_next_attempt(flow):
    item, running = flow.item(), flow.item(fold=1)
    batch = flow.batch(item, running)
    flow.store.claim(item, "gone")
    flow.storage.time += STALE_S + 1
    flow.store.claim(running, "elsewhere")

    assert _work(flow, Queue(flow.store, batch, owner="here")) == 0

    first = flow.store.record(item)
    assert (first.status, first.failure.exit_cause) == ("failed", "infra")
    assert "heartbeat stopped" in first.failure.exception["message"]
    second = flow.store.record(item.retry())
    assert (second.status, second.item.attempt) == ("ok", 1)
    assert flow.store.status(running) == "running", "an item with a live heartbeat is left alone"
    counts = progress(flow.store, batch).counts["ForkToy"]
    assert (counts["done"], counts["running"]) == (1, 1)


def _lost(flow, owner: str, finder: Queue, fold: int):
    """The record of an attempt that ``owner`` claimed and left, after ``finder`` looked at the queue."""
    item = flow.item(fold=fold)
    flow.store.claim(item, owner)
    flow.storage.time += STALE_S + 1
    retry = finder.next_attempt(flow.store.scan([item])[0])
    assert retry == item.retry()
    return flow.store.record(item).failure


def test_a_stale_item_is_preempted_when_its_job_was_restarted_or_slurm_says_so(flow):
    states = {"slurm-71_3": "PREEMPTED", "slurm-72": "NODE_FAIL"}
    batch = flow.batch(*(flow.item(fold=fold) for fold in range(5)))
    finder = Queue(flow.store, batch, owner="sky-managed-2026-12-05-1", job_state=states.get, restartable=True)

    own = _lost(flow, "sky-managed-2026-12-05-1", finder, 0)
    assert own.exit_cause == "preempted" and "started again by its scheduler" in own.exception["message"]
    preempted = _lost(flow, "slurm-71_3", finder, 1)
    assert preempted.exit_cause == "preempted" and "SLURM's accounting" in preempted.exception["message"]
    assert _lost(flow, "slurm-72", finder, 2).exit_cause == "infra", "a node that failed is no preemption"
    assert _lost(flow, "slurm-73", finder, 3).exit_cause == "infra", "no answer from the accounting"
    other = _lost(flow, "sky-managed-2026-12-05-2", finder, 4)
    assert other.exit_cause == "infra" and "heartbeat stopped" in other.exception["message"]
    assert own.signature != other.signature, "the two causes are two entries of a triage worklist"

    local = Queue(flow.store, batch, owner="node7-4242", job_state=states.get, restartable=False)
    flow.store.claim(flow.item(fold=5), "node7-4242")
    flow.storage.time += STALE_S + 1
    local.next_attempt(flow.store.scan([flow.item(fold=5)])[0])
    assert flow.store.record(flow.item(fold=5)).failure.exit_cause == "infra", "a process id can come back"


def test_a_job_that_was_started_again_takes_back_the_item_it_lost_at_once(flow):
    batch = flow.batch(*(flow.item(fold=fold) for fold in range(3)))
    before = Queue(flow.store, batch, owner="sky-managed-7", restartable=True)
    lost = next(iter(before))
    other = Queue(flow.store, batch, owner="sky-managed-8", restartable=True)
    held = next(iter(other))
    assert (lost.fold, held.fold) == (0, 1)
    assert not before.left_behind(flow.store.scan([lost])[0]), "the attempt this queue claimed is its running one"

    again = Queue(flow.store, batch, owner="sky-managed-7", restartable=True)
    claimed = next(iter(again))

    assert flow.store.scan([lost])[0].status == "running", "the heartbeat of the lost attempt has not aged"
    assert (claimed.fold, claimed.attempt) == (0, 1), "the item the machine was taken from runs again first"
    record = flow.store.record(lost)
    message = record.failure.exception["message"]
    assert record.failure.exit_cause == "preempted" and "started again" in message
    assert "heartbeat was still fresh" in message
    assert flow.store.record(held) is None, "the running attempt of another job is left alone"

    local = Queue(flow.store, batch, owner="sky-managed-8", restartable=False)
    assert not local.left_behind(flow.store.scan([held])[0]), "an id that is not a scheduler's proves nothing"


def test_two_workers_of_one_job_leave_the_running_item_of_the_other_alone(flow, monkeypatch):
    monkeypatch.delenv("SKYPILOT_TASK_ID", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    batch = flow.batch(flow.item(fold=0))
    first, second = Queue(flow.store, batch, rank=0), Queue(flow.store, batch, rank=1)
    assert first.restartable and first.owner != second.owner

    held = next(iter(first))

    assert list(second) == [], "the one item is running, so the other worker has nothing to claim"
    assert flow.store.record(held) is None
    assert flow.store.scan([held])[0].status == "running"


def test_a_recovered_managed_job_is_the_same_worker_under_a_new_launch_time():
    before = "sky-managed-2026-12-07-15-20-10-832505_tabflow-20261207-152000_79240-0#0"
    after = "sky-managed-2026-12-07-16-02-41-000001_tabflow-20261207-152000_79240-0#0"

    assert same_worker(before, before)
    assert same_worker(before, after), "the launch time at the start is no part of the job"
    assert not same_worker(before, after.replace("79240", "79241")), "another job"
    assert not same_worker(before, after.replace("#0", "#1")), "another worker of the job"
    assert not same_worker(None, after)
    assert same_worker("slurm-71_3#3", "slurm-71_3#3") and not same_worker("slurm-71_3#3", "slurm-71_4#4")


def test_the_state_of_a_slurm_job_is_read_from_sacct():
    calls = []

    def sacct(stdout: str, returncode: int = 0):
        def run(command, **options):
            calls.append(command)
            return type("Done", (), {"stdout": stdout, "returncode": returncode})()

        return run

    assert slurm_job_state("slurm-71_3", run=sacct("PREEMPTED\n")) == "PREEMPTED"
    assert calls[-1] == ["sacct", "-X", "-n", "-P", "-j", "71_3", "-o", "State"]
    assert slurm_job_state("slurm-72#1", run=sacct("CANCELLED by 1001\n")) == "CANCELLED"
    assert calls[-1][5] == "72", "the rank of a worker is no part of the job's id"
    assert slurm_job_state("slurm-72", run=sacct("")) is None
    assert slurm_job_state("slurm-72", run=sacct("PREEMPTED\n", returncode=1)) is None

    def missing(command, **options):
        raise FileNotFoundError("sacct")

    assert slurm_job_state("slurm-72", run=missing) is None
    count = len(calls)
    assert slurm_job_state("sky-managed-2026-12-05-1", run=sacct("PREEMPTED\n")) is None
    assert len(calls) == count, "a worker of another backend is not looked up in SLURM"


def test_only_failures_the_method_had_no_part_in_run_again_and_not_forever(flow):
    preempted, raised, lost = flow.item(), flow.item(5), flow.item(fold=1)
    batch = flow.batch(preempted, raised, lost)
    _failed(flow, preempted, "preempted")
    for attempt in (lost, lost.retry(), lost.retry().retry()):
        _failed(flow, attempt, "infra")

    assert _work(flow, Queue(flow.store, batch, owner="here")) == 0

    assert flow.store.record(preempted.retry()).status == "ok"
    assert flow.store.record(raised).failure.exit_cause == "exception"
    assert flow.store.status(raised.retry()) == "missing"
    assert flow.store.status(lost.retry().retry().retry()) == "missing", "three attempts and no fourth"
    result = progress(flow.store, batch)
    assert dict(result.counts["ForkToy"]) == {"done": 1, "failed": 2}
    assert dict(result.causes["ForkToy"]) == {"exception": 1, "infra": 1}
    assert result.left == 0.0


def test_an_attempt_out_of_memory_or_time_runs_again_at_the_next_fallback_step(flow):
    oom, slow, raised, plain = (
        flow.item(method="FallbackToy"),
        flow.item(method="FallbackToy", fold=1),
        flow.item(5, method="FallbackToy"),
        flow.item(),
    )
    batch = flow.batch(oom, slow, raised, plain)
    _failed(flow, oom, "oom_gpu")
    _failed(flow, slow, "predict_timeout")
    _failed(flow, slow.fall_back(), "oom_host")  # the last step failed too
    _failed(flow, raised, "exception")
    _failed(flow, plain, "oom_gpu")  # a method without steps

    assert _work(flow, Queue(flow.store, batch, owner="here")) == 0

    record = flow.store.record(oom.fall_back())
    assert record.status == "ok" and record.item.fallback == 1 and record.item.attempt == 1
    assert record.method.settings["fallbacks"] == [{"step": "smaller"}], "the record states the step it ran"
    assert flow.store.status(slow.fall_back().fall_back()) == "missing", "no step after the last one"
    assert flow.store.status(raised.retry()) == "missing", "an exception is no reason to take less compute"
    assert flow.store.status(plain.retry()) == "missing"
    result = progress(flow.store, batch)
    assert dict(result.counts["FallbackToy"]) == {"done": 1, "failed": 2}


def test_a_failure_someone_asked_to_run_again_runs_once_more_whatever_its_cause(flow):
    killed, raised, lost = flow.item(), flow.item(5), flow.item(fold=1)
    batch = flow.batch(killed, raised, lost)
    _failed(flow, killed, "oom_gpu")
    _failed(flow, raised, "exception")
    for attempt in (lost, lost.retry(), lost.retry().retry()):
        _failed(flow, attempt, "infra")
    assert dict(progress(flow.store, batch).counts["ForkToy"]) == {"failed": 3}

    for item in (killed, raised, lost.retry().retry()):
        assert flow.store.ask_rerun(item, "a larger machine", by="maintainer")
    assert dict(progress(flow.store, batch).counts["ForkToy"]) == {"retry": 3}
    assert _work(flow, Queue(flow.store, batch, owner="here")) == 0

    assert flow.store.record(killed.retry()).status == "ok"
    assert flow.store.record(lost.retry().retry().retry()).status == "ok", "asked for, so a fourth attempt"
    assert flow.store.record(raised.retry()).failure.exit_cause == "exception", "the toy raises again"
    assert flow.store.status(raised.retry().retry()) == "missing", "one more attempt was asked for, and no third"
    result = progress(flow.store, batch)
    assert dict(result.counts["ForkToy"]) == {"done": 2, "failed": 1}


def test_the_attempts_an_item_gets_by_itself_count_from_the_attempt_it_was_planned_as(flow):
    planned = flow.item().retry().retry().retry()  # a rerun of a run plans the attempt after the last one
    batch = flow.batch(planned)
    _failed(flow, planned, "preempted")

    assert dict(progress(flow.store, batch).counts["ForkToy"]) == {"retry": 1}, "the first attempt of this run"
    _failed(flow, planned.retry(), "preempted")
    _failed(flow, planned.retry().retry(), "preempted")
    assert dict(progress(flow.store, batch).counts["ForkToy"]) == {"failed": 1}, "three attempts and no fourth"

    flow.store.ask_rerun(planned.retry().retry(), "the zone had no capacity", by="maintainer")
    _failed(flow, planned.retry().retry().retry(), "preempted")
    assert dict(progress(flow.store, batch).counts["ForkToy"]) == {"retry": 1}, "counted again from the asked attempt"


def test_a_lost_attempt_keeps_its_fallback_step_and_a_step_is_no_retry(flow):
    item = flow.item(method="FallbackToy")
    batch = flow.batch(item)
    _failed(flow, item, "oom_gpu")
    lost = item.fall_back()  # attempt 1 at step 1, whose machine goes away
    flow.store.claim(lost, "gone")
    flow.storage.time += STALE_S + 1

    retry = Queue(flow.store, batch, owner="here").next_attempt(flow.store.scan([item])[0])
    assert flow.store.record(lost).item.fallback == 1, "the record states the step of the heartbeat"
    assert retry == lost.retry(), "the next attempt runs at the step the lost one ran"
    _failed(flow, lost.retry(), "preempted")
    counts = progress(flow.store, batch).counts["FallbackToy"]
    assert dict(counts) == {"retry": 1}, "two of the three attempts at that step are used, the fall back is none"
    _failed(flow, lost.retry().retry(), "preempted")
    assert dict(progress(flow.store, batch).counts["FallbackToy"]) == {"failed": 1}


def _lose(flow, planned, attempt, finder: Queue, fit_s: float | None):
    """Let ``attempt`` lose its machine ``fit_s`` seconds into its fit; the attempt ``finder`` plans after it."""
    flow.store.claim(attempt, "gone")
    phases = [] if fit_s is None else [{"phase": "fit", "elapsed_s": fit_s, "limit_s": 3600.0}]
    flow.store.beat(attempt, "gone", {"open": phases, "item": attempt.to_dict()})
    flow.storage.time += STALE_S + 1
    return finder.next_attempt(flow.store.scan([planned])[0])


def test_a_machine_lost_twice_at_the_same_point_of_the_fit_is_out_of_memory_and_takes_the_next_step(flow):
    item = flow.item(method="FallbackToy")
    finder = Queue(flow.store, flow.batch(item), owner="here")

    second = _lose(flow, item, item, finder, 351.0)
    assert (flow.store.record(item).failure.exit_cause, second) == ("infra", item.retry())
    third = _lose(flow, item, second, finder, 380.0)
    failure = flow.store.record(second).failure
    assert failure.exit_cause == "oom_host", "lost at the same point of the fit as the attempt before"
    assert (
        "380 s into its fit, where attempt 0 at the same fallback step lost its machine too (351 s)"
        in (failure.exception["message"])
    )
    assert third == second.fall_back(), "the next attempt takes the next fallback step"
    fourth = _lose(flow, item, third, finder, 360.0)
    assert flow.store.record(third).failure.exit_cause == "infra", "the attempt before ran another step"
    assert fourth == third.retry()


def test_machines_lost_at_other_points_or_at_the_start_stay_lost_machines(flow):
    items = [flow.item(fold=fold) for fold in range(3)]
    finder = Queue(flow.store, flow.batch(*items), owner="here")
    for item, first, second in ((items[0], 4445.0, 6469.0), (items[1], 20.0, 21.0), (items[2], 900.0, None)):
        retry = _lose(flow, item, item, finder, first)
        _lose(flow, item, retry, finder, second)
        assert flow.store.record(retry).failure.exit_cause == "infra", (first, second)


def test_an_item_whose_task_cannot_be_staged_is_an_infra_failure_and_is_retried(flow):
    item = dataclasses.replace(flow.item(), task=TaskRef(name="toy", release="no-such-release@1"))
    batch = flow.batch(item)
    queue = Queue(flow.store, batch, owner="here", max_attempts=2)

    assert work(queue, flow.tmp / "mirror", stage_to=flow.tmp / "staged", **_options(flow)) == 0

    records = [flow.store.record(attempt) for attempt in (item, item.retry())]
    assert [record.failure.exit_cause for record in records] == ["infra", "infra"]
    assert records[0].failure.stage == "setup"
    assert flow.store.status(item.retry().retry()) == "missing"
    assert b"Traceback" in flow.storage.read(flow.store.key(item, "log.txt"))


def _options(flow) -> dict:
    return {
        "local": flow.tmp / "local",
        "verify_environment": False,
        "benchmark_s": 0.02,
        "handle_signals": False,
        **FAST,
    }


def test_a_worker_drains_its_queue_and_writes_its_machine_once(flow):
    items = [flow.item(fold=fold) for fold in range(3)] + [flow.item(5)]
    batch = flow.batch(*items)

    assert _work(flow, Queue(flow.store, batch, owner="one")) == 0
    assert _work(flow, Queue(flow.store, batch, owner="two")) == 0

    result = progress(flow.store, batch)
    assert dict(result.counts["ForkToy"]) == {"done": 3, "failed": 1}
    assert "0.0% of 4 items left" in str(result)
    machines = [key for key in flow.storage.files if key.startswith("machines/")]
    assert len(machines) == 1
    profile = flow.store.read_json(machines[0])
    assert profile["python_loops_per_s"] > 0 and profile["matrix_products_per_s"] > 0
    record = flow.store.record(items[0])
    assert (record.resources.machine, record.versions.lock_hash) == (profile["id"], "test")


def test_a_worker_refuses_a_batch_planned_for_another_environment(flow):
    batch = flow.batch(flow.item())
    with pytest.raises(EnvironmentMismatchError, match="planned for"):
        _work(flow, Queue(flow.store, batch, owner="here"), verify_environment=True)
    assert flow.store.status(flow.item()) == "missing"

    check_environment(dataclasses.replace(batch, lock_hash=lock_hash(), code_sha=code_sha()))
    with pytest.raises(EnvironmentMismatchError):
        check_environment(dataclasses.replace(batch, lock_hash=lock_hash(), code_sha="other"))


def test_a_worker_refuses_a_gpu_its_torch_cannot_compute_on(flow, monkeypatch):
    def ends(code: int, said: str):
        return lambda *args, **kwargs: SimpleNamespace(returncode=code, stderr=said)

    def hangs(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 1.0)

    check_gpus(run=ends(0, ""))
    said = "a warning\ntorch 2.13.0+cu126 (kernels for sm_90) on RTX: CUDA error: no kernel image is available"
    with pytest.raises(EnvironmentMismatchError, match="on RTX: CUDA error: no kernel image is available"):
        check_gpus(run=ends(1, said))
    with pytest.raises(EnvironmentMismatchError, match="did not end within 1 seconds"):
        check_gpus(run=hangs, timeout_s=1.0)
    compile(GPU_PROBE, "the probe", "exec")
    seen = []
    check_gpus(promised=True, run=lambda command, **kwargs: seen.append(command) or ends(0, "")())
    assert seen[0][-3:] == ["-c", GPU_PROBE, "promised"]
    # the probe itself, with the torch and the cards of this machine. The test asks about them in a process of
    # its own, as the probe does: a process that imported torch cannot fork an item any more.
    asks = (
        "import torch; print('cpu' if torch.version.cuda is None else 'card' if torch.cuda.is_available() else 'none')"
    )
    asked = subprocess.run([sys.executable, "-P", "-c", asks], capture_output=True, text=True, check=False)  # noqa: S603
    torch = asked.stdout.strip() if asked.returncode == 0 else None
    if torch is None:
        check_gpus(promised=True)  # nothing of the environment computes on a card through torch
    elif torch == "cpu":
        check_gpus()  # a card the machine happens to have is not this environment's
        with pytest.raises(EnvironmentMismatchError, match="built without CUDA, and the launch gave this worker"):
            check_gpus(promised=True)
    elif torch == "none":
        with pytest.raises(EnvironmentMismatchError, match="sees no GPU on this machine.*CUDA_VISIBLE_DEVICES"):
            check_gpus()
    else:
        check_gpus(promised=True)

    # a worker on a machine with a GPU asks before it takes an item
    def refuse(*, promised: bool = False) -> None:
        raise EnvironmentMismatchError(f"no kernels for this card ({promised=})")

    profile = machine_profile(0.02)
    monkeypatch.setattr("tabflow.worker.check_environment", lambda batch: None)
    monkeypatch.setattr("tabflow.worker.check_gpus", refuse)
    monkeypatch.setattr("tabflow.worker.machine_profile", lambda seconds: {**profile, "gpus": 1})
    batch = flow.batch(flow.item())
    with pytest.raises(EnvironmentMismatchError, match="no kernels for this card"):
        _work(flow, Queue(flow.store, batch, owner="here"), verify_environment=True)
    # a launch that gave the worker no GPU does not switch the check off: a card of the machine is asked
    with pytest.raises(EnvironmentMismatchError, match="promised=False"):
        _work(flow, Queue(flow.store, batch, owner="here"), verify_environment=True, gpus=0)
    assert flow.store.status(flow.item()) == "missing"
    # a launch that gave it one asks for the card, also on a machine that shows none
    monkeypatch.setattr("tabflow.worker.machine_profile", lambda seconds: {**profile, "gpus": 0})
    with pytest.raises(EnvironmentMismatchError, match="promised=True"):
        _work(flow, Queue(flow.store, batch, owner="here"), verify_environment=True, gpus=1)
    assert flow.store.status(flow.item()) == "missing"
    # no card and none given: nothing to ask
    assert _work(flow, Queue(flow.store, batch, owner="here"), verify_environment=True) == 0
    assert flow.store.status(flow.item()) == "done"


def test_a_worker_whose_gpu_fails_between_items_ends_before_it_claims_another(flow, monkeypatch):
    def fails(*, promised: bool = False, timeout_s: float = 0.0) -> None:
        raise EnvironmentMismatchError(
            "This environment cannot compute on the GPU of this machine: torch sees no GPU on this machine. "
            "Check that the driver shows the card."
        )

    assert gpu_lost(check=lambda **kwargs: None) == ""
    assert gpu_lost(check=fails).endswith("torch sees no GPU on this machine.")

    probes = []

    def first_answers(*, promised: bool = False, timeout_s: float = 600.0) -> None:
        probes.append(promised)
        if len(probes) > 1:
            fails()

    profile = machine_profile(0.02)
    monkeypatch.setattr("tabflow.worker.check_environment", lambda batch: None)
    monkeypatch.setattr("tabflow.worker.check_gpus", first_answers)
    monkeypatch.setattr("tabflow.worker.machine_profile", lambda seconds: {**profile, "gpus": 1})
    first, second = flow.item(fold=1), flow.item(fold=2)
    queue = Queue(flow.store, flow.batch(first, second), owner="here")
    assert _work(flow, queue, verify_environment=True, gpus=1) == 5
    assert (flow.store.status(first), flow.store.status(second)) == ("done", "missing")
    assert probes == [True, True], "once before the first item and once after it"

    # without a card and without one given, nothing is probed between items
    probes.clear()
    monkeypatch.setattr("tabflow.worker.machine_profile", lambda seconds: {**profile, "gpus": 0})
    assert _work(flow, Queue(flow.store, flow.batch(second), owner="next"), verify_environment=True) == 0
    assert probes == [] and flow.store.status(second) == "done"


def test_a_worker_ends_when_it_is_told_to_and_when_its_gpu_is_not_free(flow, monkeypatch):
    slow, rest = flow.item(1, fit_s=600.0), flow.item(fold=1)
    batch = flow.batch(slow, rest)
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()

    assert _work(flow, Queue(flow.store, batch, owner="here"), stop=stop) == 143
    assert flow.store.record(slow).failure.exit_cause == "preempted"
    assert flow.store.status(rest) == "missing"

    monkeypatch.setattr(launcher_module, "GPU_FREE_S", 0.2)
    first, second = flow.item(fold=2), flow.item(0, fold=1, fit_s=2.0)
    assert _work(flow, Queue(flow.store, flow.batch(first, second), owner="next"), gpu=lambda: [7]) == 2
    assert (flow.store.status(first), flow.store.status(second)) == ("done", "missing")


def test_what_a_worker_knows_about_itself_and_its_methods(flow, monkeypatch):
    preload(["FlowToy", "ForkToy"])
    assert (fork_certified("ForkToy"), fork_certified("FlowToy")) == (True, False)

    profile = machine_profile(0.02)
    assert profile["id"].startswith(profile["hostname"])
    assert profile["cpus"] >= 1 and isinstance(profile["instance_type"], str)

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self) -> bytes:
            return b"projects/123/machineTypes/t2d-standard-16"

    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: Answer())
    assert cloud_machine_type() == "t2d-standard-16"

    def unreachable(request, timeout):
        raise OSError("no metadata server")

    monkeypatch.setattr("urllib.request.urlopen", unreachable)
    assert cloud_machine_type() == "", "a machine outside Google Cloud states none"

    monkeypatch.delenv("SKYPILOT_TASK_ID", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert not has_scheduler_id() and worker_id() == f"{profile['hostname']}-{os.getpid()}"
    monkeypatch.setenv("SLURM_JOB_ID", "48")
    assert has_scheduler_id() and worker_id() == "slurm-48#0"
    assert worker_id(1) == "slurm-48#1", "two workers that a local launch starts in one job differ"
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "41")  # an array task has a job id of its own; the array's id names it
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "7")
    assert worker_id(7) == "slurm-41_7#7"
    monkeypatch.setenv("SKYPILOT_TASK_ID", "sky-managed-1_job_2-0")
    assert worker_id() == "sky-managed-1_job_2-0#0"


def test_a_second_worker_on_a_machine_takes_no_items_and_waits_for_the_first(flow, monkeypatch):
    lock = flow.tmp / "machine.lock"
    first, holder = hold_machine(lock, "sky-job_1-0#0")
    assert first is not None and holder == "sky-job_1-0#0"
    assert hold_machine(lock, "sky-job_2-0#0") == (None, "sky-job_1-0#0")

    item = flow.item()
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    assert _work(flow, Queue(flow.store, flow.batch(item), owner="second"), machine_lock=lock, stop=stop) == 143
    assert flow.store.status(item) == "missing"

    threading.Timer(0.2, os.close, (first,)).start()
    wait_for_machine(lock, threading.Event(), poll_s=0.05)
    assert _work(flow, Queue(flow.store, flow.batch(item), owner="third"), machine_lock=lock) == 0
    assert flow.store.status(item) == "done"
    assert hold_machine(lock, "fourth")[0] is not None, "a worker lets go of the machine when it ends"

    monkeypatch.delenv("SKYPILOT_TASK_ID", raising=False)
    assert machine_lock_path() is None, "local and SLURM workers share machines on purpose"
    monkeypatch.setenv("SKYPILOT_TASK_ID", "sky-managed-1_job_2-0")
    assert machine_lock_path() is not None
