"""The launcher: deadlines per phase from the heartbeat, the kill of an item's session, the failure record.

The tests with a real item run the toy system in a process of its own, forked from the test process or started
fresh, against a run store in memory.
"""

from __future__ import annotations

import json
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from tabflow.launcher import cause_of_exit, overdue

from tabarena.run import Budget, read_arrays
from tabarena.run.budget import GRACE_S, deadline
from tabflow import (
    NodeNotCleanError,
    fork_in_own_session,
    launch,
    launcher as launcher_module,
    start_in_own_session,
    watch,
)
from tests.tabflow.conftest import FAST

BUDGET = Budget(fit_s=100.0, predict_s=50.0, setup_s=10.0)


def _beat(*phases: tuple[str, float, float | None], at: float = 0.0) -> dict:
    return {"time": at, "open": [{"phase": p, "elapsed_s": elapsed, "limit_s": limit} for p, elapsed, limit in phases]}


class _Process:
    """An item's process that ends after a number of looks."""

    pid = 2**22 + 1

    def __init__(self, looks: int = 10**9):
        self.looks, self.returncode = looks, None

    def poll(self) -> int | None:
        self.looks -= 1
        if self.looks < 0:
            self.returncode = 0
        return self.returncode


class _Clock:
    """A clock that a sleep moves, and a heartbeat that changes with it."""

    def __init__(self, folder, beats: dict[float, dict] | None = None):
        self.now, self.folder, self.beats = 0.0, folder, beats or {}
        folder.mkdir(exist_ok=True)

    def wall(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        for at, beat in self.beats.items():
            if at <= self.now:
                (self.folder / "heartbeat.json").write_text(json.dumps(beat))

    def watch(self, proc, **options):
        return watch(
            proc, self.folder, BUDGET, wall=self.wall, sleep=self.sleep, poll_s=1.0, **{"memory": None, **options}
        )


def test_a_phase_is_overdue_where_the_item_itself_would_raise():
    fit_deadline = deadline(100.0)
    assert fit_deadline == 1.1 * 100.0 + GRACE_S

    assert overdue(None, 0.0) is None
    assert overdue(_beat(("fit", 10.0, 100.0)), 0.0) is None
    assert overdue(_beat(("fit", 10.0, 100.0)), fit_deadline - 10.0 - 1.0) is None
    assert overdue(_beat(("fit", 10.0, 100.0)), fit_deadline - 10.0 + 1.0) == "hard_kill_timeout"
    assert overdue(_beat(("fit", 1.0, 100.0), ("features", 30.0, 5.0)), 0.0, grace_s=1.0) == "hard_kill_timeout"
    assert overdue(_beat(("predict", 60.0, 50.0)), 0.0, grace_s=1.0) == "predict_timeout"
    assert overdue(_beat(("fit", 10**9, None), ("model", 10**9, None)), 0.0) is None
    assert overdue(_beat(("fit", 10**9, float("inf"))), 0.0) is None


def test_an_item_without_a_heartbeat_is_killed_at_the_setup_deadline(tmp_path):
    clock = _Clock(tmp_path)

    assert clock.watch(_Process(), grace_s=5.0) == "hard_kill_timeout"
    assert clock.now == pytest.approx(1.1 * BUDGET.setup_s + 5.0, abs=1.5)
    assert clock.watch(_Process(looks=3)) is None


def test_the_time_between_fit_and_predict_has_the_setup_deadline_and_the_clocks_have_their_own(tmp_path):
    in_time = {
        2.0: _beat(("fit", 0.0, 100.0), at=2.0),
        90.0: _beat(("read_test", 0.0, None), at=90.0),
        95.0: _beat(("predict", 0.0, 50.0), at=95.0),
        120.0: _beat(("save", 0.0, None), at=120.0),
    }
    assert _Clock(tmp_path / "a", in_time).watch(_Process(looks=125), grace_s=5.0) is None

    stuck = _Clock(tmp_path / "b", {2.0: in_time[2.0], 90.0: _beat(("prepare_predict", 0.0, None), at=90.0)})
    assert stuck.watch(_Process(), grace_s=5.0) == "hard_kill_timeout"
    assert stuck.now == pytest.approx(90.0 + 1.1 * BUDGET.setup_s + 5.0, abs=2.5)

    slow = _Clock(tmp_path / "c", {2.0: in_time[2.0], 90.0: in_time[90.0], 95.0: in_time[95.0]})
    assert slow.watch(_Process(), grace_s=5.0) == "predict_timeout"
    assert slow.now == pytest.approx(95.0 + 1.1 * 50.0 + 5.0, abs=2.5)


def test_memory_a_stop_and_a_failing_renewal(tmp_path):
    gigabyte = 1024**3
    readings = iter([(10 * gigabyte, 64 * gigabyte)] * 3 + [(63.5 * gigabyte, 64 * gigabyte)] * 99)
    clock = _Clock(tmp_path)
    assert clock.watch(_Process(), memory=lambda: next(readings)) == "oom_host"
    assert clock.now == 3.0

    stop = threading.Event()
    stop.set()
    assert _Clock(tmp_path).watch(_Process(), stop=stop) == "preempted"

    seen = []

    def renew(beat):
        seen.append(beat)
        raise OSError("the store is away")

    clock = _Clock(tmp_path, {0.0: _beat(("fit", 0.0, 100.0))})
    assert clock.watch(_Process(looks=95), renew=renew, renew_s=30.0) is None
    assert len(seen) == 4, "a renewal that fails is tried again at the next one"


def test_the_exit_cause_of_a_process_that_left_no_record():
    assert cause_of_exit(75, killed_for_memory=False) == "infra"
    assert cause_of_exit(1, killed_for_memory=False) == "exception"
    assert cause_of_exit(-signal.SIGKILL, killed_for_memory=True) == "oom_host"
    assert cause_of_exit(-signal.SIGKILL, killed_for_memory=False) == "signal"
    assert cause_of_exit(-signal.SIGSEGV, killed_for_memory=True) == "signal"


# ------------------------------------------------------------------------------------- real item processes
def _launch(flow, item, **options):
    start = fork_in_own_session if item.method == "ForkToy" else start_in_own_session
    return launch(item, None, flow.store, start=start, local=flow.tmp / "local", owner="worker", **{**FAST, **options})


def _alive(pid: int) -> bool:
    return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE


def test_an_item_is_given_its_folders_from_the_root(flow, monkeypatch):
    """An item's process starts in its scratch folder, where a relative mirror would name another place."""
    seen = {}

    def start(work, env):
        seen.update(json.loads(work.spec.read_text()))
        raise KeyboardInterrupt

    monkeypatch.chdir(flow.tmp)
    with pytest.raises(KeyboardInterrupt):
        launch(flow.item(), "mirror", flow.store, local=flow.tmp / "local", stage_to="staged", start=start)

    assert (seen["mirror"], seen["stage_to"]) == (str(flow.tmp / "mirror"), str(flow.tmp / "staged"))
    assert seen["scratch"].startswith(str(flow.tmp / "local"))


@pytest.mark.parametrize("method", ["ForkToy", "FlowToy"])
def test_an_item_runs_in_its_own_process_and_its_folder_reaches_the_store(flow, method):
    item = flow.item(method=method)

    assert _launch(flow, item, lock_hash="lock-1", machine="machine-1") == "ok"

    record = flow.store.record(item)
    assert record.status == "ok"
    assert (record.versions.lock_hash, record.resources.machine) == ("lock-1", "machine-1")
    assert flow.store.status(item) == "done"
    assert not list((flow.tmp / "local").iterdir()), "the item's local files are removed"
    folder = flow.tmp / "back"
    for name in ("test.parquet", "record.json"):
        assert flow.storage.get(flow.store.key(item, name), folder / name)
    assert len(read_arrays(folder).pred_test.index) == 80
    beat = flow.store.read_json(flow.store.key(item, "heartbeat.json"))
    assert beat["owner"] == "worker"


def test_an_item_past_its_fit_deadline_is_killed_with_everything_it_started(flow):
    item = flow.item(7)
    started = time.monotonic()

    assert _launch(flow, item) == "failed"

    failure = flow.store.record(item).failure
    assert (failure.exit_cause, failure.stage) == ("hard_kill_timeout", "model")
    assert failure.exception["raised_by"] == "launcher"
    assert failure.budget_use["budget"]["fit_s"] == 1.0
    assert time.monotonic() - started < 15.0
    assert flow.orphan() is not None
    assert not _alive(flow.orphan()), "a process the item started in another session is killed too"
    assert flow.store.status(item) == "failed"


def test_a_slow_predict_and_a_slow_warmup_have_their_own_causes(flow):
    slow_predict, slow_warmup = flow.item(2), flow.item(3, setup_s=1.0)

    assert _launch(flow, slow_predict) == "failed"
    assert _launch(flow, slow_warmup) == "failed"

    failure = flow.store.record(slow_predict).failure
    assert (failure.exit_cause, failure.stage) == ("predict_timeout", "predict")
    failure = flow.store.record(slow_warmup).failure
    assert (failure.exit_cause, failure.stage) == ("hard_kill_timeout", "warmup")


def test_a_fresh_process_that_is_slow_to_start_is_killed_at_the_setup_deadline(flow):
    item = flow.item(method="FlowToy", setup_s=0.1)

    assert _launch(flow, item, grace_s=0.1) == "failed"

    failure = flow.store.record(item).failure
    assert (failure.exit_cause, failure.stage) == ("hard_kill_timeout", "setup")


def test_an_item_that_dies_is_a_signal_or_out_of_memory_when_the_kernel_killed_for_memory(flow, monkeypatch):
    by_signal, by_memory = flow.item(4), flow.item(4, fold=1)

    assert _launch(flow, by_signal) == "failed"
    kills = iter([3, 4])
    monkeypatch.setattr(launcher_module, "oom_kills", lambda: next(kills))
    assert _launch(flow, by_memory) == "failed"

    failure = flow.store.record(by_signal).failure
    assert (failure.exit_cause, failure.stage, failure.exception["type"]) == ("signal", "model", "exit:-9")
    assert flow.store.record(by_memory).failure.exit_cause == "oom_host"


def test_the_memory_guard_kills_an_item_as_out_of_memory(flow):
    item = flow.item(1, fit_s=600.0)
    gigabyte = 1024**3

    assert _launch(flow, item, memory=lambda: (63.9 * gigabyte, 64 * gigabyte)) == "failed"

    failure = flow.store.record(item).failure
    assert failure.exit_cause == "oom_host"
    # the record ends with what held the memory: the reading, the item's processes by what they run, the shared memory
    said = failure.exception["message"].splitlines()[-1]
    assert said.startswith("When the host was last nearly out of memory, 63.9 of 64.0 GB were in use. The item's ")
    assert "processes (1) held " in said and " GB, shared pages counted once (1 x " in said
    assert (
        said.endswith(" GB.") and "The shared memory of the host, a part of that where the item maps it, was " in said
    )


def test_the_note_of_what_holds_the_memory_groups_the_processes_by_what_they_run(monkeypatch):
    gigabyte = 1024**3

    def process(command: list[str], gb: float) -> SimpleNamespace:
        info = SimpleNamespace(pss=int(gb * gigabyte), rss=int(3 * gb * gigabyte))
        return SimpleNamespace(cmdline=lambda: command, name=lambda: "python", memory_full_info=lambda: info)

    def gone() -> list[str]:
        raise psutil.NoSuchProcess(1)

    alive = [
        *[process(["ray::_ray_fit"], 12.5) for _ in range(8)],
        process(["/venv/bin/python", "-P", "-m", "tabflow.item", "/scratch/item.json"], 0.6),
        process(["ray::_dystack"], 3.0),
        process(["/venv/bin/python", "-c", "from multiprocessing.resource_tracker import main"], 0.1),
        process(["/venv/lib/python3.12/site-packages/ray/core/src/ray/raylet/raylet", "--raylet_socket_name=x"], 0.2),
        process([], 0.01),
        SimpleNamespace(cmdline=gone),
    ]
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(shared=2 * gigabyte))

    said = launcher_module.held_memory(SimpleNamespace(alive=lambda: alive))

    assert said == (
        "The item's processes (13) held 103.9 GB, shared pages counted once (8 x ray::_ray_fit 100.0 GB, "
        "1 x ray::_dystack 3.0 GB, 1 x tabflow.item 0.6 GB, 1 x raylet 0.2 GB). The shared memory of the host, a "
        "part of that where the item maps it, was 2.0 GB."
    )


def test_what_holds_the_memory_is_noted_while_the_host_is_nearly_out_of_it():
    gigabyte, now, asked = 1024**3, [0.0], []
    readings = iter([(40.0, 64.0), (60.0, 64.0), (61.0, 64.0), (62.0, 64.0), (50.0, 64.0)])

    def describe() -> str:
        asked.append(now[0])
        return f"note {len(asked)}"

    seen = launcher_module.MemoryWatch(
        lambda: tuple(gb * gigabyte for gb in next(readings)), wall=lambda: now[0], describe=describe
    )
    for at in (0.0, 1.0, 2.0, 12.0, 13.0):
        now[0] = at
        seen()

    assert asked == [1.0, 12.0], "asked at a high reading, and not at every look"
    assert seen.note == "62.0 of 64.0 GB were in use. note 2", "the last note is kept after the memory is free again"

    def gone() -> str:
        raise psutil.NoSuchProcess(1)

    failing = launcher_module.MemoryWatch(lambda: (63.0 * gigabyte, 64.0 * gigabyte), describe=gone)
    assert failing() == (63.0 * gigabyte, 64.0 * gigabyte) and failing.note == ""


def test_a_worker_told_to_end_while_the_host_is_nearly_out_of_memory_records_out_of_memory(flow):
    """The memory monitor of a scheduler ends a job before the launcher's guard acts, and the worker sees a stop."""
    full, roomy = flow.item(1, fit_s=600.0), flow.item(1, fold=1, fit_s=600.0)
    gigabyte = 1024**3

    for item, used in ((full, 61.0), (roomy, 40.0)):
        stop = threading.Event()
        threading.Timer(1.0, stop.set).start()
        assert _launch(flow, item, stop=stop, memory=lambda used=used: (used * gigabyte, 64 * gigabyte)) == "failed"

    failure = flow.store.record(full).failure
    assert (failure.exit_cause, failure.exception["raised_by"]) == ("oom_host", "launcher")
    assert "nearly out of memory" in failure.exception["message"]
    assert "61.0 of 64.0 GB were in use. The " in failure.exception["message"]
    roomy_failure = flow.store.record(roomy).failure
    assert roomy_failure.exit_cause == "preempted", "a stop with memory to spare is a preemption"
    assert "were in use" not in roomy_failure.exception["message"]


def test_an_item_that_raises_writes_its_own_record_and_its_log_is_kept(flow):
    item = flow.item(5)

    assert _launch(flow, item) == "failed"

    failure = flow.store.record(item).failure
    assert (failure.exit_cause, failure.exception["raised_by"]) == ("exception", "method")
    assert "the toy was told to fail in fit" in failure.exception["message"]


def test_a_process_an_item_leaves_behind_is_killed_and_a_busy_gpu_fails_the_node(flow, monkeypatch):
    item, second = flow.item(6), flow.item(fold=1)
    monkeypatch.setattr(launcher_module, "GPU_FREE_S", 0.2)

    assert _launch(flow, item) == "ok"
    assert not _alive(flow.orphan())

    with pytest.raises(NodeNotCleanError, match="still holds memory"):
        _launch(flow, second, gpu=lambda: [4242])
    assert flow.store.status(second) == "done", "the item itself is committed before the node is failed"


def test_a_worker_that_is_told_to_stop_records_its_item_as_preempted(flow):
    item = flow.item(1, fit_s=600.0)
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()

    assert _launch(flow, item, stop=stop) == "failed"

    failure = flow.store.record(item).failure
    assert (failure.exit_cause, failure.stage) == ("preempted", "model")


def test_an_item_that_fails_while_its_worker_is_told_to_stop_is_preempted_and_a_finished_one_is_kept(flow, monkeypatch):
    stop = threading.Event()

    def ends_first(proc, folder, budget, **options):
        """The item ends by itself, as when the stop took Ray away from it, and the worker then sees the stop."""
        while proc.poll() is None:
            time.sleep(0.02)
        stop.set()

    monkeypatch.setattr(launcher_module, "watch", ends_first)
    raises, finishes = flow.item(5), flow.item(fold=1)

    assert _launch(flow, raises, stop=stop) == "failed"
    failure = flow.store.record(raises).failure
    assert (failure.exit_cause, failure.exception["raised_by"]) == ("preempted", "launcher")
    assert "told to end" in failure.exception["message"], "the error the item saw ends the message"

    assert _launch(flow, finishes, stop=stop) == "ok"
    assert flow.store.status(finishes) == "done"


def test_the_error_an_item_records_while_it_is_ended_gives_way_to_the_reason_it_was_ended(flow, monkeypatch):
    """Ray answers the request to end with a SystemExit inside the fit, which the item records as its own error."""

    def past_the_deadline(proc, folder, budget, **options):
        while proc.poll() is None:
            time.sleep(0.02)
        return "hard_kill_timeout"

    monkeypatch.setattr(launcher_module, "watch", past_the_deadline)
    raises, finishes = flow.item(5), flow.item(fold=1)

    assert _launch(flow, raises) == "failed"
    failure = flow.store.record(raises).failure
    assert (failure.exit_cause, failure.exception["raised_by"]) == ("hard_kill_timeout", "launcher")
    assert "it was ended (hard_kill_timeout)" in failure.exception["message"]

    assert _launch(flow, finishes) == "ok", "an item that finished before the request is kept"


def test_the_upload_of_a_finished_item_is_tried_again_and_a_store_that_stays_away_ends_the_worker(flow, monkeypatch):
    monkeypatch.setattr(launcher_module, "COMMIT_WAIT_S", 0.01)
    item, lost = flow.item(), flow.item(fold=1)
    puts = []

    def flaky_put(local, key, put=flow.storage.put):
        puts.append(key)
        if len(puts) == 1:
            raise OSError("one upload fails")
        put(local, key)

    monkeypatch.setattr(flow.storage, "put", flaky_put)
    assert _launch(flow, item) == "ok"
    assert flow.store.status(item) == "done"

    flow.storage.failing.add("put")
    with pytest.raises(OSError, match="fails every put"):
        _launch(flow, lost)
    assert flow.store.status(lost) == "running", "the lease runs out, and another worker takes the item"
    assert not list((flow.tmp / "local").iterdir())


def test_the_memory_a_method_is_told_lies_below_every_line_of_the_launcher():
    """A method at its share, with a worker next to it, is neither ended nor read as out of memory at a preemption."""
    from tabflow.launcher import HIGH_MEMORY, MEMORY_HEADROOM

    from tabarena.run.machine import METHOD_MEMORY

    sky_node = 0.95  # the Ray of a SkyPilot node ends a job from this share of the host's memory
    assert METHOD_MEMORY + 0.04 < HIGH_MEMORY < sky_node < 1 - MEMORY_HEADROOM


def test_the_memory_limit_of_an_item_is_the_one_of_its_cgroup(tmp_path, monkeypatch):
    """A SLURM job states its limit some folders above the cgroup of the process, not in the root of the tree."""
    import psutil
    from tabflow.memory import memory_use

    from tabarena.run import machine

    GB = 1024**3
    root = tmp_path / "cgroup"
    job = root / "system.slice" / "slurmstepd.scope" / "job_7"
    own = job / "step_0" / "user" / "task_0"
    own.mkdir(parents=True)
    (own / "memory.max").write_text("max\n")
    (job / "memory.max").write_text(f"{8 * GB}\n")
    (job / "memory.current").write_text(f"{3 * GB}\n")
    (job / "memory.stat").write_text(f"anon 5\ninactive_file {GB}\n")
    real = Path.read_text

    def read_text(path, *args, **kwargs):
        if str(path) == "/proc/self/cgroup":
            return "0::/system.slice/slurmstepd.scope/job_7/step_0/user/task_0\n"
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(machine, "CGROUP_ROOT", root)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 * GB, available=60 * GB))
    monkeypatch.delenv(machine.ENV_MEMORY, raising=False)
    found = machine.Machine.detect(tmp_path)
    assert found.memory_gb == 8.0 and found.method_memory_gb == 8.0 * machine.METHOD_MEMORY
    assert machine.memory_is_limited(found.method_memory_gb)
    assert memory_use() == (2.0 * GB, 8.0 * GB), "the use of the job without the file cache, against its limit"
    (job / "memory.max").write_text("max\n")  # no limit anywhere: the machine
    found = machine.Machine.detect(tmp_path)
    assert found.memory_gb == 64.0 and not machine.memory_is_limited(found.method_memory_gb)
    assert memory_use() == (4.0 * GB, 64.0 * GB)
    (root / "memory.max").write_text(f"{16 * GB}\n")  # a container: the limit is in the root of the tree it sees
    assert machine.Machine.detect(tmp_path).memory_gb == 16.0
