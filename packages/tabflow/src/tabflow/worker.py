"""The worker of one machine: it takes the next item from the queue and launches it, until none is left.

A worker runs on the machine of its items and ends with its job. It imports the methods of its queue once;
every computation happens in the item's process.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil

from tabarena.method import preload
from tabarena.method.registry import fallback_steps
from tabarena.method.settings import RESOURCE_CAUSES
from tabarena.run import Machine, code_sha, code_shas, lock_hash
from tabflow.launcher import NodeNotCleanError, fork_in_own_session, gpu_processes, launch, start_in_own_session
from tabflow.store import HEARTBEAT_FILE, MACHINES, ItemState, RunStore

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from tabarena.run import WorkBatch, WorkItem

RETRIED = ("infra", "preempted")
"""The exit causes whose items run again without anyone looking: the method had no part in them."""
MAX_ATTEMPTS = 3
"""The attempts of an item, the first one included."""
EXIT_DRAINED, EXIT_NOT_CLEAN, EXIT_SHARED, EXIT_GPU_LOST, EXIT_STOPPED = 0, 2, 4, 5, 143
SHARED_POLL_S = 30.0
"""Seconds between two looks of a worker that found its machine taken at whether the other worker has ended."""
STALE_MESSAGE = "The heartbeat stopped and the item left no record: its launcher or its machine is gone."
RESTARTED_MESSAGE = (
    "The heartbeat stopped and the item left no record. The job that ran it was started again by its scheduler, "
    "so its machine was taken away."
)
LEFT_BEHIND_MESSAGE = (
    "The item left no record, and the job that ran it was started again by its scheduler while the heartbeat "
    "was still fresh, so its machine was taken away."
)
SLURM_PREEMPTED_MESSAGE = (
    "The heartbeat stopped and the item left no record. SLURM's accounting states that the job was preempted."
)
REPEATED_LOSS_MESSAGE = (
    "The heartbeat stopped and the item left no record, {fit:.0f} s into its fit, where attempt {before} at the "
    "same fallback step lost its machine too ({before_fit:.0f} s). A machine that runs out of memory stops "
    "answering and is taken for a lost one; a loss at the same point twice is that, so the attempt counts as out "
    "of memory."
)
SAME_POINT_SHARE, SAME_POINT_MIN_S = 0.15, 60.0
"""Two lost attempts are at the same point of the fit when their fit times differ by at most this share of the
longer one, and both are at least this many seconds into it (a loss at the start is no point of the fit)."""


def runs_again(state: ItemState, max_attempts: int = MAX_ATTEMPTS) -> bool:
    """Whether a failed attempt is followed by another one: a cause in :data:`RETRIED`, a fallback step, or a rerun
    someone asked for.

    A cause in :data:`RETRIED` counts as long as the item has attempts left, counted from the attempt it was
    planned as or from the one a person asked for (:attr:`ItemState.since`). An attempt that moved the item to a
    later fallback step is no retry and is not counted, so a machine lost after two steps still gets its retries.
    An attempt that ran out of memory or of time (:data:`~tabarena.method.settings.RESOURCE_CAUSES`) is followed
    by one at the method's next fallback step while the method has one (:func:`falls_back`). A rerun that a
    person asked for (``tabflow rerun``) counts whatever the cause and the attempts before it.
    """
    steps = max(0, state.item.fallback - state.planned_fallback)
    return (
        state.rerun
        or falls_back(state)
        or (state.cause in RETRIED and state.item.attempt - state.since - steps + 1 < max_attempts)
    )


def falls_back(state: ItemState) -> bool:
    """Whether the next attempt of a failed one takes the method's next fallback step: the attempt ran out of
    memory or of time, and the method states a step after the one the attempt ran.
    """
    return state.cause in RESOURCE_CAUSES and state.item.fallback < fallback_steps(state.item.method)


def next_try(state: ItemState) -> WorkItem:
    """The attempt after a failed one: at the next fallback step after a failure on memory or time, else the same."""
    return state.item.fall_back() if falls_back(state) else state.item.retry()


class EnvironmentMismatchError(RuntimeError):
    """This environment is not the one the batch was planned for, or cannot compute on this machine."""


def check_environment(batch: WorkBatch) -> None:
    """Refuse to work on a batch that was planned for other packages or other code.

    Raises:
        EnvironmentMismatchError: The lock hash or the code sha of this environment differs from the batch's.
    """
    here = {"lock_hash": lock_hash(), "code_sha": code_sha()}
    planned = {"lock_hash": batch.lock_hash, "code_sha": batch.code_sha}
    if here != planned:
        raise EnvironmentMismatchError(
            f"The batch was planned for {planned} and this environment is {here} (code: {code_shas()}). "
            "Install the planned environment, or plan again."
        )


GPU_PROBE = """\
import sys

try:
    import torch
except ImportError:
    sys.exit(0)
promised = sys.argv[1:] == ["promised"]
if torch.version.cuda is None:
    sys.exit(f"torch {torch.__version__} is built without CUDA, and the launch gave this worker a GPU." if promised else 0)
if not torch.cuda.is_available():
    sys.exit(f"torch {torch.__version__} sees no GPU on this machine.")
for k in range(torch.cuda.device_count()):
    try:
        ones = torch.ones(64, 64, device=f"cuda:{k}")
        right = float((ones @ ones).sum()) == 64.0**3
        problem = "" if right else "a matrix product gave a wrong result"
    except Exception as error:
        problem = str(error).strip().splitlines()[0]
    if problem:
        built = " ".join(torch.cuda.get_arch_list())
        sys.exit(f"torch {torch.__version__} (kernels for {built}) on {torch.cuda.get_device_name(k)}: {problem}")
"""
"""What :func:`check_gpus` runs: a matrix product on every card torch sees.

No torch is no problem: nothing of the environment computes on a card through it. A build of torch without CUDA
is one only with the argument ``promised``, for a worker whose launch gave it a GPU.
"""


def check_gpus(*, promised: bool = False, run: Callable[..., Any] = subprocess.run, timeout_s: float = 600.0) -> None:
    """Refuse to work when the torch of this environment cannot compute on a GPU of this machine.

    A build of torch holds kernels for a list of GPU architectures. On a card outside of it the first
    operation of every item fails, and each failure reads like one of its method. The probe computes on every
    card in a process of its own, so the worker holds no CUDA state. An environment without torch passes.
    One whose torch is built without CUDA passes on a machine that happens to have a card and fails for a
    worker whose launch gave it one. A worker that is started by hand and shall leave the cards of its machine
    alone states that it has none (``TABARENA_GPUS=0``) and is not checked.

    Args:
        promised: The launch gave the worker a GPU, so its items are planned to compute on one.
        run: Runs the probe; ``subprocess.run`` by default.
        timeout_s: Seconds the probe may take.

    Raises:
        EnvironmentMismatchError: torch sees no GPU, has no CUDA where a GPU was promised, a product failed,
            or the probe did not end.
    """
    probe = [sys.executable, "-P", "-c", GPU_PROBE, *(["promised"] if promised else [])]
    try:
        done = run(probe, capture_output=True, text=True, timeout=timeout_s)
        said = (done.stderr.strip().splitlines() or [f"the probe ended with {done.returncode}"])[-1]
    except subprocess.TimeoutExpired:
        done, said = None, f"the probe did not end within {timeout_s:,.0f} seconds"
    if done is None or done.returncode:
        raise EnvironmentMismatchError(
            f"This environment cannot compute on the GPU of this machine: {said} Check that the driver and "
            "CUDA_VISIBLE_DEVICES show the card to torch, and that the build of torch is the one for this card "
            "(its CUDA tag, such as +cu129, names the wheel index); after another install, plan and launch "
            "again. A worker that shall not use the cards of its machine runs with TABARENA_GPUS=0."
        )


GPU_RECHECK_S = 120.0
"""Seconds the probe after an item may take; the card answered it before the first item."""


def gpu_lost(*, promised: bool = False, check: Callable[..., None] | None = None) -> str:
    """Why the GPU of this machine no longer computes, or ``""`` when it still does.

    A card can fail while the worker runs: the driver reports an unknown CUDA error to the item on it, and
    torch sees no GPU afterwards. A method that falls back to the CPU then runs every later item there, out of
    the plan, slower by an order of magnitude and with more memory. So the worker probes the card again after
    every item, before it claims the next one.

    Args:
        promised: The launch gave the worker a GPU.
        check: Probes the cards; :func:`check_gpus` by default.
    """
    try:
        (check or check_gpus)(promised=promised, timeout_s=GPU_RECHECK_S)
    except EnvironmentMismatchError as error:
        return str(error).split(" Check that", 1)[0]
    return ""


_RANK = "#"
"""What separates the id of a scheduler's job from the rank of a worker in it."""
_SKY_LAUNCH = re.compile(r"^sky-managed-[0-9-]+_")
"""The launch time at the start of a managed job's ``SKYPILOT_TASK_ID``."""


def worker_id(rank: int = 0) -> str:
    """The id a worker writes into its heartbeats: the job's id where a scheduler gives one, and its rank there.

    The rank follows the id of a scheduler's job, so that the workers a local launch starts inside one job
    differ.
    """
    env = os.environ
    if env.get("SKYPILOT_TASK_ID"):
        job = env["SKYPILOT_TASK_ID"]
    elif env.get("SLURM_ARRAY_JOB_ID"):
        job = f"slurm-{env['SLURM_ARRAY_JOB_ID']}_{env.get('SLURM_ARRAY_TASK_ID', '0')}"
    elif env.get("SLURM_JOB_ID"):
        job = f"slurm-{env['SLURM_JOB_ID']}"
    else:
        return f"{socket.gethostname()}-{os.getpid()}"
    return f"{job}{_RANK}{rank}"


def has_scheduler_id() -> bool:
    """Whether :func:`worker_id` is the id of a scheduler's job, which stays the same when the job starts again."""
    return any(os.environ.get(name) for name in ("SKYPILOT_TASK_ID", "SLURM_ARRAY_JOB_ID", "SLURM_JOB_ID"))


def same_worker(owner: str | None, worker: str) -> bool:
    """Whether a heartbeat of ``owner`` was written by the worker ``worker``, before or after a restart.

    The launch time at the start of a managed job's id is left out of the comparison: a SkyPilot that stamps a
    new one when it recovers a job still names the same job and task behind it.
    """
    return owner is not None and _SKY_LAUNCH.sub("", owner) == _SKY_LAUNCH.sub("", worker)


def slurm_job_state(owner: str, *, run: Callable[..., Any] = subprocess.run) -> str | None:
    """The state SLURM's accounting gives the job of a worker, such as ``PREEMPTED`` or ``NODE_FAIL``.

    Args:
        owner: A worker id as :func:`worker_id` makes it.
        run: Runs ``sacct``; ``subprocess.run`` by default.

    Returns:
        The first word of the job's state, or ``None`` for a worker of another backend and when ``sacct`` gives
        no answer.
    """
    if not owner.startswith("slurm-"):
        return None
    job = owner.removeprefix("slurm-").partition(_RANK)[0]
    command = ["sacct", "-X", "-n", "-P", "-j", job, "-o", "State"]
    try:
        out = run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    words = (out.stdout or "").split()
    return words[0] if out.returncode == 0 and words else None


GCE_MACHINE_TYPE = "http://metadata.google.internal/computeMetadata/v1/instance/machine-type"
"""Where a VM of Google Cloud states its machine type."""


def cloud_machine_type(timeout_s: float = 1.0) -> str:
    """The machine type of the Google Cloud VM this runs on, such as ``t2d-standard-16``; empty on any other machine."""
    import urllib.request

    request = urllib.request.Request(GCE_MACHINE_TYPE, headers={"Metadata-Flavor": "Google"})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
            return response.read().decode().rsplit("/", 1)[-1].strip()
    except (OSError, ValueError):
        return ""


def machine_profile(seconds: float = 10.0) -> dict[str, Any]:
    """The machine as a record points to it: its CPU, its size, and a micro-benchmark of ``seconds`` seconds.

    The benchmark counts how often one interpreter loop and one matrix product finish in half of the time
    each, on one core. Its numbers compare machines of one run; they are no measure of a method's speed.
    """
    import numpy as np

    model = platform.processor()
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        model = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), model)
    except OSError:
        pass
    machine = Machine.detect()

    def rate(step) -> float:
        done, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds / 2:
            step()
            done += 1
        return done / max(time.perf_counter() - start, 1e-9)

    matrix = np.random.default_rng(0).normal(size=(256, 256))
    profile = {
        "hostname": socket.gethostname(),
        "cpu_model": model,
        "cpus_logical": psutil.cpu_count(),
        "cpus_physical": psutil.cpu_count(logical=False),
        "cpus": machine.cpus,
        "memory_gb": machine.memory_gb,
        "gpus": machine.gpus,
        "gpu_memory_gb": machine.gpu_memory_gb,
        "instance_type": cloud_machine_type(),
        "python_loops_per_s": rate(lambda: sum(i * i for i in range(20_000))),
        "matrix_products_per_s": rate(lambda: matrix @ matrix),
    }
    text = f"{profile['hostname']}|{model}|{profile['cpus_logical']}|{profile['gpus']}"
    profile["id"] = f"{profile['hostname']}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"
    return profile


def machine_lock_path() -> Path | None:
    """The file a worker holds a lock on while it runs, so that no second worker works on its machine.

    Only a SkyPilot managed job gets one: each of its workers should have a machine to itself. SkyPilot
    gives two jobs of one launch the same machine when their cluster names on the cloud are the same (see
    :data:`tabflow.backends.SKY_NAME_LIMIT`), and the second then halves the memory the items of the first see.
    The local backend and SLURM put several workers on one machine on purpose.
    """
    return Path(tempfile.gettempdir()) / "tabflow-machine.lock" if os.environ.get("SKYPILOT_TASK_ID") else None


def hold_machine(path: str | Path, worker: str) -> tuple[int | None, str]:
    """Take the machine's lock for ``worker``.

    Returns:
        The file descriptor that holds the lock, which the worker keeps open until it ends, and ``worker``; or
        ``None`` and the worker that holds the lock. The lock goes with the process, even one that is killed.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = os.pread(fd, 4096, 0).decode(errors="replace").strip() or "another worker"
        os.close(fd)
        return None, holder
    os.ftruncate(fd, 0)
    os.pwrite(fd, worker.encode(), 0)
    return fd, worker


def wait_for_machine(path: str | Path, stop: threading.Event, poll_s: float = SHARED_POLL_S) -> None:
    """Wait without work until the worker that holds the machine's lock has ended, or until ``stop`` is set.

    A worker that found its machine taken waits rather than ending at once: SkyPilot tears the machine down
    when a job ends, and here that machine is the other worker's too, so the item it runs would be lost.
    """
    while not stop.wait(poll_s):
        fd, _ = hold_machine(path, "")
        if fd is not None:
            os.close(fd)
            return


def fork_certified(method: str) -> bool:
    """Whether the method's items may run in a fork of the worker."""
    from tabarena.method import method_entry, settings_of

    entry = method_entry(method)
    return bool(settings_of(entry.cls, entry.config(0)).fork_certified)


def fit_seconds(phases: Sequence[dict[str, Any]] | None) -> float | None:
    """How many seconds into its fit a heartbeat's open phases are; ``None`` outside the fit."""
    for phase in phases or []:
        if phase.get("phase") == "fit":
            return float(phase.get("elapsed_s") or 0.0)
    return None


def same_point(first: float | None, second: float | None) -> bool:
    """Whether two lost attempts ended at the same point of their fit (:data:`SAME_POINT_SHARE`)."""
    if first is None or second is None or min(first, second) < SAME_POINT_MIN_S:
        return False
    return abs(first - second) <= SAME_POINT_SHARE * max(first, second)


class Queue:
    """The items of a batch that nobody has run yet, claimed one at a time.

    A claim is the creation of the item's heartbeat in the store. An attempt whose heartbeat stopped gets its
    failure record here, and an attempt that failed for a cause in :data:`RETRIED`, or that a person asked to
    run again (``tabflow rerun``), runs again as the next one (:func:`runs_again`).

    A stopped heartbeat is recorded as ``oom_host`` when the attempt before it lost its machine at the same point
    of the fit (:meth:`repeated_loss`), as ``preempted`` in two cases, and as ``infra`` otherwise. The attempt
    belongs to this worker's own job, and the job has its id from a scheduler: such a job finds no stale attempt
    of its own unless the scheduler started it again, which SkyPilot does for a managed job after a preemption
    and SLURM for a requeued one. Or the attempt belongs to a SLURM job whose state in the accounting is
    ``PREEMPTED``.

    A worker that was started again does not wait for the heartbeat of the attempt it lost to age: a worker
    runs one item at a time, so an attempt with a fresh heartbeat of this worker's id that this queue did not
    claim is the one the machine was taken from, and it is recorded and run again at once. The id is the
    worker's alone when every worker of a job has its own rank, which each backend gives.

    Args:
        store: The store of the run.
        batch: The planned items; read from the store when ``None``.
        owner: The worker's id; :func:`worker_id` of ``rank`` when ``None``.
        rank: The worker's rank in its launch, which sets the group of items it starts at.
        methods: Only items of these methods.
        datasets: Only items of these datasets, for workers on a machine that only some tasks need.
        preemptible: Only items planned for such machines.
        machine: Only items planned for this machine tier; every tier when ``None``.
        max_attempts: The attempts an item gets before it stays failed.
        job_state: Reads the state of a SLURM job from its worker id.
        restartable: Whether ``owner`` stays the same when a scheduler starts the worker's job again;
            :func:`has_scheduler_id` when ``None``.
    """

    def __init__(
        self,
        store: RunStore,
        batch: WorkBatch | None = None,
        *,
        owner: str | None = None,
        rank: int = 0,
        methods: Sequence[str] | None = None,
        datasets: Sequence[str] | None = None,
        preemptible: bool | None = None,
        machine: str | None = None,
        max_attempts: int = MAX_ATTEMPTS,
        job_state: Callable[[str], str | None] = slurm_job_state,
        restartable: bool | None = None,
    ):
        self.store, self.batch = store, batch or store.batch()
        self.owner, self.rank, self.max_attempts = owner or worker_id(rank), rank, max_attempts
        self.job_state = job_state
        self.restartable = has_scheduler_id() if restartable is None else restartable
        self._claimed: set[str] = set()
        self.items = [
            item
            for item in self.batch.items
            if (methods is None or item.method in methods)
            and (datasets is None or item.task.name in datasets)
            and (preemptible is None or item.preemptible == preemptible)
            and (machine is None or item.machine == machine)
        ]

    @property
    def methods(self) -> list[str]:
        """The methods of the queue's items."""
        return sorted({item.method for item in self.items})

    def groups(self) -> list[list[WorkItem]]:
        """The items by method and dataset, starting at a group that depends on the worker's rank."""
        groups: dict[tuple[str, str], list[WorkItem]] = {}
        for item in self.items:
            groups.setdefault((item.method, item.task.name), []).append(item)
        ordered = list(groups.values())
        start = self.rank % max(len(ordered), 1)
        return ordered[start:] + ordered[:start]

    def lost(self, state: ItemState) -> tuple[str, str]:
        """Why an attempt without a record ended: the exit cause and the message of its record.

        Args:
            state: The attempt, with a heartbeat that stopped or one that :meth:`left_behind` holds.
        """
        repeated = self.repeated_loss(state.item)
        if repeated is not None:
            return "oom_host", repeated
        owner = self.store.owner(state.item)
        if self.restartable and same_worker(owner, self.owner):
            return "preempted", RESTARTED_MESSAGE if state.status == "stale" else LEFT_BEHIND_MESSAGE
        if owner is not None and (self.job_state(owner) or "").startswith("PREEMPTED"):
            return "preempted", SLURM_PREEMPTED_MESSAGE
        return "infra", STALE_MESSAGE

    def repeated_loss(self, item: WorkItem) -> str | None:
        """The message of a lost attempt that lost its machine at the same point of its fit as the attempt before
        it, at the same fallback step; ``None`` otherwise.

        A spot preemption comes at any time, so two in a row at the same second of a fit are rare: in a run of
        19,107 items with 137 lost attempts, the four items that lost two attempts in a row lost them at fit
        times far apart (4,445 and 6,469 s, 6,125 and 2,250 s, ...). A host
        that runs out of memory faster than any look at it can act freezes, its scheduler takes it for lost and
        starts the job again, and the next attempt freezes at the same point. Such an attempt is recorded as out
        of memory, so the next one takes the method's next fallback step (:func:`falls_back`).
        """
        if item.attempt == 0:
            return None
        beat = self.store.read_json(self.store.key(item, HEARTBEAT_FILE)) or {}
        before = self.store.record(dataclasses.replace(item, attempt=item.attempt - 1))
        if before is None or before.failure is None or before.failure.exit_cause not in RETRIED:
            return None
        if (before.failure.exception or {}).get("raised_by") != "launcher":
            return None
        step = (beat.get("item") or {}).get("fallback", item.fallback)
        fit, before_fit = fit_seconds(beat.get("open")), fit_seconds((before.failure.budget_use or {}).get("open"))
        if before.item.fallback != step or not same_point(fit, before_fit):
            return None
        return REPEATED_LOSS_MESSAGE.format(fit=fit, before=item.attempt - 1, before_fit=before_fit)

    def left_behind(self, state: ItemState) -> bool:
        """Whether a running attempt is one this worker held before its scheduler started its job again."""
        if state.status != "running" or not self.restartable or state.item.key in self._claimed:
            return False
        return same_worker(self.store.owner(state.item), self.owner)

    def next_attempt(self, state: ItemState) -> WorkItem | None:
        """The attempt to run for a planned item in ``state``, or ``None`` when it has none to run."""
        item = state.item
        if state.status == "missing":
            return item
        cause = state.cause
        if state.status == "stale" or self.left_behind(state):
            lost_cause, message = self.lost(state)
            self.store.fail_stale(item, message, cause=lost_cause)
            record = self.store.record(item)
            if record is None or record.failure is None:
                return None
            cause = record.failure.exit_cause
            item = dataclasses.replace(item, fallback=record.item.fallback)  # the step the lost attempt ran
        elif state.status != "failed":
            return None
        failed = dataclasses.replace(state, item=item, cause=cause)
        if runs_again(failed, self.max_attempts):
            return next_try(failed)
        return None

    def claim_in(self, group: Sequence[WorkItem]) -> WorkItem | None:
        """Claim one attempt of a group, from a fresh look at the store."""
        for state in self.store.scan(group):
            item = self.next_attempt(state)
            if item is not None and self.store.claim(item, self.owner):
                self._claimed.add(item.key)
                return item
        return None

    def __iter__(self) -> Iterator[WorkItem]:
        """Claimed attempts, until a pass over every group finds nothing to claim."""
        claimed = True
        while claimed:
            claimed = False
            for group in self.groups():
                while (item := self.claim_in(group)) is not None:
                    claimed = True
                    yield item


def work(
    queue: Queue,
    mirror: str | Path | None,
    store: RunStore | None = None,
    *,
    local: Path | None = None,
    verify_environment: bool = True,
    gpus: int = 0,
    benchmark_s: float = 10.0,
    handle_signals: bool = True,
    machine_lock: str | Path | None = None,
    **launching: Any,
) -> int:
    """Run the items of a queue on this machine, one process per item.

    Args:
        queue: The queue to take items from.
        mirror: The run mirror that ``prepare`` filled; ``None`` when every task is read by its path.
        store: The run store; the queue's when ``None``.
        local: The worker's folder on local disk.
        verify_environment: Compare this environment with the batch before the first item, and compute on the
            GPUs of the machine (:func:`check_gpus`) before the first item and after every item
            (:func:`gpu_lost`). Off only in development: records of an environment that was not planned cannot
            be told apart later.
        gpus: The GPUs the launch gave the worker. With one or more, the torch of the environment has to
            compute on them, so a build without CUDA and a machine without a card both end the worker. With
            0 the cards the machine has are checked all the same, and a build without CUDA passes.
        benchmark_s: Seconds of the machine's micro-benchmark.
        handle_signals: End the running item as preempted when the worker gets SIGTERM or SIGINT.
        machine_lock: The file whose lock keeps a second worker off the machine; :func:`machine_lock_path`
            when ``None``, which has one only in a SkyPilot managed job. A worker that finds it locked takes no
            items, waits until the other worker has ended, and ends with 4.
        **launching: Options of :func:`tabflow.launcher.launch`. A ``stop`` event ends the worker when it is
            set, as a signal does.

    Returns:
        0 when the queue is drained, 143 when the worker was told to end, 2 when the GPU was not free after
        an item, 4 when another worker had the machine, 5 when the GPU failed the probe after an item.
    """
    store = store or queue.store
    stop = launching.pop("stop", None) or threading.Event()
    if handle_signals:
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: stop.set())
    lock = machine_lock if machine_lock is not None else machine_lock_path()
    held = None
    if lock is not None:
        held, holder = hold_machine(lock, queue.owner)
        if held is None:
            print(
                f"tabflow: the worker {holder} already runs on this machine ({socket.gethostname()}), so this "
                f"worker ({queue.owner}) takes no items. It waits until the other one has ended and ends then.",
                flush=True,
            )
            wait_for_machine(lock, stop)
            return EXIT_STOPPED if stop.is_set() else EXIT_SHARED
    try:
        if verify_environment:
            check_environment(queue.batch)
        profile = machine_profile(benchmark_s)
        store.write_json(f"{MACHINES}/{profile['id']}.json", profile, once=True)
        asks_gpus = verify_environment and bool(profile["gpus"] or gpus)
        if asks_gpus:
            check_gpus(promised=bool(gpus))
        preload(queue.methods)
        options = {
            "local": local,
            "owner": queue.owner,
            "stop": stop,
            "lock_hash": queue.batch.lock_hash,
            "machine": profile["id"],
            "gpu": gpu_processes if profile["gpus"] else None,
            **launching,
        }
        for item in queue:
            start = fork_in_own_session if fork_certified(item.method) else start_in_own_session
            try:
                launch(item, mirror, store, start=start, **options)
            except NodeNotCleanError as error:
                print(f"tabflow: {error} The worker ends here.", flush=True)
                return EXIT_NOT_CLEAN
            if stop.is_set():
                return EXIT_STOPPED
            if asks_gpus and (lost := gpu_lost(promised=bool(gpus))):
                print(f"tabflow: {lost} The worker takes no more items and ends here.", flush=True)
                return EXIT_GPU_LOST
        return EXIT_DRAINED
    finally:
        if held is not None:
            os.close(held)
