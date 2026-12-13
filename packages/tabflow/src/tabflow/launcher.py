"""One item in its own process, with a deadline per phase enforced from outside the process.

:func:`launch` starts the item in a session of its own, reads the heartbeat the item writes to know which
phase it is in, and kills the whole session when a phase runs past its deadline, the machine runs out of
memory, or the worker is told to stop. An item that ends without a record gets its failure record here.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import psutil

from tabarena.run import deadline, read_heartbeat, record_failure
from tabarena.run.budget import GRACE_S
from tabarena.run.environment import THREAD_ENV
from tabarena.run.item import RECORD_FILE
from tabarena.run.machine import ENV_MACHINE, GB
from tabarena.run.recorder import CLOCKS, ENV_LOCK_HASH, HEARTBEAT_S
from tabflow.item import EXIT_STAGE
from tabflow.memory import memory_use, oom_kills

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from tabarena.run import Budget, WorkItem
    from tabflow.store import RunStore

HIGH_MEMORY = 0.9
"""The share of its memory limit from which a host counts as nearly out of memory."""
HIGH_MEMORY_RECENT_S = 30.0
"""A worker that is told to end within this many seconds of such a reading was ended for memory."""
HIGH_MEMORY_NOTE_S = 10.0
"""Seconds between two notes of what holds the memory, while the host is nearly out of it."""
POLL_S = 1.0
"""Seconds between two looks at an item's process and heartbeat."""
TERM_GRACE_S = 10.0
"""Seconds an item's processes get between the request to end and the kill."""
MEMORY_HEADROOM = 0.02
"""An item is killed for memory when less than this share of the limit is free, or less than a gigabyte."""
GPU_FREE_S = 15.0
"""Seconds the GPU may take to be free after an item's processes are gone."""
LOG_TAIL = 4_000
COMMIT_TRIES, COMMIT_WAIT_S = 3, 5.0
"""How often the upload of a finished item is tried, and the seconds between two tries."""


class NodeNotCleanError(RuntimeError):
    """An item's processes are gone and the GPU still holds memory: the worker must not start another item."""


class Process(Protocol):
    """What the launcher needs from an item's process, started fresh or forked."""

    pid: int
    returncode: int | None

    def poll(self) -> int | None:
        """The exit code, or ``None`` while it runs."""


@dataclass(frozen=True)
class ItemWork:
    """The local files of one attempt on a worker; removed when the attempt ends."""

    root: Path
    item: WorkItem

    @classmethod
    def create(cls, local: Path, item: WorkItem) -> ItemWork:
        """A new folder for an attempt below the worker's local folder."""
        local.mkdir(parents=True, exist_ok=True)
        work = cls(Path(tempfile.mkdtemp(dir=local, prefix="i")), item)
        for folder in (work.out, work.scratch, work.tmp):
            folder.mkdir()
        return work

    @property
    def out(self) -> Path:
        """The results folder of the item's process."""
        return self.root / "out"

    @property
    def folder(self) -> Path:
        """The item's folder: heartbeat, arrays, record."""
        return self.out / self.item.method / self.item.key

    @property
    def log(self) -> Path:
        """What the item's process printed."""
        return self.root / "log.txt"

    @property
    def spec(self) -> Path:
        """The file the item's process is started with."""
        return self.root / "item.json"

    @property
    def scratch(self) -> Path:
        """Local disk for the method."""
        return self.root / "s"

    @property
    def tmp(self) -> Path:
        """The temporary folder of the item's processes, Ray's included."""
        return self.root / "t"


def child_env(work: ItemWork, *, lock_hash: str = "", machine: str = "") -> dict[str, str]:
    """The environment of an item's process: this one, with its own temporary folder and without thread caps."""
    env = {name: value for name, value in os.environ.items() if name not in THREAD_ENV}
    env.update(TMPDIR=str(work.tmp), PYTHONUNBUFFERED="1")
    if lock_hash:
        env[ENV_LOCK_HASH] = lock_hash
    if machine:
        env[ENV_MACHINE] = machine
    return env


def start_in_own_session(work: ItemWork, env: dict[str, str]) -> Process:
    """Start the item in a fresh interpreter that leads a session of its own."""
    with work.log.open("ab") as log:
        return subprocess.Popen(  # noqa: S603
            [sys.executable, "-P", "-m", "tabflow.item", str(work.spec)],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=work.scratch,
            start_new_session=True,
        )


class Forked:
    """A forked item process, with the two calls of ``subprocess.Popen`` the launcher uses."""

    def __init__(self, pid: int):
        self.pid, self.returncode = pid, None

    def poll(self) -> int | None:
        """The exit code as ``Popen`` reports it (negative for a signal), or ``None`` while it runs."""
        if self.returncode is None:
            try:
                pid, status = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                pid, status = self.pid, 0
            if pid == self.pid:
                self.returncode = os.waitstatus_to_exitcode(status)
        return self.returncode


def fork_in_own_session(work: ItemWork, env: dict[str, str]) -> Process:
    """Fork the worker for the item: no interpreter start and no imports.

    Only for a worker that has imported and computed nothing else: thread pools and a CUDA context do not
    survive a fork. The child leads its own session, as a fresh process does.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid:
        return Forked(pid)
    code = 70
    try:
        os.setsid()
        log = os.open(work.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(log, 1)
        os.dup2(log, 2)
        sys.stdout = sys.stderr = os.fdopen(os.dup(log), "w", buffering=1)  # the worker's may write elsewhere
        os.environ.clear()
        os.environ.update(env)
        tempfile.tempdir = None
        os.chdir(work.scratch)
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, signal.SIG_DFL)
        from tabflow.item import main

        code = main([str(work.spec)])
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def adopt_orphans() -> bool:
    """Make this process the parent of every descendant whose own parent ends (Linux's child subreaper).

    A process that an item starts in a session of its own would otherwise be handed to the init process when
    the item ends, where nothing ties it to the item any more. ``False`` where the system has no such call.
    """
    try:
        import ctypes

        return ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    except (OSError, AttributeError):
        return False


def _descendants(pid: int) -> dict[int, float]:
    found = {}
    with contextlib.suppress(psutil.Error):
        for child in psutil.Process(pid).children(recursive=True):
            with contextlib.suppress(psutil.Error):
                found[child.pid] = child.create_time()
    return found


class Tree:
    """The processes an item started: its descendants as seen while it ran, and what it left to the launcher.

    Create it before the item starts. The launcher adopts orphans, so a process that outlives the item becomes
    a descendant of the launcher, and every descendant the launcher did not have before belongs to the item.
    """

    def __init__(self):
        adopt_orphans()
        self.before = _descendants(os.getpid())
        self.seen: dict[int, float] = {}

    def update(self) -> None:
        """Note the descendants of this moment that the launcher did not have before the item."""
        now = _descendants(os.getpid())
        self.seen.update({pid: created for pid, created in now.items() if self.before.get(pid) != created})

    def alive(self, *, but: int | None = None) -> list[psutil.Process]:
        """The item's processes that still run, without the process ``but``."""
        self.update()
        found = []
        for pid, created in self.seen.items():
            with contextlib.suppress(psutil.Error):
                process = psutil.Process(pid)
                if pid != but and process.create_time() == created and process.status() != psutil.STATUS_ZOMBIE:
                    found.append(process)
        return found

    def reap(self) -> None:
        """Collect the exit status of adopted processes that have ended, so none stays as a zombie."""
        for pid in self.seen:
            with contextlib.suppress(OSError):
                os.waitpid(pid, os.WNOHANG)


def overdue(beat: dict[str, Any] | None, now: float, *, grace_s: float = GRACE_S) -> str | None:
    """The exit cause when an open phase of a heartbeat is past its deadline at ``now``, else ``None``.

    A phase is past its deadline at the point where the item itself would raise for it: 1.1 times the limit
    it was opened with, plus the grace.
    """
    if not beat:
        return None
    written = beat.get("time")
    since = 0.0 if written is None else max(0.0, now - float(written))
    for phase in beat.get("open") or []:
        over = deadline(phase.get("limit_s"), grace_s=grace_s)
        if over is not None and float(phase.get("elapsed_s") or 0.0) + since > over:
            return "predict_timeout" if phase.get("phase") == "predict" else "hard_kill_timeout"
    return None


def held_memory(tree: Tree, groups: int = 4) -> str:
    """Which of an item's processes hold its memory, as a sentence for the record of an item that ran out of it.

    Processes are grouped by what they run (the folds of a bag are one group). A page that several processes map
    is counted once where the system tells its share per process (PSS): the pages of forked workers and of an
    object store would count once per process otherwise. The shared memory of the host, where an object store
    lives, is named next to it, and is part of the sum as far as the item maps it.
    """
    held: dict[str, list[int]] = {}
    for process in tree.alive():
        with contextlib.suppress(psutil.Error):
            command = process.cmdline() or [process.name()]
            name = command[command.index("-m") + 1] if "-m" in command[:-1] else Path(command[0]).name
            info = process.memory_full_info() if hasattr(process, "memory_full_info") else process.memory_info()
            held.setdefault(name[:40], []).append(getattr(info, "pss", info.rss))
    largest = sorted(held.items(), key=lambda group: -sum(group[1]))[:groups]
    named = ", ".join(f"{len(sizes)} x {name} {sum(sizes) / GB:.1f} GB" for name, sizes in largest)
    total, count = sum(sum(sizes) for sizes in held.values()), sum(len(sizes) for sizes in held.values())
    shared = getattr(psutil.virtual_memory(), "shared", 0)
    return (
        f"The item's processes ({count}) held {total / GB:.1f} GB, shared pages counted once ({named}). The "
        f"shared memory of the host, a part of that where the item maps it, was {shared / GB:.1f} GB."
    )


class MemoryWatch:
    """A memory reader that remembers when the host was last nearly out of memory, and what held the memory then.

    A scheduler with a memory monitor of its own ends a job before the launcher's guard acts: the Ray of a
    SkyPilot node kills the job's process above 95 percent of the host's memory and starts it again. The worker
    is then told to end as for a preemption, and a recent reading near the limit tells the two apart.

    ``describe`` says what holds the memory. It is asked while the host is nearly out of memory, and its last
    answer is the ``note`` that the record of an item that ran out of memory ends with.
    """

    def __init__(
        self,
        read: Callable[[], tuple[float, float]],
        wall: Callable[[], float] = time.time,
        describe: Callable[[], str] | None = None,
    ):
        self.read, self.wall, self.describe = read, wall, describe
        self.high_at: float | None = None
        self.note, self._noted_at = "", float("-inf")

    def __call__(self) -> tuple[float, float]:
        used, limit = self.read()
        if used >= HIGH_MEMORY * limit:
            self.high_at = self.wall()
            if self.describe is not None and self.high_at - self._noted_at >= HIGH_MEMORY_NOTE_S:
                self._noted_at = self.high_at
                with contextlib.suppress(Exception):  # a process that is gone must not end the item
                    self.note = f"{used / GB:.1f} of {limit / GB:.1f} GB were in use. {self.describe()}"
        return used, limit

    def recently_high(self) -> bool:
        """Whether a reading of the last :data:`HIGH_MEMORY_RECENT_S` seconds was near the limit."""
        return self.high_at is not None and self.wall() - self.high_at <= HIGH_MEMORY_RECENT_S


def watch(
    proc: Process,
    folder: Path,
    budget: Budget,
    *,
    renew: Callable[[dict[str, Any] | None], None] | None = None,
    stop: threading.Event | None = None,
    tree: Tree | None = None,
    memory: Callable[[], tuple[float, float]] | None = memory_use,
    poll_s: float = POLL_S,
    renew_s: float = HEARTBEAT_S,
    grace_s: float = GRACE_S,
    wall: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    """Wait for an item's process. Returns why it must be killed, or ``None`` when it ended by itself.

    Args:
        proc: The item's process.
        folder: The item's local folder, where it writes its heartbeat.
        budget: The item's limits.
        renew: Called with the item's last heartbeat every ``renew_s`` seconds: the lease on the item.
        stop: Set when the worker is told to end; the item then counts as preempted.
        tree: Notes the item's descendants for the clean-up.
        memory: Bytes in use and their limit; ``None`` switches the memory guard off.
        poll_s: Seconds between two looks.
        renew_s: Seconds between two renewals.
        grace_s: The grace of every deadline; the item raises for its own phases with the default.
        wall: The clock, in seconds since the epoch: the one the item's heartbeat uses.
        sleep: Waits between two looks.

    Returns:
        ``hard_kill_timeout`` when a phase with a limit is past its deadline, or when the item spent longer
        than the set-up deadline outside its fit and predict clocks in one stretch (staging and warm-up before
        the fit, loading between fit and predict, scoring and saving after it); ``predict_timeout`` for the
        predict clock; ``oom_host`` when the memory is used up; ``preempted`` when the worker is told to end.
    """
    off_clock_since: float | None = wall()
    renewed = float("-inf")
    while proc.poll() is None:
        now = wall()
        if stop is not None and stop.is_set():
            return "preempted"
        beat = read_heartbeat(folder)
        cause = overdue(beat, now, grace_s=grace_s)
        if cause is not None:
            return cause
        if any(phase.get("phase") in CLOCKS for phase in (beat or {}).get("open") or []):
            off_clock_since = None
        else:
            off_clock_since = now if off_clock_since is None else off_clock_since
            if now - off_clock_since > deadline(budget.setup_s, grace_s=grace_s):
                return "hard_kill_timeout"
        if memory is not None:
            used, limit = memory()
            if limit - used < min(MEMORY_HEADROOM * limit, 1024**3):
                return "oom_host"
        if tree is not None:
            tree.update()
        if renew is not None and now - renewed >= renew_s:
            renewed = now
            with contextlib.suppress(Exception):  # a storage error must not end the item; the next renewal retries
                renew(beat)
        sleep(poll_s)
    return None


def kill_group(proc: Process, tree: Tree | None = None, *, grace_s: float = TERM_GRACE_S) -> None:
    """End the item's session and every process it started: a request first, the kill after the grace."""

    def others() -> list[psutil.Process]:
        return tree.alive(but=proc.pid) if tree is not None else []

    for number in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, number)
        for process in others():
            with contextlib.suppress(psutil.Error):
                process.send_signal(number)
        until = time.monotonic() + grace_s
        while (proc.poll() is None or others()) and time.monotonic() < until:
            time.sleep(0.05)
        if proc.poll() is not None and not others():
            break
    if tree is not None:
        tree.reap()


def gpu_processes() -> list[int]:
    """The processes that hold GPU memory on this machine, from ``nvidia-smi``."""
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=30, check=True).stdout  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(line) for line in out.split() if line.strip().isdigit()]


def clean_up(
    work: ItemWork, proc: Process, tree: Tree | None = None, *, gpu: Callable[[], list[int]] | None = None
) -> None:
    """Leave the machine as the item found it: no process of the item, no local file, a free GPU.

    Args:
        work: The attempt's local files, which are removed.
        proc: The item's process.
        tree: The item's descendants as noted while it ran.
        gpu: Lists the processes that hold GPU memory; ``None`` on a machine without a GPU.

    Raises:
        NodeNotCleanError: A process still holds GPU memory.
    """
    kill_group(proc, tree, grace_s=2.0)
    shutil.rmtree(work.root, ignore_errors=True)
    if gpu is None:
        return
    until = time.monotonic() + GPU_FREE_S
    while (holders := gpu()) and time.monotonic() < until:
        time.sleep(1.0)
    if holders:
        raise NodeNotCleanError(f"The GPU still holds memory of the processes {holders} after {work.item.key}.")


def cause_of_exit(returncode: int, *, killed_for_memory: bool) -> str:
    """The exit cause of an item's process that ended by itself and left no record."""
    if returncode == EXIT_STAGE:
        return "infra"
    if returncode < 0:
        return "oom_host" if returncode == -signal.SIGKILL and killed_for_memory else "signal"
    return "exception"


def tail(path: Path, chars: int = LOG_TAIL) -> str:
    """The end of a log."""
    try:
        with path.open("rb") as file:
            file.seek(max(0, path.stat().st_size - chars))
            return file.read().decode(errors="replace")
    except OSError:
        return ""


def _commit(store: RunStore, item: WorkItem, work: ItemWork, owner: str) -> str:
    """Upload the item's folder, with the lease renewed first and a failed upload tried again."""
    for attempt in range(COMMIT_TRIES):
        try:
            store.beat(item, owner, read_heartbeat(work.folder))
            return store.commit(item, work.folder, log=work.log)
        except OSError:
            if attempt + 1 == COMMIT_TRIES:
                raise
            time.sleep(COMMIT_WAIT_S)
    raise AssertionError("unreachable")


def launch(
    item: WorkItem,
    mirror: str | Path | None,
    store: RunStore,
    *,
    start: Callable[[ItemWork, dict[str, str]], Process] = start_in_own_session,
    local: Path | None = None,
    owner: str = "",
    stage_to: str | Path | None = None,
    stop: threading.Event | None = None,
    lock_hash: str = "",
    machine: str = "",
    gpu: Callable[[], list[int]] | None = None,
    **watching: Any,
) -> str:
    """Run one claimed item in its own process and commit its folder to the store.

    An item that failed by the time its worker was told to end is recorded as preempted, whatever its own
    record says. What ends a worker often ends what the item runs on first, such as the processes of Ray, and
    the item then reports the error it saw, which says nothing about the method. That error ends the message of
    the record. When the host was nearly out of memory just before, the item is recorded as out of memory
    instead: a memory monitor of the scheduler ended the worker, and another attempt would end the same way.

    Args:
        item: The claimed attempt.
        mirror: The run mirror; ``None`` when the item's task is read by its path.
        store: The run store.
        start: Starts the item's process: a fresh interpreter, or a fork of the worker.
        local: The worker's folder on local disk; the temporary folder when ``None``.
        owner: The worker's id, written into the heartbeat.
        stage_to: A local folder the item's task is copied to before it is read; the mirror is read in place
            when ``None``.
        stop: Set when the worker is told to end.
        lock_hash: The environment's hash, which the item writes into its record.
        machine: The id of the machine profile, which the item writes into its record.
        gpu: Lists the processes that hold GPU memory, for the check after the item.
        **watching: Options of :func:`watch`.

    Returns:
        The status of the item's record, ``ok`` or ``failed``.

    Raises:
        NodeNotCleanError: The GPU is not free after the item.
    """
    work = ItemWork.create(local or Path(tempfile.gettempdir()) / f"tabflow-{os.getpid()}", item)
    # The item's process starts in its scratch folder, so a folder the worker was given relative to its own
    # is named from the root.
    spec = {
        "item": item.to_dict(),
        "mirror": None if mirror is None else str(Path(mirror).resolve()),
        "out": str(work.out),
        "stage_to": None if stage_to is None else str(Path(stage_to).resolve()),
        "scratch": str(work.scratch),
    }
    work.spec.write_text(json.dumps(spec))
    kills_before = oom_kills()
    tree = Tree()
    read_memory = watching.get("memory", memory_use)
    seen = None
    if read_memory is not None:
        seen = MemoryWatch(read_memory, watching.get("wall", time.time), describe=lambda: held_memory(tree))
        watching = {**watching, "memory": seen}
    proc = start(work, child_env(work, lock_hash=lock_hash, machine=machine))
    try:
        cause = watch(
            proc,
            work.folder,
            item.budget,
            renew=lambda beat: store.beat(item, owner, beat),
            stop=stop,
            tree=tree,
            **watching,
        )
        if cause is not None:
            kill_group(proc, tree)
        record, said = work.folder / RECORD_FILE, ""
        # Why the launcher ended the item, if it did. An item that is asked to end can still write a record of
        # the error it saw then (Ray turns the request into a SystemExit inside the fit), and that error is the
        # effect of the request, so the launcher's reason is the one that is recorded.
        ended_for = "preempted" if stop is not None and stop.is_set() else cause
        why = "its worker was told to end" if ended_for == "preempted" else f"it was ended ({ended_for})"
        if ended_for == "preempted" and seen is not None and seen.recently_high():
            ended_for = cause = "oom_host"
            why = "its worker was told to end while the host was nearly out of memory"
            said = f"\nThe item is recorded as out of memory, as {why}."
        if ended_for is not None and record.is_file():
            own = json.loads(record.read_text())
            if own["status"] != "ok":
                error = (own.get("failure") or {}).get("exception") or {}
                said = f"\nThe item failed as {why}: {error.get('type')}: {error.get('message')}"
                record.unlink()
                cause = ended_for
        if not record.is_file():
            if cause is None:
                kills = oom_kills()
                by_kernel = kills is not None and kills_before is not None and kills > kills_before
                cause = cause_of_exit(proc.returncode or 0, killed_for_memory=by_kernel)
            code = proc.returncode if proc.returncode is not None else -1
            said = said[:1_000]
            if cause == "oom_host" and seen is not None and seen.note:
                said += f"\nWhen the host was last nearly out of memory, {seen.note}"[:600]
            record_failure(item, cause, code, tail(work.log) + said, store=work.out)
        return _commit(store, item, work, owner)
    finally:
        clean_up(work, proc, tree, gpu=gpu)
