"""The run store: one folder per run, with the batch, a file per launch and machine, and a folder per item.

```text
batch.json
launches/<id>.json            backend, lock hash, code shas: written at each launch
machines/<id>.json            CPU model, micro-benchmark: written once per VM or job
items/<method>/<item key>/
    heartbeat.json            the claim, then the phase and progress while the item runs
    test.parquet  fit.parquet  children.parquet  info.json
    failed                    written before the record of a failed attempt: its files are no result
    record.json               written last: its presence is the commit
    rerun.json                next to the record of a failed attempt: the item runs once more, and why
```

An item is claimed by creating its heartbeat, which only one worker can do. The launcher renews it while
the item's process lives, so a heartbeat that stopped without a record means the machine is gone.
"""

from __future__ import annotations

import contextlib
import functools
import json
import re
import socket
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tabarena.run import RunRecord, WorkBatch, WorkItem, item_status, record_failure
from tabarena.run.arrays import TEST_FILE
from tabarena.run.item import HEARTBEAT_FILE, RECORD_FILE
from tabflow.storage import Storage, open_storage

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

BATCH_FILE, ITEMS, LAUNCHES, MACHINES = "batch.json", "items", "launches", "machines"
FAILED_FILE = "failed"
"""Written before the record of a failed attempt. A scan takes an attempt with a record and test predictions for
done without reading the record, and an attempt can fail after it wrote its test predictions."""
RERUN_FILE = "rerun.json"
"""Next to the record of a failed attempt: a person asked for one more attempt of the item."""
LOG_FILE = "log.txt"
LOG_BYTES = 1_000_000
"""The end of a failed item's log that is kept next to its record."""
_ATTEMPT = re.compile(r"/a(\d+)$")


@dataclass(frozen=True)
class ItemState:
    """What the store says about a planned item."""

    item: WorkItem
    """The item as its latest attempt."""
    status: str
    """``done``, ``running``, ``stale``, ``failed`` or ``missing``."""
    cause: str | None = None
    """The exit cause of a failed attempt."""
    signature: str | None = None
    rerun: bool = False
    """Whether a person asked for one more attempt after this failed one (:meth:`RunStore.ask_rerun`)."""
    since: int = 0
    """The attempt from which the attempts that follow by themselves are counted: the attempt the item was
    planned as (a rerun of a run is planned as the attempt after its last one), or the one after the latest
    attempt that a person asked to run again."""
    planned_fallback: int = 0
    """The fallback step the item was planned at. The steps the attempts took since are not retries."""


@functools.cache
def host() -> dict[str, str]:
    """The machine a worker runs on: its host name and the id of its boot, which a heartbeat states.

    Two workers whose heartbeats state the same host and boot shared one machine, and with it its memory.
    """
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = ""
    return {"name": socket.gethostname(), "boot_id": boot}


def base_key(item: WorkItem) -> str:
    """The key of an item without its attempt."""
    return _ATTEMPT.sub("", item.key)


class RunStore:
    """The files of one run on a storage."""

    def __init__(self, storage: Storage, *, now: Callable[[], float] = time.time):
        self.storage, self.now = storage, now

    @classmethod
    def open(cls, url: str | Path) -> RunStore:
        """The run store at a folder or an object-store URL."""
        return cls(open_storage(url))

    def __repr__(self) -> str:
        return f"RunStore({self.storage!r})"

    # ------------------------------------------------------------------ batch
    def save_batch(self, batch: WorkBatch) -> None:
        """Write the batch of the run; a run has one.

        Raises:
            FileExistsError: The store holds another batch.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / BATCH_FILE
            batch.save(path)
            data = path.read_bytes()
        if not self.storage.create(BATCH_FILE, data) and self.storage.read(BATCH_FILE) != data:
            raise FileExistsError(
                f"{self!r} already holds another batch; a run has one, and a new plan a store of its own."
            )

    def batch(self) -> WorkBatch:
        """The batch of the run.

        Raises:
            FileNotFoundError: The store has no batch.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / BATCH_FILE
            if not self.storage.get(BATCH_FILE, path):
                raise FileNotFoundError(f"{self!r} has no {BATCH_FILE}.")
            return WorkBatch.load(path)

    def write_json(self, key: str, data: dict[str, Any], *, once: bool = False) -> bool:
        """Write a JSON file; with ``once`` only when it does not exist yet."""
        text = json.dumps(data, indent=1, default=str).encode()
        if once:
            return self.storage.create(key, text)
        self.storage.write(key, text)
        return True

    def read_json(self, key: str) -> dict[str, Any] | None:
        """A JSON file, or ``None`` when it does not exist or does not parse."""
        data = self.storage.read(key)
        try:
            return None if data is None else json.loads(data)
        except ValueError:
            return None

    # ------------------------------------------------------------------ items
    def key(self, item: WorkItem, name: str = "") -> str:
        """The key of an item's folder, or of a file in it."""
        return f"{ITEMS}/{item.method}/{item.key}" + (f"/{name}" if name else "")

    def _read_item_file(self, relative: str) -> str | None:
        data = self.storage.read(f"{ITEMS}/{relative}")
        return None if data is None else data.decode()

    def status(self, item: WorkItem) -> str:
        """The status of one attempt, from its record and its heartbeat."""
        return item_status(item, self._read_item_file, now=self.now())

    def record(self, item: WorkItem) -> RunRecord | None:
        """The record of one attempt, or ``None`` without one."""
        data = self.storage.read(self.key(item, RECORD_FILE))
        return None if data is None else RunRecord.model_validate_json(data)

    def claim(self, item: WorkItem, owner: str) -> bool:
        """Take an attempt that nobody has: ``True`` for the one worker that created its heartbeat."""
        beat = {"time": self.now(), "owner": owner, "host": host(), "open": [], "claimed": True, "item": item.to_dict()}
        return self.storage.create(self.key(item, HEARTBEAT_FILE), json.dumps(beat).encode())

    def beat(self, item: WorkItem, owner: str, child: dict[str, Any] | None = None) -> None:
        """Renew the heartbeat of a running attempt, with what the item's process last said about itself."""
        beat = {**(child or {"open": [], "item": item.to_dict()}), "owner": owner, "host": host()}
        beat["child_time"], beat["time"] = beat.get("time"), self.now()
        self.storage.write(self.key(item, HEARTBEAT_FILE), json.dumps(beat, default=str).encode())

    def commit(self, item: WorkItem, folder: Path, *, log: Path | None = None) -> str:
        """Upload the folder of a finished attempt, its record last, and return the record's status.

        Args:
            item: The attempt.
            folder: The item's local folder, which holds a record.
            log: The item's log. Its end is kept next to the record of a failed attempt.
        """
        record = RunRecord.model_validate_json((folder / RECORD_FILE).read_text())
        for path in sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")):
            if path.name not in (RECORD_FILE, HEARTBEAT_FILE):
                self.storage.put(path, self.key(item, path.name))
        if record.status != "ok":
            self.storage.write(self.key(item, FAILED_FILE), b"")
            if log is not None and log.is_file():
                with log.open("rb") as file:
                    file.seek(max(0, log.stat().st_size - LOG_BYTES))
                    self.storage.write(self.key(item, LOG_FILE), file.read())
        self.storage.put(folder / RECORD_FILE, self.key(item, RECORD_FILE))
        return record.status

    def owner(self, item: WorkItem) -> str | None:
        """The worker that last renewed the heartbeat of an attempt, or ``None`` without a heartbeat."""
        beat = self.read_json(self.key(item, HEARTBEAT_FILE))
        return None if beat is None else beat.get("owner")

    def fail_stale(self, item: WorkItem, message: str, *, cause: str = "infra") -> None:
        """Write the failure record of an attempt whose heartbeat stopped; a record that exists by then is kept.

        The record states the fallback step the heartbeat states: a scan knows the step of an attempt only from
        its record, so a record at the planned step would start the next attempt from the first step again.

        Args:
            item: The attempt.
            message: What is known about the end of the attempt.
            cause: ``preempted`` when the machine was taken away, ``infra`` otherwise.
        """
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / item.method / item.key
            self.storage.get(self.key(item, HEARTBEAT_FILE), folder / HEARTBEAT_FILE)
            with contextlib.suppress(OSError, ValueError, TypeError, KeyError, AttributeError):
                beat = json.loads((folder / HEARTBEAT_FILE).read_text())
                item = replace(item, fallback=int(beat["item"].get("fallback", item.fallback)))
            record_failure(item, cause, -1, message, store=tmp)
            # the attempt may have uploaded its test predictions before its machine went away
            self.storage.write(self.key(item, FAILED_FILE), b"")
            self.storage.create(self.key(item, RECORD_FILE), (folder / RECORD_FILE).read_bytes())

    def ask_rerun(self, item: WorkItem, reason: str, *, by: str) -> bool:
        """Ask for one more attempt of an item whose latest attempt failed for good.

        The next worker that reaches the item runs it as its next attempt, whatever the cause and the count of
        attempts before it. The failed attempt and its record stay, so the run keeps what was tried.

        Args:
            item: The failed attempt.
            reason: What ended the attempt from outside the method, so that one more attempt is worth it.
            by: Who asked.

        Returns:
            ``False`` when the attempt was already asked to run again.
        """
        asked = {"reason": reason, "by": by, "time": self.now()}
        return self.write_json(self.key(item, RERUN_FILE), asked, once=True)

    # ------------------------------------------------------------------- scan
    def scan(self, items: Iterable[WorkItem]) -> list[ItemState]:
        """The latest attempt of each planned item and its status, from one listing per method and dataset.

        An attempt with a record and test predictions is done from the listing alone. A record without
        predictions and a heartbeat without a record are read.
        """
        groups: dict[tuple[str, str], list[WorkItem]] = defaultdict(list)
        for item in items:
            groups[item.method, item.task.name].append(item)
        states = []
        for (method, dataset), group in groups.items():
            prefix = f"{ITEMS}/{method}/{dataset}/"
            files: dict[str, set[str]] = defaultdict(set)
            for key in self.storage.list(prefix):
                folder, _, name = key[len(f"{ITEMS}/{method}/") :].rpartition("/")
                files[folder].add(name)
            attempts: dict[str, int] = {}
            asked: dict[str, int] = {}
            for folder, names in files.items():
                found = _ATTEMPT.search(folder)
                if found:
                    base, number = folder[: found.start()], int(found.group(1))
                    attempts[base] = max(attempts.get(base, 0), number)
                    if RERUN_FILE in names:
                        asked[base] = max(asked.get(base, 0), number + 1)
            for item in group:
                base = base_key(item)
                states.append(self._state(item, attempts.get(base), files, since=max(item.attempt, asked.get(base, 0))))
        return states

    def _state(self, planned: WorkItem, attempt: int | None, files: dict[str, set[str]], *, since: int) -> ItemState:
        counted = {"since": since, "planned_fallback": planned.fallback}
        if attempt is None:
            return ItemState(planned, "missing", **counted)
        item = planned if attempt == planned.attempt else WorkItem.from_dict({**planned.to_dict(), "attempt": attempt})
        names = files[item.key]
        if RECORD_FILE in names and TEST_FILE in names and FAILED_FILE not in names:
            return ItemState(item, "done", **counted)
        if RECORD_FILE in names:
            record = self.record(item)
            if record is not None and record.failure is not None:
                failure = record.failure
                asked = RERUN_FILE in names
                item = replace(item, fallback=record.item.fallback)  # the step the attempt ran
                return ItemState(item, "failed", failure.exit_cause, failure.signature, rerun=asked, **counted)
        return ItemState(item, self.status(item), **counted)
