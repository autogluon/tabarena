"""What the tabflow tests share: a toy task, a run store in memory, and the toys known to item processes."""

from __future__ import annotations

import contextlib
import os
import signal
from dataclasses import dataclass
from pathlib import Path

import pytest

from tabarena.run import Budget, WorkBatch, WorkItem
from tabflow import RunStore
from tests.tabarena.run.helpers import toy_item, toy_task
from tests.tabflow import toys

REPO = Path(__file__).resolve().parents[2]
FAST = {"poll_s": 0.05, "grace_s": 0.5, "memory": None}
"""Options of ``watch`` for tests: look often, a short grace, and no guard on this machine's memory."""


@dataclass
class Flow:
    """A toy task with a run store in memory."""

    task: object
    storage: toys.FakeStorage
    store: RunStore
    tmp: Path
    pid_file: Path

    def item(self, config: int = 0, *, method: str = "ForkToy", fold: int = 0, **budget: float) -> WorkItem:
        """An item of a toy; the budget is one second per clock unless stated."""
        limits = {"fit_s": 1.0, "predict_s": 1.0, "setup_s": 30.0, **budget}
        return toy_item(self.task, method=method, config=config, fold=fold, budget=Budget(**limits))

    def batch(self, *items: WorkItem) -> WorkBatch:
        """A batch of items that names no environment."""
        return WorkBatch(items=items, release="none", lock_hash="test", code_sha="test")

    def orphan(self) -> int | None:
        """The process id an item's orphan wrote, or ``None`` when no item started one."""
        return int(self.pid_file.read_text()) if self.pid_file.is_file() else None


@pytest.fixture
def flow(tmp_path, monkeypatch):
    pid_file = tmp_path / "orphan.pid"
    monkeypatch.setenv("TABARENA_METHOD_MODULES", "tests.tabflow.toys")
    monkeypatch.setenv("TABFLOW_TEST_PID_FILE", str(pid_file))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
    toys.register(str(pid_file))
    storage = toys.FakeStorage()
    made = Flow(toy_task(tmp_path), storage, RunStore(storage, now=lambda: storage.time), tmp_path, pid_file)
    yield made
    if made.orphan() is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(made.orphan(), signal.SIGKILL)
