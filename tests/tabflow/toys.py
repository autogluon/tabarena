"""A toy system for the tabflow tests, and a storage that lives in memory.

The system is registered when this module is imported, so an item's own process learns it through
``TABARENA_METHOD_MODULES``. Its config says what the item does: sleep in a phase, die, or start a process
that outlives it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
from data_foundry.task import Predictions

from tabarena.method import MethodEntry, MethodSettings, SystemMethod, register_method
from tabarena.pipeline import SYSTEM_PIPELINE

ORPHAN = "import time; time.sleep(600)"
"""The command of a process that an item leaves behind."""


def _act(what: dict, phase: str) -> None:
    if what.get("orphan") == phase:
        process = subprocess.Popen([sys.executable, "-c", ORPHAN], start_new_session=True)  # noqa: S603
        Path(what["pid_file"]).write_text(str(process.pid))
    if what.get("die") == phase:
        os.kill(os.getpid(), signal.SIGKILL)
    if what.get("raise") == phase:
        raise RuntimeError(f"the toy was told to fail in {phase}")
    if what.get("sleep") == phase:
        time.sleep(float(what.get("seconds", 60.0)))


class _Fitted:
    validation = None

    def __init__(self, info, prior: np.ndarray, what: dict):
        self.info, self.prior, self.what = info, prior, what

    def prepare_predict(self) -> None:
        _act(self.what, "prepare_predict")

    def predict(self, test) -> Predictions:
        _act(self.what, "predict")
        n = len(test.X)
        if self.info.problem_type == "regression":
            return Predictions(np.full(n, self.prior[0], dtype=np.float32), kind="value", index=test.X.index)
        return Predictions(np.tile(self.prior, (n, 1)).astype(np.float32), kind="proba", index=test.X.index)

    def metadata(self) -> dict:
        return {}


class FlowToy(SystemMethod):
    """Predicts the class shares of the train rows, after doing what its config asks for."""

    settings: ClassVar[MethodSettings] = MethodSettings(name="FlowToy", pipeline=SYSTEM_PIPELINE, seed_param=None)

    def warmup(self, problem_type: str | None = None) -> None:
        _act(self.hyperparameters, "warmup")

    def fit(self, train, *, ctx):
        _act(self.hyperparameters, "fit")
        info = train.info
        if info.problem_type == "regression":
            prior = np.array([float(train.y.mean())])
        else:
            prior = np.array([(train.y == label).mean() for label in info.classes])
        return _Fitted(info, prior, self.hyperparameters)


class ForkToy(FlowToy):
    """The same system, certified to run in a fork of the worker."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="ForkToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fork_certified=True
    )


class FallbackToy(ForkToy):
    """The same system with one fallback step, which an attempt after a failure on memory or time runs."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="FallbackToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fork_certified=True,
        fallbacks=({"step": "smaller"},),
    )  # fmt: skip


def configs(pid_file: str = "") -> tuple[dict, ...]:
    """The configs of the toys by position."""
    return (
        {},  # 0: runs
        {"sleep": "fit", "seconds": 60.0},  # 1: sleeps in fit
        {"sleep": "predict", "seconds": 60.0},  # 2: sleeps in predict
        {"sleep": "warmup", "seconds": 60.0},  # 3: sleeps before the fit clock starts
        {"die": "fit"},  # 4: is killed in fit
        {"raise": "fit"},  # 5: raises in fit
        {"orphan": "fit", "pid_file": pid_file},  # 6: runs, and leaves a process behind
        {"orphan": "fit", "pid_file": pid_file, "sleep": "fit", "seconds": 60.0},  # 7: sleeps with a process started
    )


def register(pid_file: str = "") -> None:
    """Register both toys; ``pid_file`` is where an orphan's process id is written."""
    register_method(MethodEntry("FlowToy", FlowToy, configs(pid_file)), replace=True)
    register_method(MethodEntry("ForkToy", ForkToy, configs(pid_file)), replace=True)
    register_method(MethodEntry("FallbackToy", FallbackToy, configs(pid_file)), replace=True)


register(os.environ.get("TABFLOW_TEST_PID_FILE", ""))


class FakeStorage:
    """A storage in memory with a clock of its own and calls that can be made to fail."""

    def __init__(self):
        self.files: dict[str, tuple[bytes, float]] = {}
        self.time = 1_000_000.0
        self.calls: list[tuple[str, str]] = []
        self.failing: set[str] = set()

    def _call(self, name: str, key: str) -> None:
        self.calls.append((name, key))
        if name in self.failing:
            raise OSError(f"the fake storage fails every {name}")

    def read(self, key: str) -> bytes | None:
        self._call("read", key)
        return self.files[key][0] if key in self.files else None

    def write(self, key: str, data: bytes) -> None:
        self._call("write", key)
        self.files[key] = (bytes(data), self.time)

    def create(self, key: str, data: bytes) -> bool:
        self._call("create", key)
        if key in self.files:
            return False
        self.files[key] = (bytes(data), self.time)
        return True

    def list(self, prefix: str = "") -> dict[str, float]:
        self._call("list", prefix)
        return {key: stamp for key, (_, stamp) in self.files.items() if key.startswith(prefix)}

    def put(self, local: Path, key: str) -> None:
        self._call("put", key)
        self.files[key] = (Path(local).read_bytes(), self.time)

    def get(self, key: str, local: Path) -> bool:
        self._call("get", key)
        if key not in self.files:
            return False
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        Path(local).write_bytes(self.files[key][0])
        return True
