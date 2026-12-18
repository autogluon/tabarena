"""What a method and its sampler may read about the run."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from data_foundry.schema import MetricSpec

    from tabarena.run.recorder import Recorder
    from tabarena.run.seeds import Seeds
    from tabarena.run.work import WorkItem


def _no_limit() -> float:
    return math.inf


@dataclass(frozen=True)
class FitContext:
    """The seeds, the resources and the time of one fit."""

    seeds: Seeds
    cpus: int
    gpus: int
    memory_gb: float
    """The memory the method may use: :data:`~tabarena.run.machine.METHOD_MEMORY` of the item's, which keeps a
    method that stays inside it below the memory guards of the run. A system gets it as its memory limit. A model
    fitted through AutoGluon gets it when the item has clearly less memory than its host
    (:func:`~tabarena.run.machine.memory_is_limited`), and AutoGluon reads the free memory of the host otherwise."""
    gpu_memory_gb: float | None
    scratch_dir: Path
    metric: MetricSpec | None
    """The task metric's name and parameters. The scorer itself is ``train.scorer``."""
    left: Callable[[], float] = field(default=_no_limit, repr=False, compare=False)
    predict_s: float | None = None
    """The time limit of the item's prediction of its test rows; ``None`` without one. A model whose prediction
    costs grow with what it keeps from the fit (an in-context model) sizes its fit for it."""
    note: Callable[..., None] | None = field(default=None, repr=False, compare=False)
    """Tells the heartbeat about progress (``ctx.note(children_done=3)``); ``None`` outside a run."""

    def __getstate__(self) -> dict:
        """A pickled context is outside its run: it keeps no clock and no heartbeat."""
        return {**self.__dict__, "left": _no_limit, "note": None}

    @property
    def budget_s(self) -> float:
        """What is left of the fit budget at the moment it is read; infinite outside a timed run."""
        return max(0.0, float(self.left()))

    def progress(self, **done: Any) -> None:
        """Report progress to the run's heartbeat, when there is one."""
        if self.note is not None:
            self.note(**done)

    @classmethod
    def of(cls, item: WorkItem, seeds: Seeds, recorder: Recorder, *, metric: MetricSpec | None = None) -> FitContext:
        """The context of a work item: the machine the recorder found, and the fit clock it keeps."""
        machine = recorder.machine
        return cls(
            seeds=seeds,
            cpus=machine.cpus,
            gpus=machine.gpus,
            memory_gb=machine.method_memory_gb,
            gpu_memory_gb=machine.gpu_memory_gb,
            scratch_dir=recorder.scratch,
            metric=metric if metric is not None else (None if recorder.task is None else recorder.task.info.metric),
            left=lambda: recorder.left("fit"),
            note=recorder.note,
            predict_s=item.budget.predict_s,
        )

    @classmethod
    def local(cls, seeds: Seeds, *, time_limit: float | None = None, metric: MetricSpec | None = None) -> FitContext:
        """A context outside a run: this machine's resources, a scratch folder, and an optional time limit."""
        import time

        from tabarena.run.machine import Machine

        scratch = Path(tempfile.mkdtemp(prefix="tabarena-fit-"))
        machine = Machine.detect(scratch)
        start = time.perf_counter()
        return cls(
            seeds=seeds,
            cpus=machine.cpus,
            gpus=machine.gpus,
            memory_gb=machine.method_memory_gb,
            gpu_memory_gb=machine.gpu_memory_gb,
            scratch_dir=scratch,
            metric=metric,
            left=_no_limit if time_limit is None else (lambda: time_limit - (time.perf_counter() - start)),
        )
