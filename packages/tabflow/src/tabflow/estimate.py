"""The machine hours of a batch: the most it can take, and what finished items say it will take.

Before anything ran only the limits are known, so the first number is a bound: every item at its deadlines.
A store with finished items of the same methods on the same tasks gives the second number. The pilot is such a
store: it runs the first split of every task, and an item of the full run is expected to take what the items of
its method on its task took there.

Both numbers count the time an item holds its machine. The minutes a machine needs to start and to build its
environment, the idle time of a worker and the work a preemption throws away come on top.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING

from tabarena.run import deadline

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from tabarena.run import Budget, RunRecord, WorkBatch
    from tabflow.store import RunStore

WALL_PARTS = ("open", "warmup", "sampler", "read", "fit", "read_test", "prepare_predict", "predict", "score")
"""The phases of an item that follow each other; their seconds add up to the time the item held its machine."""


def limit_s(budget: Budget) -> float:
    """The longest an item holds its machine: the deadlines of its two clocks and of its two set-ups.

    Infinite for a budget without a limit on the prediction.
    """
    if budget.predict_s is None:
        return float("inf")
    return deadline(budget.fit_s) + deadline(budget.predict_s) + 2 * deadline(budget.setup_s)


def wall_s(record: RunRecord) -> float | None:
    """The seconds a finished item held its machine, from the parts of its record; ``None`` without timing."""
    if record.timing is None:
        return None
    return sum(record.timing.parts.get(part, 0.0) for part in WALL_PARTS)


def measured_seconds(store: RunStore, batch: WorkBatch | None = None) -> dict[tuple[str, str], float]:
    """The mean seconds of the finished items of a run, by method and dataset.

    Args:
        store: The run store of a run that finished items, such as the pilot.
        batch: The run's batch; read from the store when ``None``.

    Returns:
        ``(method, dataset)`` to the mean of :func:`wall_s` over the items that are done. An item that failed
        states nothing here, so a method that ran into its limit on a task looks faster than it is.
    """
    batch = batch or store.batch()
    seconds: dict[tuple[str, str], list[float]] = defaultdict(list)
    for state in store.scan(batch.items):
        if state.status != "done":
            continue
        record = store.record(state.item)
        took = None if record is None else wall_s(record)
        if took is not None:
            seconds[state.item.method, state.item.task.name].append(took)
    return {key: fmean(values) for key, values in seconds.items()}


@dataclass(frozen=True)
class Line:
    """The items of one method on one kind of machine."""

    method: str
    preemptible: bool
    items: int
    limit_h: float
    """Machine hours when every item runs to its deadlines."""
    expected_h: float | None
    """Machine hours when a measured item takes its measured time and every other item its limit; ``None``
    without measurements."""
    measured: int = 0
    """The items with a measurement."""
    machine: str = "default"
    """The machine tier of the items."""


@dataclass(frozen=True)
class Estimate:
    """The machine hours of a batch, by method, by whether its machines may be preempted and by machine tier."""

    lines: tuple[Line, ...]

    def hours(self, *, preemptible: bool, expected: bool = False, machine: str | None = None) -> float:
        """The machine hours on one kind of machine: the bound, or the expected ones where they are known.

        ``machine`` counts one machine tier; every tier when ``None``.
        """
        lines = [
            line
            for line in self.lines
            if line.preemptible == preemptible and (machine is None or line.machine == machine)
        ]
        return sum(line.expected_h if expected and line.expected_h is not None else line.limit_h for line in lines)

    def cost(self, prices: Mapping[bool, float], *, expected: bool = False) -> float:
        """What the hours cost.

        Args:
            prices: The price of a machine hour: ``True`` to the one of a machine that may be preempted,
                ``False`` to the one of a machine that is not.
            expected: The expected hours in place of the bound.
        """
        return sum(self.hours(preemptible=kind, expected=expected) * prices[kind] for kind in (True, False))

    def __str__(self) -> str:
        width = max([len(line.method) for line in self.lines] + [6])
        known = any(line.expected_h is not None for line in self.lines)
        head = f"{'method':<{width}} {'machines':<11} {'tier':<8} {'items':>8} {'limit h':>12}"
        rows = [head + (f" {'expected h':>12} {'measured':>9}" if known else "")]
        for line in self.lines:
            row = (
                f"{line.method:<{width}} {'preemptible' if line.preemptible else 'on-demand':<11} "
                f"{line.machine:<8} {line.items:>8,} {line.limit_h:>12,.1f}"
            )
            if known:
                expected = "" if line.expected_h is None else f"{line.expected_h:,.1f}"
                row += f" {expected:>12} {line.measured:>9,}"
            rows.append(row)
        return "\n".join(rows)


def estimate(
    batch: WorkBatch,
    *,
    seconds: Mapping[tuple[str, str], float] | None = None,
    methods: Iterable[str] = (),
) -> Estimate:
    """The machine hours of a batch.

    Args:
        batch: The planned items.
        seconds: Measured seconds by method and dataset (:func:`measured_seconds`). An item of a measured
            pair is expected to take them, capped at its limit; any other item its limit.
        methods: The methods to count; every method of the batch when empty.

    Returns:
        One line per method, kind of machine and machine tier, in the order of the batch.
    """
    only = set(methods)
    groups: dict[tuple[str, bool, str], list[tuple[float, float | None]]] = defaultdict(list)
    for item in batch.items:
        if only and item.method not in only:
            continue
        limit = limit_s(item.budget)
        took = None if seconds is None else seconds.get((item.method, item.task.name))
        groups[item.method, item.preemptible, item.machine].append((limit, None if took is None else min(took, limit)))
    lines = []
    for (method, preemptible, machine), found in groups.items():
        expected = None if seconds is None else sum(limit if took is None else took for limit, took in found) / 3600
        lines.append(
            Line(
                method=method,
                preemptible=preemptible,
                items=len(found),
                limit_h=sum(limit for limit, _ in found) / 3600,
                expected_h=expected,
                measured=sum(took is not None for _, took in found),
                machine=machine,
            )
        )
    return Estimate(tuple(lines))
