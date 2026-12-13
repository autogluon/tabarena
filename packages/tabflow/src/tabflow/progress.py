"""How far a run is: the planned items by status, from the store alone."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from tabflow.worker import MAX_ATTEMPTS, runs_again

if TYPE_CHECKING:
    from tabarena.run import WorkBatch
    from tabflow.store import RunStore

STATES = ("done", "running", "stale", "retry", "missing", "failed")
"""``retry`` is a failed attempt whose item runs again, by itself or because someone asked (``tabflow rerun``);
``failed`` is one that waits for triage."""


@dataclass
class Progress:
    """The planned items of a run by method and status."""

    counts: dict[str, Counter] = field(default_factory=dict)
    causes: dict[str, Counter] = field(default_factory=dict)
    """Per method, the exit causes of the items in ``failed``."""

    @property
    def total(self) -> int:
        """The planned items."""
        return sum(sum(counter.values()) for counter in self.counts.values())

    def count(self, state: str) -> int:
        """The items in one state, over every method."""
        return sum(counter[state] for counter in self.counts.values())

    @property
    def left(self) -> float:
        """The share of the planned items that still has to run: every state but ``done`` and ``failed``."""
        return 1.0 - (self.count("done") + self.count("failed")) / max(self.total, 1)

    def __str__(self) -> str:
        width = max([len(name) for name in self.counts] + [6])
        lines = [f"{'method':<{width}} " + " ".join(f"{state:>8}" for state in STATES)]
        for method, counter in sorted(self.counts.items()):
            lines.append(f"{method:<{width}} " + " ".join(f"{counter[state]:>8,}" for state in STATES))
            if self.causes.get(method):
                causes = ", ".join(f"{cause} {n:,}" for cause, n in self.causes[method].most_common())
                lines.append(f"{'':<{width}}   failed: {causes}")
        lines.append(f"{self.left:.1%} of {self.total:,} items left")
        return "\n".join(lines)


def progress(store: RunStore, batch: WorkBatch | None = None, *, max_attempts: int = MAX_ATTEMPTS) -> Progress:
    """Count the planned items of a run by status.

    Args:
        store: The run store.
        batch: The run's batch; read from the store when ``None``.
        max_attempts: The attempts an item gets, as the workers of the run were told.
    """
    batch = batch or store.batch()
    result = Progress()
    for state in store.scan(batch.items):
        method, status = state.item.method, state.status
        if status == "failed" and runs_again(state, max_attempts):
            status = "retry"
        result.counts.setdefault(method, Counter())[status] += 1
        if status == "failed":
            result.causes.setdefault(method, Counter())[state.cause or "unknown"] += 1
    return result
