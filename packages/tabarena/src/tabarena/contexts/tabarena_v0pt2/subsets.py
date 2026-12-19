"""The subsets of TabArena-v0.2: which tasks of a release, and which outer splits of each."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from data_foundry.task import TaskSpec


def _every_task(spec: TaskSpec) -> bool:
    return True


def _first_split(spec: TaskSpec) -> list[tuple[int, int]]:
    return sorted((facts.repeat, facts.fold) for facts in spec.split_facts)[:1]


@dataclass(frozen=True)
class Subset:
    """A named part of a release.

    Args:
        name: The name a plan and a leaderboard state.
        tasks: Whether a task is in the subset; it reads the task spec only.
        splits: The outer splits of a task in the subset, as ``(repeat, fold)`` pairs; every split when ``None``.
        published: Whether numbers on the subset may leave the team.
    """

    name: str
    tasks: Callable[[TaskSpec], bool] = _every_task
    splits: Callable[[TaskSpec], Sequence[tuple[int, int]]] | None = None
    published: bool = True

    def pairs(self, spec: TaskSpec) -> list[tuple[int, int]]:
        """The outer splits of ``spec`` in the subset."""
        if self.splits is None:
            return sorted((facts.repeat, facts.fold) for facts in spec.split_facts)
        return list(self.splits(spec))


SUBSETS: dict[str, Subset] = {
    "full": Subset("full"),
    "lite": Subset("lite", splits=_first_split, published=False),
}
"""``full`` is every split of every task and the reference until a default subset is chosen. ``lite`` is the first
split of every task, as TabArena-Lite was in v0.1: for the pilot and the budget values, and its numbers are
not published yet."""
