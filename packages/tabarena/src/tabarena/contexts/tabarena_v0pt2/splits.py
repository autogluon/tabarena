"""The split sets of TabArena-v0.2: which tasks of a release, and which outer splits of each."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from data_foundry.task import TaskSpec


def _every_task(spec: TaskSpec) -> bool:
    return True


def _first_split(spec: TaskSpec) -> list[tuple[int, int]]:
    return sorted((facts.repeat, facts.fold) for facts in spec.split_facts)[:1]


@cache
def _committed_counts() -> dict[str, int]:
    from tabarena.contexts.tabarena_v0pt2.core import load_counts

    return load_counts()


def core_splits(counts: Mapping[str, int] | None = None, name: str = "core") -> SplitSet:
    """The core splits: the first splits of every task, as many as its count, ordered by repeat and fold.

    Args:
        counts: The split count of every task; the committed counts (``core.CORE_COUNTS``) when ``None``.
        name: The name of the set.
    """

    def splits(spec: TaskSpec) -> list[tuple[int, int]]:
        known = _committed_counts() if counts is None else counts
        if spec.name not in known:
            raise KeyError(
                f"{spec.name} has no core split count yet: run the core roster on all its splits, then "
                "`python -P -m tabarena.contexts.tabarena_v0pt2.core --store <store> --write`."
            )
        return sorted((facts.repeat, facts.fold) for facts in spec.split_facts)[: known[spec.name]]

    return SplitSet(name, splits=splits)


@dataclass(frozen=True)
class SplitSet:
    """A named part of a release.

    Args:
        name: The name a plan and a leaderboard state.
        tasks: Whether a task is in the set; it reads the task spec only.
        splits: The outer splits of a task in the set, as ``(repeat, fold)`` pairs; every split when ``None``.
        published: Whether numbers on the set may leave the team.
    """

    name: str
    tasks: Callable[[TaskSpec], bool] = _every_task
    splits: Callable[[TaskSpec], Sequence[tuple[int, int]]] | None = None
    published: bool = True

    def pairs(self, spec: TaskSpec) -> list[tuple[int, int]]:
        """The outer splits of ``spec`` in the set."""
        if self.splits is None:
            return sorted((facts.repeat, facts.fold) for facts in spec.split_facts)
        return list(self.splits(spec))


SPLIT_SETS: dict[str, SplitSet] = {
    "full": SplitSet("full"),
    "lite": SplitSet("lite", splits=_first_split, published=False),
    "core": core_splits(),
}
"""``core`` is the split set of the leaderboard: the first splits of every task, as many as its count in the committed
counts (:mod:`tabarena.contexts.tabarena_v0pt2.core`), at least 3, more where the ranks vary between splits and a
split is cheap. ``full`` is every split of every task: the core roster runs it, which is what the counts are
computed from. ``lite`` is the first split of every task, as TabArena-Lite was in v0.1: for pilots and the budget
values, and its numbers are not published."""
