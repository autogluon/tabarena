"""The leaderboard's budget policy, from the time limits in :mod:`tabarena.contexts.tabarena_v0pt2.arena.config`."""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha

LARGE_ABOVE_CELLS = TabArenaV0pt2Alpha.large_above_cells
"""A task with more train cells runs on the large machine tier, for every method."""
POLICY = TabArenaV0pt2Alpha.policy()
"""The leaderboard's budget policy: four hours a fit and four for the prediction, whatever the size of the task;
set-up has 15 minutes, and a system gets two fit budgets."""
