"""The board's budget policy, from the time limits in :mod:`tabarena.contexts.tabarena_v0pt2.config`."""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.config import Board

LARGE_ABOVE_CELLS = Board.large_above_cells
"""A task with more train cells runs on the large machine tier, for every method."""
POLICY = Board.policy()
"""The board's budget policy: ``5 * sqrt(cells)`` seconds a fit, held between one and ten hours; the prediction
has the fit budget as its own limit, set-up has 15 minutes, and a system gets four fit budgets."""
