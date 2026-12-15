"""The budget policy of TabArena-v0.2, as :mod:`tabarena.contexts.tabarena_v0pt2.config` states it.

Every number is set on :class:`~tabarena.contexts.tabarena_v0pt2.config.TabArenaV0pt2Config`; this module names
the board's policy for the code that reads it.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.config import TabArenaV0pt2Config

LARGE_ABOVE_CELLS = TabArenaV0pt2Config.large_above_cells
"""A task with more train cells runs on the large machine tier, for every method."""
POLICY = TabArenaV0pt2Config.policy()
"""The board's budget policy: ``5 * sqrt(cells)`` seconds a fit, held between one and ten hours; the prediction
has the fit budget as its own limit, set-up has 15 minutes, and a system gets four fit budgets."""
N_CONFIGS = TabArenaV0pt2Config.n_configs
"""The configs of a method that every split of every task runs, counted from the default."""
