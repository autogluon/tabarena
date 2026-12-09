"""The budget policy of TabArena-v0.2. Every number is a working value until the freeze signs it."""

from __future__ import annotations

from tabarena.pipeline import DEFAULT_FEATURES
from tabarena.run import BudgetPolicy

LARGE_ABOVE_CELLS = 4_000_000
"""A task with more train cells runs on the large machine tier, for every method.

The 45 tasks of the dev release fall into two groups: 30 with at most 3.0 million train cells and 15 with
5.4 million or more. The bound is between them. On the GPU track the large tier is the card with more memory,
which the launch names.
"""
POLICY = BudgetPolicy(a=5.0, b=0.5, large_above_cells=LARGE_ABOVE_CELLS, features=DEFAULT_FEATURES)
"""A fit budget of ``5 * sqrt(cells)`` seconds, held between one and ten hours.

The cells of a task are its train rows times the columns the default feature steps hand a model, so a task is
as large as a model finds it: a text column counts as its 32 components, a SMILES as its 1,407 descriptors,
and a group context adds up to 50 aggregates. A task of up to 518,400 train cells gets the hour, one of 51.84
million cells or more the ten hours. The prediction has the fit budget as its own limit, set-up has 15
minutes, and a system gets four fit budgets. A task above ``LARGE_ABOVE_CELLS`` is planned for the large
machine tier.
"""
N_CONFIGS = 25
"""The configs of a method that every split of every task runs, counted from the default."""
