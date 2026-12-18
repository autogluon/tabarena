"""The seeds of one work item, derived from the root seed of its dataset.

The derivation is frozen: ``tests/tabarena/run/test_seeds_budget_work.py`` holds a table of its values. Anyone who reads
a release can repeat it with numpy alone and gets the same inner folds.

The seeds fix every draw of the run path and are handed to the method. What a method's library computes with
them is its own. On a GPU, torch trains with kernels that are not deterministic, and the run path does not
switch on torch's deterministic algorithms: they cost speed, and some operations fail under them. Two runs of
an item can therefore differ for a network that trains on a GPU. ``certify`` measures this noise of a method
between identical runs and holds its comparisons against it, and the repeats of the benchmark average it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED_BITS = 30
"""A seed is below ``2**30``, so a seed plus a child number stays a positive int32."""
REFIT_KEY = 0x7265666974
"""The key the refit seed is spawned under (``refit`` in ASCII)."""


def _draw(*entropy: int) -> int:
    state = np.random.SeedSequence([int(e) for e in entropy]).generate_state(1, dtype=np.uint32)
    return int(state[0] >> (32 - SEED_BITS))


@dataclass(frozen=True)
class Seeds:
    """The seeds of one config on one outer split."""

    data: int
    """Inner folds and seeded samplers; the same for every method and config on a split."""
    model: int
    """Model randomness; changes with the config."""
    refit: int
    """The one fit on all sampled rows of a method whose bag children vary their seed (:meth:`final`)."""
    replicate: int = 0
    """0 on the leaderboard; other values are seed studies."""

    @classmethod
    def derive(cls, root: int, repeat: int, fold: int, config: int, replicate: int = 0) -> Seeds:
        """The seeds of ``config`` on the outer split ``(repeat, fold)`` of a dataset with the root seed ``root``."""
        model = _draw(root, replicate, repeat, fold, config)
        return cls(
            data=_draw(root, replicate, repeat, fold), model=model, refit=_draw(model, REFIT_KEY), replicate=replicate
        )

    def children(self, n: int, *, vary: bool) -> tuple[int, ...]:
        """The seeds of ``n`` bag children: the model seed plus the child number, or the model seed for each.

        ``vary`` follows AutoGluon's rule, which takes one seed and no list.
        """
        return tuple(self.model + k if vary else self.model for k in range(n))

    def final(self, *, vary: bool) -> int:
        """The seed of the one fit on all sampled rows: the refit, or a fit without validation.

        A method that gives each bag child a seed of its own gets one more for this fit (:attr:`refit`). A method
        that keeps one seed for its children keeps it here too, so the model that predicts test has the randomness
        its folds validated.
        """
        return self.refit if vary else self.model
