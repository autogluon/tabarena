"""The ledger of TabArena-v0.2: which entrants exist, what ran under the protocol, and what is on the leaderboard.

Three kinds of entries, in :mod:`~tabarena.contexts.tabarena_v0pt2.ledger.entries`:

- An entrant is a method as it enters the arena: a registry method at one version of its history, with its
  validation. It is named ``<method>@<day it was defined>``. An entrant made from another names it as its parent,
  and the entrants that share a root are a line.
- A run is work under the protocol: entrants on a subset, with the question it answers.
- A decision is a maintainer's call: which entrants are admitted, which one is the row of its line on the
  leaderboard, how many configs it has there, and which entrants the core split counts are computed from.

Only decisions are written down. What was measured is read from the result store::

    python -P -m tabarena.contexts.tabarena_v0pt2.ledger status --store <bucket folder>
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger write
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger plan <run>

``status`` holds every entrant against the leaderboard's subset and every run against its plan. ``write`` writes
``ROSTER.md``, the summary of the ledger and of the methods' histories, and ``write --check`` fails when the file
is not what it would write. ``plan`` prints what a run of the ledger plans.

How the three things an arena grows by go through the ledger:

- A new dataset: a ``datasets`` run of the core roster on every split of it, its core split count
  (:mod:`tabarena.contexts.tabarena_v0pt2.core`), then every admitted entrant on its core splits. The release of
  the config moves to the one that holds it once every chosen entrant is complete there.
- A new model, or a new version of one: an entrant, a run of it on the core subset, and, once it is complete with
  no imputed cell, a decision. It does not join the core roster.
- A study of several models: one run with an entrant per model. Each model is decided on its own.

The entrant with the highest Elo of its line is the recommendation, and a maintainer decides every time.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.ledger.entries import CORE_ROSTER, DECISIONS, ENTRANTS, LEDGER, RUNS
from tabarena.contexts.tabarena_v0pt2.ledger.model import (
    Decision,
    Entrant,
    Ledger,
    LedgerError,
    Run,
    Standing,
)

__all__ = [
    "CORE_ROSTER",
    "DECISIONS",
    "ENTRANTS",
    "LEDGER",
    "RUNS",
    "Decision",
    "Entrant",
    "Ledger",
    "LedgerError",
    "Run",
    "Standing",
]
