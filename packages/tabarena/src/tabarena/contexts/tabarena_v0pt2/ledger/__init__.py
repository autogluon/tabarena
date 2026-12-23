"""What a ledger is and how it is read: which entrants exist, what ran under the protocol, and what is on the
leaderboard. The ledger of TabArena-v0.2 itself is :mod:`tabarena.contexts.tabarena_v0pt2.arena.ledger`.

Four kinds of entries:

- An entrant is a method as it enters the arena: a registry method at one version of its history, with its
  validation and the other pipeline elements it replaces. It is named ``<method>@<day it was defined>``. An
  entrant made from another names it as its parent, and the entrants that share a root are a line. What it
  replaces says on which dataset subsets it can differ from its parent
  (:mod:`~tabarena.contexts.tabarena_v0pt2.arena.dataset_subsets`); these are its scope, and it runs there alone.
- A run is work under the protocol: entrants on a split set, with the question it asks and, once the maintainers
  have read its results, its answer: what was found and what follows from it.
- A decision is a maintainer's call: which entrants are admitted, which one is the row of its line on the
  leaderboard, which cheaper version stands next to it as a second row, how many configs it has there, and which
  entrants the core split counts are computed from.
- A question is what the protocol leaves open: what holds now, how urgent it is, and what takes it up again.

Only what someone decided is written down: entrants, runs with their answers, decisions and open questions. What
was measured is read from the result store::

    python -P -m tabarena.contexts.tabarena_v0pt2.ledger status --store <bucket folder>
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger leaderboard --store <bucket folder> [--subsets]
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger compare <entrant> --store <bucket folder>
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger line <line> --store <bucket folder>
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger write
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger plan <run>
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger questions
    python -P -m tabarena.contexts.tabarena_v0pt2.ledger report --store <bucket folder>

``status`` holds every entrant against the leaderboard's splits and every run against its plan. ``leaderboard``
gives the leaderboard of the chosen entrants and, with ``--subsets``, the one of every dataset subset
(:mod:`~tabarena.contexts.tabarena_v0pt2.dataset_subsets`). ``compare`` puts
an entrant in place of the chosen entrant of its line and gives the Elo of both, which is the evidence of a
decision. ``line`` does that for every entrant of a line. ``write`` writes ``ROSTER.md``, the summary of the
ledger and of the methods' histories, and ``write --check`` fails when the file is not what it would write.
``plan`` prints what a run of the ledger plans. ``questions`` lists what is open and says which trigger is met.
``report`` writes ``REPORT.md``: what a reader has to know about the results (fallback steps, training on real
data, leak checks, the time a leaderboard does not show).

Where results are: the first entrant of a method holds the method's own keys in the result store, and every later
entrant of the method stores its results under the name of its run, so a candidate never overwrites what the
leaderboard shows and a decision moves nothing. :class:`~tabarena.contexts.tabarena_v0pt2.ledger.read.Reader`
reads each entrant where its results are, and an entrant with a scope as its own results inside the scope and
its parent's outside it. Read the leaderboard through it (``Reader(config, store).evaluate()``) once a chosen
entrant is not the first of its method.

How the three things an arena grows by go through the ledger:

- A new dataset: a ``datasets`` run of the core roster on every split of it, its core split count
  (:mod:`tabarena.contexts.tabarena_v0pt2.core`), then every admitted entrant on its core splits. The release of
  the config moves to the one that holds it once every chosen entrant is complete there.
- A new model, or a new version of one: an entrant, a run of it on the core splits, and, once it is complete with
  no imputed cell, a decision. It does not join the core roster.
- A model with another pipeline, on every dataset or on a part of them: an entrant with its parent, the
  elements it replaces. Its run is on the core splits of its scope, and ``compare``
  reads it as its own results inside the scope and its parent's outside. That its change does nothing outside
  the scope is a property of its pipeline elements, tested with each element.
- A study of several models: one run with an entrant per model. Its answer says what was found for each model,
  and each model is decided on its own.

The entrant with the highest Elo of its line is the recommendation, and a maintainer decides every time.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.ledger.model import (
    Answer,
    Decision,
    Entrant,
    Ledger,
    LedgerError,
    Question,
    Run,
    Standing,
)

__all__ = [
    "Answer",
    "Decision",
    "Entrant",
    "Ledger",
    "LedgerError",
    "Question",
    "Run",
    "Standing",
]
