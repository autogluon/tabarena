"""The ledger of TabArena-v0.2: its entrants, the runs under its protocol and the decisions on its leaderboard.

This is the file to edit. A new model, a new version of a model or a model with another pipeline is an
:class:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Entrant`. Work under the protocol is a
:class:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Run`. Nothing reaches the leaderboard without a
:class:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Decision`, which a maintainer makes on the evidence it
states. ``ROSTER.md`` next to this file is written from it and the methods' histories
(``python -P -m tabarena.contexts.tabarena_v0pt2.ledger write``).

Keep this file short. It states what holds now, and git keeps how it got there:

- One run per question. A run that grows keeps its entry: more splits, datasets or configs are an edit of its
  ``subset``, ``datasets`` or ``configs``, never a second run for the rest. A run is named after its question, so
  the name survives the edit (the name of a run whose results are stored under it never changes).
- One decision per call. What a maintainer decided at one time on the same entrants and evidence is one entry
  with several actions.
- An entry that another one covers is removed. An entrant leaves when no run and no decision names it and the
  store holds no results of its own.
- Shared tuples (the core roster) are named once and used by name.

An entrant is named by its method and the day it was defined. The entrants of today are those the first full run
ran: each method at the version its history had then, the foundation models and KNN with one fit on all sampled
rows, the other models with the config's validation.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.ledger.model import Decision, Entrant, Ledger, Run
from tabarena.contexts.tabarena_v0pt2.ledger.scopes import SCOPES

ENTRANTS = (
    # one fit on all sampled rows
    Entrant("Causilo-1.5@2026-12-17", version="1", validation=None),
    Entrant("Kumo-Tabular@2026-12-18", version="2", validation=None),
    Entrant("Kumo-Tabular-Medium@2026-12-18", version="2", validation=None),
    Entrant("TabPFN-3.5@2026-12-17", version="1", validation=None),
    Entrant("Seldon@2026-12-17", version="1", validation=None),
    Entrant("LimiX-2-1016@2026-12-18", version="2", validation=None),
    Entrant("Causilo@2026-12-19", version="2", validation=None),
    Entrant("Kumo-Tabular-Small@2026-12-18", version="2", validation=None),
    Entrant("TabPFN-3.5-Fast@2026-12-17", version="1", validation=None),
    Entrant("Seldon-Mini@2026-12-17", version="1", validation=None),
    Entrant("LightPFN-2@2026-12-17", version="1", validation=None),
    Entrant("KNN@2026-12-17", version="1", validation=None),
    # the config's validation
    Entrant("XGBoost@2026-12-18", version="3"),
    Entrant("Linear@2026-12-18", version="3"),
    Entrant("RandomForest@2026-12-18", version="3"),
    Entrant("ExtraTrees@2026-12-18", version="3"),
    Entrant("RealMLP@2026-12-18", version="3"),
    Entrant("LightGBM@2026-12-20", version="2"),
    Entrant("CatBoost@2026-12-18", version="3"),
    Entrant("TabM@2026-12-18", version="3"),
    Entrant("TabPack@2026-12-18", version="3"),
    Entrant("EBM@2026-12-18", version="3"),
)

CORE_ROSTER = tuple(entrant.id for entrant in ENTRANTS)
"""The entrants the core split counts are computed from: each runs its default config on every split of a dataset
(:mod:`tabarena.contexts.tabarena_v0pt2.core`). A new model does not join it. Another core roster is a decision of
its own, and every count is then computed again."""

TUNED = ("XGBoost@2026-12-18", "Linear@2026-12-18", "RandomForest@2026-12-18", "ExtraTrees@2026-12-18")

RUNS = (
    Run(
        "core-protocol-rc8",
        kind="datasets",
        question="How many outer splits does each of the 193 datasets of the release keep in the core subset?",
        entrants=CORE_ROSTER,
        subset="full",
    ),
    Run(
        "tuning-20-configs",
        kind="model",
        question="What do 20 configs add over the default config of a tree model and of the linear model?",
        entrants=TUNED,
        subset="lite",  # the pilot on the first split; moving it to core is an edit of this line
        configs=20,
    ),
)

DECISIONS = (
    Decision(
        "2026-12-20",
        ("core-roster", "choose"),
        CORE_ROSTER,
        evidence=(
            "The 22 methods of the first full run at their default config: complete on all 3,473 splits of the "
            "193 datasets with no imputed cell."
        ),
        run="core-protocol-rc8",
    ),
)

LEDGER = Ledger(ENTRANTS, RUNS, DECISIONS, SCOPES)
"""The ledger of TabArena-v0.2."""
