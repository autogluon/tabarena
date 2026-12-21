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

from tabarena.contexts.tabarena_v0pt2.arena.scopes import SCOPES
from tabarena.contexts.tabarena_v0pt2.ledger.model import Decision, Entrant, Ledger, Run
from tabarena.pipeline import DEFAULT_FEATURES, GroupKey, Holdout, Temperature, Threshold, TileText

CALIBRATED = {"calibration": Temperature(), "decision": Threshold()}
"""A temperature for a metric that reads probabilities and a threshold for one that reads labels. Each is fitted
on the validated rows of a fit and kept only where it lowers the error on validated rows it was not fitted on."""
CALIBRATED_NOTE = "A temperature and a decision threshold, fitted on the inner validation and kept where they help."
TILE_WINDOW = (200, 800)
"""The input widths TILE's authors found a tabular foundation model (TabPFN-3.5) to handle best: the text columns
get as many components as bring the input into this range (``tabarena.pipeline.TileText.window``)."""
TILE_NOTE = (
    "TILE in place of TF-IDF as the text step: each text cell embedded by the first 14 blocks of Llama-3.1-8B, "
    "which read the whole row, then a PCA per column on the train rows."
)


def tile_features(window: tuple[int, int] | None = None) -> dict:
    """The default feature steps with TILE as the text step, 30 components per text column or a window of widths."""
    return {"features": DEFAULT_FEATURES.swap("text", TileText(window=window))}


FIRST_RUN = (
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
"""The entrants of the first full run: the core roster."""

ENTRANTS = (
    *FIRST_RUN,
    # calibration and the decision threshold, on the tasks whose metric they can change
    *(
        Entrant(
            f"{method}@2026-12-21",
            version,
            parent=parent,
            pipeline=CALIBRATED,
            scope="calibration",
            note=CALIBRATED_NOTE,
        )
        for method, version, parent in (
            ("XGBoost", "3", "XGBoost@2026-12-18"),
            ("LightGBM", "2", "LightGBM@2026-12-20"),
            ("CatBoost", "3", "CatBoost@2026-12-18"),
            ("EBM", "3", "EBM@2026-12-18"),
            ("RandomForest", "3", "RandomForest@2026-12-18"),
            ("ExtraTrees", "3", "ExtraTrees@2026-12-18"),
            ("Linear", "3", "Linear@2026-12-18"),
            ("RealMLP", "3", "RealMLP@2026-12-18"),
            ("TabM", "3", "TabM@2026-12-18"),
            ("TabPack", "3", "TabPack@2026-12-18"),
        )
    ),
    # a foundation model that holds a fifth of its rows out, so that the two elements have rows to fit on, and
    # then fits again on all rows
    Entrant(
        "Causilo-1.5@2026-12-21",
        version="1",
        validation=Holdout(fraction=0.2),
        parent="Causilo-1.5@2026-12-17",
        pipeline=CALIBRATED,
        scope="calibration",
        note="A holdout of a fifth of the rows before the fit on all rows, for a temperature and a decision threshold.",
    ),
    # TabM with the search space of the agentic modules: a line of its own, because its default config is another
    # pipeline than TabM's (the package's preprocessing and bf16), and the line to tune in place of TabM
    Entrant(
        "TabM-A@2026-12-21",
        version="2",
        note="TabM split into stages with agent-written candidate modules per stage; the line that is tuned.",
    ),
    # TILE as the text step, on the tasks with a text column: one foundation model first, with the window of
    # widths TILE states for one, to see whether the step helps at all before other methods run with it
    Entrant(
        "Causilo-1.5@2026-12-21b",
        version="1",
        validation=None,
        parent="Causilo-1.5@2026-12-17",
        pipeline=tile_features(TILE_WINDOW),
        scope="text",
        note=f"{TILE_NOTE} The components per column follow the window of {TILE_WINDOW[0]} to {TILE_WINDOW[1]} inputs.",
    ),
    # the group of each row as a column, for a model that reads group keys. Compared on 2026-12-21 (run group-key,
    # complete, 0 failed): Elo +3.7 against TabPFN-3.5@2026-12-17 with overlapping intervals, lower error on 28 of
    # the 50 datasets and higher on 22, mean change -0.4%. The maintainers kept the line as it is: the gain is
    # within noise, since no test row's group is in train on these splits, so the key is missing at predict time.
    # It stays a candidate, to revisit if other methods or entrants use group keys to a clearly different effect.
    Entrant(
        "TabPFN-3.5@2026-12-21",
        version="1",
        validation=None,
        parent="TabPFN-3.5@2026-12-17",
        pipeline={"features": DEFAULT_FEATURES.plus("group_key", GroupKey())},
        scope="grouped-per-sample",
        note=(
            "The group of each row as a column (the GroupKey step), which reaches tabpfn as `group_col`: one "
            "categorical feature that is missing for a group the fit did not see. A departure from the rule that "
            "a group is a role and no feature, so the method's certificate, made without the step, does not cover "
            "`respects_groups` for this entrant."
        ),
    ),
    # a faster fit
    Entrant(
        "RealMLP@2026-12-21b",
        version="4",
        parent="RealMLP@2026-12-18",
        note=(
            "The default batch grows with the rows and the learning rate with it, and Adam runs fused on the GPU: "
            "twice as fast from 76,800 train rows, 3 to 4 times from 150,000. After the column caps the "
            "fallback steps fit one model on a holdout of a fifth of the rows instead of the bag."
        ),
    ),
    # a faster fit
    Entrant(
        "TabM-A@2026-12-21b",
        version="3",
        parent="TabM-A@2026-12-21",
        note=(
            "A faster fit with the same errors: at most 1,000 columns, optimizers in fewer kernels, the out-of-fold "
            "prediction from the fit, and the train loop compiled from 5M training cells, 2 to 3 times faster there. "
            "Numerical preprocessing 6 keeps the columns with missing values. A prediction batch holds at most "
            "262,144 cells, so a fit on 700 to 1,000 columns no longer fills the card. After a failure on memory or "
            "time the first fallback step fits one model on a holdout of a fifth of the rows instead of the bag."
        ),
    ),
)

CORE_ROSTER = tuple(entrant.id for entrant in FIRST_RUN)
"""The entrants the core split counts are computed from: each runs its default config on every split of a dataset
(:mod:`tabarena.contexts.tabarena_v0pt2.core`). A new model does not join it. Another core roster is a decision of
its own, and every count is then computed again."""

WITHOUT_VALIDATION = tuple(entrant.id for entrant in FIRST_RUN if entrant.validation is None)
"""The entrants of the core roster that fit once on all sampled rows: the foundation models and KNN."""
CALIBRATED_LINES = ("RandomForest@2026-12-18", "ExtraTrees@2026-12-18", "Linear@2026-12-18", "RealMLP@2026-12-18")
"""The chosen entrants of the lines whose results are read with a temperature."""

TUNED = ("XGBoost@2026-12-18", "Linear@2026-12-18", "RandomForest@2026-12-18", "ExtraTrees@2026-12-18")
PROBES = ("thyroid_discordant_archive", "tunisian_fraud_detection_challenge")
"""A binary task under ROC AUC and a regression, outside the scope of the calibration runs: an entrant's errors
there equal its parent's when its change does nothing outside its scope."""
GROUP_KEY_PROBES = (*PROBES, "micro_mass", "musk")
"""Two tasks without groups and two whose groups have one label each (one of them with the rows of a group as
context): outside the scope of the group key run, where its step writes nothing."""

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
    Run(
        "calibration-validated",
        kind="study",
        question=(
            "Do a temperature and a decision threshold, fitted on the inner validation, lower the test error of the "
            "methods that validate?"
        ),
        entrants=tuple(
            entrant.id for entrant in ENTRANTS if entrant.scope == "calibration" and entrant.method != "Causilo-1.5"
        ),
        probes=PROBES,
    ),
    Run(
        "calibration-foundation",
        kind="model",
        question=(
            "Does a foundation model gain from a temperature and a decision threshold when it holds out a fifth of "
            "its rows to fit them?"
        ),
        entrants=("Causilo-1.5@2026-12-21",),
        probes=PROBES,
    ),
    Run(
        "tabm-a-default",
        kind="model",
        question="Where does the default config of TabM-A stand on the core subset, next to TabM's?",
        entrants=("TabM-A@2026-12-21",),
    ),
    Run(
        "tabm-a-tuning",
        kind="model",
        question="What do the tuned configs of TabM-A add over its default config and over TabM's?",
        entrants=("TabM-A@2026-12-21b",),
        subset="lite",  # the pilot on the first split; on core this run covers tabm-a-default, which then goes
        configs=5,
    ),
    Run(
        "text-tile",
        kind="study",
        question=(
            "Does TILE, the embedding of each text cell by a truncated language model that reads its row, lower the "
            "test error against TF-IDF as the text step?"
        ),
        entrants=tuple(entrant.id for entrant in ENTRANTS if entrant.scope == "text"),
        probes=PROBES,
    ),
    Run(
        "decision-holdout",
        kind="study",
        question=(
            "What do the models without validation predict on the tasks where a decision threshold can change the "
            "error, when they hold out a fifth of their rows for it and then fit again on all rows?"
        ),
        entrants=WITHOUT_VALIDATION,
        scope="threshold",
    ),
    Run(
        "group-key",
        kind="model",
        question=(
            "Does the group of each row, handed to TabPFN-3.5 as a column, lower its test error on the grouped "
            "tasks whose rows have labels of their own?"
        ),
        entrants=("TabPFN-3.5@2026-12-21",),
        probes=GROUP_KEY_PROBES,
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
    Decision(
        "2026-12-21",
        "post-hoc",
        CALIBRATED_LINES,
        evidence=(
            "Calibration and the decision rule are applied when results are read: a threshold for every model (the "
            "config's post_hoc), a temperature for these four lines. The runs calibration-validated and "
            "calibration-foundation fitted both in the run on the calibration scope: the mean test error over all "
            "splits fell by 1.5% for RandomForest, 1.6% for ExtraTrees, 1.6% for Linear and 0.9% for RealMLP with "
            "the temperature, and did not move for XGBoost, LightGBM, CatBoost, EBM, TabM, TabPack and Causilo-1.5 "
            "(+0.01%). The threshold cut the error by 24% to 38% for every model on the one core dataset whose "
            "binary metric takes labels (normalized_early_detection_utility), Causilo-1.5 with a holdout of a fifth "
            "of its rows."
        ),
        run="calibration-validated",
        post_hoc={"calibration": Temperature()},
    ),
)

LEDGER = Ledger(ENTRANTS, RUNS, DECISIONS, SCOPES)
"""The ledger of TabArena-v0.2."""
