"""The ledger of TabArena-v0.2: its entrants, the runs under its protocol and the decisions on its leaderboard.

This is the file to edit. A new model, a new version of a model or a model with another pipeline is an
:class:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Entrant`. Work under the protocol is a
:class:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Run`. Nothing reaches the leaderboard without a
:class:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Decision`, which a maintainer makes on the evidence it
states. ``ROSTER.md`` next to this file is written from it and the methods' histories
(``python -P -m tabarena.contexts.tabarena_v0pt2.ledger write``).

Keep this file short. It states what holds now, and git keeps how it got there:

- One run per question. A run that grows keeps its entry: more splits, datasets or configs are an edit of its
  ``splits``, ``datasets`` or ``configs``, never a second run for the rest. A run is named after its question, so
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

from tabarena.contexts.tabarena_v0pt2.arena.dataset_subsets import DATASET_SUBSETS
from tabarena.contexts.tabarena_v0pt2.ledger.model import Answer, Decision, Entrant, Ledger, Question, Run
from tabarena.pipeline import DEFAULT_FEATURES, GroupKey, Holdout, Temperature, Threshold, TileText

CALIBRATED = {"calibration": Temperature(), "decision": Threshold()}
"""A temperature for a metric that reads probabilities and a threshold for one that reads labels. Each is fitted
on the validated rows of a fit and kept only where it lowers the error on validated rows it was not fitted on."""
CALIBRATED_NOTE = "A temperature and a decision threshold, fitted on the inner validation and kept where they help."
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
    Entrant(
        "KNN@2026-12-17",
        version="2",
        validation=None,
        note="Version 2 fits KNN again on all rows after a holdout. Its results of version 1 hold on every task that "
        "runs without one, so all but those with a decision threshold.",
    ),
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

TILE_PICKS = {
    "text": "TILE",
    "validation": "none",
    "threshold": "on a holdout of a fifth of the rows, then a fit on all rows",
    "temperature": "none",
    "ensemble": "none, one config",
}
"""The picks of the foundation models and KNN with TILE as the text step."""

ENTRANTS = (
    *FIRST_RUN,
    # calibration and the decision threshold, on the tasks whose metric they can change
    *(
        Entrant(
            f"{method}@2026-12-21",
            version,
            parent=parent,
            pipeline=CALIBRATED,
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
        note="A holdout of a fifth of the rows before the fit on all rows, for a temperature and a decision threshold.",
    ),
    # TILE as the text step, on the tasks with a text column: one foundation model first, with the window of
    # widths TILE states for one, to see whether the step helps at all before other methods run with it
    Entrant(
        "Causilo-1.5@2026-12-21b",
        version="1",
        validation=None,
        parent="Causilo-1.5@2026-12-17",
        pipeline={"features": DEFAULT_FEATURES.swap("text", TileText())},
        note=(
            "TILE in place of TF-IDF as the text step: each text cell embedded by the first 14 blocks of "
            "Llama-3.1-8B, which read the whole row, then a PCA per column on the train rows, with as many "
            "components as bring the input to 200 to 800 columns."
        ),
        picks=TILE_PICKS,
    ),
    # round one of TILE (R-UPDATE-3): the Pareto front and the three strongest models, on the text datasets and on
    # all data, next to the pilot above
    *(
        Entrant(
            f"{method}@2026-12-23",
            version,
            validation=None,
            parent=parent,
            pipeline={"features": DEFAULT_FEATURES.swap("text", TileText())},
            note="TILE in place of TF-IDF as the text step, as Causilo-1.5@2026-12-21b.",
            picks=TILE_PICKS,
        )
        for method, version, parent in (
            ("KNN", "2", "KNN@2026-12-17"),
            ("LightPFN-2", "1", "LightPFN-2@2026-12-17"),
            ("Seldon-Mini", "1", "Seldon-Mini@2026-12-17"),
            ("Kumo-Tabular-Small", "2", "Kumo-Tabular-Small@2026-12-18"),
            ("Kumo-Tabular-Medium", "2", "Kumo-Tabular-Medium@2026-12-18"),
            ("Kumo-Tabular", "2", "Kumo-Tabular@2026-12-18"),
            ("TabPFN-3.5", "1", "TabPFN-3.5@2026-12-17"),
        )
    ),
    # the group of each row as a column, for a model that reads group keys
    Entrant(
        "TabPFN-3.5@2026-12-21",
        version="1",
        validation=None,
        parent="TabPFN-3.5@2026-12-17",
        pipeline={"features": DEFAULT_FEATURES.plus("group_key", GroupKey())},
        note=(
            "The group of each row as a column (the GroupKey step), which reaches tabpfn as `group_col`: a hash of "
            "the group's name, so it says which rows belong together and nothing a name says, and a group the fit "
            "did not see has a value the fit did not see. Certified with the step (ledger certify)."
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
    # TabM with the search space of the agentic modules: a line of its own, because its default config is another
    # pipeline than TabM's (the package's preprocessing and bf16), and the line to tune in place of TabM
    Entrant(
        "TabM-A@2026-12-21b",
        version="3",
        note=(
            "TabM split into stages with agent-written candidate modules per stage; the line that is tuned. A fit "
            "keeps at most 1,000 columns, runs the optimizers in fewer kernels, takes the out-of-fold prediction from "
            "the fit, and compiles the train loop from 5M training cells, 2 to 3 times faster there. "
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

TUNED = (
    "XGBoost@2026-12-18",
    "LightGBM@2026-12-20",
    "CatBoost@2026-12-18",
    "RandomForest@2026-12-18",
    "ExtraTrees@2026-12-18",
    "Linear@2026-12-18",
    "TabM-A@2026-12-21b",
)
"""The entrants that run 20 configs under their method's own keys: the first 20 of the frozen list, the default
included. TabM-A is tuned in place of TabM. RealMLP is tuned at a later version, in a run of its own."""

SAME_STEP = (
    "Step 1, the 50,000 columns of the highest score: every split that needed a step passed at it with the version of "
    "the full run. Only the record of the first split, of an earlier version, names the cap in another way."
)
"""Why the tuning runs start two datasets at step 1."""

RUNS = (
    Run(
        "core-protocol-rc8",
        kind="datasets",
        question="How many outer splits does each of the 193 datasets of the release keep for core?",
        entrants=CORE_ROSTER,
        splits="full",
        answer=Answer(
            "2026-12-20",
            "The core splits are 2,105 of the 3,473 outer splits, 3 to 60 per dataset, by the rule of the core "
            "splits (a floor of 3 splits, a price of 3e-4, whole repeats); arena/core_counts.json holds them. Its "
            "22 methods are the core roster and the first entrant of each line.",
            evidence="The 22 methods complete on all 3,473 splits of the 193 datasets with no imputed cell.",
        ),
    ),
    Run(
        "tuning-20-configs",
        kind="study",
        question=(
            "What do 20 configs add over the default config of the tree models, the linear model and TabM-A, and where "
            "does TabM-A stand next to TabM?"
        ),
        entrants=TUNED,
        configs=20,
        start_steps=(("XGBoost", "gse40279_methylation_age", 1), ("CatBoost", "gse40279_methylation_age", 1)),
        start_reason=SAME_STEP,
    ),
    # version 4 stores its results under this run, so the row of version 3 stays as it is until a decision
    Run(
        "realmlp-tuning",
        kind="model",
        question=(
            "Does the faster fit of RealMLP keep the errors of its default config, and what do 20 configs add to it?"
        ),
        entrants=("RealMLP@2026-12-21b",),
        configs=20,
        start_steps=(("RealMLP", "gse40279_methylation_age", 1), ("RealMLP", "numerai_v5_2_1m", 1)),
        start_reason=SAME_STEP,
    ),
    Run(
        "calibration-validated",
        kind="study",
        question=(
            "Do a temperature and a decision threshold, fitted on the inner validation, lower the test error of the "
            "methods that validate?"
        ),
        entrants=tuple(
            entrant.id for entrant in ENTRANTS if entrant.pipeline is CALIBRATED and entrant.method != "Causilo-1.5"
        ),
        answer=Answer(
            "2026-12-21",
            "A temperature for RandomForest, ExtraTrees, Linear and RealMLP; none for XGBoost, LightGBM, CatBoost, "
            "EBM, TabM and TabPack, which change by less than 0.15%. A decision threshold for every model. Both are "
            "applied when results are read (the post-hoc decision of 2026-12-21), so these entrants stay candidates.",
            evidence=(
                "Each stored fit scored with and without the elements on all 432 splits. Mean change of the test "
                "error with the temperature: ExtraTrees -1.63%, Linear -1.62%, RandomForest -1.52%, RealMLP -0.88%, "
                "CatBoost and TabM -0.13%, EBM -0.08%, LightGBM -0.01%, TabPack +0.03%, XGBoost +0.04%. The "
                "threshold changes the error on the one core dataset whose binary metric takes labels "
                "(normalized_early_detection_utility), by -24% to -38% for every model. Elo against the parents, "
                "all intervals overlapping: Linear +8.4, RandomForest +7.3, ExtraTrees +6.8, TabPack +4.0, EBM "
                "+3.1, CatBoost +2.5, TabM +1.4, LightGBM +0.9, XGBoost 0."
            ),
        ),
    ),
    Run(
        "calibration-foundation",
        kind="model",
        question=(
            "Does a foundation model gain from a temperature and a decision threshold when it holds out a fifth of "
            "its rows to fit them?"
        ),
        entrants=("Causilo-1.5@2026-12-21",),
        answer=Answer(
            "2026-12-21",
            "No temperature for a foundation model. The threshold helps where a metric takes labels, so a model "
            "without validation holds out a fifth of its rows on the tasks where a threshold can change the error "
            "(decision_validation in the config), and the run decision-holdout fits them so.",
            evidence=(
                "Causilo-1.5 with a holdout of a fifth of its rows and a fit on all rows after it, on all 432 "
                "splits: the temperature, kept on 34, changed the mean test error by +0.01%; the threshold cut it "
                "by 31% on normalized_early_detection_utility."
            ),
        ),
    ),
    Run(
        "text-tile",
        kind="study",
        question=(
            "Does TILE, the embedding of each text cell by a truncated language model that reads its row, lower the "
            "test error against TF-IDF as the text step?"
        ),
        entrants=(
            "Causilo-1.5@2026-12-21b",  # the pilot
            "KNN@2026-12-23",
            "LightPFN-2@2026-12-23",
            "Seldon-Mini@2026-12-23",
            "Kumo-Tabular-Small@2026-12-23",
            "Kumo-Tabular-Medium@2026-12-23",
            "Kumo-Tabular@2026-12-23",
            "TabPFN-3.5@2026-12-23",
        ),
        answer=Answer(
            "2026-12-23",
            "TILE for Causilo-1.5, Kumo-Tabular, Kumo-Tabular-Medium, Kumo-Tabular-Small, Seldon-Mini, LightPFN-2 and "
            "KNN, with TF-IDF as the second row of each. TF-IDF for TabPFN-3.5, whose Elo does not rise. The models "
            "outside the run keep TF-IDF until the refresh.",
            evidence=(
                "All 140 core splits of the 22 text datasets for each of the 8 models, no imputed cell, each model "
                "swapped in alone. Mean change of the test error with its 95% interval, and the change of the Elo on "
                "the text datasets and on all data: Causilo-1.5 -9.4% (-16.7 to -2.8), +73, +5; Kumo-Tabular -8.7% "
                "(-15.3 to -2.8), +97, +8; Kumo-Tabular-Medium -9.3% (-15.8 to -3.2), +133, +12; Kumo-Tabular-Small "
                "-8.3% (-14.2 to -2.8), +125, +12; Seldon-Mini -9.1% (-15.3 to -3.4), +129, +13; LightPFN-2 -7.7% "
                "(-14.3 to -1.9), +136, +14; KNN -12.9% (-22.7 to -3.1), +376, +32; TabPFN-3.5 -7.1% (-14.3 to "
                "-0.7), -12, -1. Almost all of the gain is on six datasets, picked out after the results were read: "
                "huntprohibited_1m, phreshphish_phishing_pages, emscad, wine_world_cost, kickstarter and "
                "mercari_price_suggestion. TILE adds about 2.20 USD per text split, almost all for the embeddings."
            ),
        ),
    ),
    Run(
        "decision-holdout",
        kind="study",
        question=(
            "What do the models without validation predict on the tasks where a decision threshold can change the "
            "error, when they hold out a fifth of their rows for it and then fit again on all rows?"
        ),
        entrants=WITHOUT_VALIDATION,
        subset="can-threshold",
        answer=Answer(
            "2026-12-22",
            "The holdout gives every model without validation a threshold that lowers its test error, so it stays "
            "the default (decision_validation in the config): on the threshold scope such a model holds out a fifth "
            "of its rows, fits again on all rows, and the threshold is fitted on the held-out predictions when the "
            "results are read. Its results on the scope replace those of the full run. Open: whether inner "
            "cross-validation in place of the holdout fits a better threshold, at about k times the fit cost.",
            evidence=(
                "sepsis_prediction_1m, the one core dataset of the scope, 3 splits per model, the threshold kept on "
                "all 36. Mean test error without and with the threshold: Causilo 0.986 to 0.632, TabPFN-3.5 0.998 "
                "to 0.649, Causilo-1.5 0.960 to 0.667, Seldon-Mini 0.996 to 0.671, TabPFN-3.5-Fast 0.960 to 0.671, "
                "LightPFN-2 0.999 to 0.674, Kumo-Tabular-Small 0.976 to 0.680, Kumo-Tabular-Medium 0.869 to 0.688, "
                "Kumo-Tabular 0.926 to 0.692, Seldon 0.940 to 0.708, LimiX-2-1016 0.971 to 0.786 (at its fallback "
                "step of 20,000 rows), KNN 0.994 to 0.862; the validated models with their own threshold: TabPack "
                "0.617, RealMLP 0.628, CatBoost 0.640, LightGBM 0.689, XGBoost 0.711. Elo on the core splits, with "
                "these results in place of the full run's: TabPFN-3.5 +5.5, Causilo +4.7, Seldon-Mini and "
                "LightPFN-2 +3.7, Causilo-1.5 +3.0, Kumo-Tabular-Small +2.9, TabPFN-3.5-Fast +2.7, Kumo-Tabular "
                "+1.7, Kumo-Tabular-Medium +1.5, Seldon and LimiX-2-1016 +1.3, KNN -1.0, all within the intervals. "
                "On the six datasets of the subset metric-decision (the score depends on a cut-off, below the official "
                "count): TabPFN-3.5 +145, Causilo +138, LightPFN-2 +110, Seldon-Mini +105, Causilo-1.5 +84, "
                "Kumo-Tabular-Small +83, TabPFN-3.5-Fast +75, Kumo-Tabular +40, Kumo-Tabular-Medium +36, Seldon +32, "
                "LimiX-2-1016 +31, KNN -1.5."
            ),
        ),
    ),
    Run(
        "group-key",
        kind="model",
        question=(
            "Does the group of each row, handed to TabPFN-3.5 as a column, lower its test error on the grouped "
            "tasks whose rows have labels of their own?"
        ),
        entrants=("TabPFN-3.5@2026-12-21",),
        answer=Answer(
            "2026-12-21",
            "No clear gain: the line of TabPFN-3.5 stays as it is and the entrant stays a candidate, to revisit if "
            "other methods or entrants read group keys to a clearly different effect. On these splits no test row's "
            "group is in train, so the key is one the fit did not see at predict time.",
            evidence=(
                "Complete, no failed item. Elo +3.7 against TabPFN-3.5@2026-12-17 with overlapping intervals; lower "
                "error on 28 of the 50 datasets and higher on 22, mean change -0.4%, median -0.1%."
            ),
        ),
    ),
)

DECISIONS = (
    Decision(
        "2026-12-20",
        ("core-roster", "choose"),
        CORE_ROSTER,
        run="core-protocol-rc8",
    ),
    Decision(
        "2026-12-21",
        "post-hoc",
        CALIBRATED_LINES,
        run="calibration-validated",
        post_hoc={"calibration": Temperature()},
    ),
    Decision(
        "2026-12-23",
        "choose",
        ("Causilo-1.5@2026-12-21b",),
        run="text-tile",
        evidence=(
            "The pilot of TILE, on the 22 text datasets (140 core splits): Elo 1453 against 1371 with TF-IDF there and "
            "1298 against 1293 on all data. The error falls by 9.4% on average (95% interval 2.8% to 16.9%), on 13 of "
            "the 22 datasets, at about four times the cost per split. The memory test of its language model flags no "
            "dataset (10 clear, 12 with cells too short for a verdict)."
        ),
    ),
    Decision(
        "2026-12-23",
        "second-row",
        ("Causilo-1.5@2026-12-17",),
        run="text-tile",
        evidence="TF-IDF is the cheaper version of the line: about a quarter of the cost per split on the text datasets.",
    ),
    Decision(
        "2026-12-23",
        "choose",
        (
            "KNN@2026-12-23",
            "LightPFN-2@2026-12-23",
            "Seldon-Mini@2026-12-23",
            "Kumo-Tabular-Small@2026-12-23",
            "Kumo-Tabular-Medium@2026-12-23",
            "Kumo-Tabular@2026-12-23",
        ),
        run="text-tile",
    ),
    Decision(
        "2026-12-23",
        "second-row",
        (
            "KNN@2026-12-17",
            "LightPFN-2@2026-12-17",
            "Seldon-Mini@2026-12-17",
            "Kumo-Tabular-Small@2026-12-18",
            "Kumo-Tabular-Medium@2026-12-18",
            "Kumo-Tabular@2026-12-18",
        ),
        run="text-tile",
        evidence=(
            "TF-IDF is the cheaper version of each line: 0.05 to 0.19 USD per split on the text datasets, against 2.21 "
            "to 2.38 USD with TILE."
        ),
    ),
)

QUESTIONS = (
    Question(
        "tile-refresh",
        "Which of the models outside the run text-tile gain from TILE in place of TF-IDF on the text datasets?",
        holds="TF-IDF for the 14 models that have not run with TILE (R-UPDATE-6).",
        state="parked",
        reopen="The next refresh: a new dataset release, or a maintainer's call.",
    ),
    Question(
        "twenty-configs",
        "What do 20 configs add over the default config, and does one model lead because it was tuned?",
        holds="Every model is on the leaderboard with its default config; a tuned model runs 20 configs.",
        state="next",
    ),
    Question(
        "more-than-twenty-configs",
        "Would more than 20 configs change the order of the models?",
        holds="A tuned model runs 20 configs.",
        state="parked",
        reopen="The result of twenty-configs, if the gain has not levelled off by then.",
    ),
    Question(
        "threshold-by-cross-validation",
        "Do inner folds in place of the holdout fit a better threshold for the models without validation?",
        holds="They hold out a fifth of their rows on such a task and then fit again on all rows.",
        state="parked",
        reopen="Ten datasets on which a threshold can change the error.",
        datasets=("can-threshold", 10),
    ),
    Question(
        "temporal-inner-gap",
        "Should the inner folds of temporal tasks leave the gap the test window has?",
        holds="A validation block sits next to its fit rows in time, as in BeyondArena.",
        state="parked",
        reopen="A sign that a chosen config or a stopping point is worse on the tasks with a gap.",
    ),
    Question(
        "rare-class-rows",
        "Should the rows of a class with fewer than two rows be fitted on instead of left out?",
        holds="They are in no fit and no validation. No split of the release drops a row.",
        state="parked",
        reopen="The first split that drops a row (`rows_dropped` of its record).",
    ),
)
"""What the protocol leaves open. An answered question is its run, so it leaves this list."""

LEDGER = Ledger(ENTRANTS, RUNS, DECISIONS, QUESTIONS, DATASET_SUBSETS)
"""The ledger of TabArena-v0.2."""
