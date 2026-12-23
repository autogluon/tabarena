"""The config of TabArena-v0.2: every choice of the leaderboard, in one place.

:class:`TabArenaV0pt2Alpha` is the leaderboard: its time limits, its machines, its default pipeline, its splits and
its evaluation. The methods it holds are not listed here. They are the chosen entrants of its ledger
(:mod:`tabarena.contexts.tabarena_v0pt2.arena.ledger`, next to this file), which also holds every other entrant,
the runs under this protocol and the decisions that put an entrant on the leaderboard.

Three split sets, and who runs on each:

- ``full``, every split: the core roster of the ledger only, at its default config. This gives a dataset its
  core split count (:mod:`tabarena.contexts.tabarena_v0pt2.core`), and a new dataset starts here.
- ``core``, the first splits of every dataset as counted: the leaderboard, and every new entrant and study.
- ``lite``, the first split: pilots and smoke runs.

A run that plans with this config runs under the protocol of the leaderboard. A run that departs from it, under
other limits or with other pipeline elements for a method, is planned as a study named after the run, and its
results never mix with the leaderboard's.

A config is a subclass of :class:`~tabarena.contexts.tabarena_v0pt2.run_config.RunConfig` and sets every field
that has no default (a config that leaves one unset raises an error naming it).
``TabArenaV0pt2Alpha.settings()`` plans the leaderboard and prints its launches, and
``TabArenaV0pt2Alpha.settings(run="<name>")`` plans a run of the ledger.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.arena.dataset_subsets import DATASET_SUBSETS
from tabarena.contexts.tabarena_v0pt2.arena.ledger import LEDGER
from tabarena.contexts.tabarena_v0pt2.arena.prices import PRICES
from tabarena.contexts.tabarena_v0pt2.core import CoreRule
from tabarena.contexts.tabarena_v0pt2.run_config import (
    FEATURE_CACHE,
    RTX_PRO_6000,
    T2D_STANDARD_16,
    T2D_STANDARD_32,
    CertifyRules,
    FailurePolicy,
    InnerRules,
    PostHocRules,
    Rating,
    RunConfig,
    TimesFit,
    TuningPolicy,
    UpdatePolicy,
    hours,
    minutes,
)
from tabarena.pipeline import (
    Auto,
    ContainerSample,
    DatetimeParts,
    DefaultValidation,
    FeatureSteps,
    GroupContext,
    Holdout,
    PassOrResample,
    SmilesDescriptors,
    SpectrumBasic,
    TfidfText,
    Threshold,
    Types,
)
from tabarena.run.seeds import Seeds


class TabArenaV0pt2Alpha(RunConfig):
    """The leaderboard of TabArena-v0.2, in its alpha: the chosen entrant of every line on the core splits."""

    splits = "core"
    # Every entrant, run and decision of the arena. The roster is what the decisions put on the leaderboard: the
    # chosen entrant of every line with its configs and validation, today the 22 methods of the first full run at
    # their default config (`ledger.py` next to this file, summarised in ROSTER.md).
    ledger = LEDGER
    roster = LEDGER.roster()
    seed_replicates = (0,)
    # Seeds from the task's root seed (Data Foundry), each SeedSequence([root, replicate, repeat, fold]) for the
    # data (inner folds, samplers) and with the config appended for the model; frozen, so only stated here.
    seeds = Seeds.derive

    # The inner validation of a roster method without its own: 5 folds, cut by the task's regime.
    # IID: stratified k-fold on the target (k-fold on a regression).
    # Grouped: group k-fold, whole groups per fold, stratified by a group's class where the outer split is.
    # Temporal: blocked folds, contiguous blocks in time, without the outer gap around a validation block.
    # Every regime keeps entities apart as the outer split does, leaves classes with fewer than 2 rows (or
    # groups) out of validation, and repeats the 5 folds 5 times at or below 500 rows or groups (not in time).
    validation = DefaultValidation(folds=5)
    inner_rules = InnerRules(small_up_to=500, small_repeats=5, temporal_gap=False, rare_class_below=2)

    # Every model runs until its items pass, with its own fallback steps, and its pipeline elements may differ
    # from the others' (its validation, the sampler of a row-capped step); both are how the code runs.
    run_until_pass = True
    per_model_pipeline = True

    # The default pipeline of a model. Every method's version freezes it, so it is stated here and changes in
    # tabarena.pipeline.DEFAULT_PIPELINE with new method versions. A system gets no feature steps and no
    # calibration or decision rule; a method can state its own elements (its fallback steps, e.g. `row_cap`).
    # Data Foundry's draw for the row budget: at most 1M train rows (the 21 tasks above it), the newest year of a
    # temporal task extended back, whole groups of a grouped one, stratified on the target of a classification.
    sampler = ContainerSample()
    features = FeatureSteps(
        (
            ("types", Types()),  # two-valued columns to 0/1, constant and copied columns dropped
            ("text", TfidfText(n_components=32, ngram_range=(3, 4))),  # TF-IDF on character n-grams, then SVD
            ("datetime", DatetimeParts()),  # year, epoch seconds, cyclic month, day, hour, weekday
            ("smiles", SmilesDescriptors(blocks=("rdkit2d", "maccs", "ecfp4"), ecfp_size=1024)),  # RDKit
            ("spectrum", SpectrumBasic()),  # mass spectra: sqrt, smoothing, baseline, scaling; others pass
            ("group_context", GroupContext(n_top=50)),  # group aggregates, as the task's grouping context allows
        )
    )
    weighting = PassOrResample()  # weights to a model that uses them, rows redrawn by weight for the others
    final = Auto()  # the fold models predict test; a refit on all rows where the method states one
    # Calibration and the decision rule are applied when results are read, not in the run: a run fits neither, and
    # its stored validation predictions are post-processed once, when the method's results are packed (or at the
    # first read), as a run would: fitted on the inner folds and kept where they lower the validation error.
    # A threshold for every model, a temperature for the lines a decision of the ledger gives one (RandomForest,
    # ExtraTrees, Linear, RealMLP); a system does its own post-processing and gets none (`post_hoc_of`).
    calibration = None
    decision = None
    post_hoc = {"calibration": None, "decision": Threshold()}
    post_hoc_rules = PostHocRules(min_rows=500, thresholds=99, temperatures=(0.05, 20.0), check_folds=5)
    # A model without validation (the foundation models, KNN) holds out a fifth of its rows on the tasks where a
    # decision threshold can change the error (binary tasks whose metric takes labels), then fits again on all rows,
    # so the threshold has validated rows; on every other task it keeps its one fit on all sampled rows. The run
    # decision-holdout chose this strategy (ledger.py).
    # Whether inner folds would fit a better threshold is an open question of the ledger
    # (threshold-by-cross-validation), taken up again at ten such datasets.
    decision_validation = Holdout(fraction=0.2)

    # BeyondArena's limits, whatever the size of the task
    fit_limit = hours(4)
    predict_limit = hours(4)
    system_fit_limit = TimesFit(2)
    setup_limit = minutes(15)  # warm-up and loading the fitted models
    large_above_cells = 4_000_000  # train cells above which a task runs on the large machines

    cpu_machine = T2D_STANDARD_16
    cpu_large_machine = T2D_STANDARD_32
    gpu_machine = RTX_PRO_6000
    on_demand_above_s = None  # every item on spot
    worker_hours = 24.0
    # Only what ends for a reason outside the method runs again by itself. An item is ended from outside at its
    # limit times the factor plus the grace, or when its host is nearly out of memory.
    failures = FailurePolicy(
        attempts=3,
        retried=("infra", "preempted"),
        kill_factor=1.1,
        kill_grace_s=120.0,
        method_memory=0.85,
        host_nearly_full=0.9,
        memory_headroom=0.02,
    )
    prices = PRICES  # fixed spot prices of 2026-12-21 (arena/prices.py)

    reference = ("XGBoost (default)",)
    anchor_elo = 1000
    rating = Rating(bootstrap_rounds=100, interval=0.95, seed=0, scale=400, datasets_count="equally")
    max_imputed_share = None
    max_failed_share_of_dataset = None
    # The core splits: every method of the ledger's core roster runs at these settings on every split of a dataset
    # (default config, no tuning, 0 imputed), then BeyondArena's core2k allocation per dataset decides its split
    # count. A dataset keeps at least 3 splits and adds one while it removes at least 3e-4 of the variance of its
    # mean rank per machine hour, rounded up to whole repeats. The counts are committed per dataset
    # (core.CORE_COUNTS), so a new dataset adds its own: `settings(run=...)` of a `datasets` run of the ledger,
    # then `python -P -m tabarena.contexts.tabarena_v0pt2.core --store <store> --write`.
    core = CoreRule(floor=3, price=3e-4, complete_repeats=True)
    # The parts of the datasets a leaderboard is also read on (binary tasks, temporal splits with a gap, tasks with
    # a text column, ...): rules over the facts of a dataset, each with a leaderboard of its own that is anchored
    # like the main one, official from 10 datasets on (`dataset_subsets.py` next to this file).
    dataset_subsets = DATASET_SUBSETS

    # Tuning: 20 configs for every tuned model, the default included, until the open question twenty-configs is
    # answered; the ensemble is greedy over the tried configs.
    tuning = TuningPolicy(configs=20, ensemble_size=40, trajectory=(2, 5, 10, 25, 50, 100, 200))
    # A better pipeline step (a text encoder, a calibration): one pilot, then the front and the top three of the
    # subset it acts on and of all data, then everyone else at the next refresh. The costs are recommendations, and
    # a maintainer decides on each round. The steps are in the knowledge-tabarena skill, references/updates.md.
    updates = UpdatePolicy(
        pilots=1,
        round_one_front=True,
        round_one_top=3,
        round_one_on=("subset", "all"),
        recommended_usd_per_model=100.0,
        recommended_usd_per_round=500.0,
        second_rows=1,
        refresh=("a new dataset release", "a maintainer's call"),
        picks=("text", "validation", "threshold", "temperature", "ensemble"),
    )

    certify_tiers = ("fast",)
    certify_rules = CertifyRules(joint_prediction=0.01)
    feature_cache = FEATURE_CACHE
    require_features = True

    name = "tabarena-v0pt2-alpha"
    release = "TabArena-v0.2-dev-hub@2026.12.0-rc8"
