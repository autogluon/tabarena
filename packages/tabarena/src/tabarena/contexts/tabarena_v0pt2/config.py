"""The config of TabArena-v0.2: every choice of the leaderboard, in one place.

:class:`TabArenaV0pt2Alpha` is the leaderboard: the methods it holds with their configs and inner validation,
its time limits, its machines and its evaluation. A run that plans with it adds results to the leaderboard. A
run that departs from it, under other limits or with other pipeline elements for a method, is planned as a study
named after the run, and its results never mix with the leaderboard's.

A config is a subclass of :class:`~tabarena.contexts.tabarena_v0pt2.run_config.RunConfig` and sets every field
that has no default (a config that leaves one unset raises an error naming it).
``TabArenaV0pt2Alpha.settings()`` plans the leaderboard's run and prints its launches.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.core import CoreRule
from tabarena.contexts.tabarena_v0pt2.prices import PRICES
from tabarena.contexts.tabarena_v0pt2.run_config import (
    FEATURE_CACHE,
    RTX_PRO_6000,
    T2D_STANDARD_16,
    T2D_STANDARD_32,
    Method,
    RunConfig,
    TimesFit,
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
    PassOrResample,
    SmilesDescriptors,
    SpectrumBasic,
    TfidfText,
    Types,
)
from tabarena.run.seeds import Seeds

NO_VALIDATION = Method(configs=1, validation=None)
"""The default config, fit once on all sampled rows."""


class TabArenaV0pt2Alpha(RunConfig):
    """The leaderboard of TabArena-v0.2, in its alpha: split 1 of every task."""

    subset = "lite"  # "full" once every split has run
    roster = {
        "Causilo-1.5": NO_VALIDATION,
        "Kumo-Tabular": NO_VALIDATION,
        "Kumo-Tabular-Medium": NO_VALIDATION,
        "TabPFN-3.5": NO_VALIDATION,
        "Seldon": NO_VALIDATION,
        "LimiX-2-1016": NO_VALIDATION,
        "Causilo": NO_VALIDATION,
        "Kumo-Tabular-Small": NO_VALIDATION,
        "TabPFN-3.5-Fast": NO_VALIDATION,
        "Seldon-Mini": NO_VALIDATION,
        "LightPFN-2": NO_VALIDATION,
        "KNN": NO_VALIDATION,
        "XGBoost": Method(configs=20),
        "Linear": Method(configs=20),
        "RandomForest": Method(configs=20),
        "ExtraTrees": Method(configs=20),
        "RealMLP": Method(configs=1),
        "LightGBM": Method(configs=1),
        "CatBoost": Method(configs=1),
        "TabM": Method(configs=1),
        "TabPack": Method(configs=1),
        "EBM": Method(configs=1),
    }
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
    calibration = None  # the default pipeline's is Temperature(); per method later
    decision = None  # the default pipeline's is Threshold(); per method later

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
    # Spot USD per hour behind the cost axis (SkyPilot's GCP catalog of 2026-12-17, mean over zones):
    # t2d-standard-16 0.361, t2d-standard-32 0.723, g4-standard-48 with its RTX PRO 6000 1.614.
    prices = PRICES

    reference = ("XGBoost (default)",)
    anchor_elo = 1000
    max_imputed_share = None
    max_failed_share_of_dataset = None
    # The core subset: every roster method above runs at these settings on every split of a dataset (default config,
    # no tuning, 0 imputed), then BeyondArena's core2k allocation per dataset decides its split count. A dataset
    # keeps at least 3 splits and adds one while it removes at least 3e-4 of the variance of its mean rank per
    # machine hour, rounded up to whole repeats. The counts are committed per dataset (core.CORE_COUNTS), so a new
    # dataset adds its own: `python -P -m tabarena.contexts.tabarena_v0pt2.core --store <store> --write`.
    core = CoreRule(floor=3, price=3e-4, complete_repeats=True)

    certify_tiers = ("fast",)
    feature_cache = FEATURE_CACHE
    require_features = True

    name = "tabarena-v0pt2-alpha"
    release = "TabArena-v0.2-dev-hub@2026.12.0-rc8"
