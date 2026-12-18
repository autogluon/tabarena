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

from tabarena.contexts.tabarena_v0pt2.run_config import (
    RTX_PRO_6000,
    T2D_STANDARD_16,
    T2D_STANDARD_32,
    Method,
    RunConfig,
    TimesFit,
    hours,
)
from tabarena.pipeline import DefaultValidation

NO_VALIDATION = Method(configs=1, validation=None)
"""The default config, fit once on all sampled rows."""
FIVE_FOLDS = DefaultValidation(folds=5)
"""5 inner folds of the default splitter."""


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
        "XGBoost": Method(configs=20, validation=FIVE_FOLDS),
        "Linear": Method(configs=20, validation=FIVE_FOLDS),
        "RandomForest": Method(configs=20, validation=FIVE_FOLDS),
        "ExtraTrees": Method(configs=20, validation=FIVE_FOLDS),
        "RealMLP": Method(configs=1, validation=FIVE_FOLDS),
        "LightGBM": Method(configs=1, validation=FIVE_FOLDS),
        "CatBoost": Method(configs=1, validation=FIVE_FOLDS),
        "TabM": Method(configs=1, validation=FIVE_FOLDS),
        "TabPack": Method(configs=1, validation=FIVE_FOLDS),
        "EBM": Method(configs=1, validation=FIVE_FOLDS),
    }
    calibration = None  # decided per method later
    decision = None  # decided per method later

    # BeyondArena's limits, whatever the size of the task
    fit_limit = hours(4)
    predict_limit = hours(4)
    system_fit_limit = TimesFit(2)

    cpu_machine = T2D_STANDARD_16
    cpu_large_machine = T2D_STANDARD_32
    gpu_machine = RTX_PRO_6000

    reference = ("XGBoost (default)",)
    anchor_elo = 1000

    name = "tabarena-v0pt2-alpha"
