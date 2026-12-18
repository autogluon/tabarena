"""The runs of TabArena-v0.2 and the board's time limits: every choice of a run, in one place.

A run is a subclass of :class:`~tabarena.contexts.tabarena_v0pt2.run_config.RunConfig` and sets every field that
has no default (a config that leaves one unset raises an error naming it). ``FirstRun.settings()`` plans the run and
prints its launches. A run whose limits or pipeline depart from the board's is planned as a study named after the
run, and its results never mix with the board's.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.run_config import (
    RTX_PRO_6000,
    SAME_AS_FIT,
    T2D_STANDARD_16,
    T2D_STANDARD_32,
    Method,
    RunConfig,
    ScaledLimit,
    TimeLimits,
    TimesFit,
    hours,
)
from tabarena.pipeline import DefaultValidation

NO_VALIDATION = Method(configs=1, validation=None)
"""The default config, fit once on all sampled rows."""
FIVE_FOLDS = DefaultValidation(folds=5)
"""5 inner folds of the default splitter."""


class Board(TimeLimits):
    """The time limits of the board: a task of up to 518,400 cells gets one hour, one of 51.84 million or more ten."""

    fit_limit = ScaledLimit(seconds_per_sqrt_cell=5, at_least=hours(1), at_most=hours(10))
    predict_limit = SAME_AS_FIT
    system_fit_limit = TimesFit(4)


class FirstTrial(RunConfig):
    """The first trial: the default config of 14 methods on split 1 of every task."""

    subset = "lite"
    roster = dict.fromkeys(
        [
            "Causilo-1.5",
            "Kumo-Tabular",
            "Kumo-Tabular-Medium",
            "TabPFN-3.5",
            "Seldon",
            "LimiX-2-1016",
            "Causilo",
            "Kumo-Tabular-Small",
            "TabPFN-3.5-Fast",
            "Seldon-Mini",
            "LightPFN-2",
            "RealMLP",
            "XGBoost",
            "Linear",
        ],
        NO_VALIDATION,
    )
    calibration = None
    decision = None

    # BeyondArena's limits, whatever the size of the task
    fit_limit = hours(4)
    predict_limit = hours(4)
    system_fit_limit = TimesFit(2)

    cpu_machine = T2D_STANDARD_16
    cpu_large_machine = T2D_STANDARD_32
    gpu_machine = RTX_PRO_6000

    reference = ("XGBoost (default)",)
    anchor_elo = 1000

    name = "first-trial"


class FirstRun(RunConfig):
    """The first run, the current one: split 1 of every task."""

    subset = "lite"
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
    calibration = None  # decided per method after the pilot
    decision = None  # decided per method after the pilot

    # BeyondArena's limits, whatever the size of the task
    fit_limit = hours(4)
    predict_limit = hours(4)
    system_fit_limit = TimesFit(2)

    cpu_machine = T2D_STANDARD_16
    cpu_large_machine = T2D_STANDARD_32
    gpu_machine = RTX_PRO_6000

    reference = ("XGBoost (default)",)
    anchor_elo = 1000

    name = "first-run"


class FirstRunAllSplits(FirstRun):
    """The first run on every split of every task."""

    subset = "full"
