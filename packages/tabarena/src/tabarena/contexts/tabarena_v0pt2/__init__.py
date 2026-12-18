"""TabArena-v0.2: the arena on one Data Foundry release."""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.bridge import bridge_agreement, bridge_panel, shared_datasets
from tabarena.contexts.tabarena_v0pt2.budget import POLICY
from tabarena.contexts.tabarena_v0pt2.config import Board, FirstRun, FirstRunAllSplits, FirstTrial
from tabarena.contexts.tabarena_v0pt2.context import CertificateError, TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation, EvaluationSettings, MethodState
from tabarena.contexts.tabarena_v0pt2.run_config import (
    AS_METHOD,
    FEATURE_CACHE,
    NOTSET,
    RTX_PRO_6000,
    SAME_AS_FIT,
    T2D_STANDARD_16,
    T2D_STANDARD_32,
    Hardware,
    Method,
    RunConfig,
    ScaledLimit,
    TimeLimits,
    TimesFit,
    hours,
    minutes,
)
from tabarena.contexts.tabarena_v0pt2.runs import FIRST_RUN, FIRST_RUN_ALL_SPLITS, FIRST_TRIAL, MACHINES, RunSettings
from tabarena.contexts.tabarena_v0pt2.studies import STUDY_PLANS, StudyPlan, against_board, post_effect, seed_spread
from tabarena.contexts.tabarena_v0pt2.subsets import SUBSETS, Subset
from tabarena.contexts.tabarena_v0pt2.website.leaderboard import (
    GRID_AXES,
    TUNING_VIEWS,
    grid_cells,
    method_facts,
    pool_entries,
    website_leaderboard,
    write_website_grid,
    write_website_leaderboard,
)

__all__ = [
    "AS_METHOD",
    "FEATURE_CACHE",
    "FIRST_RUN",
    "FIRST_RUN_ALL_SPLITS",
    "FIRST_TRIAL",
    "GRID_AXES",
    "MACHINES",
    "NOTSET",
    "POLICY",
    "RTX_PRO_6000",
    "SAME_AS_FIT",
    "STUDY_PLANS",
    "SUBSETS",
    "T2D_STANDARD_16",
    "T2D_STANDARD_32",
    "TUNING_VIEWS",
    "Board",
    "CertificateError",
    "Evaluation",
    "EvaluationSettings",
    "FirstRun",
    "FirstRunAllSplits",
    "FirstTrial",
    "Hardware",
    "Method",
    "MethodState",
    "RunConfig",
    "RunSettings",
    "ScaledLimit",
    "StudyPlan",
    "Subset",
    "TabArenaV0pt2Context",
    "TimeLimits",
    "TimesFit",
    "against_board",
    "bridge_agreement",
    "bridge_panel",
    "hours",
    "method_facts",
    "minutes",
    "post_effect",
    "seed_spread",
    "shared_datasets",
    "website_leaderboard",
    "write_website_grid",
    "write_website_leaderboard",
]
