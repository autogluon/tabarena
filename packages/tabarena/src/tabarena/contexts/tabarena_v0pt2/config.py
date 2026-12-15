"""Every parameter of the TabArena-v0.2 pipeline, in one place, with its value.

:class:`TabArenaV0pt2Config` states the board: the rules every run of the arena keeps. A run with other choices is
a subclass that overrides attributes, as :class:`TabArenaV0pt2Alpha` (the alpha run, planned as the study
``first-trial``) does::

    class ShorterFits(TabArenaV0pt2Alpha):
        name = "shorter-fits"
        fit_min_s = fit_max_s = 3600  # one hour a fit
        predict_s = 3600

``Config.settings()`` gives the :class:`~tabarena.contexts.tabarena_v0pt2.runs.RunSettings` that plan the run and
print its launches, and ``Config.context()`` the arena on its release. :class:`TabArenaV0pt2Context` reads its
defaults (budget policy, config count, certify tiers, release) from the config it names in its attribute
``config``, so a context subclass with another config is the arena under that config. A run whose budget or
pipeline departs from the board's is planned as a study named after the run, and its results never mix with the
board's.

The pipeline of each method (its sampler, validation, feature steps, calibration, decision rule) is part of the
method's settings and frozen in its history (``tabarena.method.frozen``). A run only replaces elements for every
method (:attr:`TabArenaV0pt2Config.pipeline`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.pipeline import DEFAULT_FEATURES, NoValidation
from tabarena.run import DEFAULT_MACHINE, LARGE_MACHINE, BudgetPolicy

if TYPE_CHECKING:
    from pathlib import Path

    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.runs import RunSettings
    from tabarena.pipeline import FeatureSteps

Track = Literal["cpu", "gpu"]

FEATURE_CACHE = "TabArena/TabArena-v0.2-features"
"""The feature cache of the arena: a Hub dataset repository of its own, apart from every release.

It holds the outputs of the costly feature steps for the board and for the studies the arena names
(``tabflow prepare --features``, ``tabflow features --publish``, or ``TABARENA_FEATURE_CACHE``). A release holds
no entry: the cache grows with every study and step version, and it can be deleted and built again.
"""


@dataclass(frozen=True)
class Hardware:
    """The machine of one track and tier, as a launch asks the backend for it.

    Args:
        cpus: Virtual CPUs, as the backend counts them: on most machine types 16 are 8 physical cores, which a
            method is given.
        memory_gb: Memory of the machine.
        gpus: GPUs of the machine.
        accelerator: The GPU, with ``gpus``; a SkyPilot name such as ``L4``.
        instance_type: A machine type the launch pins in place of the minimums of ``cpus`` and ``memory_gb``,
            such as one with a physical core per virtual CPU (``t2d-standard-16``). ``cpus`` and ``memory_gb``
            then describe it.
    """

    cpus: int
    memory_gb: int
    gpus: int = 0
    accelerator: str | None = None
    instance_type: str | None = None

    def __post_init__(self) -> None:
        if (self.gpus > 0) != (self.accelerator is not None):
            raise ValueError("A machine with GPUs names its accelerator, and one without names none.")

    def launch_flags(self) -> str:
        """The options of ``tabflow launch`` that ask for this machine."""
        if self.instance_type is not None:
            flags = f"--instance-type {self.instance_type}"
        else:
            flags = f"--cpus {self.cpus} --memory-gb {self.memory_gb}"
        return flags + (f" --gpus {self.gpus} --accelerator {self.accelerator}" if self.gpus else "")


class TabArenaV0pt2Config:
    """The board of TabArena-v0.2: every parameter of a run and its value. Override in a subclass to change one."""

    # ------------------------------------------------------------------------------------------------ the run
    name: ClassVar[str] = "board"
    """The name of the run, for its stores and launches; the study's name when the run departs from the board."""
    release: ClassVar[str] = "TabArena-v0.2-dev-hub@2026.12.0-rc8"
    """The Data Foundry release, as ``name@version``."""
    subset: ClassVar[str] = "full"
    """A subset of the arena (``tabarena.contexts.tabarena_v0pt2.subsets.SUBSETS``): ``full``, ``pilot``, ..."""
    roster: ClassVar[Mapping[str, int]] = {}
    """Every method of the run and the configs it runs, counted from the default. A run needs one method or more."""
    n_configs: ClassVar[int] = 25
    """The configs of a method that every split runs when the roster does not say, counted from the default."""
    seed_replicates: ClassVar[tuple[int, ...]] = (0,)
    """The seed replicates: 0 is the board, the others are seed studies."""

    # ---------------------------------------------------------------------------- the time limits of an item
    # The fit budget is ``fit_a * cells ** fit_b`` seconds, held between ``fit_min_s`` and ``fit_max_s``. The cells
    # of a task are its train rows times the columns ``count_columns`` hand a model (a text column counts as its
    # 32 components, a SMILES as its 1,407 descriptors). The board's numbers give a task of up to 518,400 cells
    # one hour and one of 51.84 million cells or more ten hours.
    fit_a: ClassVar[float] = 5.0
    fit_b: ClassVar[float] = 0.5
    fit_min_s: ClassVar[float] = 3_600.0
    fit_max_s: ClassVar[float] = 36_000.0
    predict_s: ClassVar[float | Literal["fit"] | None] = "fit"
    """The limit of the prediction of the test rows: seconds, ``"fit"`` for the item's fit budget, or ``None``."""
    setup_s: ClassVar[float] = 900.0
    """The limit of the warm-up and of loading the fitted models before the prediction."""
    system_multiple: ClassVar[float] = 4.0
    """A system's fit budget, in fit budgets of a model."""
    part_caps: ClassVar[Mapping[str, float] | None] = None
    """Limits of single phases of an item (``sampler``, ``features``, ``post``) in seconds; ``None`` for none."""
    large_above_cells: ClassVar[float | None] = 4_000_000
    """A task with more train cells runs on the large machine tier, for every method. The 45 tasks of the dev
    release fall into two groups, 30 with at most 3.0 million cells and 15 with 5.4 million or more; the bound
    is between them."""
    count_columns: ClassVar[FeatureSteps | None] = DEFAULT_FEATURES
    """The feature steps whose columns the cells count; ``None`` counts the columns as the task ships them."""

    # -------------------------------------------------------------------------------------------- the pipeline
    pipeline: ClassVar[Mapping[str, Any]] = {}
    """Pipeline elements the run replaces for every method, by name; ``None`` switches a stage off. Any makes the
    run a study. Without one, every method runs the pipeline its settings state, by default
    ``tabarena.pipeline.DEFAULT_PIPELINE``: sampler ``container_sample`` (the rows Data Foundry drew), validation
    ``default_validation`` (8 folds, blocked in time, entities kept apart), final ``auto_final``, the feature
    steps ``types``, ``text``, ``datetime``, ``smiles``, ``spectrum`` and ``group_context``, weighting
    ``pass_or_resample``, calibration ``temperature`` and decision ``threshold`` (each from 500 validated rows)."""

    # -------------------------------------------------------------------------------------------- the machines
    hardware: ClassVar[Mapping[tuple[Track, str], Hardware]] = {
        ("cpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64),
        ("cpu", LARGE_MACHINE): Hardware(cpus=16, memory_gb=128),
        ("gpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64, gpus=1, accelerator="L4"),
        ("gpu", LARGE_MACHINE): Hardware(cpus=16, memory_gb=128, gpus=1, accelerator="RTXPRO6000"),
    }
    """The machine of every track and tier. Every tier keeps 8 physical cores, so the seconds of a method compare
    across tiers; the large tier has more memory, and on the GPU track the card with 96 GB."""
    on_demand_above_s: ClassVar[float | None] = None
    """Items with a longer fit budget run on machines that are not preempted; ``None`` runs every item on spot."""
    worker_hours: ClassVar[float] = 24.0
    """The backend's limit on one worker's job."""

    # ---------------------------------------------------------------------------------- what a run requires
    certify_tiers: ClassVar[tuple[str, ...]] = ("fast",)
    """The certify tiers whose gates a method has passed to be planned."""
    feature_cache: ClassVar[str] = FEATURE_CACHE
    """The Hub repository the cached feature steps are read from."""
    require_features: ClassVar[bool] = True
    """Whether an item fails on a cached feature step without an entry, in place of computing it."""

    # ------------------------------------------------------------------------------------------ the evaluation
    evaluation: ClassVar[EvaluationSettings] = EvaluationSettings(
        reference=("RandomForest (default)",),  # imputes a missing cell; the first one is the Elo anchor
        max_imputed_share=0.05,  # an entry with more imputed cells is not in the headline
        max_failed_share_of_dataset=1 / 3,  # beyond this share of a dataset's splits the dataset is imputed
        anchor_elo=1000,
    )

    # ------------------------------------------------------------------------------------- what follows from it
    @classmethod
    def policy(cls) -> BudgetPolicy:
        """The budget policy of the time limits above."""
        return BudgetPolicy(
            a=cls.fit_a,
            b=cls.fit_b,
            fit_min_s=cls.fit_min_s,
            fit_max_s=cls.fit_max_s,
            predict=cls.predict_s,
            setup_s=cls.setup_s,
            system_multiple=cls.system_multiple,
            part_caps=None if cls.part_caps is None else dict(cls.part_caps),
            large_above_cells=cls.large_above_cells,
            features=cls.count_columns,
        )

    @classmethod
    def settings(cls) -> RunSettings:
        """The settings that plan this run and print its launches."""
        from tabarena.contexts.tabarena_v0pt2.runs import RunSettings

        return RunSettings(
            name=cls.name,
            release=cls.release,
            roster=dict(cls.roster),
            subset=cls.subset,
            policy=cls.policy(),
            pipeline=dict(cls.pipeline),
            seed_replicates=tuple(cls.seed_replicates),
            hardware=dict(cls.hardware),
            on_demand_above_s=cls.on_demand_above_s,
            worker_hours=cls.worker_hours,
            certify_tiers=tuple(cls.certify_tiers),
            feature_cache=cls.feature_cache,
            require_features=cls.require_features,
            evaluation=cls.evaluation,
        )

    @classmethod
    def context(
        cls, *, store: str | Path | None = None, certificates: str | Path | None = None
    ) -> TabArenaV0pt2Context:
        """The arena on this run's release, with its config counts and certify tiers."""
        return cls.settings().context(store=store, certificates=certificates)


class TabArenaV0pt2Alpha(TabArenaV0pt2Config):
    """The alpha run of TabArena-v0.2, the current one: the first split of every task of rc8 (193), the default
    config of each method.

    The roster is the ten best foundation models on the BeyondArena board, LightPFN-2 from its Pareto front, and the
    default RealMLP, XGBoost and Linear. Every method fits once on all sampled rows (no inner validation, so no
    calibration or decision rule either) under BeyondArena's limits: 4 hours a fit and 4 for its prediction. Both
    depart from the board, so the run is the study ``first-trial``. XGBoost (default) is the reference at Elo 1000.
    """

    name = "first-trial"
    subset = "pilot"  # the first split of every task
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
        1,
    )

    # 4 hours for every fit of a model, whatever the size of the task, and 4 for its prediction; 8 for a system.
    fit_a, fit_b = 0.0, 1.0
    fit_min_s = fit_max_s = 4 * 3600.0
    predict_s = 4 * 3600.0
    system_multiple = 2.0

    pipeline = {"validation": NoValidation(), "calibration": None, "decision": None}

    # CPU items on machine types with one physical core per virtual CPU (16 cores and 64 GB, 32 cores and 128 GB on
    # the large tier); every GPU item on an RTX PRO 6000 (96 GB), whose host has 24 physical cores. All on spot.
    hardware = {
        ("cpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64, instance_type="t2d-standard-16"),
        ("cpu", LARGE_MACHINE): Hardware(cpus=32, memory_gb=128, instance_type="t2d-standard-32"),
        ("gpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64, gpus=1, accelerator="RTXPRO6000"),
        ("gpu", LARGE_MACHINE): Hardware(cpus=16, memory_gb=128, gpus=1, accelerator="RTXPRO6000"),
    }

    certify_tiers = ("fast", "large")
    evaluation = EvaluationSettings(
        reference=("XGBoost (default)",), max_imputed_share=0.05, max_failed_share_of_dataset=1 / 3, anchor_elo=1000
    )


class TabArenaV0pt2AlphaFull(TabArenaV0pt2Alpha):
    """The alpha run's settings on every split of the release."""

    name = "first-run"
    subset = "full"
