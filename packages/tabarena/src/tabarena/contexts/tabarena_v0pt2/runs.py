"""The runs of TabArena-v0.2: everything one run of the board decides, in one object.

The arena's rules (budget policy, config count, subsets, pipeline defaults) live in their own modules and hold for
every run. A :class:`RunSettings` names the choices of one run on top of them: the release, the methods and their
config counts, the subset, the machines of each track and tier, and how the run is evaluated. It plans the run
with the arena's context, so a run cannot depart from the arena without becoming a study.

The pipeline of a method is frozen in the method's settings history (``tabarena.method.frozen``), and changing it
for good is a new version of the method. A run may still change pipeline elements for every method, or run under
another budget policy: such a run is planned as a study named after the run, so its results never mix with the
board's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from tabarena.contexts.tabarena_v0pt2.budget import POLICY
from tabarena.contexts.tabarena_v0pt2.context import FEATURE_CACHE, TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.pipeline import NoValidation
from tabarena.run import DEFAULT_MACHINE, LARGE_MACHINE

if TYPE_CHECKING:
    from pathlib import Path

    from tabarena.run import BudgetPolicy, WorkBatch

Track = Literal["cpu", "gpu"]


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


HARDWARE: dict[tuple[Track, str], Hardware] = {
    ("cpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64),
    ("cpu", LARGE_MACHINE): Hardware(cpus=16, memory_gb=128),
    ("gpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64, gpus=1, accelerator="L4"),
    ("gpu", LARGE_MACHINE): Hardware(cpus=16, memory_gb=128, gpus=1, accelerator="RTXPRO6000"),
}
"""The machines of the pilot. Every tier keeps 8 physical cores, so the seconds of a method compare across tiers;
the large tier has more memory, and on the GPU track the card with 96 GB in place of 24 GB."""


@dataclass(frozen=True)
class RunSettings:
    """The choices of one run of the TabArena-v0.2 board.

    Args:
        name: The name of the run, for its stores and its launches.
        release: The Data Foundry release, as ``name@version``.
        roster: Every method of the run and the configs it runs, counted from the default. A method whose list
            is shorter runs its whole list.
        subset: A subset of the arena.
        policy: The budget policy. Another one than the arena's makes the run a study named after the run.
        pipeline: Pipeline elements the run replaces for every method, by element name, such as
            ``{"validation": NoValidation()}``. Any makes the run a study named after the run.
        seed_replicates: 0 is the board.
        hardware: The machine of every track and tier.
        on_demand_above_s: Items with a longer fit budget run on machines that are not preempted; ``None`` runs
            every item on preemptible ones.
        worker_hours: The backend's limit on one worker's job.
        certify_tiers: The certify tiers whose gates a method has passed to be planned.
        feature_cache: The Hub repository the cached feature steps are read from.
        require_features: Whether an item fails on a cached feature step without an entry, in place of computing
            it, so every method gets the same columns.
        evaluation: The reference entries and the thresholds of the evaluation.
    """

    name: str
    release: str
    roster: Mapping[str, int]
    subset: str = "full"
    policy: BudgetPolicy = POLICY
    pipeline: Mapping[str, Any] = field(default_factory=dict)
    seed_replicates: tuple[int, ...] = (0,)
    hardware: Mapping[tuple[Track, str], Hardware] = field(default_factory=lambda: dict(HARDWARE))
    on_demand_above_s: float | None = None
    worker_hours: float = 24.0
    certify_tiers: tuple[str, ...] = ("fast",)
    feature_cache: str = FEATURE_CACHE
    require_features: bool = True
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)

    def __post_init__(self) -> None:
        if not self.roster:
            raise ValueError("A run needs at least one method.")
        bad = sorted(method for method, count in self.roster.items() if count < 1)
        if bad:
            raise ValueError(f"A method runs at least its default config: {bad}.")
        if 0 not in self.seed_replicates:
            raise ValueError("A run of the board holds seed replicate 0.")
        missing = sorted(
            {(t, m) for t in ("cpu", "gpu") for m in (DEFAULT_MACHINE, LARGE_MACHINE)} - set(self.hardware)
        )
        if missing:
            raise ValueError(f"A run names the machine of every track and tier; it lacks {missing}.")

    @property
    def study(self) -> str:
        """The study the run is planned as: its name when it changes the arena's budget or pipeline, else empty."""
        return self.name if self.policy != POLICY or self.pipeline else ""

    def replace(self, **changes) -> RunSettings:
        """The same run with ``changes``."""
        return dataclasses.replace(self, **changes)

    def context(
        self, *, store: str | Path | None = None, certificates: str | Path | None = None
    ) -> TabArenaV0pt2Context:
        """The arena on the run's release, with the run's config counts and certify tiers.

        The context keeps the arena's budget policy; :meth:`plan` passes the run's on as a study's.
        """
        return TabArenaV0pt2Context(
            self.release,
            store=store,
            n_configs=dict(self.roster),
            certificates=certificates,
            certify_tiers=self.certify_tiers,
        )

    def plan(self, context: TabArenaV0pt2Context | None = None, **options) -> WorkBatch:
        """The work items of the run.

        Args:
            context: The arena; :meth:`context` when ``None``.
            **options: Passed on to :meth:`TabArenaV0pt2Context.plan`, such as ``datasets`` or ``uncertified``.
        """
        context = context or self.context()
        study = {"budget": self.policy, "study": dict(self.pipeline) or None, "study_name": self.study}
        return context.plan(
            list(self.roster),
            subset=self.subset,
            configs=dict(self.roster),
            seed_replicates=self.seed_replicates,
            on_demand_above_s=self.on_demand_above_s,
            **(study if self.study else {}),
            **options,
        )

    @staticmethod
    def track(method: str) -> Track:
        """``gpu`` for a method whose default config asks for a GPU, else ``cpu``."""
        from tabarena.method import method_entry
        from tabarena.method.registry import settings_of

        entry = method_entry(method)
        default = entry.configs(0) if callable(entry.configs) else entry.configs[0]
        return "gpu" if settings_of(entry.cls, default).gpus else "cpu"

    def launch_commands(self, batch: WorkBatch, store: str, mirror: str) -> list[str]:
        """The ``tabflow launch`` commands of a planned run: one per method, tier and kind of machine with items.

        Workers take the items of their tier and kind only, so each needs a launch of its own. The number of
        workers is left to the launch (``<n>``): it is a matter of cost and capacity, not of the run.
        """
        groups: dict[tuple[str, str, bool], int] = {}
        for item in batch.items:
            key = (item.method, item.machine, item.preemptible)
            groups[key] = groups.get(key, 0) + 1
        tracks = {method: self.track(method) for method in self.roster}
        lines = []
        for (method, tier, preemptible), count in sorted(groups.items()):
            flags = self.hardware[(tracks[method], tier)].launch_flags()
            flags += f" --machine {tier}" if tier != DEFAULT_MACHINE else ""
            flags += "" if preemptible else " --on-demand"
            flags += " --require-features" if self.require_features else ""
            lines.append(
                f"tabflow launch --store {store} --mirror {mirror} --backend skypilot --ship {flags} "
                f"--method {method} --hours {self.worker_hours:g} --workers <n>  # {count:,} items"
            )
        return lines


BEYONDARENA_POLICY = dataclasses.replace(
    POLICY, a=0.0, b=1.0, fit_min_s=4 * 3600, fit_max_s=4 * 3600, system_multiple=2.0
)
"""BeyondArena's limits: 4 hours for every fit of a model and 8 for a system, whatever the size of the task;
prediction gets the fit's."""

TRIAL_HARDWARE: dict[tuple[Track, str], Hardware] = {
    ("cpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64, instance_type="t2d-standard-16"),
    ("cpu", LARGE_MACHINE): Hardware(cpus=32, memory_gb=128, instance_type="t2d-standard-32"),
    ("gpu", DEFAULT_MACHINE): Hardware(cpus=16, memory_gb=64, gpus=1, accelerator="RTXPRO6000"),
    ("gpu", LARGE_MACHINE): Hardware(cpus=16, memory_gb=128, gpus=1, accelerator="RTXPRO6000"),
}
"""CPU items on machine types with one physical core per virtual CPU (16 cores and 64 GB, 32 cores and 128 GB on
the large tier); every GPU item on an RTX PRO 6000 (96 GB), whose host has 24 physical cores."""

FIRST_TRIAL = RunSettings(
    name="first-trial",
    release="TabArena-v0.2-dev-hub@2026.12.0-rc7",
    roster=dict.fromkeys(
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
    ),
    subset="pilot",
    policy=BEYONDARENA_POLICY,
    pipeline={"validation": NoValidation(), "calibration": None, "decision": None},
    hardware=TRIAL_HARDWARE,
    certify_tiers=("fast", "large"),
    evaluation=EvaluationSettings(reference=("XGBoost (default)",)),
)
"""The first trial of TabArena-v0.2: the first split of every task of rc7 (189), the default config of each method.

The roster is the ten best foundation models on the BeyondArena board, LightPFN-2 from its Pareto front, and the
default RealMLP, XGBoost and Linear. Every method fits once on all sampled rows (no inner validation, so no
calibration or decision rule either) under BeyondArena's limit of 4 hours a fit. Both depart from the arena's
rules, so the trial is a study named ``first-trial``. XGBoost (default) is the reference at Elo 1000.
"""

FIRST_RUN = FIRST_TRIAL.replace(name="first-run", subset="full")
"""The first full run: the trial's settings on every split of rc7."""

RUNS: dict[str, RunSettings] = {run.name: run for run in (FIRST_TRIAL, FIRST_RUN)}
"""The runs of the board by name."""
