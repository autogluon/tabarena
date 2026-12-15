"""The runs of TabArena-v0.2: everything one run of the board decides, in one object.

Every parameter of a run and its value is stated in :mod:`tabarena.contexts.tabarena_v0pt2.config`: the board in
:class:`TabArenaV0pt2Config`, a run with other choices as a subclass of it, whose ``settings()`` are a
:class:`RunSettings`. A :class:`RunSettings` names the choices of one run on top of the arena's rules: the release, the methods and their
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
from typing import TYPE_CHECKING, Any

from tabarena.contexts.tabarena_v0pt2.budget import POLICY
from tabarena.contexts.tabarena_v0pt2.config import (
    FEATURE_CACHE,
    Hardware,
    TabArenaV0pt2Alpha,
    TabArenaV0pt2AlphaFull,
    TabArenaV0pt2Config,
    Track,
)
from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.run import DEFAULT_MACHINE, LARGE_MACHINE

if TYPE_CHECKING:
    from pathlib import Path

    from tabarena.run import BudgetPolicy, WorkBatch

HARDWARE: dict[tuple[Track, str], Hardware] = dict(TabArenaV0pt2Config.hardware)
"""The machines of the board (:attr:`TabArenaV0pt2Config.hardware`)."""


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


BEYONDARENA_POLICY = TabArenaV0pt2Alpha.policy()
"""BeyondArena's limits, as the alpha run states them: 4 hours for every fit of a model and 8 for a system, whatever
the size of the task, and 4 hours for the prediction."""

TRIAL_HARDWARE: dict[tuple[Track, str], Hardware] = dict(TabArenaV0pt2Alpha.hardware)
"""The machines of the alpha run (:attr:`TabArenaV0pt2Alpha.hardware`)."""

ALPHA = TabArenaV0pt2Alpha.settings()
"""The alpha run of TabArena-v0.2, the current one (:class:`TabArenaV0pt2Alpha`), planned as the study
``first-trial``."""
FIRST_TRIAL = ALPHA
"""The alpha run under the name of its study."""

FIRST_RUN = TabArenaV0pt2AlphaFull.settings()
"""The alpha run's settings on every split of the release (:class:`TabArenaV0pt2AlphaFull`)."""

RUNS: dict[str, RunSettings] = {run.name: run for run in (FIRST_TRIAL, FIRST_RUN)}
"""The runs of the board by name."""
