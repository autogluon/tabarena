"""The runs of TabArena-v0.2: everything one run decides, in one object that plans it and prints its launches.

Every choice of a run is stated in :mod:`tabarena.contexts.tabarena_v0pt2.arena.config`, as a run config whose
``settings()`` are a :class:`RunSettings`. A run plans with the arena's context, so it cannot depart from the
leaderboard without becoming a study: a run under other limits, with other seeds, or with other pipeline elements
for some method than the leaderboard's config runs it with, is planned as a study named after the run, and its
results never mix with the leaderboard's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha
from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.contexts.tabarena_v0pt2.run_config import (
    FEATURE_CACHE,
    RTX_PRO_6000,
    T2D_STANDARD_16,
    T2D_STANDARD_32,
    Hardware,
    Method,
    Track,
)
from tabarena.run import DEFAULT_MACHINE, LARGE_MACHINE, WorkBatch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from data_foundry.task import TaskSpec

    from tabarena.run import BudgetPolicy

MACHINES: dict[tuple[Track, str], Hardware] = {
    ("cpu", DEFAULT_MACHINE): T2D_STANDARD_16,
    ("cpu", LARGE_MACHINE): T2D_STANDARD_32,
    ("gpu", DEFAULT_MACHINE): RTX_PRO_6000,
    ("gpu", LARGE_MACHINE): RTX_PRO_6000,
}
"""The machines a run asks for when it names none."""
POLICY = TabArenaV0pt2Alpha.policy()
"""The leaderboard's budget policy, from the time limits of its config: four hours a fit and four for the
prediction, whatever the size of the task; set-up has 15 minutes, and a system gets two fit budgets."""


@dataclass(frozen=True)
class RunSettings:
    """The choices of one run of TabArena-v0.2.

    Args:
        name: The name of the run, for its stores and its launches.
        release: The Data Foundry release, as ``name@version``.
        roster: Every method of the run, with its configs and inner validation.
        splits: A split set of the arena.
        datasets: The datasets of the splits the run is on; all of them when ``None``.
        on: Whether the run is on a task of those, as the scope of a ledger run's entrants decides; every task
            when ``None``.
        apart: Store the results under the run's name even when the run changes nothing. A ledger run of entrants
            that do not hold their method's own keys is stored this way.
        policy: The budget policy. Another one than the leaderboard's makes the run a study named after the run.
        pipeline: Pipeline elements the run replaces for every method, by element name, such as
            ``{"calibration": None}``. Elements other than those the leaderboard runs a method with make the run a
            study named after it, and so does a method's validation.
        seed_replicates: 0 is the leaderboard's; any other makes the run a study named after it.
        hardware: The machine of every track and tier.
        on_demand_above_s: Items with a longer fit budget run on machines that are not preempted; ``None`` runs
            every item on preemptible ones.
        worker_hours: The backend's limit on one worker's job.
        certify_tiers: The certify tiers whose gates a method has passed to be planned.
        feature_cache: The Hub repository the cached feature steps are read from.
        require_features: Whether an item fails on a cached feature step without an entry, in place of computing
            it, so every method gets the same columns.
        evaluation: The reference entries and the thresholds of the evaluation.
        start_steps: Per method and dataset, the fallback step a person picked to start at.
        start_reason: Why ``start_steps`` were picked.
    """

    name: str
    release: str
    roster: Mapping[str, Method]
    splits: str = "full"
    datasets: tuple[str, ...] | None = None
    on: Callable[[TaskSpec], bool] | None = None
    apart: bool = False
    policy: BudgetPolicy = POLICY
    pipeline: Mapping[str, Any] = field(default_factory=dict)
    seed_replicates: tuple[int, ...] = (0,)
    hardware: Mapping[tuple[Track, str], Hardware] = field(default_factory=lambda: dict(MACHINES))
    on_demand_above_s: float | None = None
    worker_hours: float = 24.0
    certify_tiers: tuple[str, ...] = ("fast",)
    feature_cache: str = FEATURE_CACHE
    require_features: bool = True
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    start_steps: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    start_reason: str = ""

    def __post_init__(self) -> None:
        if not self.roster:
            raise ValueError("A run needs at least one method.")
        bad = sorted(name for name, method in self.roster.items() if not isinstance(method, Method))
        if bad:
            raise TypeError(f"A roster names a Method(configs=..., validation=...) per method; not for {bad}.")
        if 0 not in self.seed_replicates:
            raise ValueError("A run holds seed replicate 0.")
        missing = sorted(
            {(t, m) for t in ("cpu", "gpu") for m in (DEFAULT_MACHINE, LARGE_MACHINE)} - set(self.hardware)
        )
        if missing:
            raise ValueError(f"A run names the machine of every track and tier; it lacks {missing}.")

    def overrides(self, method: str) -> dict[str, Any]:
        """The pipeline elements the run replaces for ``method``: the run's own and the method's validation."""
        return {**self.pipeline, **self.roster[method].overrides()}

    @property
    def study(self) -> str:
        """The study the run is planned as: its name when it departs from the leaderboard, else empty.

        The leaderboard is the config of the arena's context (:class:`TabArenaV0pt2Context`): its limits, seed
        replicate 0, and the pipeline elements it runs each method with, on which a run's own go. A run that is
        stored ``apart`` is a study whatever it changes.
        """
        leaderboard = TabArenaV0pt2Context.config
        departs = self.apart or self.policy != leaderboard.policy() or any(self.seed_replicates)
        for method in self.roster:
            arena = leaderboard.method_pipeline(method)
            departs = departs or {**arena, **self.overrides(method)} != arena
            if self.roster[method].validation is None:
                departs = departs or self.decision_validation(method) != leaderboard.method_decision_validation(method)
        return self.name if departs else ""

    def decision_validation(self, method: str) -> Any:
        """The validation ``method`` runs with on a task where a decision threshold can change the error, when it
        runs without one elsewhere: its own, or the leaderboard's for a method that states the config's.
        """
        from tabarena.contexts.tabarena_v0pt2.run_config import DECISION_VALIDATION

        own = self.roster[method].decision_validation
        if own is DECISION_VALIDATION:
            return TabArenaV0pt2Context.config.method_decision_validation(method)
        return own

    def configs(self) -> dict[str, int]:
        """The configs of every method of the roster."""
        return {name: method.configs for name, method in self.roster.items()}

    def replace(self, **changes) -> RunSettings:
        """The same run with ``changes``."""
        return dataclasses.replace(self, **changes)

    def context(
        self, *, store: str | Path | None = None, certificates: str | Path | None = None
    ) -> TabArenaV0pt2Context:
        """The arena on the run's release, with the run's config counts and certify tiers.

        The context keeps the leaderboard's budget policy; :meth:`plan` passes the run's on as a study's.
        """
        return TabArenaV0pt2Context(
            self.release,
            store=store,
            n_configs=self.configs(),
            certificates=certificates,
            certify_tiers=self.certify_tiers,
        )

    def plan(self, context: TabArenaV0pt2Context | None = None, **options) -> WorkBatch:
        """The work items of the run: the methods that replace the same elements are planned together.

        Args:
            context: The arena; :meth:`context` when ``None``.
            **options: Passed on to :meth:`TabArenaV0pt2Context.plan`, such as ``uncertified``, or ``datasets``
                in place of the run's own.
        """
        context = context or self.context()
        if self.datasets is not None or self.on is not None:
            options.setdefault("datasets", self.dataset_names(context))
        common = {"splits": self.splits, "seed_replicates": self.seed_replicates}
        common |= {"on_demand_above_s": self.on_demand_above_s}
        common |= {"decision_validation": {method: self.decision_validation(method) for method in self.roster}}
        picked = {method: steps for method, steps in self.start_steps.items() if method in self.roster}
        if picked and "start_steps" not in options:
            options |= {"start_steps": picked, "start_reason": self.start_reason}
        if not self.study:
            return context.plan(list(self.roster), configs=self.configs(), **common, **options)
        groups: dict[str, tuple[dict[str, Any], list[str]]] = {}
        for method in self.roster:
            overrides = self.overrides(method)
            groups.setdefault(repr(sorted(overrides.items())), (overrides, []))[1].append(method)
        batches = []
        for overrides, methods in groups.values():
            batches.append(
                context.plan(
                    methods,
                    configs={method: self.roster[method].configs for method in methods},
                    budget=self.policy,
                    study=overrides or None,
                    study_name=self.study,
                    **common,
                    **options,
                )
            )
        first = batches[0]
        return WorkBatch(
            items=tuple(item for batch in batches for item in batch.items),
            release=first.release,
            lock_hash=first.lock_hash,
            code_sha=first.code_sha,
            uncertified={method: why for batch in batches for method, why in batch.uncertified.items()},
            fallbacks={method: by for batch in batches for method, by in batch.fallbacks.items()},
        )

    def dataset_names(self, context: TabArenaV0pt2Context) -> list[str]:
        """The datasets the run is on: those of its splits that it names and that ``on`` holds."""
        return [spec.name for spec in context.tasks(self.splits, self.datasets) if self.on is None or self.on(spec)]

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


LEADERBOARD = TabArenaV0pt2Alpha.settings()
"""The run of the leaderboard (:class:`~tabarena.contexts.tabarena_v0pt2.arena.config.TabArenaV0pt2Alpha`)."""
