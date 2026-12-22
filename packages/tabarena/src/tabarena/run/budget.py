"""Time budgets and the machine tier: properties of the task, the same for every method."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from data_foundry.task import TaskSpec

    from tabarena.pipeline import FeatureSteps

HARD_FACTOR = 1.1
"""A deadline is this multiple of its limit, plus the grace."""
GRACE_S = 120.0
"""Seconds a phase may run over ``HARD_FACTOR`` times its limit before it counts as a time-out."""
DEFAULT_MACHINE, LARGE_MACHINE = "default", "large"
MACHINES = (DEFAULT_MACHINE, LARGE_MACHINE)
"""The machine tiers of a plan: the machine of the track, and the larger one for the tasks above a size bound.
A launch decides what the larger machine is (more memory, a GPU with more memory)."""


@dataclass(frozen=True)
class Budget:
    """The limits of one work item, in seconds."""

    fit_s: float
    """One budget for everything on the fit clock."""
    predict_s: float | None
    """The limit of the predict clock; ``None`` is no limit."""
    setup_s: float = 900.0
    """Stage, read and warm-up; and once more for the load before predict."""
    part_caps: dict[str, float] | None = None
    """Optional caps inside the fit clock, by part: ``sampler``, ``features``, ``post``."""

    def limit(self, phase: str) -> float | None:
        """The limit of a clock (``fit``, ``predict``), of ``setup``, or the cap of a part; ``None`` without one."""
        if phase in ("fit", "predict", "setup"):
            return getattr(self, f"{phase}_s")
        return (self.part_caps or {}).get(phase)


def deadline(limit: float | None, *, grace_s: float = GRACE_S) -> float | None:
    """The seconds after which a phase with ``limit`` is a time-out. The launcher kills at the same point."""
    return None if limit is None else HARD_FACTOR * limit + grace_s


@dataclass(frozen=True)
class BudgetPolicy:
    """How budgets follow from a task. Every number is a setting of the plan."""

    a: float
    """The fit budget is ``clamp(a * cells ** b, fit_min_s, fit_max_s)``."""
    b: float
    fit_min_s: float = 3_600.0
    fit_max_s: float = 36_000.0
    predict: float | Literal["fit"] | BudgetPolicy | None = "fit"
    """Seconds, the fit budget, the predict limit another policy gives the task, or no limit. A study that samples
    the train side and keeps the test side names the policy of the leaderboard here: its fits are short, and a
    prediction costs what it costs on the leaderboard."""
    setup_s: float = 900.0
    system_multiple: float = 4.0
    """A system's fit budget, in per-config budgets."""
    part_caps: dict[str, float] | None = None
    large_above_cells: float | None = None
    """A task with more cells is planned for the ``large`` machine tier; ``None`` plans every task for the
    default one."""
    features: FeatureSteps | None = None
    """The feature steps whose columns the size of a task counts (``FeatureSteps.width``): the default steps of
    an arena, which hand a model more columns than the task ships wherever it has a text, a date, a SMILES or a
    group context. ``None`` counts the columns as the task ships them."""

    def __post_init__(self) -> None:
        if not 0 <= self.fit_min_s <= self.fit_max_s:
            raise ValueError(
                f"The fit limits of a budget policy are 0 <= fit_min_s <= fit_max_s, not {self.fit_min_s:g} and "
                f"{self.fit_max_s:g}."
            )

    def cells(self, spec: TaskSpec) -> int:
        """The size of a task: the train rows of its largest outer split, after the row budget, times its columns.

        The columns are those :attr:`features` hand a model, or the feature columns of the task without them.
        """
        columns = len(spec.info.features) if self.features is None else self.features.width(spec.info)
        return max(facts.n_train for facts in spec.split_facts) * columns

    def machine(self, spec: TaskSpec) -> str:
        """The machine tier of every item on the task of ``spec``: a rule of the task's size, for every method."""
        large = self.large_above_cells is not None and self.cells(spec) > self.large_above_cells
        return LARGE_MACHINE if large else DEFAULT_MACHINE

    def budget(self, spec: TaskSpec, *, system: bool = False) -> Budget:
        """The budget of every item on the task of ``spec``, from its :meth:`cells`."""
        cells = self.cells(spec)
        fit_s = min(max(self.a * cells**self.b, self.fit_min_s), self.fit_max_s)
        predict_s = fit_s if self.predict == "fit" else self.predict
        if isinstance(predict_s, BudgetPolicy):
            predict_s = predict_s.budget(spec).predict_s
        if system:
            fit_s *= self.system_multiple
        return Budget(fit_s=float(fit_s), predict_s=predict_s, setup_s=self.setup_s, part_caps=self.part_caps)
