"""The machinery behind :mod:`tabarena.contexts.tabarena_v0pt2.arena.config`: what a run config is made of.

A run config is a subclass of :class:`RunConfig` whose attributes are the run's choices. A field without a
reasonable default is :data:`NOTSET`, and a config that leaves one unset raises an error naming it as soon as it
is used. :class:`TimeLimits` holds the time limits alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from tabarena.contexts.tabarena_v0pt2.arena.prices import PRICES, MachinePrice
from tabarena.contexts.tabarena_v0pt2.core import CoreRule
from tabarena.contexts.tabarena_v0pt2.dataset_subsets import SubsetCatalog
from tabarena.contexts.tabarena_v0pt2.evaluation import EvaluationSettings
from tabarena.pipeline import DEFAULT_FEATURES, DEFAULT_PIPELINE, Holdout, NoValidation, ref_of
from tabarena.run import DEFAULT_MACHINE, LARGE_MACHINE, BudgetPolicy
from tabarena.run.seeds import Seeds

if TYPE_CHECKING:
    from pathlib import Path

    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.ledger.model import Ledger
    from tabarena.contexts.tabarena_v0pt2.runs import RunSettings
    from tabarena.pipeline import FeatureSteps

Track = Literal["cpu", "gpu"]


class _Marker:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return self.name


NOTSET: Any = _Marker("NOTSET")
"""The value of a required field that a config has not set."""
AS_METHOD: Any = _Marker("AS_METHOD")
"""A pipeline element the run keeps as the arena runs each method: the element the leaderboard's config gives
the method, or else the one of the method's own settings."""
VALIDATION: Any = _Marker("VALIDATION")
"""The inner validation of a roster method that is the config's own (:attr:`RunConfig.validation`)."""
DECISION_VALIDATION: Any = _Marker("DECISION_VALIDATION")
"""The validation of a roster method without one, on a task where a decision threshold can change the error, that
is the config's own (:attr:`RunConfig.decision_validation`)."""
SAME_AS_FIT = "fit"
"""A prediction limit equal to the item's fit limit."""

PICKS = ("text", "validation", "threshold", "temperature", "ensemble")
"""The steps with more than one accepted option, which every submission picks: the text encoder, the inner
validation, the decision threshold, the temperature, and the ensemble of the tuned configs."""

FEATURE_CACHE = "LennartPurucker/TabArena-v0.2-features"
"""The feature cache of the arena: a Hub dataset repository of its own, apart from every release.

It holds the outputs of the costly feature steps for the leaderboard and for the studies the arena names
(``tabflow prepare --features``, ``tabflow features --publish``, or ``TABARENA_FEATURE_CACHE``). A release holds
no entry: the cache grows with every study and step version, and it can be deleted and built again.
"""


def hours(n: float) -> float:
    """``n`` hours in seconds."""
    return n * 3600.0


def minutes(n: float) -> float:
    """``n`` minutes in seconds."""
    return n * 60.0


# ---------------------------------------------------------------------------------------------------- time limits
@dataclass(frozen=True)
class ScaledLimit:
    """A fit limit of ``seconds_per_sqrt_cell * sqrt(cells)`` seconds, held between ``at_least`` and ``at_most``.

    The cells of a task are its train rows times the columns the feature steps of ``count_columns`` hand a model
    (a text column counts as its 32 components, a SMILES as its 1,407 descriptors).
    """

    seconds_per_sqrt_cell: float
    at_least: float
    at_most: float


@dataclass(frozen=True)
class TimesFit:
    """A system's fit limit as a multiple of a model's fit limit on the same task."""

    multiple: float


class TimeLimits:
    """The time limits of every item of a run. Subclass and set the fields that are :data:`NOTSET`."""

    fit_limit: ClassVar[float | ScaledLimit] = NOTSET
    """The fit limit of a model: seconds, the same for every task, or a :class:`ScaledLimit`."""
    predict_limit: ClassVar[float | str | None] = NOTSET
    """The limit of the prediction of the test rows: seconds, :data:`SAME_AS_FIT`, or ``None`` for none."""
    system_fit_limit: ClassVar[TimesFit] = NOTSET
    """The fit limit of a system."""
    setup_limit: ClassVar[float] = minutes(15)
    """The limit of the warm-up and of loading the fitted models before the prediction."""
    part_caps: ClassVar[Mapping[str, float] | None] = None
    """Limits of single phases of an item (``sampler``, ``features``, ``post``) in seconds; ``None`` for none."""
    large_above_cells: ClassVar[float | None] = 4_000_000
    """A task with more train cells runs on the large machine tier, for every method. The 45 tasks of the dev
    release fall into two groups, 30 with at most 3.0 million cells and 15 with 5.4 million or more; the bound
    is between them."""
    count_columns: ClassVar[FeatureSteps | None] = DEFAULT_FEATURES
    """The feature steps whose columns the cells count; ``None`` counts the columns as the task ships them."""

    @classmethod
    def missing(cls) -> list[str]:
        """The required fields the config leaves unset."""
        return sorted(name for name in dir(cls) if not name.startswith("_") and getattr(cls, name) is NOTSET)

    @classmethod
    def check(cls) -> None:
        """Raise when the config leaves a required field unset."""
        missing = cls.missing()
        if missing:
            raise TypeError(f"{cls.__name__} leaves required fields unset: {', '.join(missing)}.")

    @classmethod
    def policy(cls) -> BudgetPolicy:
        """The budget policy of the time limits."""
        cls.check()
        if isinstance(cls.fit_limit, ScaledLimit):
            scaled = cls.fit_limit
            a, b, low, high = float(scaled.seconds_per_sqrt_cell), 0.5, float(scaled.at_least), float(scaled.at_most)
        else:
            a, b, low, high = 0.0, 1.0, float(cls.fit_limit), float(cls.fit_limit)
        return BudgetPolicy(
            a=a,
            b=b,
            fit_min_s=low,
            fit_max_s=high,
            predict=cls.predict_limit,
            setup_s=cls.setup_limit,
            system_multiple=float(cls.system_fit_limit.multiple),
            part_caps=None if cls.part_caps is None else dict(cls.part_caps),
            large_above_cells=cls.large_above_cells,
            features=cls.count_columns,
        )


# ------------------------------------------------------------------------------------------------------- machines
@dataclass(frozen=True)
class Hardware:
    """The machine of one track and tier, as a launch asks the backend for it.

    Args:
        cpus: Virtual CPUs, as the backend counts them.
        memory_gb: Memory of the machine.
        gpus: GPUs of the machine.
        accelerator: The GPU, with ``gpus``; a SkyPilot name such as ``RTXPRO6000``.
        instance_type: A machine type the launch pins in place of the minimums of ``cpus`` and ``memory_gb``.
            ``cpus`` and ``memory_gb`` then describe it.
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


T2D_STANDARD_16 = Hardware(cpus=16, memory_gb=64, instance_type="t2d-standard-16")
"""16 physical cores (one per virtual CPU) and 64 GB."""
T2D_STANDARD_32 = Hardware(cpus=32, memory_gb=128, instance_type="t2d-standard-32")
"""32 physical cores (one per virtual CPU) and 128 GB."""
RTX_PRO_6000 = Hardware(cpus=48, memory_gb=180, gpus=1, accelerator="RTXPRO6000", instance_type="g4-standard-48")
"""One RTX PRO 6000 (96 GB) on its whole host, ``g4-standard-48``: 48 virtual CPUs (24 physical cores) and 180 GB.
GCP serves one card only on this host, and the launch pins it by name, so the GPU runs stay on the machine the
first runs used."""


# --------------------------------------------------------------------------------------------- stated protocol values
@dataclass(frozen=True)
class SeedPolicy:
    """The seeds of a run."""

    replicates: tuple[int, ...] = (0,)
    """The seed replicates: 0 is the leaderboard's, the others are seed studies."""
    derive: Any = Seeds.derive
    """How the seeds of an item are derived from the root seed of its task, which Data Foundry ships
    (``TaskSpec.seed``), each the top 30 bits of numpy's ``SeedSequence`` of: ``[root, replicate, repeat, fold]``
    for the data seed (inner folds and seeded samplers, the same for every method and config on a split),
    ``[root, replicate, repeat, fold, config]`` for the model seed, and ``[model seed, REFIT_KEY]`` for the refit.
    A bag child gets the model seed plus its number where the method varies it, else the model seed. The rule is
    frozen with a table of its values (``tests/tabarena/run/test_seeds_budget_work.py``), so a config states it and
    chooses only :attr:`replicates`."""


@dataclass(frozen=True)
class PostHocRules:
    """The limits of calibration and of the decision rule."""

    min_rows: int = 500
    """Validated rows needed before an element is tried."""
    thresholds: int = 99
    """The thresholds tried, evenly spaced inside (0, 1)."""
    temperatures: tuple[float, float] = (0.05, 20.0)
    """The range the temperature is searched in."""
    check_folds: int = 5
    """The folds of the kept-or-not check on a validation with a single fold."""


@dataclass(frozen=True)
class TuningPolicy:
    """How a method is tuned."""

    configs: int = 20
    """The configs of a tuned model, its default included. A decision of the ledger puts them on the leaderboard."""
    ensemble_size: int = 40
    """The greedy selection steps of an ensembled entry."""
    trajectory: tuple[int, ...] = (2, 5, 10, 20)
    """The config counts a tuning trajectory is drawn over, none above :attr:`configs`. The count a method runs
    ends its trajectory."""

    def __post_init__(self) -> None:
        if any(count > self.configs for count in self.trajectory):
            raise ValueError(
                f"A trajectory over {self.trajectory} configs goes past the {self.configs} of a tuned model."
            )


@dataclass(frozen=True)
class FailurePolicy:
    """What happens to an item that does not finish."""

    attempts: int = 3
    """The attempts of an item that ended for a reason outside the method, the first one included."""
    retried: tuple[str, ...] = ("infra", "preempted")
    """The exit causes that run again without anyone looking."""
    kill_factor: float = 1.1
    """An item is ended at its limit times this, plus :attr:`kill_grace_s`."""
    kill_grace_s: float = 120.0
    method_memory: float = 0.85
    """The share of an item's memory a method is told it has."""
    host_nearly_full: float = 0.9
    """The share of its memory from which a host counts as nearly out of it."""
    memory_headroom: float = 0.02
    """An item is ended for memory when less than this share of the limit is free."""


@dataclass(frozen=True)
class CertifyRules:
    """What a method has to hold before it is planned."""

    tiers: tuple[str, ...] = ("fast",)
    """The certify tiers whose gates the method has passed."""
    joint_prediction: float = 0.01
    """The largest shift of a prediction by the other test rows, as a share of the spread of the predictions, except
    where a task lets predictions use the whole group."""


@dataclass(frozen=True)
class CachedFeatures:
    """Where the cached feature steps of a run come from."""

    repository: str = FEATURE_CACHE
    """The Hub repository they are read from."""
    required: bool = True
    """Whether an item fails on a cached feature step without an entry, in place of computing it, so that every
    method gets the same columns."""


@dataclass(frozen=True)
class Rating:
    """How the leaderboard rates the entries of a split set: its anchor, its Elo, and what a missing result does."""

    reference: tuple[str, ...]
    """The entries that stand in for a missing result; the first one is the Elo anchor."""
    anchor_elo: int = 1000
    """The Elo of the first reference entry."""
    bootstrap_rounds: int = 100
    """The resamples of the datasets behind the interval of an Elo."""
    interval: float = 0.95
    """The interval is between the 2.5% and the 97.5% quantile of the resamples."""
    seed: int = 0
    """The seed of the resampling."""
    scale: int = 400
    """The Elo difference that is odds of 10 to 1."""
    datasets_count: Literal["equally"] = "equally"
    """Every dataset has the same weight, whatever its splits: the errors of its splits are averaged first."""
    max_imputed_share: float | None = None
    """The largest share of imputed cells a method may have and stay on the leaderboard; ``None`` for no bound."""
    max_failed_share_of_dataset: float | None = None
    """The largest share of a dataset's splits a method may fail and stay on the leaderboard; ``None`` for no
    bound."""


@dataclass(frozen=True)
class UpdatePolicy:
    """How the leaderboard takes up a pipeline step that helps any model, such as a better text encoder.

    The rules are the group R-UPDATE of the knowledge-tabarena skill. The costs are recommendations: a maintainer
    decides on each round.
    """

    pilots: int = 1
    """The strong models a step is tried on first, on the subset it acts on."""
    round_one_front: bool = True
    """Round one reruns the models on the Pareto front."""
    round_one_top: int = 3
    """Round one also reruns this many models with the highest Elo."""
    round_one_on: tuple[str, ...] = ("subset", "all")
    """The datasets the front and the top are read on: those the step acts on, and all of them. Round one is the
    union, and runs on the subset alone."""
    recommended_usd_per_model: float = 100.0
    recommended_usd_per_round: float = 500.0
    second_rows: int = 1
    """The cheaper versions a line can show next to its row, marked and outside the rating."""
    refresh: tuple[str, ...] = ("a new dataset release", "a maintainer's call")
    """When every other model gets the steps accepted since the last refresh."""
    picks: tuple[str, ...] = PICKS
    """The steps a submission picks."""


# ------------------------------------------------------------------------------------------------------- the run
OTHER_ELEMENTS = ("features", "weighting", "final", "calibration", "decision")
"""The pipeline elements next to the validation that a run can replace for a method (``tabarena.pipeline.Pipeline``).
The sampler is not among them: it is frozen (:attr:`RunConfig.sampler`)."""


@dataclass(frozen=True)
class Method:
    """A method of a run's roster.

    Args:
        configs: The configs the method runs, counted from its default. A method whose list is shorter runs its
            whole list.
        validation: The inner validation of every fit: :data:`VALIDATION` for the config's own
            (:attr:`RunConfig.validation`), an element such as ``DefaultValidation(folds=5)``, ``None`` for one fit
            on all sampled rows, or :data:`AS_METHOD`.
        pipeline: Other pipeline elements the run replaces for the method, by element name
            (:data:`OTHER_ELEMENTS`), such as ``{"calibration": None}``; ``None`` switches a stage off.
        decision_validation: For a method whose ``validation`` is ``None``: the validation it runs with on a task
            where a decision threshold can change the error (:func:`~tabarena.pipeline.threshold_can_change`).
            :data:`DECISION_VALIDATION` for the config's own (:attr:`RunConfig.decision_validation`), an element,
            or ``None`` for one fit on all sampled rows there too.
    """

    configs: int
    validation: Any = VALIDATION
    pipeline: Mapping[str, Any] = field(default_factory=dict)
    decision_validation: Any = DECISION_VALIDATION

    def __post_init__(self) -> None:
        if self.configs < 1:
            raise ValueError(f"A method runs at least its default config, not {self.configs}.")
        unknown = sorted(set(self.pipeline) - set(OTHER_ELEMENTS))
        if unknown:
            raise ValueError(
                f"A method's pipeline names elements of {OTHER_ELEMENTS}, and its validation is stated on its own; "
                f"not {unknown}."
            )

    def resolved(self, validation: Any, decision_validation: Any = None) -> Method:
        """The method with :data:`VALIDATION` replaced by ``validation`` and :data:`DECISION_VALIDATION` by
        ``decision_validation``, the config's own.
        """
        found = replace(self, validation=validation) if self.validation is VALIDATION else self
        if found.decision_validation is DECISION_VALIDATION:
            found = replace(found, decision_validation=decision_validation)
        return found

    def overrides(self) -> dict[str, Any]:
        """The pipeline elements of the method that the run replaces."""
        if self.validation is VALIDATION:
            raise ValueError("Resolve the config's validation first (Method.resolved).")
        if self.validation is AS_METHOD:
            return dict(self.pipeline)
        return {**self.pipeline, "validation": NoValidation() if self.validation is None else self.validation}


class RunConfig(TimeLimits):
    """A run of TabArena-v0.2. Subclass and set every field that is :data:`NOTSET`."""

    # what runs
    splits: ClassVar[str] = NOTSET
    """A split set of the arena (``tabarena.contexts.tabarena_v0pt2.splits.SPLIT_SETS``): ``lite``, ``full``, ..."""
    roster: ClassVar[Mapping[str, Method]] = NOTSET
    """Every method of the run, by name. The leaderboard's is the chosen entrant of every line of its ledger
    (:meth:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Ledger.roster`)."""
    ledger: ClassVar[Ledger | None] = None
    """The ledger of the arena: its entrants, the runs under its protocol and the decisions on its leaderboard
    (:mod:`tabarena.contexts.tabarena_v0pt2.ledger`). ``settings(run=...)`` plans one of its runs, and its core
    roster is what :meth:`core_methods` gives. ``None`` for a config without one."""
    calibration: ClassVar[Any] = NOTSET
    """The calibration of every method in the run: an element, ``None`` for none, or :data:`AS_METHOD`."""
    decision: ClassVar[Any] = NOTSET
    """The decision rule of every method in the run: an element, ``None`` for none, or :data:`AS_METHOD`."""
    post_hoc: ClassVar[Mapping[str, Any]] = {}
    """The calibration and the decision rule applied to the stored predictions of every model when its results are
    read, by place (``calibration``, ``decision``), where a record's pipeline holds none: each is fitted on the
    validation predictions of the record and kept where it helps, as a run fits it (:meth:`post_hoc_of`). A
    decision of the ledger sets them per line, and a system gets none."""
    decision_validation: ClassVar[Any] = Holdout(fraction=0.2)
    """The validation of a model that runs without one (``validation=None``) on a task where a decision threshold
    can change the error, a binary task whose metric takes labels (:func:`~tabarena.pipeline.threshold_can_change`),
    so that a decision rule has validated rows to be fitted on. After a holdout the final model is fitted again on
    all rows (``refit = Auto()``). ``None`` keeps such a model without validation on every task; a method states
    its own as :attr:`Method.decision_validation`."""
    seeds: ClassVar[SeedPolicy] = SeedPolicy()
    """The seed replicates of the run, and how a seed is derived."""
    validation: ClassVar[Any] = NOTSET
    """The inner validation of a roster method that states :data:`VALIDATION`, such as
    ``DefaultValidation(folds=5)``: the folds follow the task's regime (``DefaultValidation.split``), and the
    element also says what happens on a small, temporal or rare-class train side."""
    run_until_pass: ClassVar[bool] = True
    """Every item runs until it passes: an attempt that runs out of memory or time runs again at the next fallback
    step its model declares (``fallbacks``), and an item that still fails is fixed and run again, so the results
    have no imputed cell. The workers and the triage always do this, so a config states it and cannot switch it
    off; the steps and their order are in the benchmark-model skill, section "Fallback steps"."""
    per_model_pipeline: ClassVar[bool] = True
    """The pipeline elements may differ per model: the roster's inner validation, and the elements a model's
    fallback steps change (``row_cap`` sets the sampler). Planning always allows this, so a config states it and
    cannot switch it off, like :attr:`run_until_pass`."""

    # the default pipeline of a model, which every method's version freezes (a system has its own)
    sampler: ClassVar[Any] = DEFAULT_PIPELINE.sampler
    """The rows of a train side a model is fitted on (``tabarena.pipeline.RowSampler``): Data Foundry's draw for the
    row budget. It is frozen: neither a config nor an entrant of the ledger can state another one. The one change to
    it is a model's own fallback step (``row_cap``)."""
    features: ClassVar[FeatureSteps] = DEFAULT_PIPELINE.features
    """The feature steps a model's rows pass before its fit: types, text, dates, SMILES, spectra, group context."""
    weighting: ClassVar[Any] = DEFAULT_PIPELINE.weighting
    """How the row weights of a task reach a model."""
    refit: ClassVar[Any] = DEFAULT_PIPELINE.final
    """Whether the fold models predict the test rows or one refit on all rows does: ``Auto()`` (the fold models,
    unless the method states a refit or the newest rows are in no fold), ``FoldModels()`` or ``Refit()``. The
    pipeline and the records call this element ``final``."""

    # machines
    cpu_machine: ClassVar[Hardware] = NOTSET
    """The machine of a CPU method on a task of the default tier."""
    cpu_large_machine: ClassVar[Hardware] = T2D_STANDARD_32
    """The machine of a CPU method on a task above ``large_above_cells``."""
    gpu_machine: ClassVar[Hardware] = NOTSET
    """The machine of a GPU method, on both tiers."""
    on_demand_above_s: ClassVar[float | None] = None
    """Items with a longer fit limit run on machines that are not preempted; ``None`` runs every item on spot."""
    worker_hours: ClassVar[float] = 24.0
    """The backend's limit on one worker's job."""
    prices: ClassVar[Mapping[str, MachinePrice]] = PRICES
    """The spot price of each machine type, behind the cost axis of the evaluation (``arena.prices.PRICES``). The
    evaluation reads them from ``tabarena.contexts.tabarena_v0pt2.arena.prices``, so a config states them and a change
    goes there."""

    # evaluation
    rating: ClassVar[Rating] = NOTSET
    """The entry that anchors the Elo and stands in for a missing result, how an Elo and its interval are computed,
    and how many missing results an entry may have."""
    core: ClassVar[CoreRule] = CoreRule()
    """How many outer splits each dataset keeps in the ``core`` splits. The protocol: every method of the core
    roster (:meth:`core_methods`) runs at this config's settings (its default config, the default pipeline) on
    every split of a dataset, the results have no imputed cell, and the rule turns the dataset's rank noise and
    compute per split into its count (:mod:`tabarena.contexts.tabarena_v0pt2.core`, which also holds the command
    that computes and stores them)."""
    dataset_subsets: ClassVar[SubsetCatalog] = SubsetCatalog(())
    """The parts of the datasets a leaderboard is also read on, each a rule over the facts of a dataset
    (:mod:`tabarena.contexts.tabarena_v0pt2.dataset_subsets`). These are another thing than :attr:`splits`, which
    says which outer splits run."""

    # values the code holds, stated here so that the config is the whole protocol (:meth:`check_values`)
    post_hoc_rules: ClassVar[PostHocRules] = PostHocRules()
    """The limits of calibration and of the decision rule."""
    tuning: ClassVar[TuningPolicy] = TuningPolicy()
    """How a method is tuned and ensembled."""
    failures: ClassVar[FailurePolicy] = FailurePolicy()
    """Attempts, kill margins and memory guards. Every item runs until it passes (:attr:`run_until_pass`), so these are
    working values of the workers and no choice of a config."""
    updates: ClassVar[UpdatePolicy] = UpdatePolicy()
    """How the leaderboard takes up a better pipeline step. No code reads the costs; an agent and a maintainer do."""

    # what a method needs to be planned
    certify: ClassVar[CertifyRules] = CertifyRules()
    """The certify tiers a method has passed to be planned, and the tolerance of their gates."""
    feature_cache: ClassVar[CachedFeatures] = CachedFeatures()
    """Where the cached feature steps are read from, and what a missing entry does."""

    # bookkeeping
    name: ClassVar[str] = NOTSET
    """The name of the run, for its stores and launches, and of its study when it departs from the leaderboard."""
    release: ClassVar[str] = "TabArena-v0.2-dev-hub@2026.12.0-rc8"
    """The Data Foundry release, as ``name@version``."""

    @classmethod
    def check(cls) -> None:
        """Raise when the config leaves a required field unset or states another default pipeline of a model.

        The default pipeline is frozen into the version of every method that uses it, so it changes in
        ``tabarena.pipeline.DEFAULT_PIPELINE`` together with new versions of those methods, and a config only
        states it.
        """
        super().check()
        fixed = {
            "run_until_pass": (cls.run_until_pass, True),
            "per_model_pipeline": (cls.per_model_pipeline, True),
            "seeds": (cls.seeds.derive, Seeds.derive),
            "prices": (dict(cls.prices), PRICES),
        }
        places = sorted(set(cls.post_hoc) - {"calibration", "decision"})
        if places:
            raise ValueError(
                f"{cls.__name__} applies calibration and a decision rule when it reads results; not {places}."
            )
        unlike = sorted(name for name, (stated, actual) in fixed.items() if stated != actual)
        if unlike:
            raise ValueError(
                f"{cls.__name__} states another {', '.join(unlike)} than the code runs with; these are stated, not "
                "chosen (see each field)."
            )
        stated = {"sampler": cls.sampler, "features": cls.features, "weighting": cls.weighting, "refit": cls.refit}
        usual = {"refit" if name == "final" else name: ref for name, ref in DEFAULT_PIPELINE.refs().items()}
        other = sorted(name for name, element in stated.items() if ref_of(element) != usual[name])
        if other:
            raise ValueError(
                f"{cls.__name__} states another {', '.join(other)} than the default pipeline of a model; that "
                "pipeline is frozen into the methods' versions, so change it in tabarena.pipeline.DEFAULT_PIPELINE "
                "with new versions of the methods."
            )

    @classmethod
    def check_values(cls) -> None:
        """Raise when the config states another value than the code runs with, for the values the code holds
        (:attr:`post_hoc_rules` to :attr:`updates`, :attr:`rating` and :attr:`certify`). Every plan calls it.

        The values that live in ``tabflow`` are compared by a test (``tests/tabflow/test_config_values.py``), and
        those no code reads (the costs and the rounds of :attr:`updates`, the configs of :attr:`tuning`) are the
        config's alone.
        """
        unlike = [f"{name}: {stated} for {held}" for name, (stated, held) in cls._held().items() if stated != held]
        if unlike:
            raise ValueError(
                f"{cls.__name__} states other values than the code runs with: {'; '.join(unlike)}. Change the "
                "constant in the code and the config together."
            )

    @classmethod
    def _held(cls) -> dict[str, tuple[Any, Any]]:
        """Per field that states values of the code: what the config states, and what the code holds."""
        import inspect

        from bencheval.evaluator import BenchmarkEvaluator
        from tabarena.certify.checks import GROUP_FLOOR
        from tabarena.contexts.tabarena_v0pt2.tuning import ENSEMBLE_SIZE, TRAJECTORY_KS
        from tabarena.pipeline import Temperature, Threshold
        from tabarena.pipeline.elements.calibration import TEMPERATURES
        from tabarena.pipeline.post import CHECK_FOLDS
        from tabarena.run.budget import GRACE_S, HARD_FACTOR
        from tabarena.run.machine import METHOD_MEMORY

        elo = {
            name: value.default for name, value in inspect.signature(BenchmarkEvaluator.compute_elo).parameters.items()
        }
        rules, failures, rating = cls.post_hoc_rules, cls.failures, cls.rating
        return {
            "post_hoc_rules": (
                (rules.min_rows, rules.min_rows, rules.thresholds, rules.temperatures, rules.check_folds),
                (Temperature().min_rows, Threshold().min_rows, Threshold().grid, TEMPERATURES, CHECK_FOLDS),
            ),
            "tuning": ((cls.tuning.ensemble_size, cls.tuning.trajectory), (ENSEMBLE_SIZE, TRAJECTORY_KS)),
            "failures": (
                (failures.kill_factor, failures.kill_grace_s, failures.method_memory),
                (HARD_FACTOR, GRACE_S, METHOD_MEMORY),
            ),
            "rating": (
                (rating.bootstrap_rounds, rating.seed, rating.scale),
                (elo["BOOTSTRAP_ROUNDS"], elo["bootstrap_seed"], elo["SCALE"]),
            ),
            "certify": (cls.certify.joint_prediction, GROUP_FLOOR),
            "updates.picks": (cls.updates.picks, PICKS),
        }

    @classmethod
    def methods(cls) -> dict[str, Method]:
        """The roster, with the config's validation in place of :data:`VALIDATION`."""
        cls.check()
        return {name: cls.resolve(method) for name, method in cls.roster.items()}

    @classmethod
    def configs(cls) -> dict[str, int]:
        """The configs of every method of the roster."""
        cls.check()
        return {name: method.configs for name, method in cls.roster.items()}

    @classmethod
    def core_methods(cls) -> dict[str, Method]:
        """The methods the core split counts are computed from, each at its default config.

        The core roster of the config's ledger. A config without a ledger takes its own roster.
        """
        cls.check()
        if cls.ledger is not None:
            found = cls.ledger.core_methods()
        else:
            found = {name: replace(method, configs=1) for name, method in cls.roster.items()}
        return {name: cls.resolve(method) for name, method in found.items()}

    @classmethod
    def pipeline(cls) -> dict[str, Any]:
        """The pipeline elements the run replaces for every method, by name; ``None`` switches a stage off."""
        cls.check()
        stages = {"calibration": cls.calibration, "decision": cls.decision}
        return {stage: element for stage, element in stages.items() if element is not AS_METHOD}

    @classmethod
    def method_pipeline(cls, method: str) -> dict[str, Any]:
        """The pipeline elements the run replaces for ``method``: those of every method, then the method's own.

        These are the elements of the results stored under the method's own keys. With a ledger they are those
        of the method's first entrant (:meth:`~tabarena.contexts.tabarena_v0pt2.ledger.model.Ledger.protocol_method`),
        whether a decision is on it or not: a later entrant of the method stores its results under the name of
        its run. Without one they are the roster's. A method that neither names gets the elements of every method.
        """
        cls.check()
        found = None if cls.ledger is None else cls.ledger.protocol_method(method)
        if found is None:
            found = cls.roster.get(method)
        own = {} if found is None else cls.resolve(found).overrides()
        return {**cls.pipeline(), **own}

    @classmethod
    def resolve(cls, method: Method) -> Method:
        """A method of the roster with the config's validation and decision validation where it states them."""
        return method.resolved(cls.validation, cls.decision_validation)

    @classmethod
    def method_decision_validation(cls, method: str) -> Any:
        """The validation ``method`` runs with on a task where a decision threshold can change the error, when it
        runs without one elsewhere; how the results under its own keys were run, as :meth:`method_pipeline` says.
        """
        cls.check()
        found = None if cls.ledger is None else cls.ledger.protocol_method(method)
        if found is None:
            found = cls.roster.get(method, Method(configs=1))
        return cls.resolve(found).decision_validation

    @classmethod
    def post_hoc_of(cls, method: str, entrant: str | None = None) -> dict[str, Any]:
        """The calibration and the decision rule applied to the stored predictions of a method when they are read.

        The config's :attr:`post_hoc`, with those a decision of the ledger set for the line in their place, for
        ``entrant`` or the first entrant of the method in the ledger. A place the entrant's own pipeline states is
        left out, because its records hold that element, or none by its choice. So is a place that the method's
        own pipeline leaves empty, as a system's does: it does its own post-processing.

        Args:
            method: The method, as a run calls it.
            entrant: The entrant of the ledger whose results are read; the method's first one when ``None``.

        Returns:
            The elements by place, without the places that get none.
        """
        import contextlib

        from tabarena.method import method_entry
        from tabarena.method.settings import settings_of

        cls.check()
        elements = dict(cls.post_hoc)
        if cls.ledger is not None:
            held = entrant or cls.ledger.protocol_entrant(method)
            if held is not None:
                elements = cls.ledger.post_hoc(held, elements)
        own = None
        with contextlib.suppress(KeyError):  # a method outside the registries states no pipeline
            entry = method_entry(method)
            own = settings_of(entry.cls, entry.config(0)).pipeline
        return {
            slot: element
            for slot, element in elements.items()
            if element is not None and (own is None or getattr(own, slot) is not None)
        }

    @classmethod
    def hardware(cls) -> dict[tuple[Track, str], Hardware]:
        """The machine of every track and tier."""
        cls.check()
        return {
            ("cpu", DEFAULT_MACHINE): cls.cpu_machine,
            ("cpu", LARGE_MACHINE): cls.cpu_large_machine,
            ("gpu", DEFAULT_MACHINE): cls.gpu_machine,
            ("gpu", LARGE_MACHINE): cls.gpu_machine,
        }

    @classmethod
    def evaluation(cls) -> EvaluationSettings:
        """The settings of the run's evaluation; the thresholds are :class:`EvaluationSettings`' own."""
        cls.check()
        return EvaluationSettings(
            reference=tuple(cls.rating.reference),
            anchor_elo=cls.rating.anchor_elo,
            max_imputed_share=cls.rating.max_imputed_share,
            max_failed_share_of_dataset=cls.rating.max_failed_share_of_dataset,
        )

    @classmethod
    def settings(cls, run: str | None = None) -> RunSettings:
        """The settings that plan this run and print its launches.

        Args:
            run: A run of the config's ledger. The settings are then those of that run: its name, its entrants
                with its configs, its splits, its datasets, its subset or the scope of its entrants, under this config's
                limits and machines. A run of entrants that do not hold their method's own keys is
                stored under its name. ``None`` plans the methods of the leaderboard on its splits, each as the
                results under its own keys were run. A chosen entrant that stores its results apart, such as one
                with another text encoder, has them from its run and is planned with it.

        Raises:
            ValueError: ``run`` is named and the config has no ledger.
            KeyError: The ledger has no such run.
        """
        from tabarena.contexts.tabarena_v0pt2.runs import RunSettings

        cls.check()
        roster = cls.methods()
        if cls.ledger is not None:
            kept = {name: cls.ledger.protocol_method(name) for name in roster}
            roster = {
                name: cls.resolve(replace(kept[name], configs=method.configs)) if kept[name] is not None else method
                for name, method in roster.items()
            }
        settings = RunSettings(
            name=cls.name,
            release=cls.release,
            roster=roster,
            splits=cls.splits,
            policy=cls.policy(),
            pipeline=cls.pipeline(),
            seed_replicates=tuple(cls.seeds.replicates),
            hardware=cls.hardware(),
            on_demand_above_s=cls.on_demand_above_s,
            worker_hours=cls.worker_hours,
            certify_tiers=tuple(cls.certify.tiers),
            feature_cache=cls.feature_cache.repository,
            require_features=cls.feature_cache.required,
            evaluation=cls.evaluation(),
        )
        if run is None:
            return settings
        if cls.ledger is None:
            raise ValueError(f"{cls.__name__} has no ledger, so it names no run {run!r}.")
        ledger = cls.ledger
        found = ledger.run(run)
        roster = {name: cls.resolve(method) for name, method in ledger.run_methods(run).items()}
        keys = ledger.scope_of(found.entrants[0]) if found.subset is None else (found.subset,)
        return settings.replace(
            name=found.name,
            roster=roster,
            splits=found.splits,
            datasets=found.datasets,
            on=None if keys is None else partial(ledger.holds, keys),
            apart=ledger.apart(found.entrants[0]),
            start_steps=found.picked_starts(),
            start_reason=found.start_reason,
        )

    @classmethod
    def context(
        cls, *, store: str | Path | None = None, certificates: str | Path | None = None
    ) -> TabArenaV0pt2Context:
        """The arena on this run's release, with its config counts and certify tiers."""
        return cls.settings().context(store=store, certificates=certificates)
