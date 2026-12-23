"""What a method states about itself, and how its settings are resolved for one config.

A model class states its fixed facts in AutoGluon's ``ModelSpec`` (key, seed parameter, size limits, how its
folds are fitted). :class:`MethodSettings` extends that type with what only the benchmark reads, so one
object on a model or system class holds everything. :func:`settings_of` resolves it for one config.
"""

from __future__ import annotations

import contextlib
import dataclasses
from dataclasses import dataclass
from typing import Any, Literal

from tabarena.method.weights import HubWeights
from tabarena.pipeline import DEFAULT_PIPELINE, Pipeline

try:
    from autogluon.core.models import ModelSpec
except ImportError:  # an AutoGluon without ModelSpec: the same type, defined here

    @dataclass(frozen=True, kw_only=True)
    class ModelSpec:
        """What a model class states about itself; the fields and defaults of AutoGluon's type of the same name."""

        key: str | None = None
        name: str | None = None
        priority: int = 0
        problem_types: tuple[str, ...] | None = None
        seed_param: str | None = None
        gpus: int = 0
        min_gpus: float = 0
        physical_cores_only: bool = False
        max_rows: int | None = None
        max_features: int | None = None
        max_cells: int | None = None
        max_classes: int | None = None
        parallel_folds: bool = True
        seed_per_child: bool | None = None
        refit_folds: bool = False
        can_refit_full: bool = False

        def __post_init__(self) -> None:
            if self.problem_types is not None and not isinstance(self.problem_types, tuple):
                object.__setattr__(self, "problem_types", tuple(self.problem_types))
            if self.refit_folds:  # a refit that predicts test is a fit on all rows: stating it states both
                object.__setattr__(self, "can_refit_full", True)

        def replace(self, **changes: Any) -> ModelSpec:
            """A copy with ``changes`` applied."""
            return dataclasses.replace(self, **changes)

        def to_dict(self) -> dict[str, Any]:
            """The fields by name."""
            return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}


RESOURCE_CAUSES = ("oom_host", "oom_gpu", "hard_kill_timeout", "predict_timeout", "graceful_time_limit")
"""The exit causes of an attempt that ran out of memory or of time: the next attempt takes the method's next
fallback step (:attr:`MethodSettings.fallbacks`)."""
PIPE_PREFIX = "pipe."
SET_PREFIX = "set."
SET_KEYS = ("parallel_folds",)
"""The settings a config may change through ``set.`` keys. A fallback step fits the folds of a bag one after the
other (``set.parallel_folds: False``), so one copy of the data is in memory at a time."""
CONFIG_ELEMENTS = ("calibration", "decision", "sampler", "validation")
"""The pipeline elements a config may set through ``pipe.`` keys, next to the feature steps. A fallback step sets
the sampler to fit on fewer rows (``pipe.sampler``: a ``stratified_subsample`` reference), or the validation to fit
one model instead of a bag (``pipe.validation``: a ``holdout`` reference). A config's validation replaces the one
the run states for the method, so a fallback step takes effect under every run."""
LIMITS = ("max_rows", "max_features", "max_cells", "max_classes")


@dataclass(frozen=True, kw_only=True)
class MethodSettings(ModelSpec):
    """The settings of a model or system class: AutoGluon's facts, and what only the benchmark reads."""

    physical_cores_only: bool = True
    seed_param: str | None = "random_state"
    uses_sample_weight: bool = False
    """Whether the fit takes a sample weight. Without it, the weighting element resamples the rows. A model class
    that takes them although AutoGluon does not know it states ``uses_sample_weight = True``."""
    concurrency: int = 1
    """API methods: calls the provider allows at once."""
    fit_metric: str | None = "task"
    """``task`` calls the task scorer in the fit; a metric name is one the method's library takes; ``None`` uses none."""
    fits_at_predict: bool = False
    """One remote call fits and predicts."""
    remote: bool = False
    """Whether the fit or the predict calls a service on another machine, as an API method does. Certify fails a
    method that calls a host inside its fit or predict without stating it."""
    warmup_modules: tuple[str, ...] = ()
    cheap_hyperparameters: dict | None = None
    """Hyperparameters for the warm-up fit and the smoke fit."""
    version: str = ""
    """The method version the settings are frozen with. A class that leaves it empty has the version its history
    ends with (:mod:`tabarena.method.history`); one that states it has to agree with the history."""
    fork_certified: bool = False
    """Whether a worker may fork the item's process after its imports, with no fresh interpreter per item."""
    weights: tuple[HubWeights, ...] = ()
    """The Hub repositories the method reads, each at a commit. A run with a mirror reads these and nothing else
    from the Hub (:mod:`tabarena.method.weights`). A model class states them as ``hub_weights``: a tuple of
    :class:`HubWeights` or of dicts with their fields."""
    parallel_folds_min_rows: int = 0
    """The train rows from which the folds of a bag fit in parallel, where :attr:`parallel_folds` lets them. On a
    smaller train side they fit one after the other in the process of the item: AutoGluon starts a fresh process
    for every fold of a GPU bag, and on a small table that start takes longer than the fit. A model class states it
    as ``parallel_folds_min_rows``."""
    needs_validation: bool = False
    """Whether the fit splits its own validation rows off the training rows when it gets none, as a random hold-out
    for early stopping does. Such a split ignores the task's groups and time, so the method never runs under
    ``NoValidation``: its settings refuse that pipeline. A model class states it as ``needs_validation = True``."""
    state_growth: Literal["none", "rows"] = "none"
    """Whether the fitted state grows with the train rows: ``rows`` for a model that keeps them or grows a node
    per row (a forest, nearest neighbours, a model that predicts from its train rows in context)."""
    pipeline: Pipeline = DEFAULT_PIPELINE
    fallbacks: tuple[dict, ...] = ()
    """Less compute, in steps: config changes an attempt runs with after the attempt before it failed on memory or
    on time (:data:`RESOURCE_CAUSES`). Every item runs the method as it is first; the attempt after such a failure
    takes the next step, so a reduction only reaches the items that failed without it. A step is a whole set of
    config keys (a context cap, fewer columns), and a later step states what it keeps of an earlier one. A model
    class states them as ``fallbacks``."""

    def over_limits(self, *, rows: int, features: int, classes: int | None) -> list[str]:
        """The size limits a fit of this size breaks, as ``name: value > limit`` texts."""
        sizes = {"max_rows": rows, "max_features": features, "max_cells": rows * features, "max_classes": classes or 0}
        return [
            f"{name}: {sizes[name]:,} > {getattr(self, name):,}"
            for name in LIMITS
            if getattr(self, name) is not None and sizes[name] > getattr(self, name)
        ]


AUTOGLUON_MODELS: dict[str, dict[str, Any]] = {
    "GBM": {
        "uses_sample_weight": True,
        "warmup_modules": ("lightgbm",),
        "cheap_hyperparameters": {"num_boost_round": 20},
    },
    "CAT": {"uses_sample_weight": True, "warmup_modules": ("catboost",), "cheap_hyperparameters": {"iterations": 20}},
    "XGB": {"uses_sample_weight": True, "warmup_modules": ("xgboost",), "cheap_hyperparameters": {"n_estimators": 20}},
    "RF": {
        "uses_sample_weight": True,
        "warmup_modules": ("sklearn.ensemble",),
        "cheap_hyperparameters": {"n_estimators": 20},
        "state_growth": "rows",
    },
    "XT": {
        "uses_sample_weight": True,
        "warmup_modules": ("sklearn.ensemble",),
        "cheap_hyperparameters": {"n_estimators": 20},
        "state_growth": "rows",
    },
    "KNN": {"warmup_modules": ("sklearn.neighbors",), "state_growth": "rows"},
    # After a holdout, as on the tasks with a decision threshold, the final model holds the rows of both sides. The
    # class states no refit of its own, because the legacy arenas read it and score KNN on its leave-one-out bag.
    "TA-KNN": {"refit_folds": True},
    "LR": {"uses_sample_weight": True, "warmup_modules": ("sklearn.linear_model",)},
    "NN_TORCH": {"warmup_modules": ("torch",), "cheap_hyperparameters": {"num_epochs": 2}},
    "FASTAI": {"warmup_modules": ("fastai.tabular.all",), "cheap_hyperparameters": {"epochs": 2}},
    "EBM": {
        "uses_sample_weight": True,
        "needs_validation": True,  # without bags interpret early-stops on a random 15% of the training rows
        "warmup_modules": ("interpret.glassbox",),
        "cheap_hyperparameters": {"max_rounds": 20},
    },
    # AutoGluon's Mitra reads ``main`` of its two repositories. These are the heads of 2026-12-07; the weights date
    # from 2025-06-22 and the commits after them changed the model cards.
    "MITRA": {
        "weights": (
            HubWeights(
                "autogluon/mitra-classifier",
                "c425e9fa0910a6be1c494321792e7ba2a1367b1a",
                files=("config.json", "model.safetensors"),
            ),
            HubWeights(
                "autogluon/mitra-regressor",
                "5f277aa8f69042d39d6ac3612aed18bb9279bd95",
                files=("config.json", "model.safetensors"),
            ),
        ),
    },
}
"""The benchmark-only settings of the model classes AutoGluon owns, by ``ag_key``. A TabArena wrapper states its own,
except for a setting the legacy arenas would read from the class too."""


UNREAD_AUTOGLUON_LIMITS = ("max_features",)
"""Limits an AutoGluon model class states that the benchmark does not take over. A column limit there is stock
AutoGluon's or an earlier guess, not measured on the benchmark, and it would only skip wide tasks. A method that
fails on many columns states its own cap in its settings."""


def _autogluon_facts(model_cls: type) -> dict[str, Any]:
    """The facts of an AutoGluon model class, read where the class states them, without :data:`UNREAD_AUTOGLUON_LIMITS`."""
    facts = _stated_autogluon_facts(model_cls)
    return {**facts, **dict.fromkeys(set(UNREAD_AUTOGLUON_LIMITS) & set(facts))}


def _stated_autogluon_facts(model_cls: type) -> dict[str, Any]:
    """The facts of an AutoGluon model class as it states them."""
    if hasattr(model_cls, "get_ag_spec"):
        return model_cls.get_ag_spec().to_dict()
    bag = dict(model_cls._get_default_ag_args_ensemble()) if hasattr(model_cls, "_get_default_ag_args_ensemble") else {}
    problem_types = getattr(model_cls, "_supported_problem_types", None)
    facts: dict[str, Any] = {
        "key": getattr(model_cls, "ag_key", None),
        "name": getattr(model_cls, "ag_name", None),
        "priority": getattr(model_cls, "ag_priority", 0),
        "problem_types": None if problem_types is None else tuple(problem_types),
        "seed_param": getattr(model_cls, "seed_name", None),
        "gpus": getattr(model_cls, "default_num_gpus", 0),
        "min_gpus": getattr(model_cls, "minimum_num_gpus", 0),
        "physical_cores_only": getattr(model_cls, "default_resources_physical_cores_only", False),
        "parallel_folds": bag.get("fold_fitting_strategy") != "sequential_local",
        "seed_per_child": bag.get("vary_seed_across_folds"),
        "refit_folds": bool(bag.get("refit_folds", False)),
    }
    with contextlib.suppress(Exception):  # a class that cannot be built without data states no limits here
        model = model_cls(problem_type="binary")
        aux = model._get_default_auxiliary_params()
        facts.update({name: aux.get(name) for name in LIMITS})
        facts["can_refit_full"] = bool(model._get_tags().get("can_refit_full", False))
    return facts


def declared_weights(cls: type) -> tuple[HubWeights, ...]:
    """The Hub weights a model or system class states as ``hub_weights``.

    A class states them as plain data (dicts with the fields of :class:`HubWeights`), so its module imports nothing
    of the benchmark.
    """
    declared = getattr(cls, "hub_weights", ()) or ()
    return tuple(w if isinstance(w, HubWeights) else HubWeights(**w) for w in declared)


def declared_pipeline(cls: type) -> Pipeline | None:
    """The pipeline of a model class that states elements of its own as ``pipeline_elements``, else ``None``.

    A class states them as plain data, like its weights: a pipeline element name to the reference of the
    element (``{"id": ..., "version": ..., "params": {...}}``), or to ``None`` for a stage it switches off.
    The elements it does not name are those of :data:`DEFAULT_PIPELINE`.

    Raises:
        ValueError: A name that is no element of a pipeline.
    """
    declared = _stated(cls, "pipeline_elements")
    if not declared:
        return None
    unknown = sorted(set(declared) - {f.name for f in dataclasses.fields(Pipeline)})
    if unknown:
        raise ValueError(f"{cls.__name__}.pipeline_elements names {unknown}, which are no pipeline elements.")
    return DEFAULT_PIPELINE.with_params(dict(declared))


def _stated(cls: type, name: str) -> Any:
    """What a class states under ``name``: its own attribute before an inherited one, ``None`` without either."""
    return cls.__dict__.get(name, getattr(cls, name, None))


def class_settings(method_cls: type) -> MethodSettings:
    """The settings a class states, before any config: its own object, or AutoGluon's facts plus the table above.

    Raises:
        ValueError: A class that states settings of its own and ``pipeline_elements``.
    """
    for name in ("settings", "ag_spec"):
        stated = _stated(method_cls, name)
        if isinstance(stated, MethodSettings):
            if _stated(method_cls, "pipeline_elements"):
                raise ValueError(
                    f"{method_cls.__name__} states `{name}` and `pipeline_elements`. A class with settings of its "
                    f"own names its elements there (`MethodSettings.pipeline`)."
                )
            return stated
    facts = _autogluon_facts(method_cls)
    known = {f.name for f in dataclasses.fields(MethodSettings)}
    extra = dict(AUTOGLUON_MODELS.get(facts.get("key") or "", {}))
    weights = declared_weights(method_cls)
    if weights:
        extra["weights"] = weights
    pipeline = declared_pipeline(method_cls)
    if pipeline is not None:
        extra["pipeline"] = pipeline
    if _stated(method_cls, "needs_validation"):
        extra["needs_validation"] = True
    if _stated(method_cls, "parallel_folds_min_rows"):
        extra["parallel_folds_min_rows"] = int(_stated(method_cls, "parallel_folds_min_rows"))
    if _stated(method_cls, "uses_sample_weight"):
        extra["uses_sample_weight"] = True
    fallbacks = _stated(method_cls, "fallbacks")
    if fallbacks:
        extra["fallbacks"] = tuple(dict(step) for step in fallbacks)
    return MethodSettings(**{k: v for k, v in {**facts, **extra}.items() if k in known})


def split_config(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A config as its hyperparameters and its ``pipe.`` keys (without the prefix); ``set.`` keys are in neither."""
    pipe = {k[len(PIPE_PREFIX) :]: v for k, v in config.items() if isinstance(k, str) and k.startswith(PIPE_PREFIX)}
    prefixes = (PIPE_PREFIX, SET_PREFIX)
    return {k: v for k, v in config.items() if not (isinstance(k, str) and k.startswith(prefixes))}, pipe


def _pipe_params(pipeline: Pipeline, pipe: dict[str, Any]) -> dict[str, Any]:
    """``pipe.`` keys as the dotted keys :meth:`Pipeline.with_params` takes.

    Raises:
        ValueError: A key that names no feature step, calibration or decision rule, or no field of one.
    """
    steps = pipeline.features.names
    out = {}
    for key, value in pipe.items():
        name, _, field_name = key.partition(".")
        if name in steps:
            target, path = pipeline.features[name], f"features.{name}"
        elif name in CONFIG_ELEMENTS:
            target, path = getattr(pipeline, name), name
        else:
            raise ValueError(
                f"pipe.{key}: a config sets feature steps ({', '.join(steps)}), {', '.join(CONFIG_ELEMENTS)} only."
            )
        if field_name and (target is None or field_name not in {f.name for f in dataclasses.fields(target)}):
            raise ValueError(f"pipe.{key}: {type(target).__name__} has no parameter {field_name!r}.")
        out[f"{path}.{field_name}" if field_name else path] = value
    return out


def fallback_config(settings: MethodSettings, config: dict[str, Any], level: int) -> dict[str, Any]:
    """The config an attempt at fallback ``level`` runs: the config itself at 0, with the step ``level`` on top.

    Raises:
        ValueError: The method has fewer steps than ``level``.
    """
    if level == 0:
        return dict(config)
    if not 0 < level <= len(settings.fallbacks):
        raise ValueError(f"Fallback step {level} of a method with {len(settings.fallbacks)} steps.")
    return {**config, **settings.fallbacks[level - 1]}


def settings_of(method_cls: type, config: dict[str, Any] | None = None, study: dict | None = None) -> MethodSettings:
    """The settings of a class for one config, lowest precedence first: defaults, class, config, study, and the
    config's validation last.

    Args:
        method_cls: An AutoGluon model class or a system class.
        config: The config; its ``pipe.<step or element>.<field>`` keys set parameters of feature steps,
            calibration, the decision rule and the sampler, and its ``set.<setting>`` keys change the settings
            of :data:`SET_KEYS`.
        study: An ablation override: a pipeline element name to an element, its reference, or ``None``.

    Raises:
        ValueError: An unknown ``pipe.`` key or study element.
    """
    settings = class_settings(method_cls)
    pipeline = settings.pipeline
    _, pipe = split_config(config or {})
    steps_off = [name for name, value in pipe.items() if value is None and name in pipeline.features.names]
    for name in steps_off:
        pipeline = pipeline.replace(features=pipeline.features.without(name))
    validation = {k: v for k, v in pipe.items() if k.partition(".")[0] == "validation"}
    rest = {k: v for k, v in pipe.items() if k not in steps_off and k not in validation}
    pipeline = pipeline.with_params(_pipe_params(pipeline, rest))
    if study:
        unknown = sorted(set(study) - {f.name for f in dataclasses.fields(Pipeline)})
        if unknown:
            raise ValueError(f"A study replaces pipeline elements; {unknown} are none.")
        pipeline = pipeline.with_params(dict(study))
    # the validation of a config comes after the run's: a fallback step that fits one model on a holdout
    # (``HOLDOUT``) replaces whatever validation the run states for the method
    pipeline = pipeline.with_params(_pipe_params(pipeline, validation))
    changed = {
        k[len(SET_PREFIX) :]: v for k, v in (config or {}).items() if isinstance(k, str) and k.startswith(SET_PREFIX)
    }
    unknown = sorted(set(changed) - set(SET_KEYS))
    if unknown:
        raise ValueError(
            f"A config changes the settings {list(SET_KEYS)} through set. keys; {unknown} are none of them."
        )
    if changed:
        settings = dataclasses.replace(settings, **changed)
    if settings.needs_validation and type(pipeline.validation).__name__ == "NoValidation":
        raise ValueError(
            f"{method_cls.__name__} splits its own validation rows off the training rows when it gets none, which "
            "ignores the task's groups and time (`needs_validation`): run it with a validation element, such as "
            "DefaultValidation."
        )
    return dataclasses.replace(settings, pipeline=pipeline)


def largest_fit_rows(rows: int, pipeline: Pipeline, *, can_refit: bool) -> int:
    """The rows of the largest single fit a method does on ``rows`` sampled rows, from its splitter and final model.

    A refit on all rows is the largest fit. Without one, it is the fit side of a fold: all rows but one fold
    of the splitter (:attr:`n_folds` of a splitter, or the fraction of a holdout).
    """
    validation, final = pipeline.validation, pipeline.final
    if hasattr(validation, "splitter"):  # a splitter that depends on the rows (``HoldoutAbove``)
        validation = validation.splitter(rows)
    if type(validation).__name__ == "NoValidation" or type(final).__name__ == "Refit":
        return rows
    if type(final).__name__ == "Auto" and can_refit and type(validation).__name__ == "Holdout":
        return rows
    fraction = getattr(validation, "fraction", None)
    if fraction is not None:
        return rows - int(rows * fraction)
    folds = getattr(validation, "folds", None) or getattr(validation, "k", None) or 8
    return rows - rows // int(folds)
