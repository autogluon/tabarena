"""The methods a run can build by name: a model class or a system class, and its ordered config list."""

from __future__ import annotations

import functools
import importlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from tabarena.method.settings import (
    MethodSettings,
    class_settings,
    fallback_config,
    largest_fit_rows,
    settings_of,
    split_config,
)
from tabarena.method.system import SystemMethod

if TYPE_CHECKING:
    from tabarena.pipeline import Pipeline

_METHODS: dict[str, MethodEntry] = {}
_FROM_REGISTRIES: set[str] = set()
"""The names in ``_METHODS`` that :func:`method_entry` took from TabArena's registries."""
ENV_METHOD_MODULES = "TABARENA_METHOD_MODULES"
"""Modules that register methods when they are imported, separated by commas. A process of its own, such as
the one of a work item, learns methods outside TabArena's registry from this variable."""


@dataclass(frozen=True)
class MethodEntry:
    """One registered method."""

    name: str
    cls: type
    """An AutoGluon model class, or a :class:`SystemMethod` subclass."""
    configs: Sequence[dict[str, Any]] | Callable[[int], dict[str, Any]] = ({},)
    """The ordered config list, or a function from a position to its config. Position 0 is the default."""
    config_system: bool = False
    """The config list is a portfolio that stands for the search of a model. The method runs its configs like
    a model, and a leaderboard shows one entry of it: the ensemble over them, as a system."""

    @property
    def kind(self) -> Literal["model", "system"]:
        """Whether the class is a system or a model that AutoGluon fits."""
        return "system" if isinstance(self.cls, type) and issubclass(self.cls, SystemMethod) else "model"

    @property
    def leaderboard_kind(self) -> Literal["model", "system"]:
        """What the method is on a leaderboard: a system, a config-system included, or a model."""
        return "system" if self.config_system else self.kind

    @property
    def default_pipeline(self) -> Pipeline:
        """The pipeline a method of this kind has when it states nothing."""
        from tabarena.pipeline import DEFAULT_PIPELINE, SYSTEM_PIPELINE

        return SYSTEM_PIPELINE if self.kind == "system" else DEFAULT_PIPELINE

    def config(self, position: int) -> dict[str, Any]:
        """The config at ``position``.

        Raises:
            IndexError: The method has no config at that position.
        """
        if callable(self.configs):
            return dict(self.configs(position))
        if not 0 <= position < len(self.configs):
            raise IndexError(f"{self.name} has {len(self.configs)} configs; there is no config {position}.")
        return dict(self.configs[position])


def register_method(entry: MethodEntry, *, replace: bool = False) -> MethodEntry:
    """Add a method to the registry.

    Raises:
        ValueError: The name is taken by another class and ``replace`` is not set.
    """
    known = _METHODS.get(entry.name)
    if known is not None and known.cls is not entry.cls and not replace:
        raise ValueError(f"The method {entry.name!r} is already registered as {known.cls.__name__}.")
    _METHODS[entry.name] = entry
    _FROM_REGISTRIES.discard(entry.name)
    return entry


def registered_outside(name: str) -> bool:
    """Whether the method a run builds by ``name`` was registered here and is none of TabArena's registries."""
    return name in _METHODS and name not in _FROM_REGISTRIES


def method_entry(name: str) -> MethodEntry:
    """The registered method ``name``; a model or system of TabArena's registries is registered on first use.

    Raises:
        KeyError: No method of that name exists.
    """
    if name not in _METHODS:
        for module in filter(None, os.environ.get(ENV_METHOD_MODULES, "").split(",")):
            importlib.import_module(module.strip())
    if name not in _METHODS:
        from tabarena.method.legacy_registry import entry_from_registries

        entry = entry_from_registries(name)
        if entry is None:
            raise KeyError(f"No method {name!r} is registered. Known: {sorted(_METHODS)}.")
        _METHODS[name] = entry
        _FROM_REGISTRIES.add(name)
    return _METHODS[name]


class Method(Protocol):
    """What a run holds: the AutoGluon adapter around a model, or a system."""

    settings: MethodSettings

    def warmup(self, problem_type: str | None = None) -> None:
        """Imports, weights and compilation, for fit and predict; sees no data.

        ``problem_type`` is the task's when a task is known, so a warm-up can load what only one kind of task
        needs (a regressor's checkpoint) or fit once on made-up rows of that kind.
        """
        ...

    def fit(self, train: Any, *, ctx: Any) -> Any:
        """Fit on the sampled train rows, build and report the validation."""
        ...


class Runner(Protocol):
    """Where a method's code runs: this process, or a sandbox."""

    def wrap(self, method: Method) -> Method:
        """The method as the runner executes it."""
        ...


def build(
    name: str, config: int = 0, study: dict | None = None, runner: Runner | None = None, *, fallback: int = 0
) -> Method:
    """The method ``name`` with the config at position ``config`` at its fallback step ``fallback``, its settings
    resolved.
    """
    entry = method_entry(name)
    full = fallback_config(class_settings(entry.cls), entry.config(config), fallback)
    hyperparameters, _ = split_config(full)
    settings = settings_of(entry.cls, full, study)
    if entry.kind == "system":
        method: Method = entry.cls(hyperparameters, settings=settings)
    else:
        from tabarena.method.autogluon import AutoGluonMethod

        method = AutoGluonMethod(entry.cls, hyperparameters, settings=settings)
    return method if runner is None else runner.wrap(method)


def preload(methods: Sequence[str]) -> None:
    """Import what the methods import, so a forked item starts with it. Nothing is computed and no GPU is asked for."""
    importlib.import_module("tabarena.run")
    for name in methods:
        entry = method_entry(name)
        if entry.kind == "model":
            importlib.import_module("tabarena.method.autogluon")
        for module in settings_of(entry.cls, entry.config(0)).warmup_modules:
            importlib.import_module(module)


def build_method(item: Any, runner: Runner | None = None) -> Method:
    """The method of a work item."""
    return build(item.method, item.config, item.study, runner, fallback=item.fallback)


@functools.cache
def fallback_steps(name: str) -> int:
    """How many fallback steps the method ``name`` states."""
    return len(class_settings(method_entry(name).cls).fallbacks)


def explain_item(item: Any) -> str:
    """One work item in words: the resolved pipeline, the largest single fit, the limits and the budget."""
    from data_foundry.task import Task

    entry = method_entry(item.method)
    settings = settings_of(entry.cls, entry.config(item.config), item.study)
    lines = [f"{item.method} c{item.config} on {item.task.name} r{item.repeat} f{item.fold} ({entry.kind})"]
    lines += [
        f"  {name}: {ref.id}@{ref.version} {ref.params or ''}".rstrip()
        for name, ref in settings.pipeline.refs().items()
    ]
    budget = item.budget
    predict = "no limit" if budget.predict_s is None else f"{budget.predict_s:,.0f} s"
    lines.append(f"  budget: fit {budget.fit_s:,.0f} s, predict {predict}, setup {budget.setup_s:,.0f} s")
    lines.append(f"  machine tier: {item.machine}")
    if item.test_sample:
        lines.append(f"  test sample: {item.test_sample}")
    try:
        spec = Task.open(item.task).spec
    except Exception as error:
        lines.append(f"  task not readable here: {type(error).__name__}")
        return "\n".join(lines)
    facts = spec.split_address(item.repeat, item.fold)
    rows = largest_fit_rows(facts.n_train, settings.pipeline, can_refit=settings.can_refit_full)
    features = len(spec.info.features)
    classes = None if spec.info.classes is None else len(spec.info.classes)
    over = settings.over_limits(rows=rows, features=features, classes=classes)
    lines.append(f"  largest single fit: {rows:,} rows x {features:,} features; limits broken: {over or 'none'}")
    return "\n".join(lines)
