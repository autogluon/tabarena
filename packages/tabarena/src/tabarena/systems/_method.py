"""Registered systems as methods of the v0.2 run path.

A registered system is an ``ExternalSystemModel`` subclass (``systems/<key>/system.py``), the interface the legacy
arenas run. :func:`system_method` gives that class as a :class:`~tabarena.method.SystemMethod`, so a system has one
implementation for both run paths. The hooks of the class are called as its base class documents them:
``_fit_system``, ``_predict`` or ``_predict_proba``, ``pre_predict``, ``cleanup`` and, when it has one,
``get_metadata``.

What the system is handed:

* The feature columns as the container has them, and the task's group columns under their names. A time column is
  in the frame when it dates the features. A time that dates the label, the unit and entity keys and the weights are
  in no frame, as a prediction frame cannot have them; the fit gets them in ``fit_roles``.
* The group columns only under a grouping context that lets a row read rows of its group (``all_rows``,
  ``past_rows``). Under ``none`` neither the fit frame nor the prediction frame has them.
* For its own validation, ``task_info`` (the task's ``TaskInfo``, every column role included) and ``fit_roles``
  (the role columns of the fit rows, a time that dates the label, units, entities and weights included) on the
  system for the length of the fit.
* Only when the system class sets ``uses_run_folds = True``: the run's default inner folds as ``fold_of`` for the
  length of the fit, a fold number per handed row (:func:`handed_folds`), on a task whose rows are not
  exchangeable (groups, a time, entities). They keep groups apart and follow the time of the label.
* The labels as stored, and ``validation_metadata`` with the target's name, the group and time columns of the
  frame and the task's ``grouping_context``.
* An AutoGluon scorer with the name of the task metric (:func:`fit_scorer`). It scores rows without the task's
  weights and scoring units; the test score of the run is the task scorer's either way.
* The task's own scorer, bound to the handed rows, as ``task_scorer`` on the system for the length of the fit. A
  system may use it or leave it. One that optimises it sets ``fit_metric_used = "task"``, which the record of the
  run then states in place of the AutoGluon scorer's name.
* The CPUs, GPUs and memory of the run, what is left of the fit budget as ``time_limit``, and the model seed of the
  config as ``random_state``.
"""

from __future__ import annotations

import importlib
import math
import weakref
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from tabarena.method import FitReport, MethodEntry, MethodSettings, SystemMethod
from tabarena.method.settings import declared_weights
from tabarena.pipeline import SYSTEM_PIPELINE
from tabarena.pipeline.post import held_scorer

if TYPE_CHECKING:
    from autogluon.core.metrics import Scorer
    from data_foundry.task import Predictions, TaskInfo, TestData, TrainData

    from tabarena.method import FitContext

DEFAULT_FIT_METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
"""The scorer a system is handed when AutoGluon has none with the name of the task metric."""


def fit_scorer(info: TaskInfo) -> Scorer:
    """The AutoGluon scorer a registered system is handed for a task.

    It is the scorer with the name of the task metric when AutoGluon has one and the metric takes no parameters, and
    the scorer of :data:`DEFAULT_FIT_METRIC` for the problem type otherwise. The record of the run names it
    (``fit_metric_used``).
    """
    from autogluon.core.metrics import get_metric

    if not info.metric.params:
        try:
            return get_metric(info.metric.name, problem_type=info.problem_type, metric_type="eval_metric")
        except ValueError:
            pass
    return get_metric(DEFAULT_FIT_METRIC[info.problem_type], problem_type=info.problem_type, metric_type="eval_metric")


def handed_roles(info: TaskInfo) -> dict[str, Any]:
    """The fields of ``validation_metadata`` for a task: the target's name and the role columns of the frame."""
    roles = info.column_roles
    group = list(roles.group)
    return {
        "target_name": info.target,
        "group_on": None if not group else (group[0] if len(group) == 1 else group),
        "group_labels": roles.group_labels if group else None,
        "grouping_context": info.grouping_context if group else None,
        "time_on": roles.time if roles.time_of == "features" else None,
        "group_time_on": roles.group_time if group and roles.group_time_of == "features" else None,
    }


def _frame(X: pd.DataFrame, roles: pd.DataFrame, info: TaskInfo) -> pd.DataFrame:
    """The features and the group columns in one frame that the system may edit; under the grouping context
    ``none`` the features alone.
    """
    if info.grouping_context == "none":
        return X.copy()
    added = [name for name in info.column_roles.group if name not in X.columns and name in roles.columns]
    return pd.concat([X, roles[added]], axis=1) if added else X.copy()


def handed_folds(train: TrainData, *, seed: int) -> pd.Series | None:
    """The run's default inner folds of a task whose rows are not exchangeable, as a fold number per row.

    The folds are the ones a model config gets from :class:`~tabarena.pipeline.DefaultValidation` with the same
    seed: groups apart, blocks in time, entities apart. A row the folds leave out (no time, a class too rare to
    validate) gets a fold in turn, as a system's folds put every row in one.

    Returns:
        The fold per row of ``train``, or ``None`` for a task without groups, time and entities.
    """
    if train.groups is None and train.time is None and train.entities is None:
        return None
    from tabarena.pipeline import DefaultValidation

    splits = DefaultValidation()(train, seed=seed)
    fold = np.asarray(splits.fold_of()[0]).copy()
    missing = fold < 0
    fold[missing] = np.arange(int(missing.sum())) % splits.n_folds
    return pd.Series(fold, index=train.X.index, name="fold")


def _aligned(out: Any, index: pd.Index) -> Any:
    """``out`` in the row order of ``index``; a pandas object with another index is put into that order."""
    if len(out) != len(index):
        raise ValueError(f"The system predicted {len(out):,} rows for {len(index):,} test rows.")
    if isinstance(out, (pd.Series, pd.DataFrame)) and not out.index.equals(index):
        if not out.index.is_unique or set(out.index) != set(index):
            raise ValueError("The index of the system's predictions is not the index of the test rows.")
        out = out.loc[index]
    return out


def _in_class_order(proba: Any, classes: tuple) -> np.ndarray:
    """Class probabilities with one column per task class, in the task's order.

    Raises:
        ValueError: The columns are not classes of the task.
    """
    if not isinstance(proba, pd.DataFrame):
        values = np.asarray(proba, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != len(classes):
            raise ValueError(f"The system predicted an array of shape {values.shape} for {len(classes)} classes.")
        return values
    columns = list(proba.columns)
    if not set(columns) <= set(classes):
        by_text = {str(cls): cls for cls in classes}
        if len(by_text) != len(classes) or not {str(c) for c in columns} <= set(by_text):
            raise ValueError(f"The system's probability columns {columns} are not classes of the task {list(classes)}.")
        proba = proba.set_axis([by_text[str(c)] for c in columns], axis=1)
    return proba.reindex(columns=list(classes), fill_value=0.0).to_numpy(dtype=np.float32)


class _FittedSystem:
    """A fitted registered system. It reports no validation: the old interface has none."""

    validation = None

    def __init__(self, system: Any, info: TaskInfo, fit_report: FitReport) -> None:
        self.system, self.info, self.fit_report = system, info, fit_report
        # Files and served state of the system are released when the run lets go of the fitted object.
        self._cleanup = weakref.finalize(self, system.cleanup)

    def prepare_predict(self) -> None:
        self.system.pre_predict()

    def predict(self, test: TestData) -> Predictions:
        from data_foundry.task import Predictions

        X = _frame(test.X, test.roles, self.info)
        if self.info.problem_type == "regression":
            values = np.asarray(_aligned(self.system._predict(X), X.index), dtype=np.float32)
            return Predictions(values, kind="value", index=test.X.index)
        proba = _in_class_order(_aligned(self.system._predict_proba(X), X.index), self.info.classes)
        return Predictions(proba, kind="proba", index=test.X.index)

    def metadata(self) -> dict:
        reported = getattr(self.system, "get_metadata", None)
        return dict(reported() or {}) if callable(reported) else {}

    def report(self) -> FitReport:
        return self.fit_report


class RegisteredSystem(SystemMethod):
    """A registered system behind the v0.2 interface; :func:`system_method` makes the subclass of one system."""

    system_cls: ClassVar[type]
    """The ``ExternalSystemModel`` subclass that fits and predicts."""

    def warmup(self, problem_type: str | None = None) -> None:
        for module in getattr(self.system_cls, "warmup_modules", ()):
            importlib.import_module(module)

    @classmethod
    def declares_warmup(cls) -> bool:
        """Whether the registered system names ``warmup_modules``; its environment work is its own otherwise."""
        return bool(cls.settings.warmup_modules)

    def fit(self, train: TrainData, *, ctx: FitContext) -> _FittedSystem:
        info = train.info
        scorer = fit_scorer(info)
        left = ctx.budget_s
        system = self.system_cls(
            problem_type=info.problem_type,
            eval_metric=scorer,
            validation_metadata=handed_roles(info),
            fit_kwargs={
                "num_cpus": ctx.cpus,
                "num_gpus": ctx.gpus,
                "memory_limit": ctx.memory_gb,
                "time_limit": None if math.isinf(left) else left,
            },
            **self.hyperparameters,
        )
        system.task_scorer = held_scorer(train.scorer, train)
        system.task_info, system.fit_roles = info, train.roles
        uses_folds = getattr(self.system_cls, "uses_run_folds", False)
        system.fold_of = handed_folds(train, seed=int(ctx.seeds.data)) if uses_folds else None
        try:
            system._fit_system(
                _frame(train.X, train.roles, info),
                train.y.copy(),
                target_name=system.validation_metadata.get_target_name(),
                problem_type=info.problem_type,
                eval_metric=scorer,
                validation_metadata=system.validation_metadata,
                num_cpus=system.num_cpus,
                num_gpus=system.num_gpus,
                memory_limit=system.memory_limit,
                time_limit=system.time_limit,
                random_state=int(ctx.seeds.model),
            )
        finally:
            system.task_scorer = system.fold_of = system.fit_roles = None  # the fitted system keeps no rows
        report = FitReport(
            model_type=self.settings.name or self.system_cls.__name__,
            hyperparameters=dict(self.hyperparameters),
            fit_metric_used=getattr(system, "fit_metric_used", None) or scorer.name,
        )
        return _FittedSystem(system, info, report)


def system_method(
    system_cls: type, *, name: str | None = None, settings: MethodSettings | None = None, remote: bool = False
) -> type[RegisteredSystem]:
    """The registered system ``system_cls`` as a :class:`~tabarena.method.SystemMethod` subclass.

    Args:
        system_cls: An ``ExternalSystemModel`` subclass.
        name: The method's name in records; the class name when not given.
        settings: The settings of the method. The default is the system pipeline, no seed parameter, no scorer
            of TabArena's inside the fit, and the Hub weights the class states as ``hub_weights``.
        remote: Whether the system calls a service on another machine; read for the default settings only.
    """
    name = name or system_cls.__name__
    if settings is None:
        settings = MethodSettings(
            name=name,
            pipeline=SYSTEM_PIPELINE,
            state_growth=getattr(system_cls, "state_growth", "none"),
            problem_types=getattr(system_cls, "_supported_problem_types", None),
            seed_param=None,
            fit_metric=None,
            warmup_modules=tuple(getattr(system_cls, "warmup_modules", ())),
            remote=remote,
            weights=declared_weights(system_cls),
        )
    members = {"system_cls": system_cls, "settings": settings, "__doc__": f"{name}, a registered system."}
    return type(f"{system_cls.__name__}Method", (RegisteredSystem,), members)


def entry_from_system_registry(name: str) -> MethodEntry | None:
    """The registered system whose config generator is named ``name``, with its configs; ``None`` when none is.

    A system whose registry entry has the tag ``closed-source-api`` states ``remote`` in its settings.
    """
    from tabarena.systems._registry import get_system_registry

    for info in get_system_registry().values():
        generator = info.config_generator
        if generator.name == name:
            configs = tuple(dict(config) for config in generator.manual_configs) or ({},)
            remote = "closed-source-api" in info.method_metadata.tags
            cls = system_method(info.system_cls, name=name, remote=remote)
            return MethodEntry(name=name, cls=cls, configs=configs)
    return None
