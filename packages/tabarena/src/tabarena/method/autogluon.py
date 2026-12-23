"""A model class of AutoGluon as a method of a run.

The adapter turns the pipeline's elements into AutoGluon arguments: the inner folds become explicit
``custom_splits`` (one repeat per fit call, so a bag that runs out of time keeps the repeats it finished), a
holdout becomes ``tuning_data``, no validation becomes ``validation_mode="none"``, the final model a
``refit_full``. Seeds go in as ``model_random_seed`` and ``ag.refit_hyperparameters``, never as a hyperparameter
of the config. A config's own ``ag.refit_hyperparameters`` reach the model that is fitted on all rows: the refit,
or the one fit without validation. The task metric reaches a fit as a scorer that finds its rows by position.

Labels are handed to AutoGluon as codes in the order of the task's classes, so the columns of every
probability array map back to that order whatever classes a fit happened to see.

A pipeline with the ``GroupKey`` step hands the group of each row as a column. It reaches AutoGluon as a feature
of the special type ``S_GROUP_KEY``, which only a model class that reads group keys (``uses_group_key``) keeps.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import os
import pickle
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from autogluon.core.metrics import _PredictScorer, _ProbaScorer
from autogluon.core.utils.exceptions import TimeLimitExceeded
from autogluon.tabular import TabularPredictor
from data_foundry.task import Predictions

from tabarena.method.report import FitReport, Validation
from tabarena.method.settings import MethodSettings, settings_of
from tabarena.metrics.task_scorer import fast_scorer
from tabarena.pipeline.autogluon import KeepRowsLearner, as_generator
from tabarena.pipeline.element import from_ref, ref_of
from tabarena.pipeline.elements.features import GROUP_KEY
from tabarena.pipeline.elements.validation import check_inner_splits
from tabarena.pipeline.post import ValueBounds

if TYPE_CHECKING:
    from collections.abc import Callable

    from data_foundry.task import Scorer, TaskInfo, TestData, TrainData

    from tabarena.method.context import FitContext
    from tabarena.pipeline.elements.validation import InnerSplits

LABEL, WEIGHT = "__label__", "__weight__"
RUN_KEY = "tabarena_run"
"""The ``ag_args_fit`` entry that carries the weighting element into each fold's fit."""
AG_MEMORY_LIMIT = "AG_MEMORY_LIMIT_IN_GB"
"""The memory AutoGluon counts as its own, in GB, when the variable is set."""
QUIET = dict(  # everything AutoGluon would add around one model, switched off
    feature_generator=None,
    fit_weighted_ensemble=False,
    calibrate=False,
    calibrate_decision_threshold=False,
    dynamic_stacking=False,
    num_stack_levels=0,
    auto_stack=False,
    raise_on_model_failure=True,
    raise_on_no_models_fitted=False,
)


# ----------------------------------------------------------------------------------------------- the task scorer
def _unused(*_args: Any, **_kwargs: Any) -> float:
    raise NotImplementedError("The task scorer overrides __call__.")


class _TaskScorer:
    """The task metric as an AutoGluon scorer: it finds the rows of a call by their position in the frame.

    The rows come from the index of ``y_true`` when AutoGluon passes a Series (a child's validation score, the
    out-of-fold score), and otherwise from the rows the scorer is bound to for the length of a fit (calls from
    inside a training loop). With neither it raises. Either way the labels of the call are held against the
    labels of those rows, so a caller that reorders, subsets or transforms its validation rows raises instead of
    being scored on other rows. The labels and scoring columns stay in a file on local disk; the scorer holds
    the path, so no pickled model carries rows. The metric is computed with TabArena's kernels where they compute
    it (:func:`~tabarena.metrics.task_scorer.fast_scorer`): a model that stops early calls it every round.
    """

    def __init__(
        self,
        name: str,
        table: str,
        *,
        classes: list | None,
        present: list[int] | None,
        kind: str,
        bounds: ValueBounds | None = None,
    ):
        super().__init__(name=name, score_func=_unused, optimum=0, sign=-1)
        self.table, self.classes, self.present, self.kind, self.bounds = table, classes, present, kind, bounds
        self._rows: np.ndarray | None = None
        self._index: pd.Index | None = None
        self._bound: Any = None
        self._table: Any = None

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_rows": None, "_index": None, "_bound": None, "_table": None}

    def bind(self, rows: np.ndarray) -> None:
        """Bind the scorer to the validation rows of the fit that starts."""
        self._rows, self._index, self._bound = np.asarray(rows), pd.Index(rows), None

    def unbind(self) -> None:
        """Forget the bound rows."""
        self._rows, self._index, self._bound = None, None, None

    def _scorer(self) -> Scorer:
        if self._table is None:
            with Path(self.table).open("rb") as file:
                self._table = fast_scorer(pickle.load(file))
        return self._table

    def _on(self, rows: np.ndarray, y_true: Any) -> Scorer:
        """The scorer of ``rows``, after holding the labels of the call against the labels of those rows."""
        scorer = self._scorer().on(rows)
        truth = scorer.rows[scorer.info.target].to_numpy()
        given = y_true.to_numpy() if hasattr(y_true, "to_numpy") else np.asarray(y_true)
        if self.kind == "value":
            same = np.allclose(given.astype(float), truth.astype(float), rtol=1e-5, atol=1e-8, equal_nan=True)
        else:
            codes = pd.Categorical(truth, categories=self.classes).codes
            same = np.array_equal(np.asarray(self.present)[given.astype(np.int64)], codes)
        if not same:
            raise ValueError(
                f"{self.name}: the labels of a call are not those of the {len(rows):,} validation rows it is scored "
                "on. A model that reorders, subsets or transforms its validation rows cannot use the task scorer "
                "inside its fit; give it a metric of its library (fit_metric)."
            )
        return scorer

    def to_task(self, y_pred: Any) -> np.ndarray:
        """AutoGluon's internal output as the task's: classes in the task's order, labels as the task has them."""
        values = y_pred.to_numpy() if hasattr(y_pred, "to_numpy") else np.asarray(y_pred)
        if self.kind == "value":
            return values
        if self.kind == "label":
            return np.asarray(self.classes)[np.asarray(self.present)[values.astype(np.int64)]]
        if values.ndim == 1:
            values = np.column_stack([1.0 - values, values])
        out = np.zeros((len(values), len(self.classes)), dtype=values.dtype)
        out[:, self.present] = values
        return out

    def __call__(self, y_true: Any, y_pred: Any, sample_weight: Any = None, **kwargs: Any) -> float:
        """The task score of ``y_pred`` on the rows of the call, higher is better: the negated error."""
        if isinstance(y_true, pd.Series):
            rows = y_true.index.to_numpy()
            index, scorer = pd.Index(rows), self._on(rows, y_true)
        elif self._rows is not None and len(y_true) == len(self._rows):
            index = self._index  # one index object for every round, so the scorer compares the rows once
            if self._bound is None:  # a training loop calls with the same labels every round: checked once
                self._bound = self._on(self._rows, y_true)
            scorer = self._bound
        else:
            bound = "no rows" if self._rows is None else f"{len(self._rows):,} rows"
            raise ValueError(
                f"{self.name}: called with {len(y_true):,} labels that carry no row positions while bound to {bound}."
            )
        pred = Predictions(self.to_task(y_pred), kind=self.kind, index=index)
        if self.bounds is not None:  # as the run holds the stored predictions: one wild value is no overflow
            pred = self.bounds.hold(pred)[0]
        return -float(scorer(pred))


class TaskProbaScorer(_TaskScorer, _ProbaScorer):
    """The task scorer for a metric that takes probabilities."""


class TaskPredictScorer(_TaskScorer, _PredictScorer):
    """The task scorer for a metric that takes labels or values."""


def autogluon_scorer(
    scorer: Scorer,
    info: TaskInfo,
    *,
    present: list[int] | None,
    folder: Path,
    bounds: ValueBounds | None = None,
) -> _TaskScorer:
    """The task scorer of a train side as an AutoGluon metric.

    Args:
        scorer: The scorer bound to the sampled train rows.
        info: The task's info.
        present: The class codes among the rows AutoGluon is given, ascending; ``None`` for regression.
        folder: A folder on local disk for the scorer's rows.
        bounds: The range value predictions are held to before they are scored; ``None`` for a task without one.
    """
    table = Path(folder) / f"scorer-{uuid.uuid4().hex}.pkl"
    with table.open("wb") as file:
        pickle.dump(scorer, file)
    kind = "value" if info.problem_type == "regression" else info.metric.prediction
    cls = TaskProbaScorer if kind == "proba" else TaskPredictScorer
    classes = None if info.classes is None else list(info.classes)
    # LightGBM and XGBoost switch to a built-in metric by name, so the name is none of theirs
    return cls(f"task_{info.metric.name}", str(table), classes=classes, present=present, kind=kind, bounds=bounds)


# -------------------------------------------------------------------------------- the model class of a run
@dataclass(frozen=True)
class _FoldRows:
    """The fit side of one fold, as the weighting element takes it."""

    X: pd.DataFrame
    y: pd.Series
    sample_weight: pd.Series | None


class _RunMixin:
    """What a run adds to a model class: the scorer's rows and the weighting, around each fit."""

    _tabarena_base: type

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val: Any = None, y_val: Any = None, **kwargs: Any):
        run = (getattr(self, "params_aux", None) or {}).get(RUN_KEY) or {}
        self.predict_limit_s = run.get("predict_s")
        weight = kwargs.get("sample_weight")
        if weight is not None and run.get("weighting") is not None:
            rows = _FoldRows(X, y, pd.Series(np.asarray(weight, dtype=float), index=X.index))
            digest = hashlib.sha256(np.asarray(X.index, dtype="<i8").tobytes()).digest()
            seed = np.random.SeedSequence([int(run["seed"]), int.from_bytes(digest[:4], "little")])
            settings = SimpleNamespace(uses_sample_weight=bool(run["uses_sample_weight"]))
            out = from_ref(run["weighting"])(rows, settings, seed=int(seed.generate_state(1)[0]))
            X, y = out.X, out.y
            kwargs["sample_weight"] = None if out.sample_weight is None else out.sample_weight.to_numpy()
            if out.sample_weight is None:
                kwargs.pop("sample_weight_val", None)
        scorers = [m for m in {id(m): m for m in _metrics(self)}.values() if isinstance(m, _TaskScorer)]
        if X_val is not None:
            for scorer in scorers:
                scorer.bind(X_val.index.to_numpy())
        try:
            return super()._fit(X=X, y=y, X_val=X_val, y_val=y_val, **kwargs)
        finally:
            for scorer in scorers:
                scorer.unbind()


def predict_limit_s(model: Any) -> float | None:
    """The time limit of the prediction of the test rows of the run a model is fitted in; ``None`` outside a run
    or without a limit. A model reads it inside its ``_fit`` to size what its prediction will cost, as the
    attribute ``predict_limit_s`` when its module may not import the run (the legacy runner loads model modules).
    """
    return getattr(model, "predict_limit_s", None)


def _metrics(model: Any) -> list[Any]:
    return [getattr(model, name, None) for name in ("eval_metric", "stopping_metric")]


_RUN_CLASSES: dict[type, type] = {}
_PREFIX = "Run_"


def state_memory_limit() -> None:
    """Tell AutoGluon the memory of the item where it is less than the host's, before Ray starts.

    AutoGluon reads the free memory of the host unless ``AG_MEMORY_LIMIT_IN_GB`` is set. The fit sets it from its
    ``memory_limit`` argument, but the fold workers of Ray take their environment when Ray starts, which the
    warm-up does before the fit, so the variable is set here for them. A process runs one item, so it stays.
    """
    from tabarena.run.machine import Machine, memory_is_limited  # the run package imports this module

    memory_gb = Machine.detect().method_memory_gb
    if memory_is_limited(memory_gb):
        os.environ[AG_MEMORY_LIMIT] = str(memory_gb)


def run_class(model_cls: type) -> type:
    """The model class a run fits: ``model_cls`` with the scorer binding and the weighting around ``_fit``.

    The class is created once per model class and found again by name in any process (a Ray worker, a
    process that loads a saved model): its name encodes the module and name of ``model_cls``.
    """
    if issubclass(model_cls, _RunMixin):
        return model_cls
    if model_cls not in _RUN_CLASSES:
        name = _PREFIX + f"{model_cls.__module__}:{model_cls.__qualname__}".encode().hex()
        cls = type(model_cls.__name__, (_RunMixin, model_cls), {"__module__": __name__, "_tabarena_base": model_cls})
        cls.__qualname__ = name
        _RUN_CLASSES[model_cls] = cls
        globals()[name] = cls
    return _RUN_CLASSES[model_cls]


def __getattr__(name: str) -> Any:
    """Resolve the name of a run class, so pickle finds it in a process that never built it."""
    if name.startswith(_PREFIX):
        try:
            module, _, qualname = bytes.fromhex(name[len(_PREFIX) :]).decode().partition(":")
        except ValueError:
            raise AttributeError(name) from None
        obj: Any = importlib.import_module(module)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        return run_class(obj)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def reads_group_key(model_cls: type) -> bool:
    """Whether a model class reads the group of a row, and the installed AutoGluon hands it to such a class alone."""
    from autogluon.core.models import AbstractModel

    return hasattr(AbstractModel, "uses_group_key") and bool(getattr(model_cls, "uses_group_key", False))


def group_key_metadata(features: pd.DataFrame) -> Any:
    """The feature metadata AutoGluon infers for ``features``, with :data:`GROUP_KEY` named as the group key."""
    from autogluon.common.features.feature_metadata import FeatureMetadata
    from autogluon.common.features.types import S_GROUP_KEY

    return FeatureMetadata.from_df(features).add_special_types({GROUP_KEY: [S_GROUP_KEY]})


def takes_stop_rows() -> bool:
    """Whether the installed AutoGluon lets a split of ``custom_splits`` name the rows its child stops early on."""
    from autogluon.core.models.ensemble import fold_fitting_strategy

    return hasattr(fold_fitting_strategy, "fold_sides")


# ---------------------------------------------------------------------------------------------- the method
class AutoGluonMethod:
    """One config of an AutoGluon model class, fitted with the elements of its pipeline.

    Args:
        model_cls: The model class.
        hyperparameters: The config, without ``pipe.`` keys.
        settings: The resolved settings; from the class and the config when ``None``.
    """

    def __init__(self, model_cls: type, hyperparameters: dict | None = None, *, settings: MethodSettings | None = None):
        self.model_cls = model_cls
        self.hyperparameters = dict(hyperparameters or {})
        self.settings = settings if settings is not None else settings_of(model_cls, self.hyperparameters)
        seed_param = self.settings.seed_param
        if seed_param is not None and seed_param in self.hyperparameters:
            raise ValueError(
                f"The config names the seed parameter {seed_param!r}. A run passes the seed itself: a seed in a "
                "config would give every fold model the same seed."
            )

    def warmup(self, problem_type: str | None = None) -> None:
        """Import what fit and predict need, start Ray for parallel folds and run the warm-up the class declares.

        It sees no data. AutoGluon starts Ray inside the fit when it is not running, so a bag whose folds run in
        parallel gets it started here, with the resources the fit passes.

        With a ``problem_type`` the class is also fitted once on made-up rows of that kind, as the registry's
        warm-up does on the legacy arenas (:func:`tabarena.models.warmup.warmup_dummy_fit`). That pays the costs
        of a first fit that imports do not cover, and for a class with shared weights it loads the checkpoint of
        the config, so fit times compare with the legacy arenas. The fit runs under the registry's guard of the
        random state, which leaves the random state of the timed fit as it was, and it runs once per process for
        a class, problem type and config. A class opts out with ``warmup_dummy_fit = False``. Without a
        ``problem_type`` (``prepare``, which warms for a whole batch) there is no dummy fit.
        """
        for module in self.settings.warmup_modules:
            with contextlib.suppress(ImportError):
                importlib.import_module(module)
        state_memory_limit()
        resources = self._ray_resources()
        if resources is not None:
            from tabarena.utils.ray_utils import ensure_ray_initialized

            with contextlib.suppress(Exception):  # AutoGluon starts Ray inside the fit when this fails
                ensure_ray_initialized(num_cpus=resources[0], num_gpus=resources[1] or None)
        from tabarena.models.warmup import warmup_model_cls
        from tabarena.run.machine import Machine

        # What the class declares by TabArena's convention: its ``warmup`` classmethod, torch with the CUDA context
        # for a torch model, and its ``warmup_modules``. A class that fits on CPUs gets no CUDA context. The dummy
        # fit takes the config, so it loads the checkpoint the config names, with the method's cheap settings on top.
        warmup_model_cls(
            self.model_cls,
            problem_type=problem_type,
            num_cpus=Machine.detect().cpus,
            num_gpus=None if self.settings.gpus else 0,
            hyperparameters={**self.hyperparameters, **(self.settings.cheap_hyperparameters or {})},
            dummy_fit=problem_type is not None,
        )

    def _ray_resources(self) -> tuple[int, int] | None:
        """The CPUs and GPUs Ray is started with when a fit of this method runs its fold models as Ray tasks.

        That is a fit with parallel folds and several of them, on CPUs or on a GPU: AutoGluon runs the folds of a
        GPU bag as Ray tasks too. ``None`` for every other fit.
        """
        from tabarena.run.machine import Machine

        settings, machine = self.settings, Machine.detect()
        one_fit = type(settings.pipeline.validation).__name__ in ("NoValidation", "Holdout")
        if not settings.parallel_folds or one_fit:
            return None
        return machine.cpus, min(settings.gpus, machine.gpus)

    # ------------------------------------------------------------------------------------------------ fit
    def fit(self, train: TrainData, *, ctx: FitContext) -> AutoGluonFitted:
        """Fit the config on the sampled train rows with the pipeline's splitter, final model and weighting."""
        work, splits, refit = self._plan(train, ctx)
        if splits is None:
            return work.single()
        if len(splits.folds) == 1:
            return work.holdout(splits, train, refit)
        return work.bag(splits, train, refit)

    def arguments(self, train: TrainData, *, ctx: FitContext) -> AutoGluonArguments:
        """The first AutoGluon call of :meth:`fit` as arguments, without fitting anything.

        A fit with several repeats makes one such call per repeat, each with the folds and the seed of its
        repeat; ``repeats`` says how many.
        """
        work, splits, refit = self._plan(train, ctx)
        if splits is None:
            fit, repeats = work.single_args(), 0
        elif len(splits.folds) == 1:
            fit, repeats = work.holdout_args(splits, refit), 1
        else:
            fit, repeats = work.bag_args(0, splits, refit), splits.repeats
        tag = "all" if splits is None else "holdout" if len(splits.folds) == 1 else "repeat0"
        return AutoGluonArguments(
            init=work.init_args(tag),
            fit={**fit, **work.fit_args()},
            repeats=repeats,
            classes=None if work.info.classes is None else tuple(work.info.classes),
        )

    def _plan(self, train: TrainData, ctx: FitContext) -> tuple[_Work, InnerSplits | None, bool]:
        """The inner splits, whether a refit predicts test, and the AutoGluon calls of the rows that are fitted."""
        settings, pipe = self.settings, self.settings.pipeline
        splits = pipe.validation(train, seed=ctx.seeds.data)
        check_inner_splits(splits, train)  # before the fit: a split that breaks a rule costs no fit time
        refit = splits is not None and bool(pipe.final.refit(splits, settings.refit_folds))
        if refit and not settings.can_refit_full:
            raise ValueError(
                f"{self.model_cls.__name__} cannot be fitted again on all rows (can_refit_full), which the final "
                f"model {type(pipe.final).__name__} asks for on {splits.kind} validation."
            )
        if splits is not None and any(fold.stop is not None for fold in splits.folds):
            if len(splits.folds) == 1:
                raise NotImplementedError("One held-out fold has no early-stopping rows of its own: use folds.")
            if not takes_stop_rows():
                raise NotImplementedError(
                    "A fold with its own early-stopping rows needs an AutoGluon whose custom_splits take a third "
                    "array per split; the installed one does not."
                )
        self._check_limits(train, splits, refit)
        if GROUP_KEY in train.X.columns and not reads_group_key(self.model_cls):
            raise ValueError(
                f"The pipeline hands the group of each row (the GroupKey step), which {self.model_cls.__name__} does "
                "not read: a model class states `uses_group_key = True` and takes the column from its features, on "
                "an AutoGluon that keeps a group key from every other model. Without that the fit would be the "
                "method's own, at the cost of a second run."
            )

        kept = train.without(None if splits is None else splits.dropped)
        frame, present = _frame(kept)
        work = _Work(self, kept, frame, present, ctx, bounds=ValueBounds.of(train))
        work.report.size_rules_fired = [] if splits is None else list(splits.rules)
        return work, splits, refit

    def _check_limits(self, train: TrainData, splits: InnerSplits | None, refit: bool) -> None:
        rows = len(train) if splits is None or refit else max(len(fold.fit) for fold in splits.folds)
        classes = None if train.info.classes is None else len(train.info.classes)
        over = self.settings.over_limits(rows=rows, features=train.X.shape[1], classes=classes)
        if over:
            raise ValueError(f"{self.model_cls.__name__} is over its declared limits: {'; '.join(over)}.")


@dataclasses.dataclass(frozen=True)
class AutoGluonArguments:
    """One config as arguments of AutoGluon: ``TabularPredictor(**init).fit(**fit)``."""

    init: dict
    """Label column, problem type, the task metric, the learner that keeps every row."""
    fit: dict
    """The train frame, the hyperparameters under the model class, the explicit folds and the seed."""
    repeats: int
    """How many such calls a benchmark fit makes: one per repeat of the inner folds; 0 for a fit without folds."""
    classes: tuple | None
    """Classification: the classes behind the label codes 0, 1, ... of the frame."""
    prepare: Callable[..., pd.DataFrame] | None = None
    """New rows as the frame AutoGluon was fitted on: the feature steps that ran before it. Set by the estimator."""


def _frame(kept: TrainData) -> tuple[pd.DataFrame, list[int] | None]:
    """The frame AutoGluon is given, and the class codes present in it."""
    info = kept.info
    clash = {LABEL, WEIGHT} & set(kept.X.columns)
    if clash:
        raise ValueError(f"The feature names {sorted(clash)} are reserved.")
    frame, present = kept.X.copy(), None
    if info.problem_type == "regression":
        frame[LABEL] = kept.y.to_numpy()
    else:
        codes = pd.Categorical(kept.y.to_numpy(), categories=list(info.classes)).codes.astype(np.int64)
        if (codes < 0).any():
            raise ValueError("A label is none of the task's classes.")
        frame[LABEL] = codes
        present = np.unique(codes).tolist()
    if kept.sample_weight is not None:
        frame[WEIGHT] = kept.sample_weight.to_numpy()
    return frame, present


class _Work:
    """The AutoGluon calls of one fit."""

    def __init__(
        self,
        method: AutoGluonMethod,
        kept: TrainData,
        frame: pd.DataFrame,
        present: list[int] | None,
        ctx: FitContext,
        *,
        bounds: ValueBounds | None = None,
    ):
        self.method, self.kept, self.frame, self.present, self.ctx = method, kept, frame, present, ctx
        self.bounds = bounds
        self.settings, self.info = method.settings, kept.info
        self.cls = run_class(method.model_cls)
        self.folder = Path(ctx.scratch_dir)
        self.kept_scorer = fast_scorer(kept.scorer)
        self.scorer = self._scorer()
        self.report = FitReport(
            model_type=method.model_cls.__name__,
            ag_key=getattr(method.model_cls, "ag_key", None),
            hyperparameters=dict(method.hyperparameters),
            parallel_folds=bool(self.settings.parallel_folds),
            fit_metric_used=self.settings.fit_metric,
            classes_fitted=None if present is None else len(present),
            n_features_model=kept.X.shape[1],
            method_package=_package_version(method.model_cls),
        )

    def __getstate__(self) -> dict:
        """A pickled fit keeps what prediction reads (``info``, ``present``, ``report``): no training rows, no
        scorer and no clock of the run.
        """
        return {**self.__dict__, "kept": None, "frame": None, "ctx": None, "kept_scorer": None, "scorer": None}

    def _scorer(self) -> Any:
        fit_metric = self.settings.fit_metric
        if fit_metric == "task":
            return autogluon_scorer(
                self.kept_scorer, self.info, present=self.present, folder=self.folder, bounds=self.bounds
            )
        return fit_metric

    @property
    def final_seed(self) -> int:
        """The seed of the one fit on all sampled rows: its own when the children vary theirs, else the model seed."""
        return self.ctx.seeds.final(vary=bool(self.settings.seed_per_child))

    def _hyperparameters(self, *, seed: int | None = None, refit: bool = False, all_rows: bool = False) -> dict:
        """The hyperparameters of one call, under the model class.

        A config's ``ag.refit_hyperparameters`` are those of the model that is fitted on all rows and predicts
        test: they travel to a refit next to its seed, and a fit without validation (``all_rows``), which is
        such a model itself, takes them as its own.
        """
        settings, pipe = self.settings, self.settings.pipeline
        hp = dict(self.method.hyperparameters)
        final_hp = dict(hp.pop("ag.refit_hyperparameters", None) or {})
        if all_rows:
            hp.update(final_hp)
        elif refit or final_hp:
            hp["ag.refit_hyperparameters"] = final_hp
        hp[f"ag.{RUN_KEY}"] = {
            "weighting": dataclasses.asdict(ref_of(pipe.weighting)),
            "uses_sample_weight": bool(settings.uses_sample_weight),
            "seed": self.ctx.seeds.data,
            "predict_s": self.ctx.predict_s,
        }
        # the limits are checked against the largest single fit before any call; a bag would check the whole train side
        hp.update({f"ag.{name}": None for name in ("max_rows", "max_features", "max_classes")})
        # a GPU estimate places the folds but never skips a fit: a real out-of-memory error goes to the fallback steps
        hp["ag.max_gpu_memory_usage_ratio"] = None
        steps = pipe.features.fold_steps()
        if steps:
            generators = [pair for step in steps for pair in as_generator(step, self.info)]
            hp["ag.model_specific_feature_generator_kwargs"] = {"feature_generators": generators}
        if settings.seed_param is not None:
            if seed is not None:
                hp[settings.seed_param] = seed
            if refit:
                hp["ag.refit_hyperparameters"] = {**final_hp, settings.seed_param: self.final_seed}
        return {self.cls: hp}

    def init_args(self, tag: str) -> dict:
        """The arguments of the predictor of one call."""
        return dict(
            label=LABEL,
            problem_type=self.info.problem_type,
            eval_metric=self.scorer,
            path=str(self.folder / f"ag-{tag}"),
            verbosity=0,
            learner_type=KeepRowsLearner,
            sample_weight=WEIGHT if WEIGHT in self.frame.columns else None,
            weight_evaluation=False,
        )

    def fit_args(self) -> dict:
        """The arguments every call shares: no stacking and no ensemble around the model, resources, the time left."""
        left, settings = self.ctx.budget_s, self.settings
        args = dict(QUIET, num_cpus=self.ctx.cpus, num_gpus=min(settings.gpus, self.ctx.gpus))
        if np.isfinite(left):
            args["time_limit"] = left
        from tabarena.run.machine import memory_is_limited  # the run package imports this module

        if memory_is_limited(self.ctx.memory_gb):
            # AutoGluon reads the free memory of the host, which is not the item's inside a SLURM job or a container.
            # The warm-up states the same limit for the fold workers (state_memory_limit).
            args["memory_limit"] = self.ctx.memory_gb
        return args

    def _group_key(self, train_data: pd.DataFrame) -> dict:
        """The feature metadata of a call whose rows carry their group: it names the column as the group key."""
        if GROUP_KEY not in train_data.columns:
            return {}
        return {"feature_metadata": group_key_metadata(train_data.drop(columns=[LABEL, WEIGHT], errors="ignore"))}

    def single_args(self) -> dict:
        """One fit on all rows, without validation."""
        hp = self._hyperparameters(seed=self.final_seed, all_rows=True)
        return dict(
            train_data=self.frame,
            hyperparameters=hp,
            num_bag_folds=0,
            validation_mode="none",
            **self._group_key(self.frame),
        )

    def holdout_args(self, splits: InnerSplits, refit: bool) -> dict:
        """One fit with the validation rows of the one fold held out."""
        fit_rows, val_rows = splits.pairs()[0]
        return dict(
            train_data=self.frame.iloc[fit_rows],
            tuning_data=self.frame.iloc[val_rows],
            hyperparameters=self._hyperparameters(seed=self.ctx.seeds.model, refit=refit),
            num_bag_folds=0,
            **self._group_key(self.frame),
        )

    def bag_args(self, r: int, splits: InnerSplits, refit: bool) -> dict:
        """The bag of repeat ``r`` on its explicit folds; the refit's hyperparameters travel with the first bag."""
        k, pairs, settings = splits.n_folds, splits.pairs(), self.settings
        vary = bool(settings.seed_per_child)
        ensemble = {
            # A fold with early-stopping rows of its own names them as a third array.
            "custom_splits": [tuple(np.asarray(rows) for rows in fold) for fold in splits.sides()[r * k : (r + 1) * k]],
            "oof_per_fold": True,
            "model_random_seed": self.ctx.seeds.children(len(pairs), vary=vary)[r * k],
            "vary_seed_across_folds": vary,
            # The final model of the pipeline decides the refit and `_refit` runs it. A class that asks AutoGluon
            # for one inside the bag would lose its fold models, and with them the facts of the children.
            "refit_folds": False,
        }
        if not settings.parallel_folds or len(self.frame) < settings.parallel_folds_min_rows:
            ensemble["fold_fitting_strategy"] = "sequential_local"
        return dict(
            train_data=self.frame,
            hyperparameters=self._hyperparameters(refit=refit and r == 0),
            num_bag_folds=k,
            num_bag_sets=1,
            ag_args_ensemble=ensemble,
            **self._group_key(self.frame),
        )

    def _fit(self, tag: str, **args: Any) -> tuple[TabularPredictor, str]:
        """One AutoGluon fit of the model, and the name AutoGluon gave it.

        Raises:
            TimeLimitExceeded: AutoGluon trained no model; with failures raised, that is a fit it had no time for.
        """
        predictor = TabularPredictor(**self.init_args(tag))
        predictor.fit(**args, **self.fit_args())
        names = predictor.model_names()
        if not names:
            raise TimeLimitExceeded(f"AutoGluon trained no model within {self.ctx.budget_s:,.0f} s.")
        if self.present is not None and list(predictor.class_labels) != self.present:
            raise RuntimeError(f"AutoGluon's classes {list(predictor.class_labels)} are not the codes {self.present}.")
        return predictor, names[0]

    def _layer(self, values: Any, rows: np.ndarray) -> Predictions:
        """Validation output of AutoGluon in the label space of the frame, as predictions of ``rows`` of the frame."""
        kind = "value" if self.info.problem_type == "regression" else "proba"
        values = _from_labels(values, self.info)
        return Predictions(values[rows].astype(np.float32), kind=kind, index=self.frame.index[rows])

    # -------------------------------------------------------------------------------------------- the routes
    def single(self) -> AutoGluonFitted:
        """One fit on all rows, without validation."""
        start = time.perf_counter()
        predictor, name = self._fit("all", **self.single_args())
        took = time.perf_counter() - start
        report = self.report
        report.refit, report.refit_s, report.fit_no_val_s = True, took, took
        report.child_seeds = [self.final_seed] if self.settings.seed_param else []
        model = predictor._trainer.load_model(name)
        report.trained = dict(getattr(model, "params_trained", None) or {})
        self.estimated(model)
        return AutoGluonFitted(self, None, [(predictor, name)], final=True)

    def holdout(self, splits: InnerSplits, train: TrainData, refit: bool) -> AutoGluonFitted:
        """One fit with validation rows held out, and a refit on all rows when the final model asks for one."""
        start = time.perf_counter()
        fit_rows, val_rows = splits.pairs()[0]
        predictor, name = self._fit("holdout", **self.holdout_args(splits, refit))
        regression = self.info.problem_type == "regression"
        held = (predictor.predict_multi if regression else predictor.predict_proba_multi)(models=[name])[name]
        if not held.index.equals(self.frame.index[val_rows]):
            raise RuntimeError("AutoGluon's validation predictions are not those of the held-out rows.")
        layer = self._layer(held.reindex(self.frame.index), np.asarray(val_rows))
        fit_s = time.perf_counter() - start
        report = self.report
        report.n_children, report.repeats_done = 1, 1
        report.child_seeds = [self.ctx.seeds.model] if self.settings.seed_param else []
        report.child_fit_rows, report.child_fit_s = [len(fit_rows)], [fit_s]
        report.child_val_errors = [self._error(layer)]
        report.fit_no_val_s = fit_s
        final = self._refit(predictor, name) if refit else name
        validation = self._validation(splits, train, [layer])
        return AutoGluonFitted(self, validation, [(predictor, final)], final=True)

    def bag(self, splits: InnerSplits, train: TrainData, refit: bool) -> AutoGluonFitted:
        """One bag per repeat on explicit folds; a repeat that runs out of time ends the bag with the ones before."""
        k, pairs, settings = splits.n_folds, splits.pairs(), self.settings
        vary = bool(settings.seed_per_child)
        seeds = self.ctx.seeds.children(len(pairs), vary=vary)
        report, fitted, layers = self.report, [], []
        for r in range(splits.repeats):
            if r and self.ctx.budget_s <= 0:
                break
            try:
                predictor, name = self._fit(f"repeat{r}", **self.bag_args(r, splits, refit))
            except TimeLimitExceeded:
                if r == 0:
                    raise
                break
            regression = self.info.problem_type == "regression"
            oof = predictor.predict_oof(model=name) if regression else predictor.predict_proba_oof(model=name)
            validated = np.zeros(len(self.frame), dtype=bool)
            for _, val in pairs[r * k : (r + 1) * k]:
                validated[val] = True
            layers.append(self._layer(oof.reindex(self.frame.index), np.flatnonzero(validated)))
            fitted.append((predictor, name))
            self._child_facts(predictor, name, pairs[r * k : (r + 1) * k])
            report.repeats_done = r + 1
            self.ctx.progress(repeats_done=r + 1, children_done=(r + 1) * k)
        done = len(fitted) * k
        report.n_children, report.child_seeds = done, list(seeds[:done]) if settings.seed_param else []
        report.fit_no_val_s = float(sum(report.child_fit_s))
        validation = self._validation(splits, train, layers)
        if refit:
            predictor, name = fitted[0]
            return AutoGluonFitted(self, validation, [(predictor, self._refit(predictor, name))], final=True)
        return AutoGluonFitted(self, validation, fitted, final=False)

    # ------------------------------------------------------------------------------------------- the parts
    def _refit(self, predictor: TabularPredictor, name: str) -> str:
        start = time.perf_counter()
        full = predictor.refit_full(model=name, set_best_to_refit_full=False)[name]
        report = self.report
        report.refit, report.refit_s = True, time.perf_counter() - start
        report.fit_no_val_s = report.refit_s
        report.refit_uses_folds = _trained_params(predictor._trainer.load_model(name))
        return full

    def _error(self, layer: Predictions) -> float:
        """The task error of validation predictions on their rows; NaN where the metric has no value for them."""
        info = self.info
        pred = layer
        if layer.kind == "proba" and info.metric.prediction == "label":
            from tabarena.pipeline.elements.decision import default_decision

            pred = default_decision(layer, info)
        if self.bounds is not None:
            pred = self.bounds.hold(pred)[0]
        try:
            return float(self.kept_scorer.on(np.asarray(layer.index))(pred))
        except ValueError:
            return float("nan")

    def _child_facts(self, predictor: TabularPredictor, name: str, pairs: list) -> None:
        """Add the children of one repeat to the report: rows, seconds, validation errors."""
        report = self.report
        bag = predictor._trainer.load_model(name)
        kind = "value" if self.info.problem_type == "regression" else "proba"
        per_fold = bag.predict_proba_oof_per_fold()
        for child, (fit_rows, _), (rows, pred) in zip(bag.models, pairs, per_fold, strict=True):
            model = bag.load_child(child)
            self.estimated(model)
            report.child_fit_rows.append(len(fit_rows))
            report.child_fit_s.append(float(model.fit_time or 0.0))
            report.child_val_predict_s.append(float(model.predict_time or 0.0))
            values = pred if kind == "value" else self._proba(np.asarray(pred))
            layer = Predictions(np.asarray(values, dtype=np.float32), kind=kind, index=self.frame.index[rows])
            report.child_val_errors.append(self._error(layer))

    def estimated(self, model: Any) -> None:
        """Keep the most memory a model of this fit estimated its own fit to need.

        AutoGluon keeps the estimate on the model that made it, in bytes. A fold model fitted in a Ray worker made
        none, because its bag estimated for it; it holds one only when its AutoGluon version hands it that estimate.
        """
        from tabarena.run.machine import GB

        report = self.report
        for name, attribute in (
            ("memory_estimate_gb", "_memory_usage_estimate"),
            ("gpu_memory_estimate_gb", "_gpu_memory_usage_estimate"),
        ):
            value = getattr(model, attribute, None)
            if value is not None:
                setattr(report, name, max(getattr(report, name) or 0.0, float(value) / GB))

    def _proba(self, values: np.ndarray) -> np.ndarray:
        """AutoGluon's internal probabilities with one column per class of the task, in the task's order."""
        if values.ndim == 1:
            values = np.column_stack([1.0 - values, values])
        out = np.zeros((len(values), len(self.info.classes)), dtype=np.float32)
        out[:, self.present] = values
        return out

    def _validation(self, splits: InnerSplits, train: TrainData, layers: list[Predictions]) -> Validation:
        """The validation report on the row axis of ``train``: the layers that were fitted, and who validated what."""
        fold_of = splits.fold_of()[: len(layers)]
        n = len(train)
        dropped = np.zeros(n, dtype=bool)
        if splits.dropped is not None:
            dropped[splits.dropped] = True
        done = splits.folds[: len(layers) * splits.n_folds] if len(splits.folds) > 1 else splits.folds
        mask = np.zeros((len(done), n), dtype=bool)
        plain = True
        for i, fold in enumerate(done):
            mask[i, fold.fit] = True
            rest = ~dropped
            rest[fold.validate] = False
            plain = plain and np.array_equal(mask[i], rest)
        return Validation(
            oof=tuple(layers),
            fold_of=fold_of,
            kind=splits.kind,
            fit_mask=None if plain else mask,
            dropped=None if splits.dropped is None or not len(splits.dropped) else np.asarray(splits.dropped),
        )


def _trained_params(model: Any) -> bool:
    """Whether a refit of ``model`` takes parameters its fit found, such as the rounds its fold models stopped at."""
    children = getattr(model, "models", None)
    if children:
        first = children[0] if not isinstance(children[0], str) else model.load_child(children[0])
        return bool(getattr(first, "params_trained", None))
    return bool(getattr(model, "params_trained", None))


def _from_labels(values: Any, info: TaskInfo) -> np.ndarray:
    """Predictor output in the label space of the frame (class codes as columns) as an array in the task's order."""
    if info.problem_type == "regression":
        return np.asarray(values, dtype=np.float64)
    return values.reindex(columns=range(len(info.classes)), fill_value=0.0).to_numpy(dtype=np.float64)


def _package_version(model_cls: type) -> str:
    """The version of the distribution that provides the module of ``model_cls``."""
    import importlib.metadata

    top = model_cls.__module__.split(".")[0]
    for name in (model_cls.__module__.rsplit(".", 1)[0] if top == "autogluon" else top, "autogluon.tabular", top):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            return f"{name}=={importlib.metadata.version(name)}"
    return ""


class AutoGluonFitted:
    """A fitted AutoGluon model: the fold models of one or more repeats, or one model fitted on all rows.

    Args:
        work: The fit that built it.
        validation: The validation report, or ``None`` for a fit without validation.
        models: A predictor and a model name per repeat, or one pair for the final model.
        final: Whether one model predicts test (a refit, a holdout model, a fit without validation).
    """

    def __init__(
        self, work: _Work, validation: Validation | None, models: list[tuple[TabularPredictor, str]], *, final: bool
    ):
        self.validation = validation
        self._work, self._models, self._final = work, models, final
        self._loaded: list[Any] = []

    def __getstate__(self) -> dict:
        """A pickled fitted model names its predictors on disk; :meth:`prepare_predict` loads them again."""
        return {**self.__dict__, "_loaded": []}

    def prepare_predict(self) -> None:
        """Load the models that predict test into memory, and read the memory each estimated for its fit."""
        self._loaded = []
        for predictor, name in self._models:
            model = predictor._trainer.load_model(name)
            if hasattr(model, "persist_child_models"):
                model.persist_child_models(reset_paths=False)
            self._loaded.append(model)
            children = getattr(model, "models", None)
            for one in [model] if children is None else [c for c in children if not isinstance(c, str)]:
                self._work.estimated(one)

    def predict(self, test: TestData) -> Predictions:
        """The model's raw output on the test rows: one model's, or the mean over the fold models of every repeat."""
        work, info = self._work, self._work.info
        if not self._loaded:
            self.prepare_predict()
        kind = "value" if info.problem_type == "regression" else "proba"
        outputs = []
        for (predictor, _), model in zip(self._models, self._loaded, strict=True):
            X = predictor.transform_features(test.X)
            if hasattr(model, "predict_proba_children") and not self._final:
                outputs.extend(model.predict_proba_children(X))
            else:
                outputs.append(model.predict_proba(X))
        arrays = [np.asarray(o, dtype=np.float32) if kind == "value" else work._proba(np.asarray(o)) for o in outputs]
        if len(arrays) > 1:
            work.report.children_test = tuple(Predictions(a, kind=kind, index=test.X.index) for a in arrays)
        total = np.zeros(arrays[0].shape, dtype=np.float64)
        for array in arrays:
            total += array
        return Predictions((total / len(arrays)).astype(np.float32), kind=kind, index=test.X.index)

    def report(self) -> FitReport:
        """What the adapter knows about the fit."""
        return self._work.report

    def metadata(self) -> dict:
        """AutoGluon models report nothing of their own."""
        return {}
