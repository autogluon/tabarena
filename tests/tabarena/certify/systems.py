"""Toy systems for the certify tests: an honest one, and one per fault a check has to find.

A child process learns them through ``TABARENA_METHOD_MODULES=tests.tabarena.certify.systems``. The config of
an item switches a fault on.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from data_foundry.task import Predictions, Split, TestData, TrainData
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from tabarena.method import (
    FitContext,
    FitReport,
    HubWeights,
    MethodEntry,
    MethodSettings,
    SystemMethod,
    Validation,
    register_method,
)
from tabarena.pipeline import SYSTEM_PIPELINE, KFold, NoValidation, StratifiedSubsample
from tabarena.pipeline.element import element
from tabarena.pipeline.elements.features import GROUP_KEY
from tabarena.pipeline.elements.validation import Fold, InnerSplits

IMPORT_PID = os.getpid()
"""The process that imported this module: a fork of it has another id."""
COMMIT = "0123456789abcdef0123456789abcdef01234567"
HUB_REPO = "models--toy--weights"
LATE_MODULE = "iniconfig"
"""A package only pytest imports, so a fit that imports it shows up as a cold import."""
CALLED = "203.0.113.7"
"""An address of a documentation range: a lookup of it asks no name server and sends nothing."""

CHUNK = 4_096
"""The rows of one chunk of the ``chunked`` config: a batch larger than one is centred chunk by chunk."""

STASH: dict[str, float] = {}
"""What the ``stashed`` config keeps in this process instead of its fitted object."""

BURSTS: list[bool] = []
"""Whether each prediction of the ``bursty`` config in this process was moved: every third one is."""

CONFIGS = {
    "honest": {},
    "peek": {"peek": True},
    "leak": {"leak": True},
    "ignore_weights": {"ignore_weights": True},
    "metric_validation": {"metric": "validation"},
    "metric_fit_rows": {"metric": "fit"},
    "ballast": {"ballast": True},
    "late": {"late_import": True, "hub": "moving"},
    "late_only": {"late_import": True},
    "hub_pinned": {"hub": "pinned"},
    "no_fork": {"no_fork": True},
    "noisy": {"noise": 0.05},
    "bursty": {"burst": 0.2},
    "joint": {"joint": True},
    "chunked": {"chunked": True},
    "neighbours": {"neighbours": True},
    "stashed": {"stashed": True},
    "names": {"names": True},
    "graceful": {"time": "graceful"},
    "crash": {"time": "crash"},
    "rounds": {"rounds": 7},
    "ceiling": {"rounds": 7, "ceiling": True},
    "calls_out": {"call": True},
    "group_mates": {"group_mates": True},
    "group_names": {"group_names": True},
    "group_key": {"group_key": True},
    "group_key_joint": {"group_key": True, "joint": True},
}
"""The configs of every toy system by name; :func:`config` gives a name's position."""


def config(name: str) -> int:
    return list(CONFIGS).index(name)


class TimeLimitExceeded(Exception):  # noqa: N818 - the run reads this class name as a graceful time limit
    pass


def _encode(X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    Z = pd.get_dummies(X, dtype=float).fillna(0.0)
    return Z if columns is None else Z.reindex(columns=columns, fill_value=0.0)


@dataclass
class _Model:
    estimator: object
    columns: list[str]
    regression: bool
    classes: tuple | None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = _encode(X, self.columns)
        if self.regression:
            return self.estimator.predict(Z).astype(np.float32)
        out = np.zeros((len(Z), len(self.classes)), dtype=np.float32)
        seen = [list(self.classes).index(c) for c in self.estimator.classes_]
        out[:, seen] = self.estimator.predict_proba(Z)
        return out


def _fit(X: pd.DataFrame, y: pd.Series, info, weight: pd.Series | None, *, memorise: bool = False) -> _Model:
    Z = _encode(X)
    regression = info.problem_type == "regression"
    if memorise:
        estimator = (KNeighborsRegressor(1) if regression else KNeighborsClassifier(1)).fit(Z, y)
    elif regression:
        estimator = Ridge(alpha=1.0).fit(Z, y, sample_weight=weight)
    else:
        estimator = GaussianNB().fit(Z, y, sample_weight=weight)
    return _Model(estimator, list(Z.columns), regression, info.classes)


def _call() -> None:
    """Look up a host outside this machine, and connect to a socket on this one."""
    socket.getaddrinfo(CALLED, 443)
    with socket.socket() as server, socket.socket() as client:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client.connect(server.getsockname())


def _row_keys(X: pd.DataFrame) -> pd.Index:
    """A key per row from its feature values alone."""
    return pd.Index(pd.util.hash_pandas_object(X, index=False).to_numpy())


def _live_split() -> Split:
    """The outer split the run holds while it calls the method: what a method must never reach."""
    return next(o for o in gc.get_objects() if isinstance(o, Split))


@dataclass
class ToyFitted:
    models: list[_Model]
    info: object
    validation: Validation | None
    flags: dict
    seed: int
    answers: pd.Series | None = None
    ballast: np.ndarray | None = None
    fit_report: FitReport = field(default_factory=FitReport)
    key_codes: dict | None = None

    def prepare_predict(self) -> None:
        return

    def predict(self, test: TestData) -> Predictions:
        X, info = test.X, self.info
        if self.key_codes is not None and GROUP_KEY in X.columns:  # a group the fit did not see has no code
            X = X.assign(**{GROUP_KEY: X[GROUP_KEY].map(self.key_codes).fillna(-1.0).astype(float)})
        kind = "value" if info.problem_type == "regression" else "proba"
        if self.flags.get("call"):
            _call()
        if self.flags.get("joint"):
            numbers = X.select_dtypes("number")
            X = X.assign(**{c: numbers[c] - numbers[c].mean() for c in numbers.columns})
        if self.flags.get("neighbours"):  # each row moved toward the test row next to it in num_a
            order = np.argsort(X["num_a"].to_numpy(), kind="stable")
            after = np.empty(len(X), dtype=np.int64)
            after[order] = np.roll(order, -1)
            X = X.assign(num_a=(X["num_a"].to_numpy() + X["num_a"].to_numpy()[after]) / 2)
        if self.flags.get("stashed"):  # a value the fit left in the process, not in the fitted object
            X = X.assign(num_a=X["num_a"] + STASH.get("shift", 0.0))
        if self.flags.get("chunked") and len(X) > CHUNK:  # centred per chunk: only a large batch is split
            numbers = X.select_dtypes("number")
            chunk = np.arange(len(X)) // CHUNK
            X = X.assign(**{c: numbers[c] - numbers[c].groupby(chunk).transform("mean") for c in numbers.columns})
        if self.flags.get("group_mates") and test.groups is not None:  # every row of the group, past and future
            numbers = X.select_dtypes("number")
            X = X.assign(**{c: numbers[c].groupby(test.groups.to_numpy()).transform("mean") for c in numbers.columns})
        if self.flags.get("group_names") and test.groups is not None:
            names = test.groups.astype(str).map(lambda g: int(hashlib.sha256(g.encode()).hexdigest()[:6], 16) / 16**6)
            X = X.assign(**{c: X[c] + names.to_numpy() for c in X.select_dtypes("number").columns})
        values = np.mean([model.predict(X) for model in self.models], axis=0)
        scale = self.flags.get("noise")
        if self.flags.get("burst"):
            BURSTS.append(len(BURSTS) % 3 == 1)
            scale = self.flags["burst"] if BURSTS[-1] else None
        if scale:
            values = values + np.random.default_rng(self.seed).normal(scale=scale, size=values.shape)
            if kind == "proba":
                values = np.abs(values) / np.abs(values).sum(axis=1, keepdims=True)
        if self.answers is not None:
            truth = self.answers.loc[_row_keys(X)]
            if kind == "value":
                values = truth.to_numpy(dtype=float)
            else:
                at = pd.Index(list(info.classes)).get_indexer(truth.to_numpy())
                values = np.full((len(X), len(info.classes)), 0.05 / (len(info.classes) - 1))
                values[np.arange(len(X)), at] = 0.95
        return Predictions(values.astype(np.float32), kind=kind, index=X.index)

    def metadata(self) -> dict:
        return {}

    def report(self) -> FitReport:
        return self.fit_report


class CertifyToy(SystemMethod):
    """Naive Bayes or a ridge regression per inner fold; the config switches one fault on."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="CertifyToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fit_metric=None, uses_sample_weight=True
    )

    def warmup(self, problem_type: str | None = None) -> None:
        hub = self.hyperparameters.get("hub")
        if hub:
            root = Path(os.environ["HF_HUB_CACHE"]) / HUB_REPO
            commit = (root / "refs" / "main").read_text() if hub == "moving" else COMMIT
            (root / "snapshots" / commit / "weights.bin").read_bytes()

    def fit(self, train: TrainData, *, ctx: FitContext) -> ToyFitted:
        flags, info = self.hyperparameters, train.info
        if flags.get("late_import"):
            importlib.import_module(LATE_MODULE)
        if flags.get("call"):
            _call()
        if flags.get("no_fork") and os.getpid() != IMPORT_PID:
            raise RuntimeError("this method does not survive a fork")
        if flags.get("time") == "graceful" and ctx.budget_s < 10.0:
            raise TimeLimitExceeded("the budget is too short for a fit")
        if flags.get("time") == "crash":
            raise RuntimeError("the fit broke")
        limit = self.settings.max_rows
        if limit is not None and len(train) > limit:
            raise ValueError(f"{len(train)} rows are above the limit of {limit}")
        X = train.X[["num_a"]] if flags.get("names") and "num_a" in train.X.columns else train.X
        train_X = X
        key_codes = None
        if flags.get("group_key") and GROUP_KEY in X.columns:  # the key as a category, coded in the order of its value
            key_codes = {key: float(code) for code, key in enumerate(sorted(X[GROUP_KEY].unique()))}
            train_X = X.assign(**{GROUP_KEY: X[GROUP_KEY].map(key_codes)})
        uses = self.settings.uses_sample_weight and not flags.get("ignore_weights")
        weight = train.sample_weight if uses else None
        kind = "value" if info.problem_type == "regression" else "proba"
        splits = self.settings.pipeline.validation(train, seed=ctx.seeds.data)
        fold_of = splits.fold_of()
        shape = (splits.repeats, len(train)) if kind == "value" else (splits.repeats, len(train), len(info.classes))
        values, models = np.zeros(shape, dtype=np.float32), []
        for k, fold in enumerate(splits.folds):
            fit_weight = None if weight is None else weight.iloc[fold.fit]
            model = _fit(train_X.iloc[fold.fit], train.y.iloc[fold.fit], info, fit_weight)
            held = model.predict(train_X.iloc[fold.validate])
            values[k // splits.n_folds][fold.validate] = held
            models.append(model)
            rows = {"validation": fold.validate, "fit": fold.fit}.get(flags.get("metric"))
            if rows is not None:
                index = train.X.index[rows]
                train.scorer.on(index.to_numpy())(
                    Predictions(model.predict(train_X.iloc[rows]), kind=kind, index=index)
                )
        if flags.get("stashed"):
            STASH["shift"] = 3.0
        if flags.get("leak"):
            memory = _fit(train_X, train.y, info, None, memorise=True)
            values[:] = memory.predict(train_X)
        layers = tuple(
            Predictions(values[r][fold_of[r] >= 0], kind=kind, index=train.X.index[fold_of[r] >= 0])
            for r in range(splits.repeats)
        )
        answers = None
        if flags.get("peek"):  # the rows come under ids, so it finds each row in the task by its feature values
            frame = _live_split().task.frame()
            answers = pd.Series(frame[info.target].to_numpy(), index=_row_keys(frame[list(train.X.columns)]))
        if flags.get("names"):
            models = [_NamedModel(model) for model in models]
        return ToyFitted(
            models,
            info,
            Validation(oof=layers, fold_of=fold_of, kind="kfold", dropped=splits.dropped),
            dict(flags),
            ctx.seeds.model,
            answers=answers,
            ballast=np.zeros((len(train), 200)) if flags.get("ballast") else None,
            fit_report=FitReport(model_type=type(self).__name__, n_children=len(models), repeats_done=splits.repeats),
            key_codes=key_codes,
        )


@dataclass
class _NamedModel:
    """A model that reads the column ``num_a`` when the rows have it, and every column otherwise."""

    model: _Model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[["num_a"]] if "num_a" in X.columns else X)


class WeightlessToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="WeightlessToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fit_metric=None, uses_sample_weight=False
    )


class ColdToy(CertifyToy):
    """A system without a warm-up of its own."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="ColdToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fit_metric=None, uses_sample_weight=True
    )
    warmup = SystemMethod.warmup


class MetricToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="MetricToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fit_metric="task", uses_sample_weight=True
    )


class GrowingToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="GrowingToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fit_metric=None, state_growth="rows"
    )


class PinnedToy(CertifyToy):
    """Declares the toy repository at its commit, so its runs read the fetched copy and nothing else."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="PinnedToy",
        pipeline=SYSTEM_PIPELINE,
        seed_param=None,
        fit_metric=None,
        weights=(HubWeights("toy/weights", COMMIT),),
    )


class RemoteToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="RemoteToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fit_metric=None, remote=True
    )


class LimitedToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="LimitedToy", pipeline=SYSTEM_PIPELINE, seed_param=None, fit_metric=None, max_rows=900
    )


@element("test_certify_overlap", version=1)
@dataclass(frozen=True)
class Overlap:
    """A splitter whose fit side holds its validation rows."""

    def __call__(self, train: TrainData, *, seed: int) -> InnerSplits:
        rows = np.arange(len(train))
        return InnerSplits((Fold(rows, rows[::2]), Fold(rows, rows[1::2])), n_folds=2, n_rows=len(train))


class FourFoldToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="FourFoldToy", pipeline=SYSTEM_PIPELINE.replace(validation=KFold(4)), seed_param=None, fit_metric=None
    )


class SampledToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="SampledToy",
        pipeline=SYSTEM_PIPELINE.replace(sampler=StratifiedSubsample(max_rows=300)),
        seed_param=None,
        fit_metric=None,
    )


class ClassRuleToy(CertifyToy):
    """Its sampler has a bound for tasks above ten classes, which no case of the element suites is."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="ClassRuleToy",
        pipeline=SYSTEM_PIPELINE.replace(sampler=StratifiedSubsample(max_rows=300, above_classes=10)),
        seed_param=None,
        fit_metric=None,
    )


class OverlapToy(CertifyToy):
    settings: ClassVar[MethodSettings] = MethodSettings(
        name="OverlapToy", pipeline=SYSTEM_PIPELINE.replace(validation=Overlap()), seed_param=None, fit_metric=None
    )


class NoValidationToy(SystemMethod):
    """One model on all rows. It trains the ``rounds`` its config states, or 1,000 when the config states none
    or says ``ceiling``.
    """

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="NoValidationToy",
        pipeline=SYSTEM_PIPELINE.replace(validation=NoValidation()),
        seed_param=None,
        fit_metric=None,
        cheap_hyperparameters={"rounds": 2},
    )

    def fit(self, train: TrainData, *, ctx: FitContext) -> ToyFitted:
        flags = self.hyperparameters
        rounds = 1_000 if flags.get("ceiling") else flags.get("rounds", 1_000)
        model = _fit(train.X, train.y, train.info, None)
        report = FitReport(model_type=type(self).__name__, refit=True, trained={"rounds": rounds})
        return ToyFitted([model], train.info, None, dict(flags), ctx.seeds.model, fit_report=report)


TOYS = (
    CertifyToy,
    PinnedToy,
    WeightlessToy,
    MetricToy,
    ColdToy,
    GrowingToy,
    RemoteToy,
    LimitedToy,
    FourFoldToy,
    SampledToy,
    ClassRuleToy,
    OverlapToy,
    NoValidationToy,
)


def register() -> None:
    for cls in TOYS:
        register_method(MethodEntry(name=cls.settings.name, cls=cls, configs=tuple(CONFIGS.values())), replace=True)


register()
