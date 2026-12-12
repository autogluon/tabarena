"""Toy tasks and toy systems for the run tests: real Data Foundry tasks, and methods that fit in milliseconds."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from data_foundry.metrics import METRICS
from data_foundry.schema import MetricSpec
from data_foundry.task import Predictions, Task, TestData, TrainData
from sklearn.linear_model import LogisticRegression, Ridge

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
from tabarena.pipeline import SYSTEM_PIPELINE, DefaultValidation
from tabarena.run import Budget, RunEnv, WorkItem


def toy_frame(n: int = 240, *, problem: str = "binary", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    signal = a + 0.5 * b + rng.normal(scale=0.5, size=n)
    if problem == "regression":
        y = signal
    elif problem == "multiclass":
        y = pd.cut(signal, [-np.inf, -0.5, 0.5, np.inf], labels=["low", "mid", "high"]).astype(str)
    else:
        y = (signal > 0).astype(int)
    return pd.DataFrame({"a": a, "b": b, "c": rng.integers(0, 4, size=n).astype(float), "y": y})


def shipped_as_log(name: str) -> MetricSpec:
    """The spec of a regression metric on a target that ships as its logarithm."""
    registered = METRICS[name]
    return MetricSpec(
        name=name,
        kind=registered.kind,
        prediction="value",
        greater_is_better=registered.greater_is_better,
        origin="context",
        params={},
        inputs={},
        reason="A toy price.",
        target_transform="log",
    )


def toy_task(
    tmp: Path, *, n: int = 240, problem: str = "binary", metric: str | None = None, folds: int = 3, **options
) -> Task:
    frame = options.pop("frame", None)
    frame = toy_frame(n, problem=problem) if frame is None else frame
    rows = np.arange(len(frame))
    splits = [(rows[rows % folds != k], rows[rows % folds == k]) for k in range(folds)]
    metric = metric or {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}[problem]
    return Task.from_frame(
        frame,
        target="y",
        metric=metric,
        splits=splits,
        name=options.pop("name", "toy"),
        path=tmp / "task",
        problem_type=problem,
        **options,
    )


@dataclass
class ToyFitted:
    models: list
    info: object
    validation: Validation | None
    fit_report: FitReport = field(default_factory=FitReport)
    prepared: bool = False
    wild: int = 0

    def prepare_predict(self) -> None:
        self.prepared = True

    def predict(self, test: TestData) -> Predictions:
        assert self.prepared, "predict before prepare_predict"
        outs = [_predict(model, test.X, self.info) for model in self.models]
        for out in outs:
            out[: self.wild] = WILD
        kind = "value" if self.info.problem_type == "regression" else "proba"
        self.fit_report.children_test = tuple(Predictions(o, kind=kind, index=test.X.index) for o in outs)
        return Predictions(np.mean(outs, axis=0).astype(np.float32), kind=kind, index=test.X.index)

    def metadata(self) -> dict:
        return {"api_version": "toy-1"}

    def report(self) -> FitReport:
        return self.fit_report


WILD = 1e6
"""What the toy system predicts for its first ``wild`` rows: far outside any toy target."""


def _model(info, seed: int):
    return (
        Ridge(random_state=seed)
        if info.problem_type == "regression"
        else LogisticRegression(random_state=seed, max_iter=200)
    )


def _predict(model, X: pd.DataFrame, info) -> np.ndarray:
    if info.problem_type == "regression":
        return model.predict(X).astype(np.float32)
    return model.predict_proba(X).astype(np.float32)


class ToySystem(SystemMethod):
    """A linear model with the default inner folds: one fold model per fold, their mean predicts test."""

    settings: ClassVar[MethodSettings] = MethodSettings(name="ToySystem", pipeline=SYSTEM_PIPELINE, seed_param=None)
    calls: ClassVar[list[str]] = []
    warmed_for: ClassVar[list[str | None]] = []

    def warmup(self, problem_type: str | None = None) -> None:
        self.calls.append("warmup")
        self.warmed_for.append(problem_type)

    def fit(self, train: TrainData, *, ctx: FitContext) -> ToyFitted:
        self.calls.append("fit")
        time.sleep(float(self.hyperparameters.get("sleep", 0.0)))
        if self.hyperparameters.get("raise"):
            raise RuntimeError("the toy system was told to fail")
        info, n = train.info, len(train)
        fold_seed = ctx.seeds.data + int(self.hyperparameters.get("fold_seed", 0))
        splits = DefaultValidation(folds=int(self.hyperparameters.get("folds", 4)))(train, seed=fold_seed)
        kind = "value" if info.problem_type == "regression" else "proba"
        fold_of = splits.fold_of()
        values = np.zeros(
            (splits.repeats, n) if kind == "value" else (splits.repeats, n, len(info.classes)), dtype=np.float32
        )
        models = []
        for k, fold in enumerate(splits.folds):
            model = _model(info, ctx.seeds.model + k).fit(train.X.iloc[fold.fit], train.y.iloc[fold.fit])
            values[k // splits.n_folds][fold.validate] = _predict(model, train.X.iloc[fold.validate], info)
            models.append(model)
        wild = int(self.hyperparameters.get("wild", 0))
        values[:, :wild] = WILD
        layers = [
            Predictions(values[r][fold_of[r] >= 0], kind=kind, index=train.X.index[fold_of[r] >= 0])
            for r in range(splits.repeats)
        ]
        if self.hyperparameters.get("leak"):
            fold_of = fold_of[:, ::-1].copy()
        report = FitReport(
            model_type="ToySystem",
            n_children=len(models),
            repeats_done=splits.repeats,
            child_seeds=[ctx.seeds.model + k for k in range(len(models))],
            memory_estimate_gb=self.hyperparameters.get("estimate_gb"),
        )
        validation = Validation(oof=tuple(layers), fold_of=fold_of, kind="kfold", dropped=splits.dropped)
        return ToyFitted(models, info, validation, report, wild=wild)


TOY_WEIGHTS = HubWeights("toy/net", "c" * 40)


class WeightsToy(ToySystem):
    """Declares weights and reads them in its warm-up, by name through the cache the environment names."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="WeightsToy", pipeline=SYSTEM_PIPELINE, seed_param=None, weights=(TOY_WEIGHTS,)
    )
    read: ClassVar[list[tuple[str, str, bytes]]] = []

    def warmup(self, problem_type: str | None = None) -> None:
        super().warmup(problem_type)
        root = Path(os.environ["HF_HUB_CACHE"]) / TOY_WEIGHTS.folder
        commit = (root / "refs" / "main").read_text()
        self.read.append(
            (os.environ["HF_HUB_OFFLINE"], commit, (root / "snapshots" / commit / "net.ckpt").read_bytes())
        )


def register_toy() -> None:
    configs = ({}, {"folds": 3}, {"raise": True}, {"sleep": 0.2}, {"leak": True})
    register_method(MethodEntry(name="ToySystem", cls=ToySystem, configs=configs), replace=True)
    register_method(MethodEntry(name="WeightsToy", cls=WeightsToy, configs=({},)), replace=True)


def toy_item(task: Task, *, config: int = 0, fold: int = 0, budget: Budget | None = None, **changes) -> WorkItem:
    budget = budget or Budget(fit_s=60.0, predict_s=60.0, setup_s=60.0)
    return WorkItem(
        method=changes.pop("method", "ToySystem"),
        config=config,
        task=task.ref,
        repeat=0,
        fold=fold,
        budget=budget,
        **changes,
    )


def toy_env(tmp: Path) -> RunEnv:
    return RunEnv(out=tmp / "results", scratch=tmp / "scratch")
