"""Cases for the element suites of :mod:`tabarena.pipeline.checks`, built from real toy tasks.

A contributed element is tried on the same rows as a default one: a train side with a row budget, with rare
classes, with groups that have one label each, with a time and a gap, with training weights, with text and a
datetime column, with a SMILES column, with a raw mass spectrum, and with groups whose rows a model may read.
A suite that finds no case for an element says so.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from data_foundry.task import Predictions

from tabarena.certify import toys
from tabarena.method import Validation
from tabarena.pipeline import DefaultValidation

if TYPE_CHECKING:
    from pathlib import Path

    from data_foundry.task import Task, TrainData


def case_tasks(folder: Path) -> dict[str, Task]:
    """The toy tasks of the element suites, written below ``folder``."""
    return {
        name: toys.build(frame, folder, name=f"case_{name}", problem=problem, **options)
        for name, (frame, problem, options) in toys.case_frames().items()
    }


def _train(task: Task) -> TrainData:
    split = task.split(0, 0)
    return split.train(split.train_index().default_rows)


def sampler_cases(tasks: dict[str, Task]) -> list[tuple[Any, Any]]:
    """The train side of every task as a sampler sees it, with the task's row budget."""
    return [(task.split(0, 0).train_index(), task.info.row_budget) for task in tasks.values()]


def train_cases(tasks: dict[str, Task]) -> list[TrainData]:
    """The sampled train rows of every task."""
    return [_train(task) for task in tasks.values()]


def weighting_cases(tasks: dict[str, Task]) -> list[TrainData]:
    """A weighted train side and one without weights."""
    return [_train(tasks["weighted"]), _train(tasks["regression"])]


def _probabilities(train: TrainData, sharpness: float, *, seed: int = 0) -> np.ndarray:
    """Probabilities that lean to the true class; a ``sharpness`` above 1 makes them overconfident."""
    rng = np.random.default_rng(seed)
    classes = list(train.info.classes)
    truth = train.y.map(classes.index).to_numpy()
    logits = rng.normal(size=(len(truth), len(classes)))
    logits[np.arange(len(truth)), truth] += 1.0
    logits *= sharpness
    logits -= logits.max(axis=1, keepdims=True)
    return (np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)).astype(np.float32)


def _report(train: TrainData, values: np.ndarray, kind: str) -> Validation:
    """A validation report for the default inner folds, with ``values`` as the prediction of each train row."""
    splits = DefaultValidation()(train, seed=1)
    fold_of = splits.fold_of()
    layers = []
    for r in range(len(fold_of)):
        rows = np.flatnonzero(fold_of[r] >= 0)
        layers.append(Predictions(values[rows], kind=kind, index=train.y.index[rows]))
    return Validation(tuple(layers), fold_of, splits.kind, dropped=splits.dropped)


def post_cases(folder: Path, metric: str) -> list[tuple[TrainData, Validation]]:
    """Validation reports a calibrator or a decision rule is tried on, for a binary task with ``metric``.

    Overconfident and calibrated probabilities on 2,000 rows, overconfident ones on 300 rows, and a regression.
    For a metric that takes labels the positive class gets half its probability, so the even threshold is off.
    """
    cases = []
    for sharpness, rows in ((4.0, 3_000), (1.0, 3_000), (4.0, 450)):
        name = f"post_{metric}_{rows}"
        task = toys.build(
            toys.toy_frame("binary", rows=rows, seed=rows), folder, name=name, problem="binary", metric=metric
        )
        train = _train(task)
        values = _probabilities(train, sharpness)
        if task.info.metric.prediction != "proba":
            values = np.column_stack([1 - values[:, 1] * 0.5, values[:, 1] * 0.5]).astype(np.float32)
        cases.append((train, _report(train, values, "proba")))
    regression = _train(toys.build(toys.toy_frame("regression"), folder, name="post_regression", problem="regression"))
    cases.append((regression, _report(regression, np.zeros(len(regression), dtype=np.float32), "value")))
    return cases
