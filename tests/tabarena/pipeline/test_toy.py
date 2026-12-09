"""The toy task types of the pipeline tests stay within Data Foundry's task types."""

from __future__ import annotations

import dataclasses

import numpy as np
from data_foundry.schema import SpecialFeature, SpectrumDetails
from data_foundry.task import ColumnRoles, OuterSplit, TaskInfo, TestData, TrainData, TrainFrame

from . import toy
from .elements.test_features import _frame, _spectrum_task


def _fields(cls: type) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def test_a_toy_type_has_the_fields_of_its_task_type():
    for mine, real in ((toy.Train, TrainData), (toy.Test, TestData), (toy.Info, TaskInfo)):
        assert _fields(mine) <= _fields(real), f"{mine.__name__} has a field that {real.__name__} lacks"
        # a new field of the task type belongs in the toy type too
        assert _fields(real) - _fields(mine) <= {"roles"}, f"{real.__name__} has a field that {mine.__name__} lacks"
    train = toy.toy_train(60, groups=6, time="datetime", units=5, entities=4, weights=True)
    assert set(vars(train.info.column_roles)) <= _fields(ColumnRoles)
    assert set(vars(train.info.outer)) <= _fields(OuterSplit)


def test_a_toy_frame_is_described_as_a_real_frame_is():
    X = _frame()
    labelled = X.assign(target=np.resize(["c0", "c1"], len(X)))
    real = TrainFrame.of(labelled, target="target", metric="log_loss").info
    mine = toy.toy_data(X).info
    assert mine.feature_kinds == real.feature_kinds
    assert (mine.problem_type, mine.classes, mine.target) == (real.problem_type, real.classes, real.target)
    assert (mine.metric.name, mine.metric.prediction) == (real.metric.name, real.metric.prediction)
    assert mine.grouping_context == real.grouping_context == "none"


def test_a_toy_special_feature_has_the_fields_of_a_declared_one():
    train, raw, _, axis = _spectrum_task()
    toy_spectrum = train.info.special[0]
    declared = SpecialFeature(
        name="ms",
        kind="spectrum",
        layout="group",
        columns=list(raw.columns),
        description="a raw mass spectrum",
        encoding_required=False,
        details=SpectrumDetails(axis=list(axis), axis_unit="m/z", technique="mass_spectrometry", state="raw"),
    )
    frame = train.X[["x", *raw.columns]].assign(target=train.y.to_numpy())
    real = TrainFrame.of(frame, target="target", metric="log_loss", special_features=[declared]).info
    (spectrum,) = real.special
    for name, value in vars(toy_spectrum).items():
        assert getattr(spectrum, name) == value, f"the toy spectrum and the declared one differ in {name}"
    assert real.columns("spectrum") == list(raw.columns)
