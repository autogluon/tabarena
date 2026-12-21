"""The element suites: every default element passes, and an element that breaks a rule is caught."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from tabarena.method import Validation
from tabarena.pipeline import (
    DEFAULT_FEATURES,
    ContainerSample,
    DefaultValidation,
    FeatureStep,
    GroupKey,
    Holdout,
    InnerSplits,
    KFold,
    ModelOOF,
    NoValidation,
    PassOrResample,
    StratifiedSubsample,
    Temperature,
    Threshold,
    element,
)
from tabarena.pipeline.checks import (
    _relabelled,
    check_calibrator,
    check_decision_rule,
    check_feature_step,
    check_row_sampler,
    check_validation_splitter,
    check_weighting,
    steps_of,
)
from tabarena.pipeline.elements.validation import Fold

from .elements.test_features import _frame, _grouped, _spectrum_task
from .test_post import _probabilities, _report
from .toy import Predictions, toy_data, toy_train


@dataclass(frozen=True)
class Index:
    y: pd.Series
    groups: pd.Series | None
    units: pd.Series | None
    sampling_unit: pd.Series | None
    info: object
    default_rows: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def _index(train, *, unit=False, default=None):
    rows = np.arange(0, len(train.y), 2) if default is None else default
    return Index(train.y, train.groups, train.units, train.groups if unit else None, train.info, rows)


def _units(sizes, names=None):
    """A train side whose sampling unit has units of these sizes, in rows that follow each other."""
    train = toy_train(sum(sizes))
    names = np.arange(len(sizes), dtype=float) if names is None else names
    unit = pd.Series(np.repeat(names, sizes), index=train.y.index)
    return Index(train.y, train.groups, train.units, unit, train.info, np.arange(len(train.y)))


def _budget(train):
    return SimpleNamespace(train=train, test=None)


def _sampler_cases():
    budget = _budget(300)
    grouped = toy_train(1000, groups=50)
    whole = np.flatnonzero(grouped.groups.to_numpy() < 12)  # Data Foundry's sample keeps the unit whole
    return [
        (_index(toy_train(1000, problem="multiclass"), default=np.arange(0, 600, 2)), budget),
        (_index(toy_train(1000, problem="regression"), default=np.arange(300)), budget),
        (_index(grouped, unit=True, default=whole), budget),
        (_index(toy_train(200), default=np.arange(200)), None),
    ]


def _trains():
    return [
        toy_train(900, problem="multiclass", rare=(1, 1)),
        toy_train(400, problem="regression"),
        toy_train(900, groups=45, group_labels="per_group"),
        toy_train(900, problem="multiclass", groups=45, rare=(3,)),
        toy_train(600, units=60),
        toy_train(900, time="numeric", gap=2, gap_unit="steps", entities=40),
        toy_train(900, time="datetime", gap=5, gap_unit="hours"),
    ]


def test_default_samplers_pass_the_suite():
    check_row_sampler(ContainerSample(), _sampler_cases())
    check_row_sampler(StratifiedSubsample(max_rows=250), _sampler_cases())
    # bounds around the size of two units: whole units when two fit, rows across the units when none do (the draw
    # of Data Foundry keeps the units whole, and the sampler draws within it)
    grouped = [(_index(toy_train(1_000, groups=50), unit=True, default=np.arange(1_000)), None)]
    for bound in (19, 20, 30, 45):
        check_row_sampler(StratifiedSubsample(max_rows=bound), grouped)
    # one set of whole units fits: every seed gives it
    check_row_sampler(StratifiedSubsample(max_rows=1_000), [(_units([300, 400, 800]), None)])
    # rows without a unit name are one unit
    check_row_sampler(StratifiedSubsample(max_rows=400), [(_units([300, 300], names=[1.0, np.nan]), None)])
    # no two units fit: the rows may come from one of them, and follow the seed
    check_row_sampler(StratifiedSubsample(max_rows=3), [(_units([2, 7]), None)])
    check_row_sampler(StratifiedSubsample(max_rows=1), [(_units([1, 1]), None)])
    # a train side of a few rows, where the classes tie for the rows of the sample
    for problem in ("binary", "multiclass", "regression"):
        for n in range(2, 7):
            few = _index(toy_train(n, problem=problem), default=np.arange(n))
            for bound in range(1, n + 1):
                check_row_sampler(StratifiedSubsample(max_rows=bound), [(few, None)])


def test_a_sampler_with_a_class_bound_passes_the_suite_on_both_sides_of_it():
    rule = StratifiedSubsample(max_rows=250, above_classes=10)
    check_row_sampler(rule, _sampler_cases())  # no task above the bound: the draw of the container, for every seed
    many = toy_train(1200, problem="multiclass", classes=12)
    grouped = toy_train(1200, problem="multiclass", classes=12, groups=60)
    check_row_sampler(
        rule,
        [
            (_index(many), None),
            (_index(many), _budget(300)),
            (_index(grouped, unit=True, default=np.flatnonzero(grouped.groups.to_numpy() < 15)), _budget(300)),
        ],
    )
    assert len(rule(_index(many), budget=None, seed=1, ctx=None)) == 250


def test_the_draw_of_data_foundry_passes_the_suite_when_it_is_one_whole_group():
    from data_foundry.sampling import sample_train_positions

    rows, units = _units([300, 400, 800]), set()
    frame = pd.DataFrame({"unit": rows.sampling_unit.to_numpy()})
    for random_state in range(6):
        drawn = sample_train_positions(frame, np.arange(len(rows)), 1_000, group_on="unit", random_state=random_state)
        units.add((len(drawn), rows.sampling_unit.iloc[drawn].nunique()))
        check_row_sampler(ContainerSample(), [(dataclasses.replace(rows, default_rows=drawn), _budget(1_000))])
    assert units == {(800, 1), (700, 2)}  # the large group alone under some seeds, the two others under the rest


def test_the_suite_names_many_units_apart():
    """Names made by a hash gave two units one name on a task of tens of thousands, in most processes."""
    rows = _units([2] * 60_000)
    again = _relabelled(rows)
    assert again.sampling_unit.nunique() == 60_000 and not again.sampling_unit.isin(rows.sampling_unit).any()
    # 300,000 units: a hash into a billion names gives two of them one name in every process, for all that matters
    many = _relabelled(_units([1] * 300_000))
    assert many.sampling_unit.nunique() == 300_000
    named = _units([3, 3, 4], names=[1.0, np.nan, 2.0])  # rows without a name stay one unit of their own
    assert _relabelled(named).sampling_unit.value_counts().sort_index().tolist() == [4, 3, 3]
    check_row_sampler(StratifiedSubsample(max_rows=10_000), [(rows, None)])


@element("test_bad_sampler", version=1)
@dataclass(frozen=True)
class _BadSampler:
    fault: str
    seeded: ClassVar[bool] = True

    def __call__(self, rows, *, budget, seed, ctx):
        n = min(len(rows), budget.train if budget else len(rows))
        if self.fault == "over budget":
            return np.arange(len(rows))
        if self.fault == "global state":
            return np.sort(np.random.choice(len(rows), n, replace=False))
        if self.fault == "ignores seed":
            return np.arange(n)
        if self.fault in ("splits units", "splits units next to a large one"):
            return np.sort(np.random.default_rng(seed).choice(len(rows), n, replace=False))
        if self.fault == "the first units for every seed":
            unit = rows.sampling_unit.to_numpy()
            return np.flatnonzero(np.isin(unit, pd.unique(unit)[1:4]))
        tie = np.random.default_rng(seed).random(len(rows))
        return np.sort(np.lexsort((tie, rows.y.astype(str).to_numpy()))[:n])  # reads class names


@pytest.mark.parametrize(
    ("fault", "rule"),
    [
        ("over budget", "row budget"),
        ("global state", "global random state"),
        ("ignores seed", "follows its seed"),
        ("splits units", "taken whole"),
        ("class names", "other class or unit names"),
    ],
)
def test_sampler_suite_catches(fault, rule):
    with pytest.raises(AssertionError, match=rule):
        check_row_sampler(_BadSampler(fault), _sampler_cases())


@pytest.mark.parametrize(
    ("fault", "rule"),
    [("the first units for every seed", "follows its seed"), ("splits units next to a large one", "taken whole")],
)
def test_sampler_suite_catches_a_fault_next_to_a_large_unit(fault, rule):
    # one unit is larger than the sample, so the suite cannot read "every unit is small" off the sizes
    with pytest.raises(AssertionError, match=rule):
        check_row_sampler(_BadSampler(fault), [(_units([400, *[100] * 6]), _budget(300))])


@element("test_constant_sampler", version=1)
@dataclass(frozen=True)
class _ConstantSampler:
    """Says it is seeded and gives one sample for every seed."""

    takes: str
    seeded: ClassVar[bool] = True

    def __call__(self, rows, *, budget, seed, ctx):
        n, unit = budget.train, rows.sampling_unit
        if self.takes == "the first rows":
            return np.arange(n)
        if self.takes == "the first unit":
            return np.flatnonzero((unit == unit.iloc[0]).to_numpy())
        sizes, taken = unit.value_counts().sort_values(kind="stable"), []  # the smallest units that fit
        for name, size in sizes.items():
            if sizes[taken].sum() + size <= n:
                taken.append(name)
        return np.flatnonzero(unit.isin(taken).to_numpy())


@pytest.mark.parametrize(
    ("takes", "sizes", "budget"),
    [
        # the unit of 400 rows alone, where any of the smaller ones would fit in its place
        ("the first unit", [400, 100, 110, 120, 130, 140, 150], 450),
        # every unit is small against the sample, and only larger ones are left out
        ("the smallest units", list(range(10, 31)), 250),
        # no two units fit, so rows of a unit in part: the first ones for every seed
        ("the first rows", [200, 300], 100),
    ],
)
def test_sampler_suite_catches_a_seeded_sampler_that_gives_one_sample(takes, sizes, budget):
    with pytest.raises(AssertionError, match="follows its seed"):
        check_row_sampler(_ConstantSampler(takes), [(_units(sizes), _budget(budget))])


def test_sampler_suite_tries_enough_seeds_for_a_sampler_with_two_samples():
    """A sampler that picks one of two units gives the first one four times in a row for some seeds."""

    @element("test_two_sample_sampler", version=1)
    @dataclass(frozen=True)
    class OneOfTwo:
        seeded: ClassVar[bool] = True

        def __call__(self, rows, *, budget, seed, ctx):
            unit = rows.sampling_unit.to_numpy()
            return np.flatnonzero(unit == pd.unique(unit)[int(seed >= 5)])

    check_row_sampler(OneOfTwo(), [(_units([100, 100, 500]), _budget(150))])


def test_sampler_suite_reads_a_sample_that_must_be_what_it_is():
    """One set of whole units fits next to the large one, so a seeded sampler may give it for every seed."""

    @element("test_only_set_sampler", version=1)
    @dataclass(frozen=True)
    class OnlySet:
        seeded: ClassVar[bool] = True

        def __call__(self, rows, *, budget, seed, ctx):
            unit = rows.sampling_unit.to_numpy()
            return np.flatnonzero(np.isin(unit, pd.unique(unit)[:2]))

    check_row_sampler(OnlySet(), [(_units([300, 400, 800]), _budget(1_000))])
    with pytest.raises(AssertionError, match="follows its seed"):  # a third unit of 300 rows could take the place
        check_row_sampler(OnlySet(), [(_units([300, 400, 800, 300]), _budget(1_000))])


def test_default_splitters_pass_the_suite():
    for splitter in (
        DefaultValidation(),
        DefaultValidation(temporal="forward"),
        DefaultValidation(rare="fit_only"),
        DefaultValidation(rare="validate", stop_fraction=0.1),
        KFold(4, repeats=2),
        Holdout(0.25),
        NoValidation(),
        ModelOOF(),
    ):
        check_validation_splitter(splitter, _trains())


@element("test_bad_splitter", version=1)
@dataclass(frozen=True)
class _BadSplitter:
    fault: str
    gap: bool = True
    keep_entities_apart: bool = True

    def __call__(self, train, *, seed):
        n = len(train.y)
        rng = np.random.default_rng(seed) if self.fault != "global state" else np.random
        order = rng.permutation(n)
        if self.fault == "class names":
            order = np.argsort(train.y.astype(str).to_numpy(), kind="stable")
        if self.fault == "ignores gap" and train.time is not None:
            order = np.argsort(train.time.to_numpy(), kind="stable")
        parts = np.array_split(order, 4)
        folds = [Fold(np.sort(np.concatenate(parts[:i] + parts[i + 1 :])), np.sort(parts[i])) for i in range(4)]
        if self.fault == "overlap":
            folds[0] = Fold(folds[0].fit, np.sort(np.append(folds[0].validate[1:], folds[0].fit[0])))
        blocks = self.fault == "ignores gap" and train.time is not None  # blocks in time, without the gap
        return InnerSplits(tuple(folds), n_folds=4, n_rows=n, kind="blocked" if blocks else "kfold")


@pytest.mark.parametrize(
    ("fault", "rule", "case"),
    [
        ("overlap", "on more than one of its sides", 0),
        ("random", "group or unit on both sides", 2),
        ("global state", "global random state", 1),
        ("class names", "other class or group names", 0),
        ("ignores gap", "within the gap", 6),
    ],
)
def test_splitter_suite_catches(fault, rule, case):
    with pytest.raises(AssertionError, match=rule):
        check_validation_splitter(_BadSplitter(fault), [_trains()[case]])


def _feature_cases():
    special = (SimpleNamespace(name="mol", kind="smiles", columns=("mol",), technique=None, state=None, axis=None),)
    molecules = pd.Series(np.resize(["CCO", "CCN", "CCC", "c1ccccc1", None], 300), dtype="string")
    grouped, time = _grouped(context="all_rows")
    past, time2 = _grouped(context="past_rows", seed=1)
    return [
        toy_data(_frame()),
        toy_data(pd.DataFrame({"x": np.arange(300.0), "mol": molecules}), special=special),
        _spectrum_task()[0],
        dataclasses.replace(grouped, time=time),
        dataclasses.replace(past, time=time2),
    ]


def test_the_group_key_step_passes_the_suite():
    """A step that reads no feature column and writes one: checked on the cases with groups, skipped on the rest."""
    cases = _feature_cases()
    assert [bool(GroupKey().adds(case.info)) for case in cases] == [False, False, False, True, True]
    check_feature_step(GroupKey(), cases)
    with pytest.raises(AssertionError, match="consumes or adds"):
        check_feature_step(GroupKey(), cases[:3])


def test_default_feature_steps_pass_the_suite():
    pytest.importorskip("rdkit")
    for step in steps_of(DEFAULT_FEATURES):
        check_feature_step(step, _feature_cases())


@element("test_bad_step", version=1)
@dataclass(frozen=True)
class _BadStep(FeatureStep):
    fault: str
    scope: ClassVar = "split"

    def consumes(self, info):
        return [*info.columns("numeric"), *(["no_such_column"] if self.fault == "names" else [])]

    def fit(self, X, info, y=None):
        return X.copy() if self.fault == "state" else X.mean()

    def transform(self, X, state=None):
        if self.fault == "batch":
            return X - X.mean()  # centred on the rows of the call
        if self.fault == "index":
            return X.reset_index(drop=True).set_axis(X.index[::-1])
        if self.fault == "missing":
            if X.isna().any().any():
                raise ValueError("cannot handle a missing value")
            return X
        if self.fault == "random":
            return X + np.random.normal(size=X.shape)
        return X


@element("test_bad_row_step", version=1)
@dataclass(frozen=True)
class _BadRowStep(FeatureStep):
    scope: ClassVar = "row"

    def consumes(self, info):
        return info.columns("numeric")

    def transform(self, X, state=None):
        return X / X.abs().max()


@pytest.mark.parametrize(
    ("fault", "rule"),
    [
        ("batch", "row by row"),
        ("index", "index of the input"),
        ("missing", "missing value"),
        ("random", "global random state"),
        ("state", "state grows"),
        ("names", "only columns its task has"),
    ],
)
def test_feature_suite_catches(fault, rule):
    with pytest.raises((AssertionError, ValueError), match=rule):
        check_feature_step(_BadStep(fault), [toy_data(_frame())])


def test_feature_suite_catches_a_row_step_that_reads_other_rows_and_a_step_without_columns():
    with pytest.raises(AssertionError, match="whatever other rows"):
        check_feature_step(_BadRowStep(), [toy_data(_frame())])
    with pytest.raises(AssertionError, match="no case has a column"):
        check_feature_step(DEFAULT_FEATURES["smiles"], [toy_data(_frame())])


def test_default_weighting_passes_the_suite_and_a_uniform_resample_is_caught():
    cases = [toy_train(2000, weights=True), toy_train(500), toy_train(1500, problem="regression", weights=True)]
    check_weighting(PassOrResample(), cases)

    @dataclass(frozen=True)
    class Uniform:
        def __call__(self, fit_rows, settings, *, seed):
            if settings.uses_sample_weight or fit_rows.sample_weight is None:
                return fit_rows
            picked = np.sort(np.random.default_rng(seed).integers(0, len(fit_rows.y), len(fit_rows.y)))
            return dataclasses.replace(
                fit_rows, X=fit_rows.X.iloc[picked], y=fit_rows.y.iloc[picked], sample_weight=None
            )

    with pytest.raises(AssertionError, match="in proportion to the weights"):
        check_weighting(Uniform(), cases)


def _post_cases(metric):
    cases = []
    for sharpness, n in ((4.0, 2000), (1.0, 2000), (4.0, 300)):
        train = toy_train(n, metric=metric)
        splits = DefaultValidation()(train, seed=1)
        values = _probabilities(train, sharpness)
        if metric != "log_loss":  # probabilities that sit below one half for both classes
            values = np.column_stack([1 - values[:, 1] * 0.5, values[:, 1] * 0.5]).astype(np.float32)
        cases.append((train, _report(train, splits, values)))
    regression = toy_train(1000, problem="regression")
    splits = DefaultValidation()(regression, seed=1)
    cases.append((regression, _report(regression, splits, np.zeros(1000, dtype=np.float32), kind="value")))
    return cases


def test_default_calibrator_and_decision_rule_pass_their_suites():
    check_calibrator(Temperature(), _post_cases("log_loss"))
    check_decision_rule(Threshold(), _post_cases("f1"))
    with pytest.raises(AssertionError, match="no case shows the element at work"):
        check_calibrator(Temperature(), _post_cases("f1"))


def test_calibrator_suite_catches_invalid_probabilities():
    @dataclass(frozen=True)
    class Doubling:
        min_rows: int = 500

        def triggered(self, info, pred, scorer):
            return pred.kind == "proba"

        def fit(self, pred, scorer, info):
            return 2.0

        def transform(self, pred, state):
            return Predictions(pred.values * state, pred.kind, pred.index)

    with pytest.raises(AssertionError, match="sum to one"):
        check_calibrator(Doubling(), _post_cases("log_loss"))
    assert isinstance(_post_cases("log_loss")[0][1], Validation)
