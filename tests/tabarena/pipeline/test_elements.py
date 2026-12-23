from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tabarena.pipeline import (
    DEFAULT_PIPELINE,
    SYSTEM_PIPELINE,
    ContainerSample,
    DefaultValidation,
    Holdout,
    StratifiedSubsample,
    Temperature,
    departures,
    element,
    from_ref,
    ref_of,
    stratified_positions,
)

from .toy import toy_train


def test_a_reference_rebuilds_its_element():
    splitter = DefaultValidation(folds=5, temporal="forward", rare="fit_only")
    ref = ref_of(splitter)
    assert (ref.id, ref.version) == ("default_validation", 2)
    assert ref_of(StratifiedSubsample(max_rows=10)).version == 2  # version 2 draws within the rows of Data Foundry
    assert ref.params["folds"] == 5 and ref.params["stop_fraction"] is None
    assert from_ref(ref) == splitter
    assert from_ref({"id": "holdout", "version": 2, "params": {"fraction": 0.25}}) == Holdout(0.25)
    with pytest.raises(
        ValueError, match="No element 'holdout' at version 99 .* has version 2 of it.* plan the batch again"
    ):
        from_ref({"id": "holdout", "version": 99, "params": {}})
    with pytest.raises(ValueError, match="No element 'no_such_element' is registered at any version"):
        from_ref({"id": "no_such_element", "version": 1, "params": {}})


def test_a_reference_holds_the_rule_of_small_tasks_only_when_it_is_not_the_default():
    stated = DefaultValidation(folds=5, small_up_to=500, small_repeats=5)
    assert stated == DefaultValidation(folds=5) and not {"small_up_to", "small_repeats"} & set(ref_of(stated).params)
    other = DefaultValidation(folds=5, small_repeats=2)
    assert ref_of(other).params["small_repeats"] == 2 and from_ref(ref_of(other)) == other
    assert departures(DEFAULT_PIPELINE.replace(validation=DefaultValidation(small_repeats=2)).refs()) == (
        "validation: default_validation (small_repeats=2)",
    )


def test_the_elements_that_are_not_the_default_ones_are_named_as_tags():
    assert departures(DEFAULT_PIPELINE.refs()) == ()
    assert departures(SYSTEM_PIPELINE.refs(), SYSTEM_PIPELINE) == ()
    assert departures({}) == (), "a failure a launcher wrote states no pipeline"

    own = DEFAULT_PIPELINE.replace(
        sampler=StratifiedSubsample(1_000),
        validation=Holdout(0.25),
        calibration=None,
        features=DEFAULT_PIPELINE.features.without("text"),
    )
    assert departures(own.refs()) == (
        "sampler: stratified_subsample",
        "validation: holdout",
        "features.text: none",
        "calibration: none",
    )
    five = DEFAULT_PIPELINE.with_params({"validation.folds": 5, "features.text.n_components": 8})
    assert departures(five.refs()) == (
        "validation: default_validation (folds=5)",
        "features.text: text_tfidf (n_components=8)",
    )
    # what a record holds after it was written and read: plain data, and lists where a tuple was
    stored = {
        name: {"id": ref.id, "version": ref.version + 1, "params": ref.params} for name, ref in five.refs().items()
    }
    assert departures(stored) == departures(five.refs()), "another version of an element is no other element"

    calibrated = SYSTEM_PIPELINE.replace(calibration=Temperature(min_rows=50))
    assert departures(calibrated.refs(), SYSTEM_PIPELINE) == ("calibration: temperature",)
    assert "decision: none" in departures(calibrated.refs()), "a system is held against the pipeline of a system"


def test_an_element_is_a_frozen_dataclass_with_a_unique_id():
    with pytest.raises(TypeError):

        @element("not_frozen", version=1)
        @dataclass
        class NotFrozen:
            x: int = 0

    with pytest.raises(ValueError, match="already"):

        @element("holdout", version=2)
        @dataclass(frozen=True)
        class Other:
            fraction: float = 0.1


def test_elements_nest_in_references():
    @element("test_outer", version=3)
    @dataclass(frozen=True)
    class Outer:
        inner: Holdout
        sizes: tuple = (1, 2)

    ref = ref_of(Outer(Holdout(0.5)))
    assert ref.params == {"inner": {"id": "holdout", "version": 2, "params": {"fraction": 0.5}}, "sizes": [1, 2]}
    assert from_ref(ref) == Outer(Holdout(0.5))


def test_stratified_positions():
    y = pd.Series(["a"] * 700 + ["b"] * 250 + ["c"] * 50)
    picked = stratified_positions(y, n=100, keep_whole=None, seed=1)
    assert len(picked) == 100 and len(set(picked)) == 100 and (np.diff(picked) > 0).all()
    assert y.iloc[picked].value_counts().to_dict() == {"a": 70, "b": 25, "c": 5}
    assert np.array_equal(picked, stratified_positions(y, n=100, keep_whole=None, seed=1))
    assert not np.array_equal(picked, stratified_positions(y, n=100, keep_whole=None, seed=2))
    renamed = y.map({"a": "z", "b": "y", "c": "x"})
    assert np.array_equal(picked, stratified_positions(renamed, n=100, keep_whole=None, seed=1))
    assert np.array_equal(stratified_positions(y, n=5000, keep_whole=None, seed=1), np.arange(1000))
    unit = pd.Series(np.arange(1000) // 30)
    whole = stratified_positions(y, n=100, keep_whole=unit, seed=1)
    assert (
        0 < len(whole) <= 100
        and (
            unit.iloc[whole].map(unit.value_counts()) == unit.iloc[whole].value_counts()[unit.iloc[whole]].to_numpy()
        ).all()
    )
    assert len(stratified_positions(y, n=10, keep_whole=unit, seed=1)) == 10  # no unit fits: the row count caps
    # classes that tie for the last row of the sample get it by the seed, and not by which comes first
    tied = pd.Series([0, 1] * 5)
    first = {int(tied.iloc[stratified_positions(tied, n=1, keep_whole=None, seed=s)].iloc[0]) for s in range(16)}
    assert first == {0, 1}
    shares = [np.bincount(tied.iloc[stratified_positions(tied, n=5, keep_whole=None, seed=s)]) for s in range(16)]
    assert {tuple(share) for share in shares} == {(2, 3), (3, 2)}
    # classes of other sizes tie too: 1, 4 and 1 rows have a third of a row left each, in whole numbers
    uneven = pd.Series([0, 1, 1, 1, 1, 2])
    shares = [
        np.bincount(uneven.iloc[stratified_positions(uneven, n=2, keep_whole=None, seed=s)], minlength=3)
        for s in range(40)
    ]
    assert {tuple(share) for share in shares} == {(0, 2, 0), (1, 1, 0), (0, 1, 1)}
    # the order of tied classes is drawn after the rows: a sample without a tie has the rows it always had
    seven_three = pd.Series(["a"] * 7 + ["b"] * 3)
    drawn = [stratified_positions(seven_three, n=4, keep_whole=None, seed=seed).tolist() for seed in (1, 2, 3)]
    # seeds 2 and 3 give other rows when the order of the classes is drawn before the rows
    assert drawn == [[0, 1, 5, 9], [2, 5, 6, 7], [2, 5, 6, 8]]


def test_samplers():
    train = toy_train(1000, problem="multiclass")

    class Index(SimpleNamespace):
        def __len__(self) -> int:
            return len(self.y)

    rows = Index(y=train.y, sampling_unit=None, info=train.info, default_rows=np.arange(0, 1000, 2))
    budget = SimpleNamespace(train=300, test=None)
    assert np.array_equal(ContainerSample()(rows, budget=budget, seed=1, ctx=None), np.arange(0, 1000, 2))
    assert len(StratifiedSubsample(max_rows=400)(rows, budget=budget, seed=1, ctx=None)) == 300
    # a bound on the cells gives a wide task fewer rows: the rows times the feature columns the task ships
    columns = list(rows.info.features)
    wide = StratifiedSubsample(max_rows=400, max_cells=120 * len(columns))
    assert len(wide(rows, budget=None, seed=1, ctx=None)) == 120
    assert len(StratifiedSubsample(max_rows=400, max_cells=10**9)(rows, budget=None, seed=1, ctx=None)) == 400
    assert len(StratifiedSubsample(max_rows=400, max_cells=1)(rows, budget=None, seed=1, ctx=None)) == 1
    # the cells bound leaves a wide task min_rows rows, and never more than the rows bound allows
    assert len(StratifiedSubsample(max_rows=400, max_cells=1, min_rows=50)(rows, budget=None, seed=1, ctx=None)) == 50
    assert len(StratifiedSubsample(max_rows=40, max_cells=1, min_rows=50)(rows, budget=None, seed=1, ctx=None)) == 40
    # the rows are drawn within the draw of Data Foundry, and a bound that draw is within leaves it as it is
    for bound in (40, 200, 499):
        assert np.isin(
            StratifiedSubsample(max_rows=bound)(rows, budget=None, seed=1, ctx=None), rows.default_rows
        ).all()
    for bound in (500, 5000):
        assert np.array_equal(
            StratifiedSubsample(max_rows=bound)(rows, budget=None, seed=3, ctx=None), rows.default_rows
        )
    # the sampling unit is kept whole while two units or more fit; rows of one unit could not be validated by unit
    rows.default_rows = np.arange(1000)
    rows.sampling_unit = pd.Series(np.arange(1000) // 150, index=train.y.index)
    unit = rows.sampling_unit.to_numpy()
    for bound, whole in ((400, True), (160, False), (80, False)):
        picked = StratifiedSubsample(max_rows=bound)(rows, budget=None, seed=1, ctx=None)
        assert len(picked) <= bound and len(set(unit[picked])) >= 2, bound
        kept_whole = all((unit[picked] == key).sum() == (unit == key).sum() for key in set(unit[picked]))
        assert kept_whole == whole, bound
    # one large unit next to small ones: whichever unit the seed draws first, two whole units fit and are taken
    rows.sampling_unit = pd.Series(np.maximum(np.arange(1000) - 400, -1) // 100, index=train.y.index)
    unit = rows.sampling_unit.to_numpy()
    assert sorted(np.bincount(unit + 1)) == [100] * 6 + [400]
    for seed in range(30):
        picked = StratifiedSubsample(max_rows=450)(rows, budget=None, seed=seed, ctx=None)
        taken = set(unit[picked])
        assert len(taken) >= 2 and len(picked) <= 450, seed
        assert all((unit[picked] == key).sum() == (unit == key).sum() for key in taken), seed
    rows.sampling_unit = None
    assert len(StratifiedSubsample(max_rows=200)(rows, budget=None, seed=1, ctx=None)) == 200
    assert len(StratifiedSubsample(max_rows=5000)(rows, budget=None, seed=1, ctx=None)) == 1000
    assert not ContainerSample.seeded and StratifiedSubsample.seeded
    assert StratifiedSubsample.within_draw and not getattr(ContainerSample, "within_draw", False)


def test_a_sampler_bound_for_tasks_above_a_number_of_classes():
    class Index(SimpleNamespace):
        def __len__(self) -> int:
            return len(self.y)

    def index(train):
        return Index(y=train.y, sampling_unit=None, info=train.info, default_rows=np.arange(0, len(train.y), 2))

    rule = StratifiedSubsample(max_rows=120, above_classes=10)
    assert ref_of(rule).params["above_classes"] == 10 and from_ref(ref_of(rule)) == rule
    twelve = index(toy_train(1200, problem="multiclass", classes=12))
    assert len(twelve.info.classes) == 12
    picked = rule(twelve, budget=None, seed=1, ctx=None)
    # above the number: the bound holds, each class has its share, and the rows follow the seed
    assert len(picked) == 120 and twelve.y.iloc[picked].nunique() == 12
    assert not np.array_equal(picked, rule(twelve, budget=None, seed=2, ctx=None))
    assert len(rule(twelve, budget=SimpleNamespace(train=90, test=None), seed=1, ctx=None)) == 90
    # at the number or below, and on a regression: the rows of the container, whatever the seed
    for train in (
        toy_train(1200, problem="multiclass", classes=10),
        toy_train(1200, problem="multiclass"),
        toy_train(1200),
        toy_train(1200, problem="regression"),
    ):
        rows = index(train)
        for seed in (1, 2):
            assert np.array_equal(rule(rows, budget=None, seed=seed, ctx=None), rows.default_rows)
    assert len(dataclasses.replace(rule, above_classes=11)(twelve, budget=None, seed=1, ctx=None)) == 120
    assert len(dataclasses.replace(rule, above_classes=12)(twelve, budget=None, seed=1, ctx=None)) == 600
    # a bound that the draw of the container is within leaves that draw, for every seed
    for max_rows in (600, 5000):
        wide = dataclasses.replace(rule, max_rows=max_rows)
        for seed in (1, 2):
            assert np.array_equal(wide(twelve, budget=None, seed=seed, ctx=None), twelve.default_rows)
    assert len(dataclasses.replace(rule, max_rows=599)(twelve, budget=None, seed=1, ctx=None)) == 599
    # without the number the sampler draws within the draw of the container, as it does on every task
    assert len(StratifiedSubsample(max_rows=5000)(twelve, budget=None, seed=1, ctx=None)) == 600
    assert len(StratifiedSubsample(max_rows=300)(twelve, budget=None, seed=1, ctx=None)) == 300
