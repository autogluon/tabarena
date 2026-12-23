from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tabarena.pipeline import (
    GAP_DROPPED,
    GAP_MIN_FIT_SHARE,
    TINY,
    DefaultValidation,
    Fold,
    Holdout,
    HoldoutAbove,
    InnerSplits,
    KFold,
    ModelOOF,
    NoFitRowsError,
    NoValidation,
    blocked_folds,
    check_inner_splits,
    forward_windows,
    group_kfold,
    rare_class_rows,
    stratified_kfold,
    tiny_rule,
)
from tests.tabarena.pipeline.toy import toy_train


def _same(a: InnerSplits, b: InnerSplits) -> bool:
    return len(a.folds) == len(b.folds) and all(
        np.array_equal(x.fit, y.fit) and np.array_equal(x.validate, y.validate)
        for x, y in zip(a.folds, b.folds, strict=False)
    )


def _validated_once_per_repeat(splits: InnerSplits, rows: np.ndarray) -> None:
    fold_of = splits.fold_of()
    assert fold_of.shape == (splits.repeats, splits.n_rows)
    expected = np.zeros(splits.n_rows, dtype=bool)
    expected[rows] = True
    for repeat in fold_of:
        assert np.array_equal(repeat >= 0, expected)


def test_pairs_shift_positions_past_dropped_rows():
    splits = InnerSplits(
        (Fold(np.array([0, 3]), np.array([4, 5])), Fold(np.array([4, 5]), np.array([0, 3]))),
        n_folds=2,
        n_rows=6,
        dropped=np.array([1, 2]),
    )
    pairs = splits.pairs()
    assert [p.tolist() for p in pairs[0]] == [[0, 1], [2, 3]]
    assert splits.fold_of().tolist() == [[1, -1, -1, 1, 0, 0]]


def test_stratified_kfold_is_a_seeded_partition():
    train = toy_train(1000, problem="multiclass")
    splits = stratified_kfold(train, k=8, repeats=2, seed=7)
    check_inner_splits(splits, train)
    assert (splits.n_folds, splits.repeats, len(splits.folds)) == (8, 2, 16)
    _validated_once_per_repeat(splits, np.arange(1000))
    shares = train.y.value_counts(normalize=True)
    for fold in splits.folds:
        assert len(fold.fit) + len(fold.validate) == 1000
        assert (train.y.iloc[fold.validate].value_counts(normalize=True) - shares).abs().max() < 0.03
    assert _same(splits, stratified_kfold(train, k=8, repeats=2, seed=7))
    assert not _same(splits, stratified_kfold(train, k=8, repeats=2, seed=8))


def test_folds_do_not_depend_on_class_names_or_global_random_state():
    train = toy_train(600, problem="multiclass", groups=40)
    renamed = dataclasses.replace(
        train, y=train.y.map({"c0": "z", "c1": "a", "c2": "m"}), groups=train.groups.map(lambda g: f"g{99 - g}")
    )
    for build in (
        lambda t: stratified_kfold(t, k=5, repeats=1, seed=3),
        lambda t: group_kfold(t, k=5, repeats=2, stratified=True, seed=3),
    ):
        np.random.seed(0)
        first = build(train)
        np.random.seed(1)
        assert _same(first, build(renamed))


@pytest.mark.parametrize("group_labels", ["per_sample", "per_group"])
def test_group_kfold_keeps_groups_whole(group_labels):
    train = toy_train(900, problem="binary", groups=60, group_labels=group_labels)
    splits = group_kfold(train, k=8, repeats=2, stratified=True, seed=1)
    check_inner_splits(splits, train)
    assert (splits.n_folds, splits.repeats) == (8, 2)
    _validated_once_per_repeat(splits, np.arange(900))
    for fold in splits.folds:
        assert not set(train.groups.iloc[fold.fit]) & set(train.groups.iloc[fold.validate])


def test_group_kfold_caps_the_folds_at_the_number_of_groups():
    train = toy_train(300, problem="regression", groups=5)
    splits = group_kfold(train, k=8, repeats=3, stratified=False, seed=1)
    assert (splits.n_folds, splits.repeats, len(splits.folds)) == (5, 1, 5)


def test_units_stay_whole_on_a_task_without_groups():
    train = toy_train(600, problem="binary", units=50)
    splits = DefaultValidation()(train, seed=2)
    check_inner_splits(splits, train)
    for fold in splits.folds:
        assert not set(train.units.iloc[fold.fit]) & set(train.units.iloc[fold.validate])


@pytest.mark.parametrize("temporal", ["blocked", "forward"])
@pytest.mark.parametrize("key", ["units", "groups"])
def test_a_unit_or_group_that_a_cut_in_time_passes_through_is_not_fitted_where_it_is_validated(temporal, key):
    """A unit of a temporal task can be a cell of a place and a year, and a block of the inner folds ends in a year."""
    train = toy_train(600, problem="regression", time="datetime", outer={"n_repeats": 3, "test_fraction": 0.2})
    order = np.argsort(np.argsort(train.time.to_numpy(), kind="stable"), kind="stable")
    cells = pd.Series(order // 35, index=train.y.index, name=key)  # 35 rows in a row along the time: a cell
    train = dataclasses.replace(train, **{key: cells})
    splits = DefaultValidation(folds=4, temporal=temporal)(train, seed=2)

    check_inner_splits(splits, train)
    cut_through = 0
    for fold in splits.folds:
        validated = set(cells.iloc[fold.validate])
        assert not validated & set(cells.iloc[fold.fit])
        cut_through += sum(len(cells[cells == cell]) > (cells.iloc[fold.validate] == cell).sum() for cell in validated)
    assert cut_through, "the case has cells that a cut passes through"
    assert min(len(fold.fit) for fold in splits.folds) > 100, "only the cells at a cut are lost"


def test_blocked_folds_are_the_blocks_of_beyondarena():
    from tabarena.legacy.benchmark.exec_models.autogluon_utils import split_time_index_into_intervals

    train = toy_train(1000, time="numeric")
    splits = blocked_folds(train, k=8, gap=None, keep_apart=None)
    check_inner_splits(splits, train)
    legacy, n_blocks = split_time_index_into_intervals(time_data=train.time, goal_n_intervals=8)
    assert splits.n_folds == n_blocks == 8 and splits.kind == "blocked"
    for block, fold in enumerate(splits.folds):
        assert np.array_equal(fold.validate, np.flatnonzero(legacy.to_numpy() == block))
        assert len(fold.fit) + len(fold.validate) == 1000  # fits on every other row, newer ones included


def test_blocked_folds_never_have_more_blocks_than_distinct_times():
    train = toy_train(300, time="numeric")
    train = dataclasses.replace(train, time=train.time // 40)  # three distinct times
    assert blocked_folds(train, k=8, gap=None, keep_apart=None).n_folds == 3


def test_gap_in_steps_leaves_the_neighbouring_times_out():
    train = toy_train(600, time="numeric", gap=2, gap_unit="steps")
    splits = blocked_folds(train, k=4, gap=2, keep_apart=None)
    check_inner_splits(splits, train)
    time = train.time.to_numpy()
    for fold in splits.folds:
        lo, hi = time[fold.validate].min(), time[fold.validate].max()
        outside = np.setdiff1d(np.arange(600), fold.validate)
        expected = outside[(time[outside] < lo - 2) | (time[outside] > hi + 2)]
        assert np.array_equal(fold.fit, expected)


def test_calendar_gap_on_datetimes():
    train = toy_train(720, time="datetime", gap=5, gap_unit="hours")
    splits = blocked_folds(train, k=4, gap=5, keep_apart=None)
    for fold in splits.folds:
        lo, hi = train.time.iloc[fold.validate].min(), train.time.iloc[fold.validate].max()
        fit_time = train.time.iloc[fold.fit]
        assert ((fit_time < lo - pd.Timedelta(5, unit="h")) | (fit_time > hi + pd.Timedelta(5, unit="h"))).all()
        # exactly the rows at that distance are left out, no more
        kept = (train.time < lo - pd.Timedelta(5, unit="h")) | (train.time > hi + pd.Timedelta(5, unit="h"))
        assert len(fold.fit) == int(kept.sum())


def test_entities_of_the_validation_rows_leave_the_fit_side():
    train = toy_train(800, time="numeric", entities=40)
    apart = blocked_folds(train, k=4, gap=None, keep_apart="entity")
    together = blocked_folds(train, k=4, gap=None, keep_apart=None)
    for fold, other in zip(apart.folds, together.folds, strict=True):
        assert not set(train.entities.iloc[fold.fit]) & set(train.entities.iloc[fold.validate])
        assert 0 < len(fold.fit) < len(other.fit)
    everywhere = dataclasses.replace(train, entities=pd.Series(np.arange(800) % 40))  # each entity at every time
    with pytest.raises(ValueError, match="leaves no row to fit on"):
        blocked_folds(everywhere, k=4, gap=None, keep_apart="entity")


def test_forward_windows_validate_only_newer_rows():
    train = toy_train(1000, time="numeric", gap=1, gap_unit="steps")
    splits = forward_windows(train, n=4, test_fraction=0.1, gap=1, keep_apart=None)
    check_inner_splits(splits, train)
    assert splits.kind == "forward" and splits.n_folds == 4
    time = train.time.to_numpy()
    for fold in splits.folds:
        assert time[fold.fit].max() < time[fold.validate].min() - 1
        assert abs(len(fold.validate) - 100) <= 3
    assert time[splits.folds[-1].validate].max() == time.max()
    validated = np.concatenate([f.validate for f in splits.folds])
    assert len(validated) == len(set(validated)) and len(validated) < 1000  # the oldest rows are never validated


def test_forward_windows_keep_a_block_that_is_only_fitted():
    train = toy_train(400, time="numeric")
    assert forward_windows(train, n=4, test_fraction=0.25, gap=None, keep_apart=None).n_folds == 3
    assert forward_windows(train, n=4, test_fraction=0.6, gap=None, keep_apart=None).n_folds == 1


def test_default_validation_follows_the_regime():
    iid = toy_train(900, problem="multiclass")
    assert DefaultValidation()(iid, seed=1).kind == "kfold"
    assert len(DefaultValidation()(iid, seed=1).folds) == 8
    grouped = toy_train(900, groups=30)
    for fold in DefaultValidation()(grouped, seed=1).folds:
        assert not set(grouped.groups.iloc[fold.fit]) & set(grouped.groups.iloc[fold.validate])
    temporal = toy_train(900, time="datetime", gap=2, gap_unit="hours", outer={"n_repeats": 3, "test_fraction": 0.1})
    blocked = DefaultValidation()(temporal, seed=1)
    assert (blocked.kind, blocked.n_folds, blocked.repeats) == ("blocked", 8, 1)
    forward = DefaultValidation(temporal="forward")(temporal, seed=1)
    assert (forward.kind, forward.n_folds) == ("forward", 3)
    # The default leaves no gap around a validation block, as BeyondArena's blocked folds; the gap is an ablation.
    assert all(len(fold.fit) + len(fold.validate) == 900 for fold in blocked.folds)
    with_gap = DefaultValidation(gap=True)(temporal, seed=1)
    check_inner_splits(with_gap, temporal)
    assert sum(len(f.fit) for f in with_gap.folds) < sum(len(f.fit) for f in blocked.folds)


def test_tiny_rule():
    assert tiny_rule(toy_train(500), 8) == (5, 5)
    assert tiny_rule(toy_train(501), 8) == (8, 1)
    assert tiny_rule(toy_train(2000, groups=100, group_labels="per_group"), 8) == (5, 5)
    assert tiny_rule(toy_train(2000, groups=100, group_labels="per_sample"), 8) == (8, 1)
    tiny = DefaultValidation()(toy_train(300, problem="multiclass"), seed=1)
    assert (tiny.n_folds, tiny.repeats, len(tiny.folds)) == (5, 5, 25)
    temporal = DefaultValidation()(toy_train(300, time="numeric"), seed=1)
    assert (temporal.n_folds, temporal.repeats) == (5, 1)
    stated = DefaultValidation(small_up_to=300, small_repeats=2)
    assert [(s.n_folds, s.repeats) for s in (stated(toy_train(n), seed=1) for n in (300, 301))] == [(5, 2), (8, 1)]


@pytest.mark.parametrize("regime", [{}, {"groups": 30}, {"time": "numeric"}])
def test_rare_class_rule(regime):
    train = toy_train(600, problem="multiclass", rare=(1, 1), **regime)
    lone = rare_class_rows(train)
    assert lone.tolist() == [0, 1]
    drop = DefaultValidation()(train, seed=1)
    check_inner_splits(drop, train)
    assert drop.dropped.tolist() == [0, 1]
    assert not np.isin([0, 1], np.concatenate([np.concatenate([f.fit, f.validate]) for f in drop.folds])).any()
    assert max(p.max() for pair in drop.pairs() for p in pair) == 597
    fit_only = DefaultValidation(rare="fit_only")(train, seed=1)
    check_inner_splits(fit_only, train)
    assert fit_only.dropped is None
    for fold in fit_only.folds:
        assert not np.isin([0, 1], fold.validate).any()
    assert all(np.isin([0, 1], fold.fit).all() for fold in fit_only.folds) or regime.get("time")
    validate = DefaultValidation(rare="validate")(train, seed=1)
    assert validate.dropped is None
    assert np.isin([0, 1], np.concatenate([f.validate for f in validate.folds])).all()


def test_a_class_in_one_group_is_rare_however_many_rows_it_has():
    train = toy_train(600, problem="multiclass", groups=30, rare=(12,))
    assert rare_class_rows(train).tolist() == list(range(12))
    assert rare_class_rows(toy_train(600, problem="multiclass", rare=(12,))).tolist() == []
    assert rare_class_rows(toy_train(600, problem="regression")).tolist() == []


def test_kfold_holdout_model_oof_and_no_validation():
    iid = toy_train(1000, problem="multiclass", rare=(1,))
    kfold = KFold(k=4, repeats=2)(iid, seed=1)
    assert (kfold.n_folds, kfold.repeats, kfold.dropped.tolist()) == (4, 2, [0])
    holdout = Holdout(fraction=0.2)(iid, seed=1)
    check_inner_splits(holdout, iid)
    assert (holdout.kind, holdout.n_folds, len(holdout.folds[0].validate)) == ("holdout", 1, 200)
    grouped = toy_train(1000, groups=50)
    held = Holdout(fraction=0.2)(grouped, seed=1)
    check_inner_splits(held, grouped)
    assert 150 <= len(held.folds[0].validate) <= 200
    temporal = toy_train(1000, time="numeric", gap=1, gap_unit="steps")
    newest = Holdout(fraction=0.2)(temporal, seed=1)
    time = temporal.time.to_numpy()
    assert time[newest.folds[0].validate].max() == time.max()
    # The fit rows end one step before the validated ones: a holdout leaves no gap, as the default folds.
    assert time[newest.folds[0].fit].max() == time[newest.folds[0].validate].min() - 1
    assert NoValidation()(iid, seed=1) is None
    assert ModelOOF()(iid, seed=1).kind == "model_oof"
    assert ModelOOF()(grouped, seed=1).kind == "kfold"
    check_inner_splits(ModelOOF()(iid, seed=1), iid)


@pytest.mark.parametrize("regime", [{}, {"groups": 50}, {"time": "numeric"}])
def test_holdout_above_validates_on_folds_up_to_its_rows_and_on_one_holdout_above(regime):
    rule = HoldoutAbove(rows=1000, fraction=0.2, folds=5)
    small, large = toy_train(1000, **regime), toy_train(1001, **regime)
    assert _same(rule(small, seed=1), DefaultValidation(folds=5)(small, seed=1))
    assert _same(rule(large, seed=1), Holdout(fraction=0.2)(large, seed=1))
    assert rule(large, seed=1).n_folds == 1
    check_inner_splits(rule(large, seed=1), large)
    # the tiny rule of the default folds holds below the rows
    tiny = rule(toy_train(300), seed=1)
    assert (tiny.n_folds, tiny.repeats) == (5, 5)


def test_stop_rows_come_from_the_fit_side():
    for train in (toy_train(900, problem="multiclass"), toy_train(900, groups=40), toy_train(900, time="numeric")):
        plain = DefaultValidation()(train, seed=1)
        splits = DefaultValidation(stop_fraction=0.1)(train, seed=1)
        check_inner_splits(splits, train)
        for fold, before in zip(splits.folds, plain.folds, strict=False):
            assert np.array_equal(np.sort(np.concatenate([fold.fit, fold.stop])), before.fit)
            assert 0 < len(fold.stop) <= round(0.1 * len(before.fit))
    time = train.time.to_numpy()
    assert all(time[f.stop].min() >= np.sort(time[np.concatenate([f.fit, f.stop])])[-len(f.stop)] for f in splits.folds)


def test_a_gap_that_leaves_no_row_to_fit_on_is_dropped_and_the_folds_say_so():
    # 600 hourly rows and a gap of 600 hours: every row outside a block lies within the gap of the block.
    train = toy_train(600, time="datetime", gap=600, gap_unit="hours", outer={"n_repeats": 3, "test_fraction": 0.1})
    with pytest.raises(NoFitRowsError, match="leaves no row to fit on"):
        blocked_folds(train, k=8, gap=600, keep_apart=None)

    for splitter in (DefaultValidation(gap=True), DefaultValidation(gap=True, temporal="forward")):
        splits = splitter(train, seed=1)
        check_inner_splits(splits, train)
        assert splits.rules == (GAP_DROPPED,), splitter
    # The splitters that keep no gap drop none: the default, a holdout and folds by number.
    for splitter in (DefaultValidation(), DefaultValidation(temporal="forward"), Holdout(0.2), KFold(4)):
        splits = splitter(train, seed=1)
        check_inner_splits(splits, train)
        assert splits.rules == (), type(splitter).__name__
    blocked = DefaultValidation(gap=True)(train, seed=1)
    without = DefaultValidation()(train, seed=1)
    assert all(np.array_equal(a.fit, b.fit) for a, b in zip(blocked.folds, without.folds, strict=True))
    assert DefaultValidation(gap=True, stop_fraction=0.1)(train, seed=1).rules == (GAP_DROPPED,)

    fits = toy_train(900, time="datetime", gap=2, gap_unit="hours", outer={"n_repeats": 3, "test_fraction": 0.1})
    assert DefaultValidation(gap=True)(fits, seed=1).rules == (), "a gap that leaves rows to fit on is kept"
    tiny = toy_train(300, time="datetime", gap=300, gap_unit="hours")
    assert DefaultValidation(gap=True)(tiny, seed=1).rules == (TINY, GAP_DROPPED)
    assert DefaultValidation()(tiny, seed=1).rules == (TINY,)


def test_a_gap_that_leaves_a_fold_a_sliver_of_its_rows_or_costs_a_window_is_dropped():
    outer = {"n_repeats": 3, "test_fraction": 0.1}
    # 600 hourly rows in 8 blocks of 75: a gap of 88 hours on both sides leaves a middle fold 36 of its 525 rows.
    sliver = toy_train(600, time="datetime", gap=88, gap_unit="hours", outer=outer)
    smallest = min(len(fold.fit) for fold in blocked_folds(sliver, k=8, gap=88, keep_apart=None).folds)
    assert 0 < smallest < GAP_MIN_FIT_SHARE * 525
    assert DefaultValidation(gap=True)(sliver, seed=1).rules == (GAP_DROPPED,)
    kept = toy_train(600, time="datetime", gap=40, gap_unit="hours", outer=outer)
    with_gap = DefaultValidation(gap=True)(kept, seed=1)
    assert with_gap.rules == (), "a gap that takes a part of the rows of a fold is kept"
    assert min(len(fold.fit) for fold in with_gap.folds) < 525

    # With a gap of 179 hours the two older windows of three have no row to fit on.
    lost = toy_train(600, time="datetime", gap=179, gap_unit="hours", outer=outer)
    assert len(forward_windows(lost, n=3, test_fraction=0.1, gap=179, keep_apart=None).folds) == 1
    forward = DefaultValidation(gap=True, temporal="forward")(lost, seed=1)
    check_inner_splits(forward, lost)
    assert (forward.rules, forward.n_folds) == ((GAP_DROPPED,), 3)
    plain = DefaultValidation(temporal="forward")(lost, seed=1)
    assert (plain.rules, plain.n_folds) == ((), 3)

    small = toy_train(300, time="datetime", outer=outer)
    assert DefaultValidation(temporal="forward")(small, seed=1).rules == (), "forward windows have no tiny rule"
    assert DefaultValidation()(small, seed=1).rules == (TINY,)
    assert DefaultValidation()(toy_train(300), seed=1).rules == (TINY,)
    assert KFold(5, 5)(toy_train(300), seed=1).rules == (), "folds that were asked for are no rule"

    stuck = toy_train(800, time="numeric", entities=40)
    stuck = dataclasses.replace(stuck, entities=pd.Series(np.arange(800) % 5))  # each entity in every block
    with pytest.raises(NoFitRowsError):
        DefaultValidation()(stuck, seed=1)


def test_the_sides_of_a_fold_name_its_stop_rows_as_positions_among_the_kept_rows():
    train = toy_train(300, problem="multiclass")
    plain, stopped = DefaultValidation()(train, seed=1), DefaultValidation(stop_fraction=0.2)(train, seed=1)

    assert {len(side) for side in plain.sides()} == {2}
    assert {len(side) for side in stopped.sides()} == {3}
    for (fit, validate, stop), fold in zip(stopped.sides(), stopped.folds, strict=True):
        assert all(np.array_equal(given, held) for given, held in ((fit, fold.fit), (validate, fold.validate)))
        assert np.array_equal(stop, fold.stop)
    assert all(
        np.array_equal(a, b)
        for pair, side in zip(stopped.pairs(), stopped.sides(), strict=False)
        for a, b in zip(pair, side, strict=False)
    )

    dropped = dataclasses.replace(
        stopped,
        dropped=np.array([0, 1]),
        folds=tuple(
            Fold(fold.fit[fold.fit > 1], fold.validate[fold.validate > 1], fold.stop[fold.stop > 1])
            for fold in stopped.folds
        ),
    )
    for (fit, validate, stop), fold in zip(dropped.sides(), dropped.folds, strict=True):
        assert np.array_equal(stop, fold.stop - 2), "two dropped rows in front move every position by two"
        assert np.array_equal(fit, fold.fit - 2) and np.array_equal(validate, fold.validate - 2)


def test_check_inner_splits_refuses_broken_folds():
    train = toy_train(100, groups=10)
    good = DefaultValidation()(train, seed=1)
    fold = good.folds[0]
    broken = [
        Fold(np.append(fold.fit, fold.validate[0]), fold.validate),  # a row on both sides
        Fold(fold.fit, np.append(fold.validate, 100)),  # outside the train rows
        Fold(fold.fit, np.array([], dtype=int)),  # an empty side
    ]
    for bad in broken:
        with pytest.raises(ValueError):
            check_inner_splits(InnerSplits((bad, *good.folds[1:]), good.n_folds, good.n_rows, good.repeats), train)
    with pytest.raises(ValueError, match="twice in repeat"):
        check_inner_splits(InnerSplits((fold, fold, *good.folds[2:]), good.n_folds, good.n_rows, good.repeats), train)
    leaky = stratified_kfold(train, k=5, repeats=1, seed=1)
    with pytest.raises(ValueError, match="group or unit"):
        check_inner_splits(leaky, train)
    with pytest.raises(ValueError, match="dropped"):
        check_inner_splits(
            InnerSplits(good.folds, good.n_folds, good.n_rows, good.repeats, dropped=fold.fit[:1]), train
        )
    check_inner_splits(None, train)


@pytest.mark.parametrize("time", ["numeric", "datetime"])
def test_a_method_may_validate_a_temporal_task_on_random_folds_and_a_forward_window_looks_back(time):
    train = toy_train(600, time=time)
    check_inner_splits(DefaultValidation()(train, seed=1), train)
    check_inner_splits(stratified_kfold(train, k=5, repeats=1, seed=1), train)  # the method's own choice
    order = np.argsort(train.time.rank(method="first").to_numpy())
    oldest, newest = np.sort(order[:120]), np.sort(order[120:])
    with pytest.raises(ValueError, match="Forward window 0 fits rows that are not older"):
        check_inner_splits(InnerSplits((Fold(newest, oldest),), 1, len(train.y), kind="forward"), train)


def test_a_holdout_keeps_the_rows_of_a_validated_entity_out_of_its_fit_side():
    train = toy_train(600, entities=40)
    fold = Holdout(fraction=0.2)(train, seed=1).folds[0]
    entity = train.entities.to_numpy()
    assert len(fold.validate) and not np.isin(entity[fold.fit], entity[fold.validate]).any()


def test_a_holdout_validates_the_smallest_group_where_no_whole_group_fits_the_fraction():
    train = toy_train(500, groups=2)
    for seed in range(5):
        splits = Holdout(fraction=0.2)(train, seed=seed)
        check_inner_splits(splits, train)
        group = train.groups.to_numpy()
        (held,) = np.unique(group[splits.folds[0].validate])
        assert held == pd.Series(group).value_counts().idxmin()
        assert len(splits.folds[0].validate) > 0.2 * 500
    with pytest.raises(NoFitRowsError, match="one group"):
        Holdout(fraction=0.2)(toy_train(500, problem="regression", groups=1), seed=1)


def test_a_holdout_in_time_validates_the_newest_time_value_where_it_alone_exceeds_the_fraction():
    train = toy_train(600, time="numeric")
    years = pd.Series(np.minimum(train.time.to_numpy() // 50, 3.0), index=train.time.index)  # 4 values, each a quarter
    coarse = dataclasses.replace(train, time=years)
    with pytest.raises(NoFitRowsError):
        forward_windows(coarse, n=1, test_fraction=0.2, gap=None, keep_apart=None)
    splits = Holdout(fraction=0.2)(coarse, seed=1)
    check_inner_splits(splits, coarse)
    fold = splits.folds[0]
    assert (splits.kind, set(years.to_numpy()[fold.validate])) == ("holdout", {3.0})
    assert set(years.to_numpy()[fold.fit]) == {0.0, 1.0, 2.0}
    one = dataclasses.replace(train, time=pd.Series(1.0, index=train.time.index))
    with pytest.raises(NoFitRowsError, match="newest time value"):
        Holdout(fraction=0.2)(one, seed=1)
