"""The suite of each element interface: what any element has to hold, default or contributed.

Every suite takes the element and the cases to try it on, and raises ``AssertionError`` with the rule that
broke. Two rules hold for every element: its randomness comes from the seed alone, and its output depends
on the data only through its content, so other class or group names change nothing.
"""

from __future__ import annotations

import dataclasses
import pickle
import random
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tabarena.pipeline.elements.features import TIME_KEY, UNIT_KEY, FeatureStep, FeatureSteps, _view, cells_of
from tabarena.pipeline.elements.validation import (
    GAP_DROPPED,
    DefaultValidation,
    _shift_time,
    check_inner_splits,
    rare_class_rows,
)
from tabarena.pipeline.post import fit_post, pooled_oof

if TYPE_CHECKING:
    from data_foundry.schema import RowBudget
    from data_foundry.task import TrainData, TrainIndex

    from tabarena.method import Validation
    from tabarena.pipeline.elements.calibration import Calibrator
    from tabarena.pipeline.elements.sampler import RowSampler
    from tabarena.pipeline.elements.validation import InnerSplits, ValidationSplitter
    from tabarena.pipeline.elements.weighting import Weighting


def check_row_sampler(
    sampler: RowSampler, cases: Iterable[tuple[TrainIndex, RowBudget | None]], ctx: Any = None
) -> None:
    """Unique positions inside the train side, within the row budget, seeded, with the sampling unit whole.

    A sample that the two smallest units fit holds whole units. The suite does not know the bound a sampler
    works under and reads the size of the sample as the room it had: a smaller sample may hold rows of any
    units. Missing values of the unit column are one unit. How many units a sample holds is a promise of the
    sampler and no rule here: the draw of Data Foundry (``ContainerSample``) is one whole group when a group
    is large against the row budget, and ``StratifiedSubsample`` holds two or more.

    A seeded sampler gives other rows under another seed where the sample shows that another one exists: rows
    were left out on a task without a unit, a unit is taken in part, a unit that was left out is no larger than
    one that was taken, or every unit is small against the sample. Where only larger units were left out, the
    sample can be the only set of whole units that fits, and every seed then gives it. The rows Data Foundry
    drew are the same for every seed under any sampler: a sampler with a rule gives them on the tasks its rule
    leaves alone (``StratifiedSubsample.above_classes``). A sampler that states ``within_draw`` returns rows of
    the draw of Data Foundry only.
    """
    for rows, budget in cases:

        def draw(seed: int, rows: Any = rows, budget: Any = budget) -> np.ndarray:
            return np.asarray(sampler(rows, budget=budget, seed=seed, ctx=ctx))

        picked = draw(1)
        n, cap = len(rows), budget.train if budget is not None and budget.train else len(rows)
        assert len(np.unique(picked)) == len(picked), "a sampler returns each position once"
        assert picked.size, "a sampler returns rows"
        assert picked.min() >= 0, "positions lie inside the train side"
        assert picked.max() < n, "positions lie inside the train side"
        assert len(picked) <= cap, f"{len(picked)} rows for a row budget of {cap}"
        if getattr(sampler, "within_draw", False):
            assert np.isin(picked, np.asarray(rows.default_rows)).all(), "a draw within Data Foundry's is of its rows"
        _seeded(lambda: draw(1), "the sampler")
        sizes = taken = None
        if rows.sampling_unit is not None:
            codes = pd.factorize(rows.sampling_unit.to_numpy(), use_na_sentinel=False)[0]
            sizes = np.bincount(codes)
            taken = np.bincount(codes[picked], minlength=len(sizes))
        own_draw = not np.array_equal(picked, np.asarray(rows.default_rows))
        if sampler.seeded and own_draw and len(picked) < n and _another_sample_exists(sizes, taken):
            assert any(not np.array_equal(picked, draw(seed)) for seed in range(2, 18)), (
                "a seeded sampler follows its seed"
            )
        if not sampler.seeded:
            assert np.array_equal(picked, draw(2)), "a sampler that is not seeded gives the same rows for every seed"
        if sizes is not None and len(sizes) >= 2 and np.sort(sizes)[:2].sum() <= len(picked):
            assert (taken[taken > 0] == sizes[taken > 0]).all(), "the sampling unit is taken whole"
        assert np.array_equal(picked, draw(1, rows=_relabelled(rows))), "other class or unit names give the same rows"


def _another_sample_exists(sizes: np.ndarray | None, taken: np.ndarray | None) -> bool:
    """Whether a sample that left rows out shows a second sample of its shape; rows per unit, and those taken.

    A second sample is seen where a unit is taken in part, or where a unit that was left out is no larger than
    one that was taken. That misses some: a sampler that takes the smallest units for every seed passes next to
    a unit that is large against the sample. Asking for more than this fails the default sampler on layouts
    where it draws the larger unit for few seeds.
    """
    if sizes is None or sizes.max() * 4 <= taken.sum():
        return True
    whole, left = (taken == sizes) & (taken > 0), taken == 0
    in_part = (taken > 0) & ~whole
    return bool(in_part.any() or (whole.any() and left.any() and sizes[left].min() <= sizes[whole].max()))


def check_validation_splitter(splitter: ValidationSplitter, cases: Iterable[TrainData]) -> None:
    """Disjoint sides, whole groups, the gap and the entity rule on temporal tasks, dropped rows in no fold."""
    for train in cases:
        folds = splitter(train, seed=1)
        if folds is None:
            continue
        try:
            check_inner_splits(folds, train)
        except ValueError as err:
            raise AssertionError(str(err)) from err
        _seeded(lambda train=train: _positions(splitter(train, seed=1)), "the splitter")
        again = splitter(_relabelled(train), seed=1)
        assert _same(_positions(folds), _positions(again)), "other class or group names give the same folds"
        roles = train.info.column_roles
        if train.time is not None and getattr(splitter, "gap", False) and roles.gap and GAP_DROPPED not in folds.rules:
            for fold in folds.folds:
                assert not _in_gap(train, fold.fit, fold.validate).any(), "a fit row lies within the gap of its fold"
        if train.entities is not None and train.time is not None and getattr(splitter, "keep_entities_apart", False):
            entity = train.entities.to_numpy()
            for fold in folds.folds:
                assert not np.isin(entity[fold.fit], entity[fold.validate]).any(), (
                    "an entity is on both sides of a fold"
                )
        if isinstance(splitter, DefaultValidation) and splitter.rare == "drop":
            dropped = np.array([], dtype=int) if folds.dropped is None else np.sort(folds.dropped)
            rare = np.sort(rare_class_rows(train, min_rows=splitter.rare_min_rows))
            assert np.array_equal(dropped, rare), (
                "under the default rule the dropped rows are those of the rare classes"
            )


def check_feature_step(step: FeatureStep, cases: Iterable[TrainData]) -> None:
    """Named columns exist, the scope holds, the index is kept, odd values do not raise, the state grows as declared.

    A step with a row encoder is given the cells of the rows it is tried on, as a run gives them: the encoder's
    output for the rows as the task ships them, with the step's columns as the step is handed them.
    """
    ran = False
    for train in cases:
        named = step.consumes(train.info)
        assert set(named) <= set(train.X.columns), "a step names only columns its task has"
        columns = [c for c in named if c in train.X.columns]
        added = step.adds(train.info)
        assert not set(added) & set(train.X.columns), "a step adds only columns its task does not have"
        if (not columns and not added) or step.scope == "fold":
            continue
        ran = True
        X, n, info = _view(step, train.X[columns], train), len(train.X), train.info

        def fit(frame: pd.DataFrame, train: Any = train) -> object:
            return step.fit(frame, train.info, **cells_of(step, frame, train.X, train.info))

        def transform(frame: pd.DataFrame, state: object, train: Any = train) -> pd.DataFrame:
            return step.transform(frame, state, **cells_of(step, frame, train.X, train.info))

        state = fit(X)
        out = transform(X, state)
        assert out.index.equals(X.index), "the output is on the index of the input"
        assert set(added) <= set(out.columns), "a step writes the columns it says it adds"
        assert not {UNIT_KEY, TIME_KEY} & set(train.X.columns), "a task column has a reserved name"
        _seeded(lambda X=X, fit=fit, transform=transform: transform(X, fit(X)), "the step")
        half, shared = np.arange(n // 2), np.arange(n // 4, n // 2)
        if step.scope in ("value", "row"):
            first = step.transform(X.iloc[half], step.fit(X.iloc[half], info))
            other = np.arange(n // 4, n)
            second = step.transform(X.iloc[other], step.fit(X.iloc[other], info))
            assert _same(first.iloc[shared], second.loc[first.index[shared]]), (
                f"a {step.scope} step gives a row the same output whatever other rows it is built on"
            )
        elif step.reads_unit_rows:
            units = X[UNIT_KEY].to_numpy()
            inside = np.isin(units, pd.unique(units)[::2])
            alone = step.transform(X.loc[inside], state)
            assert _same(alone, out.loc[inside]), "a step that reads unit rows does not change with other units"
        else:
            assert _same(transform(X.iloc[shared], state), out.iloc[shared]), "a split step transforms row by row"
            one = transform(X.iloc[[n // 3]], state)
            assert _same(one, out.iloc[[n // 3]]), "a split step transforms row by row"
        odd = transform(_odd_values(X), state)
        assert len(odd) == len(X), "unseen categories, missing values and empty strings give a row each"
        if step.state_growth == "none" and step.scope == "split":
            small = len(pickle.dumps(fit(X.iloc[half])))
            assert len(pickle.dumps(state)) <= 1.2 * small + 1024, (
                "the state grows with the rows, against its declaration"
            )
        encoder = step.encoder()
        if encoder is not None:
            read = [c for c in encoder.reads(info) if c in train.X.columns]
            first = encoder.encode(train.X.iloc[half][read], columns)
            second = encoder.encode(train.X.iloc[shared][read], columns)
            near = (np.allclose(first[c][shared], second[c], rtol=1e-2, atol=1e-2) for c in columns)
            assert all(near), "a row encoder gives a row the same output whatever other rows it is given with"
    assert ran, "no case has a column the step consumes or adds"


def check_weighting(weighting: Weighting, cases: Iterable[TrainData]) -> None:
    """Weights pass to a method that uses them; otherwise the fit rows are redrawn in proportion to them."""
    uses, ignores = SimpleNamespace(uses_sample_weight=True), SimpleNamespace(uses_sample_weight=False)
    for train in cases:
        passed = weighting(train, uses, seed=1)
        assert passed.X.equals(train.X), "rows pass unchanged to a method that uses weights"
        if train.sample_weight is None:
            assert weighting(train, ignores, seed=1).X.equals(train.X), "rows without weights pass unchanged"
            continue
        assert passed.sample_weight.equals(train.sample_weight), "weights pass unchanged to a method that uses them"
        drawn = weighting(train, ignores, seed=1)
        assert drawn.sample_weight is None, "a method that ignores weights gets none"
        assert drawn.X.index.isin(train.X.index).all(), "resampled rows come from the fit rows"
        assert drawn.y.equals(train.y.loc[drawn.y.index]), "a resampled row keeps its label"
        _seeded(lambda train=train: weighting(train, ignores, seed=1).X.index.to_numpy(), "the weighting")
        counts = np.zeros(len(train.y))
        for seed in range(20):
            np.add.at(counts, train.X.index.get_indexer(weighting(train, ignores, seed=seed).X.index), 1)
        weights = train.sample_weight.to_numpy(dtype=float)
        expected = 20 * len(weights) * weights / weights.sum()
        heavy, light = weights >= np.median(weights), weights < np.median(weights)
        for part in (heavy, light):
            assert abs(counts[part].sum() - expected[part].sum()) < 0.1 * expected.sum(), (
                "resampled counts are in proportion to the weights"
            )


def check_calibrator(calibrator: Calibrator, cases: Iterable[tuple[TrainData, Validation]]) -> None:
    """Valid probabilities out, and no change unless the trigger holds and held-out validated rows show a gain."""
    _check_post(calibrator, cases, "calibration")


def check_decision_rule(rule: Calibrator, cases: Iterable[tuple[TrainData, Validation]]) -> None:
    """Labels from the class set out, and no change unless the trigger holds and held-out validated rows show a gain."""
    _check_post(rule, cases, "decision")


def _check_post(element: Calibrator, cases: Iterable[tuple[TrainData, Validation]], name: str) -> None:
    from tabarena.metrics.task_scorer import fast_scorer

    acted = False
    for train, validation in cases:
        pred, info = pooled_oof(validation), train.info
        scorer = fast_scorer(train.scorer.on(pred.index))
        triggered = element.triggered(info, pred, scorer) and len(pred.index) >= element.min_rows
        if triggered:
            out = element.transform(pred, element.fit(pred, scorer, info))
            assert out.index.equals(pred.index), "the output is for the rows of the input"
            if out.kind == "proba":
                assert np.isfinite(out.values).all(), "probabilities are finite"
                assert (out.values >= 0).all(), "probabilities are not negative"
                assert np.allclose(out.values.sum(axis=1), 1.0, atol=1e-4), "probabilities sum to one"
            else:
                assert set(np.unique(out.values)) <= set(info.classes), "labels come from the class set"
        elements = {"calibration": None, "decision": None, name: element}
        post = fit_post(validation=validation, train=train, seed=1, **elements)
        entry = post.report[name]
        assert fit_post(validation=validation, train=train, seed=1, **elements).report == post.report, (
            "the same seed gives the same decision"
        )
        assert entry["triggered"] == triggered, "an element acts only when its trigger holds"
        if entry["kept"]:
            acted = True
            assert entry["error_after"] < entry["error_before"], "an element is kept only when the error drops"
        else:
            assert name not in post.params, "an element that shows no gain is left out"
    assert acted, "no case shows the element at work: add one where it helps"


def _seeded(make: Callable[[], Any], what: str) -> None:
    """Assert that ``make`` gives the same output under two global random states."""
    outputs = []
    for state in (0, 1):
        random.seed(state)
        np.random.seed(state)
        outputs.append(make())
    assert _same(outputs[0], outputs[1]), (
        f"{what} depends on a global random state: its randomness has to come from the seed"
    )


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, pd.DataFrame):
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            return False
        numeric = a.select_dtypes("number").columns
        close = np.allclose(
            a[numeric].to_numpy(float), b[numeric].to_numpy(float), rtol=1e-5, atol=1e-6, equal_nan=True
        )
        rest = a.columns.difference(numeric)
        return bool(close and (a[rest].astype(str).to_numpy() == b[rest].astype(str).to_numpy()).all())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return np.array_equal(np.asarray(a), np.asarray(b))


def _positions(folds: InnerSplits | None) -> list:
    if folds is None:
        return []
    dropped = np.array([], dtype=int) if folds.dropped is None else np.sort(folds.dropped)
    return [dropped, *[side for fold in folds.folds for side in (np.sort(fold.fit), np.sort(fold.validate))]]


def _relabelled(data: Any) -> Any:
    """A copy with other names for classes, groups, units and entities, in another sort order."""
    changes = {}
    for name in ("groups", "units", "entities", "sampling_unit"):
        keys = getattr(data, name, None)
        if keys is not None:  # one new name per key, missing ones included: no two keys share a name
            codes, uniques = pd.factorize(keys.to_numpy(), use_na_sentinel=False)
            changes[name] = pd.Series([f"k{len(uniques) - code:012d}" for code in codes], index=keys.index)
    info = data.info
    if info.classes is not None:
        names = {c: f"z{len(info.classes) - i:04d}" for i, c in enumerate(info.classes)}
        changes["y"] = data.y.map(names)
        changes["info"] = dataclasses.replace(info, classes=tuple(sorted(names.values())))
    return dataclasses.replace(data, **changes)


def _in_gap(train: TrainData, fit: np.ndarray, validate: np.ndarray) -> np.ndarray:
    """Per fit row: whether its time lies within the task's gap before or after the validation rows."""
    roles, time = train.info.column_roles, train.time
    lo, hi = time.iloc[validate].min(), time.iloc[validate].max()
    fit_time = time.iloc[fit]
    if roles.gap_unit == "steps":
        distinct = np.sort(time.dropna().unique())
        code = pd.Series(np.searchsorted(distinct, fit_time.to_numpy()), index=fit_time.index)
        first, last = np.searchsorted(distinct, lo), np.searchsorted(distinct, hi)
        return ((code >= first - roles.gap) & (code <= last + roles.gap)).to_numpy()
    unit = getattr(roles, "time_unit", None)
    older = _shift_time(time.to_numpy(), lo, -roles.gap, roles.gap_unit, time_unit=unit)
    newer = _shift_time(time.to_numpy(), hi, roles.gap, roles.gap_unit, time_unit=unit)
    return ((fit_time >= older) & (fit_time <= newer)).to_numpy()


def _odd_values(X: pd.DataFrame) -> pd.DataFrame:
    """The frame with a missing value, an unseen category and an empty string in its first rows."""
    out = X.copy()
    for col in out.columns.drop([UNIT_KEY, TIME_KEY], errors="ignore"):
        dtype, at = out[col].dtype, out.columns.get_loc(col)
        if isinstance(dtype, pd.CategoricalDtype):
            out[col] = out[col].cat.add_categories(["__unseen__"])
            out.iloc[0, at] = "__unseen__"
            out.iloc[1, at] = np.nan
        elif pd.api.types.is_bool_dtype(dtype):
            continue
        elif pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_datetime64_any_dtype(dtype):
            out.iloc[1, at] = np.nan if dtype.kind != "i" else out.iloc[1, at]
        else:
            out.iloc[0, at] = ""
            out.iloc[1, at] = None
            out.iloc[2, at] = "__unseen__ value"
    return out


def steps_of(features: FeatureSteps) -> list[FeatureStep]:
    """The steps of a :class:`FeatureSteps`, for a test that runs :func:`check_feature_step` on each."""
    return [step for _, step in features.steps]
