"""StratifiedSubsample draws within the rows Data Foundry drew and keeps the structure of the task as it does."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from data_foundry.schema import TrainSampling
from data_foundry.task import TrainFrame

from tabarena.pipeline import ContainerSample, StratifiedSubsample, feature_rows
from tabarena.pipeline.checks import check_row_sampler


def _index(df: pd.DataFrame, *, default=None, sampling=None, unit=None, **roles):
    """The train index of a toy frame, with the draw of Data Foundry and its train sampling set by hand."""
    frame = TrainFrame.of(df, target="y", metric="roc_auc", problem_type="binary", **roles)
    index = frame.train_index()
    info = index.info if sampling is None else dataclasses.replace(index.info, train_sampling=sampling)
    changes = {"info": info, "default_rows": np.arange(len(df)) if default is None else np.asarray(default)}
    if unit is not None:
        changes["sampling_unit"] = frame.frame[unit]
    return dataclasses.replace(index, **changes)


def _daily(days: int, *, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.normal(size=days),
            "t": pd.Timestamp("2021-01-01") + pd.to_timedelta(np.arange(days), unit="D"),
            "y": rng.integers(0, 2, size=days),
        }
    )


def _draw(rows, bound: int, seed: int = 1) -> np.ndarray:
    return StratifiedSubsample(max_rows=bound)(rows, budget=None, seed=seed, ctx=None)


def test_the_draw_is_within_the_draw_of_data_foundry_and_follows_the_seed():
    rows = _index(_daily(900), default=np.arange(100, 900, 2))
    for bound in (10, 150, 399):
        picked = _draw(rows, bound)
        assert len(picked) == bound and np.isin(picked, rows.default_rows).all()
        assert np.array_equal(picked, _draw(rows, bound)), "the same seed gives the same rows"
        assert np.array_equal(picked, np.sort(picked))
    assert not np.array_equal(_draw(rows, 150, seed=1), _draw(rows, 150, seed=2))
    assert np.array_equal(_draw(rows, 400), rows.default_rows), "a draw within the bound is the sample"
    check_row_sampler(StratifiedSubsample(max_rows=150), [(rows, None)])


def test_a_temporal_task_keeps_its_newest_year():
    df = _daily(3 * 365)
    rows = _index(df, time="t")
    times = df["t"]
    cutoff = times.max() - pd.DateOffset(years=1)
    for seed in range(5):
        picked = _draw(rows, 200, seed)
        assert len(picked) == 200 and (times.iloc[picked] >= cutoff).all(), "the year holds enough rows"
    assert not np.array_equal(_draw(rows, 200, 1), _draw(rows, 200, 2)), "a random sample of the year"
    # the year holds fewer rows than the sample: extended back in time, the newest rows
    picked = _draw(rows, 500)
    assert np.array_equal(picked, np.arange(len(df) - 500, len(df)))
    # within the draw of Data Foundry: the newest year of that draw
    older = _index(df, time="t", default=np.arange(0, 2 * 365))
    picked = _draw(older, 100)
    assert np.isin(picked, older.default_rows).all()
    assert (times.iloc[picked] >= times.iloc[2 * 365 - 1] - pd.DateOffset(years=1)).all()
    # a task whose draw of Data Foundry is random gets random rows of its whole draw
    random = _index(df, time="t", sampling=TrainSampling(default="random", unit="rows"))
    assert (times.iloc[_draw(random, 200)] < cutoff).any()


def test_a_numeric_time_without_a_unit_keeps_the_newest_half():
    df = _daily(600)
    df["t"] = np.arange(600) // 10  # 60 steps of 10 rows, no unit
    rows = _index(df, time="t")
    for seed in range(5):
        picked = _draw(rows, 30, seed)
        assert len(picked) == 30 and (picked >= 300).all(), "a sample of the newest half"
    assert not np.array_equal(_draw(rows, 30, 1), _draw(rows, 30, 2)), "a random sample of the half"
    assert not np.array_equal(_draw(rows, 30, 1), np.arange(570, 600)), "not only the newest rows"
    assert np.array_equal(_draw(rows, 400), np.arange(200, 600)), "the half holds fewer: the newest rows"


def test_a_grouped_task_keeps_its_groups_whole():
    rng = np.random.default_rng(3)
    sizes = rng.integers(5, 40, size=60)
    df = pd.DataFrame(
        {"x": rng.normal(size=sizes.sum()), "g": np.repeat(np.arange(60), sizes), "y": rng.integers(0, 2, sizes.sum())}
    )
    default = np.flatnonzero(df["g"].to_numpy() < 45)  # the draw of Data Foundry keeps the groups whole
    rows = _index(df, group="g", default=default)
    groups = df["g"].to_numpy()
    for seed in range(10):
        picked = _draw(rows, 300, seed)
        assert len(picked) <= 300 and np.isin(picked, default).all()
        taken = set(groups[picked])
        assert len(taken) >= 2
        assert all((groups[picked] == g).sum() == (groups == g).sum() for g in taken), seed
    check_row_sampler(StratifiedSubsample(max_rows=300), [(rows, None)])
    # one large group next to two small ones: two whole groups for every seed
    df = pd.DataFrame({"x": 0.0, "g": np.repeat([0, 1, 2], [300, 400, 800]), "y": np.arange(1500) % 2})
    rows = _index(df, group="g")
    for seed in range(10):
        picked = _draw(rows, 1_000, seed)
        assert sorted(set(df["g"].iloc[picked])) == [0, 1], seed


def test_a_task_sampled_by_time_value_keeps_whole_time_values():
    df = _daily(1_000)
    df["t"] = df["t"].dt.to_period("M").dt.to_timestamp()  # about 30 rows per month
    by_value = TrainSampling(default="random", unit="time_values")
    rows = _index(df, time="t", sampling=by_value, unit="t")
    months = df["t"].to_numpy()
    for seed in range(5):
        picked = _draw(rows, 200, seed)
        taken = set(months[picked])
        assert len(picked) <= 200 and len(taken) >= 2
        assert all((months[picked] == m).sum() == (months == m).sum() for m in taken), seed
    # newest year by whole time values: the newest months, each whole
    newest = _index(df, time="t", sampling=TrainSampling(default="newest_year", unit="time_values"), unit="t")
    picked = _draw(newest, 200)
    assert (df["t"].iloc[picked] >= df["t"].max() - pd.DateOffset(years=1)).all()
    # the two newest values do not fit together: the sample still holds two whole values
    sizes = [100, 600, 600]  # oldest first
    df = pd.DataFrame(
        {
            "x": 0.0,
            "t": np.repeat(pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]), sizes),
            "y": np.arange(sum(sizes)) % 2,
        }
    )
    rows = _index(df, time="t", sampling=TrainSampling(default="newest_year", unit="time_values"), unit="t")
    for seed in range(5):
        picked = _draw(rows, 1_000, seed)
        values = df["t"].iloc[picked]
        assert (
            values.nunique() == 2
            and values.value_counts().to_dict() == df["t"][df["t"].isin(values)].value_counts().to_dict()
        )


def test_the_feature_steps_are_fitted_on_the_draw_of_data_foundry():
    rows = _index(_daily(400), default=np.arange(0, 400, 2))
    picked = _draw(rows, 50)
    fit, model = feature_rows(StratifiedSubsample(max_rows=50), picked, rows.default_rows)
    assert np.array_equal(fit, rows.default_rows) and np.array_equal(fit[model], picked)
    fit, model = feature_rows(StratifiedSubsample(max_rows=500), rows.default_rows, rows.default_rows)
    assert np.array_equal(fit, rows.default_rows) and model is None
    fit, model = feature_rows(ContainerSample(), rows.default_rows, rows.default_rows)
    assert model is None
    with pytest.raises(ValueError, match="returned others"):
        feature_rows(StratifiedSubsample(max_rows=50), np.array([1, 2]), rows.default_rows)
