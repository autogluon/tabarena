"""The feature steps, their mechanics and the feature cache."""

from __future__ import annotations

import dataclasses
import fnmatch
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from tabarena.pipeline import (
    DEFAULT_FEATURES,
    NO_FEATURES,
    DatetimeParts,
    FeatureCache,
    FeatureStep,
    FeatureSteps,
    GroupContext,
    GroupKey,
    SmilesDescriptors,
    SpectrumBasic,
    TfidfText,
    Types,
    build_dataset_entries,
    build_split_entries,
    element,
    ref_of,
)
from tabarena.pipeline.elements.features import GROUP_KEY, clean_text, group_key_codes
from tabarena.pipeline.feature_cache import SECONDS_KEY
from tests.tabarena.pipeline.toy import as_test, rows_of, toy_data

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"]


def _text(n: int, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series([" ".join(rng.choice(WORDS, size=rng.integers(2, 9))) for _ in range(n)], dtype="string")


def _frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "flag": rng.choice([3.5, np.nan], size=n),
            "level": pd.Categorical(
                rng.choice(["low", "mid", "high"], size=n), categories=["low", "mid", "high"], ordered=True
            ),
            "note": _text(n, seed),
            "when": pd.Timestamp("2021-03-05") + pd.to_timedelta(rng.integers(0, 10**7, n), unit="s"),
            "copy": 0.0,
        }
    ).assign(copy=lambda d: d["num"])


def test_types_makes_booleans_and_drops_constant_and_copied_columns():
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "two": rng.choice([10, 20], size=n),
            "one_or_missing": rng.choice([7.0, np.nan], size=n),
            "constant": 1.0,
            "all_missing": np.nan,
            "truth": rng.choice([True, False], size=n),
            "pair": pd.Categorical(rng.choice(["no", "yes"], size=n)),
            "level": pd.Categorical(rng.choice(["a", "b", "c"], size=n), categories=["c", "b", "a"], ordered=True),
        }
    )
    X["num_copy"] = X["num"]
    X["level_renamed"] = X["level"].cat.rename_categories({"a": "x", "b": "y", "c": "z"})
    train = toy_data(X)
    fitted, out = FeatureSteps((("types", Types()),)).fit_transform(train)
    assert list(out.X.columns) == ["num", "two", "one_or_missing", "truth", "pair", "level"]
    assert out.X["two"].dtype == "int8" and (out.X["two"] == (X["two"] == 20)).all()
    assert (out.X["one_or_missing"] == X["one_or_missing"].notna()).all() and out.X["truth"].dtype == "int8"
    assert out.X["pair"].dtype == X["pair"].dtype  # a category column is not touched
    assert out.X["level"].dtype == X["level"].dtype and out.X["level"].cat.ordered
    assert fitted.n_features_in == 10 and fitted.n_features_out == 6

    other = X.assign(two=[10, 20, 30, None] * 50, level=X["level"])
    seen = fitted.transform(as_test(toy_data(other))).X
    assert seen["two"].tolist() == [0, 1, 0, 0] * 50  # an unseen and a missing value are 0
    as_before = dataclasses.replace(DEFAULT_FEATURES["types"], categories=True)
    out = FeatureSteps((("types", as_before),)).fit_transform(train)[1]
    assert out.X["pair"].dtype == "int8" and (out.X["pair"] == (X["pair"] == "yes")).all()


def test_types_hands_numeric_columns_on_in_numpy_dtypes():
    n = 6
    X = pd.DataFrame(
        {
            "count": pd.array([1, 5, None, 3, 2, 8], dtype="Int64"),
            "length": pd.array([4, 9, 2, 7, 1, 3], dtype="Int64"),
            "unsigned": np.array([3, 1, 4, 1, 5, 9], dtype="uint32"),
            "huge": np.array([2**64 - 1, 0, 1, 2, 3, 4], dtype="uint64"),
            "share": pd.array([0.5, None, 0.25, 1.0, 0.0, 0.75], dtype="Float32"),
            "num": np.arange(n, dtype="float32"),
        }
    )
    out = FeatureSteps((("types", Types()),)).fit_transform(toy_data(X))[1].X
    assert out["count"].dtype == "float64" and np.isnan(out["count"].iloc[2])
    assert out["count"].drop(index=out.index[2]).tolist() == [1, 5, 3, 2, 8]
    assert out["length"].dtype == "int64" and out["length"].tolist() == [4, 9, 2, 7, 1, 3]
    assert out["unsigned"].dtype == "int64" and out["unsigned"].tolist() == [3, 1, 4, 1, 5, 9]
    assert out["huge"].dtype == "float64"  # out of the range of int64
    assert out["share"].dtype == "float64" and np.isnan(out["share"].iloc[1])
    assert out["num"].dtype == "float32"  # a NumPy dtype is kept


def test_text_step_equals_skrub_string_encoder_on_cleaned_text():
    skrub = pytest.importorskip("skrub")
    X = pd.DataFrame({"note": _text(400), "tiny": pd.Series(["aa", "ab", None, "ba"] * 100, dtype="string")})
    X.loc[3, "note"] = None
    X.loc[4, "note"] = "  Ｆｕｌｌ\x00 Width\tTEXT  "
    train = toy_data(X)
    step = TfidfText()
    fitted, out = FeatureSteps((("text", step),)).fit_transform(rows_of(train, np.arange(300)))
    test = fitted.transform(as_test(rows_of(train, np.arange(300, 400)))).X
    tiny = [c for c in out.X.columns if c.startswith("tiny.")]
    assert list(out.X.columns[:2]) == ["note.00", "note.01"] and out.X.shape[1] == 32 + len(tiny)
    assert tiny[0] == "tiny.00" and len(tiny) == 12  # too few terms for an SVD: the TF-IDF columns themselves
    assert (out.X.dtypes == "float32").all()
    assert clean_text(X["note"].iloc[[3, 4]]).tolist() == ["na", "full width text"]
    for col in ("note", "tiny"):
        encoder = skrub.StringEncoder(n_components=32, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = encoder.fit_transform(clean_text(X[col].iloc[:300]).rename(col))
            expected_test = encoder.transform(clean_text(X[col].iloc[300:]).rename(col))
        ours = out.X[[c for c in out.X.columns if c.startswith(f"{col}.")]]
        # skrub computes the SVD in single precision: its components move by its rounding where two singular
        # values lie close together, and its components without a singular value hold noise of 1e-8. The two
        # strings that occur once and share no n-gram ("na", "full width text") have the same singular value,
        # so their two components are any basis of one plane: the squared length in it is what both agree on.
        tied = [12, 13] if col == "note" else []
        rest = [i for i in range(ours.shape[1]) if i not in tied]
        for mine, theirs in ((ours, expected), (test[ours.columns], expected_test)):
            mine, theirs = mine.to_numpy(), theirs.to_numpy()
            assert np.allclose(mine[:, rest], theirs[:, rest], atol=1e-4)
            assert np.allclose((mine[:, tied] ** 2).sum(axis=1), (theirs[:, tied] ** 2).sum(axis=1), atol=1e-4)
    empty = toy_data(pd.DataFrame({"note": pd.Series([None, " "] * 20, dtype="string"), "x": 1.0}))
    assert list(FeatureSteps((("text", step),)).fit_transform(empty)[1].X.columns)[-1] == "x"


def test_text_step_computes_in_double_precision_and_gives_zeros_where_no_singular_value_is():
    from threadpoolctl import threadpool_limits

    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"]
    rng = np.random.default_rng(0)
    free = pd.Series([" ".join(rng.choice(words, 5)) for _ in range(600)], dtype="string")
    few = pd.Series(rng.choice(["north east", "south west", "centre", "coast", "island"], 600), dtype="string")
    train = rows_of(toy_data(pd.DataFrame({"free": free, "few": few})), np.arange(600))
    steps = FeatureSteps((("text", TfidfText()),))
    outs = []
    for threads in (1, 4):
        with threadpool_limits(threads):
            fitted, out = steps.fit_transform(train)
        outs.append(out.X.to_numpy(dtype="float64"))
    _, svd, _ = fitted.steps[0].state["free"]
    assert svd.components_.dtype == np.float64 and (out.X.dtypes == "float32").all()
    assert np.abs(outs[0] - outs[1]).max() <= 1e-6 * np.abs(outs[0]).max()  # single precision gives 1e-3 here
    # five strings have five patterns: the other 27 components have no singular value and are zero, not noise
    block = out.X[[c for c in out.X.columns if c.startswith("few.")]].to_numpy()
    assert block.shape[1] == 32 and (np.abs(block).max(axis=0) > 1e-3).sum() == 5
    assert (block[:, np.abs(block).max(axis=0) <= 1e-3] == 0.0).all()
    later = fitted.transform(as_test(train)).X[[c for c in out.X.columns if c.startswith("few.")]].to_numpy()
    assert (later[:, np.abs(block).max(axis=0) <= 1e-3] == 0.0).all()


def test_datetime_step_equals_skrub_datetime_encoder():
    skrub = pytest.importorskip("skrub")
    rng = np.random.default_rng(0)
    seconds = pd.to_timedelta(rng.integers(0, 10**8, 200), unit="s")
    X = pd.DataFrame(
        {
            "stamp": pd.Timestamp("2019-06-01") + seconds,
            "day": (pd.Timestamp("2019-06-01") + seconds).floor("D"),
            "zoned": (pd.Timestamp("2019-06-01", tz="UTC") + seconds).floor("D"),
        }
    )
    X.loc[5, ["stamp", "day"]] = pd.NaT
    train = toy_data(X)
    fitted, out = FeatureSteps((("datetime", DatetimeParts()),)).fit_transform(rows_of(train, np.arange(150)))
    test = fitted.transform(as_test(rows_of(train, np.arange(150, 200)))).X
    assert "stamp_hour_circular_0" in out.X and "day_hour_circular_0" not in out.X and "zoned_hour_circular_0" in out.X
    assert out.X.loc[5, [c for c in out.X.columns if not c.startswith("zoned")]].isna().all()
    for col in X:
        encoder = skrub.DatetimeEncoder(add_weekday=True, periodic_encoding="circular")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # skrub's own deprecation warnings
            expected = encoder.fit_transform(X[col].iloc[:150])
            expected_test = encoder.transform(X[col].iloc[150:])
        ours = [c for c in out.X.columns if c.startswith(f"{col}_")]
        # skrub 0.10 also drops the hour of a zoned column of dates; the step keeps it, as its version 1 states
        assert [c for c in ours if c in expected.columns] == list(expected.columns)
        assert set(ours) - set(expected.columns) <= {f"{col}_hour_circular_0", f"{col}_hour_circular_1"}
        assert np.allclose(out.X[expected.columns], expected, equal_nan=True, rtol=1e-6, atol=1e-6)
        assert np.allclose(test[expected.columns], expected_test, equal_nan=True, rtol=1e-6, atol=1e-6)


def _spectrum_task(n: int = 40, bins: int = 60) -> tuple:
    rng = np.random.default_rng(0)
    axis = np.linspace(1000, 4000, bins)
    raw = pd.DataFrame(rng.gamma(2.0, 50.0, size=(n, bins)), columns=[f"mz_{i}" for i in range(bins)])
    raw.iloc[3, 7] = np.nan
    raw.iloc[4, 2] = -5.0
    infrared = pd.DataFrame(rng.normal(size=(n, 30)), columns=[f"ir_{i}" for i in range(30)])
    special = (
        SimpleNamespace(
            name="ms",
            kind="spectrum",
            columns=tuple(raw.columns),
            technique="mass_spectrometry",
            state="raw",
            axis=tuple(axis),
        ),
        SimpleNamespace(
            name="ir",
            kind="spectrum",
            columns=tuple(infrared.columns),
            technique="infrared",
            state="processed",
            axis=tuple(range(30)),
        ),
    )
    X = pd.concat([pd.DataFrame({"x": rng.normal(size=n)}), raw, infrared], axis=1)
    return toy_data(X, special=special), raw, infrared, axis


def test_spectrum_step_equals_data_foundrys_chain_for_raw_mass_spectra_and_passes_the_rest():
    spectra = pytest.importorskip("data_foundry.special.spectra")
    train, raw, infrared, axis = _spectrum_task()
    assert train.info.columns("spectrum") == [*raw.columns, *infrared.columns]
    fitted, out = FeatureSteps((("spectrum", SpectrumBasic()),)).fit_transform(train)
    expected = spectra.encode_spectrum(raw, axis, spectra.MS_RAW_ENCODING)
    assert list(out.X.columns) == list(train.X.columns)
    # atol: the encoded values are at most about 1e-3 and many are 0, which the last bits of a sum can miss by a
    # residue that depends on the CPU's vector width
    assert np.allclose(out.X[raw.columns], expected, equal_nan=True, rtol=1e-12, atol=1e-15)
    assert out.X.loc[3, raw.columns].isna().all() and out.X[infrared.columns].equals(infrared)
    one_row = fitted.transform(as_test(rows_of(train, np.array([9])))).X  # a row step: each row on its own
    assert np.allclose(one_row[raw.columns], expected.iloc[[9]], rtol=1e-12, atol=1e-15)


def test_smiles_step_equals_data_foundrys_encoding_and_gives_missing_for_an_unparsable_string():
    pytest.importorskip("rdkit")
    chemistry = pytest.importorskip("data_foundry.special.chemistry")
    smiles = pd.Series(["CCO", "c1ccccc1O", "CC(=O)O", "CCO", "C1CC1N", "CCN(CC)CC.Cl"], dtype="string")
    X = pd.DataFrame({"x": np.arange(6.0), "mol": smiles})
    special = (SimpleNamespace(name="mol", kind="smiles", columns=("mol",), technique=None, state=None, axis=None),)
    out = FeatureSteps((("smiles", SmilesDescriptors()),)).fit_transform(toy_data(X, special=special))[1].X
    expected = chemistry.encode_smiles(smiles.astype(object)).add_prefix("mol.")
    assert list(out.columns) == ["x", *expected.columns] and out.shape[1] == 1 + 217 + 166 + 1024
    info = toy_data(X, special=special).info
    assert (
        FeatureSteps((("smiles", SmilesDescriptors()),)).width(info) == out.shape[1]
    )  # RDKit's count is the stated one
    assert SmilesDescriptors(blocks=("maccs",)).width(info) == 166
    assert np.allclose(out[expected.columns], expected.astype("float64"), equal_nan=True, rtol=1e-6, atol=1e-6)
    broken = X.assign(mol=pd.Series(["CCO", "not a molecule", None, "CCO", "C1CC1N", "CC"], dtype="string"))
    out = (
        FeatureSteps((("smiles", SmilesDescriptors(blocks=("maccs",))),))
        .fit_transform(toy_data(broken, special=special))[1]
        .X
    )
    assert (
        out.shape[1] == 1 + 166
        and out.iloc[[1, 2], 1:].isna().all().all()
        and out.iloc[[0, 3, 4, 5], 1:].notna().all().all()
    )
    assert out.iloc[0, 1:].equals(out.iloc[3, 1:])


def _grouped(n: int = 300, groups: int = 30, context: str = "all_rows", seed: int = 0):
    rng = np.random.default_rng(seed)
    group = pd.Series(rng.integers(0, groups, n), name="group")
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.integers(0, 5, n).astype(float),
            "c": pd.Categorical(rng.choice(["u", "v", "w"], n)),
            "note": _text(n, seed),
        }
    )
    X.loc[rng.choice(n, 20, replace=False), "a"] = np.nan
    time = pd.Series(rng.permutation(n) // 2, name="time").astype(float)
    return toy_data(X, groups=group, context=context, roles={"time": None}), time


def test_group_context_aggregates_all_rows_of_a_group_and_no_other_group():
    train, time = _grouped()
    train = dataclasses.replace(train, time=time)
    steps = FeatureSteps((("group_context", GroupContext()),))
    fitted, out = steps.fit_transform(train)
    made = [c for c in out.X.columns if c not in train.X.columns]
    assert len(made) == 5 + 5 + 3 and list(out.X.columns[:3]) == ["a", "b", "c"] and out.X.columns[-1] == "note"
    by = train.X.assign(g=train.groups, t=time).sort_values("t", kind="stable").groupby("g")
    assert np.allclose(out.X["a_mean"], by["a"].transform("mean").reindex(out.X.index), equal_nan=True)
    assert np.allclose(out.X["b_std"], by["b"].transform("std").reindex(out.X.index), equal_nan=True)
    # the last value is the newest one, and among rows of one time the largest
    frame = train.X.assign(g=train.groups, t=time, c_text=train.X["c"].astype("string"))
    newest_a = frame.sort_values(["t", "a"], kind="stable").groupby("g")["a"].transform("last")
    newest_c = frame.sort_values(["t", "c_text"], kind="stable").groupby("g")["c_text"].transform("last")
    assert np.allclose(out.X["a_last"], newest_a.reindex(out.X.index), equal_nan=True)
    assert (out.X["c_nunique"] == by["c"].transform("nunique").reindex(out.X.index)).all()
    assert (out.X["c_last"].astype(str) == newest_c.reindex(out.X.index).astype(str)).all()
    # the rows of one group give the same output without the other groups
    rows = np.flatnonzero(train.groups.to_numpy() < 10)
    alone = fitted.transform(as_test(rows_of(train, rows))).X
    assert alone.equals(out.X.iloc[rows])
    assert (
        GroupContext(n_top=4)
        .fit(out.X[["a", "b", "c"]].assign(__unit__=train.groups, __time__=time), train.info)["selected"]
        .__len__()
        == 4
    )
    none = dataclasses.replace(train, info=dataclasses.replace(train.info, grouping_context="none"))
    assert steps.fit_transform(none)[1].X.equals(train.X) and steps.fit(none).steps == []


def test_the_group_key_names_the_group_of_each_row_with_one_value_at_fit_and_at_predict():
    train, _ = _grouped(context="none")
    train = dataclasses.replace(train, groups=train.groups.map(lambda g: f"site {g}"))
    steps = DEFAULT_FEATURES.plus("group_key", GroupKey())
    assert steps.names[-1] == "group_key" and steps.width(train.info) == DEFAULT_FEATURES.width(train.info) + 1
    fitted, out = steps.fit_transform(train)
    plain = DEFAULT_FEATURES.fit_transform(train)[1].X
    assert list(out.X.columns) == [*plain.columns, GROUP_KEY], "the key joins the columns at their end"
    assert out.X.drop(columns=GROUP_KEY).equals(plain)
    key = out.X[GROUP_KEY]
    assert key.dtype == np.int64 and key.nunique() == train.groups.nunique()
    assert key.groupby(train.groups.to_numpy()).nunique().eq(1).all(), "one value per group"
    assert np.array_equal(key, group_key_codes(train.groups)), "a hash of the name, whatever rows come with it"
    # later rows: a group of the fit has its value of the fit, and another group a value the fit did not see
    rows = np.flatnonzero(train.groups.isin(["site 3", "site 4"]).to_numpy())
    later = as_test(rows_of(train, rows))
    later = dataclasses.replace(later, groups=later.groups.replace({"site 4": "a site of no fit row"}))
    made = fitted.transform(later).X[GROUP_KEY]
    known = (later.groups == "site 3").to_numpy()
    assert made[known].equals(key.iloc[rows][known]) and not set(made[~known]) & set(key)
    # one row alone gets the value it has among all rows
    alone = fitted.transform(as_test(rows_of(train, rows[:1]))).X[GROUP_KEY]
    assert alone.iloc[0] == key.iloc[rows[0]]


def test_the_group_key_is_written_only_where_the_rows_of_a_group_have_labels_of_their_own():
    per_group = toy_data(_frame(), groups=pd.Series(np.arange(300) % 30, name="group"), group_labels="per_group")
    for other in (toy_data(_frame()), per_group):
        steps = DEFAULT_FEATURES.plus("group_key", GroupKey())
        fitted, out = steps.fit_transform(other)
        assert "group_key" not in fitted.seconds and GROUP_KEY not in out.X.columns
        assert out.X.equals(DEFAULT_FEATURES.fit_transform(other)[1].X)
        assert steps.width(other.info) == DEFAULT_FEATURES.width(other.info)


def test_group_context_past_rows_reads_no_later_row():
    train, time = _grouped(context="past_rows")
    train = dataclasses.replace(train, time=time)
    steps = FeatureSteps((("group_context", GroupContext()),))
    fitted, out = steps.fit_transform(train)
    frame = train.X.assign(g=train.groups, t=time)
    for row in (0, 17, 123, 299):
        seen = frame[(frame["g"] == frame.loc[row, "g"]) & (frame["t"] <= frame.loc[row, "t"])].sort_values("t")
        assert np.isclose(out.X.loc[row, "a_mean"], seen["a"].mean(), equal_nan=True)
        assert np.isclose(out.X.loc[row, "b_max"], seen["b"].max()) and np.isclose(
            out.X.loc[row, "b_min"], seen["b"].min()
        )
        assert out.X.loc[row, "c_count"] == len(seen) and out.X.loc[row, "c_nunique"] == seen["c"].nunique()
        assert np.isclose(out.X.loc[row, "b_std"], seen["b"].std(), equal_nan=True)
    # changing the newest rows changes nothing for the older ones
    newest = time >= time.quantile(0.7)
    changed = dataclasses.replace(
        train, X=train.X.assign(a=train.X["a"].where(~newest, 99.0), b=train.X["b"].where(~newest, -3.0))
    )
    again = fitted.transform(changed).X
    made = [c for c in out.X.columns if c not in train.X.columns]
    assert again.loc[~newest, made].equals(out.X.loc[~newest, made])
    assert not again.loc[newest, made].equals(out.X.loc[newest, made])
    without_time = dataclasses.replace(train, time=None)
    with pytest.raises(ValueError, match="past_rows needs a time"):
        steps.fit(without_time)


@element("test_target_mean", version=1)
@dataclass(frozen=True)
class _FoldStep(FeatureStep):
    scope: ClassVar = "fold"

    def consumes(self, info):
        return info.columns("categorical")


@element("test_clash", version=1)
@dataclass(frozen=True)
class _Clash(FeatureStep):
    scope: ClassVar = "row"
    shift: bool = False

    def consumes(self, info):
        return ["num"]

    def transform(self, X, state=None):
        out = X.rename(columns={"num": "when"})
        return out.iloc[::-1] if self.shift else out


def test_the_width_of_the_steps_bounds_the_columns_a_model_gets_and_needs_no_data():
    """The size of a task in a budget counts these columns, and a plan knows no row of the task."""
    train = toy_data(_frame())  # two numbers, a category, a text, a time and a copy of a number
    out = DEFAULT_FEATURES.fit_transform(train)[1].X
    assert len(train.info.features) == 6 and DEFAULT_FEATURES.width(train.info) == 4 + 32 + 10
    assert out.shape[1] == 3 + 32 + 10, "the copy is dropped: the width is a bound"
    assert DEFAULT_FEATURES.swap("text", TfidfText(n_components=4)).width(train.info) == 4 + 4 + 10
    assert DEFAULT_FEATURES.without("text").width(train.info) == 6 + 9 and NO_FEATURES.width(train.info) == 6
    with_fold = FeatureSteps((*DEFAULT_FEATURES.steps, ("encode", _FoldStep())))
    assert with_fold.width(train.info) == DEFAULT_FEATURES.width(train.info), "a fold step is the method's own"
    declared = SimpleNamespace(features=train.info.features, columns=train.info.columns, grouping_context="none")
    assert DEFAULT_FEATURES.width(declared) == 46, "read from what the task declares, with no row"

    grouped = _grouped()[0]  # two numbers, a category and a text, in groups whose rows are context
    out = DEFAULT_FEATURES.fit_transform(grouped)[1].X
    assert DEFAULT_FEATURES.width(grouped.info) == 3 + 32 + 5 * 3 and out.shape[1] <= 3 + 32 + 5 * 3
    assert DEFAULT_FEATURES.swap("group_context", GroupContext(n_top=2)).width(grouped.info) == 3 + 32 + 2
    alone = toy_data(grouped.X, groups=grouped.groups, context="none", roles={"time": None})
    assert DEFAULT_FEATURES.width(alone.info) == 3 + 32, "no context, no aggregate"


def test_steps_run_in_order_and_can_be_swapped_or_removed():
    train = toy_data(_frame())
    fit_rows, test_rows = rows_of(train, np.arange(200)), as_test(rows_of(train, np.arange(200, 300)))
    fitted, out = DEFAULT_FEATURES.fit_transform(fit_rows)
    assert [one.name for one in fitted.steps] == ["types", "text", "datetime"]  # no SMILES, spectrum or group here
    assert list(out.X.columns[:3]) == ["num", "flag", "level"] and "copy" not in out.X and "note.00" in out.X
    assert out.X["level"].dtype == train.X["level"].dtype and out.X["flag"].dtype == "int8"
    assert set(fitted.seconds) == {"types", "text", "datetime"} and fitted.cache_use == dict.fromkeys(
        fitted.seconds, "off"
    )
    assert out.y is fit_rows.y and fitted.n_features_out == out.X.shape[1]
    test = fitted.transform(test_rows)
    assert list(test.X.columns) == list(out.X.columns) and set(fitted.test_seconds) == set(fitted.seconds)
    one = fitted.transform(as_test(rows_of(train, np.array([250])))).X  # a split step transforms row by row
    assert np.allclose(one.select_dtypes("number"), test.X.loc[[250]].select_dtypes("number"), atol=1e-6)

    assert NO_FEATURES.fit_transform(fit_rows)[1].X is fit_rows.X
    no_text = DEFAULT_FEATURES.without("text")
    assert "note" in no_text.fit_transform(fit_rows)[1].X and no_text.names == [
        "types",
        "datetime",
        "smiles",
        "spectrum",
        "group_context",
    ]
    small = DEFAULT_FEATURES.swap("text", TfidfText(n_components=4))
    assert sum(c.startswith("note.") for c in small.fit_transform(fit_rows)[1].X.columns) == 4
    assert DEFAULT_FEATURES["text"] == TfidfText() and small.names == DEFAULT_FEATURES.names
    with pytest.raises(KeyError):
        DEFAULT_FEATURES.swap("nothing", TfidfText())
    with pytest.raises(ValueError, match="names have to differ"):
        FeatureSteps((("a", Types()), ("a", Types())))
    with_fold = FeatureSteps((*DEFAULT_FEATURES.steps, ("encode", _FoldStep())))
    assert with_fold.fold_steps() == (_FoldStep(),) and [o.name for o in with_fold.fit(fit_rows).steps] == [
        "types",
        "text",
        "datetime",
    ]
    with pytest.raises(ValueError, match="exist already"):
        FeatureSteps((("clash", _Clash()),)).fit(fit_rows)
    with pytest.raises(ValueError, match="other rows"):
        FeatureSteps((("clash", _Clash(shift=True)),)).fit(
            fit_rows.__class__(**{**vars(fit_rows), "X": fit_rows.X.drop(columns="when")})
        )


def test_feature_cache_round_trip(tmp_path):
    pytest.importorskip("rdkit")
    train, _ = _grouped(400, groups=40)
    special = (SimpleNamespace(name="mol", kind="smiles", columns=("mol",), technique=None, state=None, axis=None),)
    molecules = pd.Series(np.resize(["CCO", "CCN", "CCC", None], 400), dtype="string")
    X = train.X.assign(mol=molecules)
    train = toy_data(X, groups=train.groups, context="all_rows", special=special)
    steps = DEFAULT_FEATURES.swap("smiles", SmilesDescriptors(blocks=("maccs",)))
    fit_rows, test_rows = rows_of(train, np.arange(300)), as_test(rows_of(train, np.arange(300, 400)))
    hub, local = tmp_path / "hub", tmp_path / "local"
    key = {"dataset": "toy", "data_fp": "d1", "fit_key": "k1", "repeat": 0, "fold": 2}

    plain_fit, plain = steps.fit_transform(fit_rows)
    plain_test = plain_fit.transform(test_rows)
    unbound = FeatureCache(None, local)
    assert steps.fit(fit_rows, cache=unbound).cache_use["text"] == "miss"  # no split is bound: nothing to look up

    builder = FeatureCache(None, hub).bound(**key)
    written = build_dataset_entries(steps, builder, train.X, train.info) + build_split_entries(
        steps, builder, fit_rows, test_rows
    )
    assert len(written) == 3 and build_split_entries(steps, builder, fit_rows, test_rows) == []  # entries never change
    assert sorted(p.split("/")[0].split("@")[0] for p in written) == [
        "group_context",
        "smiles_descriptors",
        "text_tfidf",
    ]
    assert any("/toy/d1/values-mol.parquet" in p for p in written) and any("/toy/k1/r0_f2-" in p for p in written)
    assert (hub / written[0].split("/")[0] / "step.json").exists()

    cache = FeatureCache(str(hub), local, mode="require").bound(**key)
    fitted, out = steps.fit_transform(fit_rows, cache=cache)
    assert fitted.cache_use == {"types": "off", "text": "hit", "smiles": "hit", "group_context": "hit"}
    pd.testing.assert_frame_equal(out.X, plain.X)
    hits = ("text", "smiles", "group_context")
    assert fitted.read_seconds("train") == pytest.approx(sum(fitted.seconds[name] for name in hits))
    assert fitted.cached_seconds["text"]["test"] is None and fitted.read_seconds("test") == 0.0  # no later rows yet
    pd.testing.assert_frame_equal(fitted.transform(test_rows).X, plain_test.X)
    assert set(fitted.cache_entries) == {"text", "smiles", "group_context"} and len(fitted.cache_entries["text"]) == 64
    text_seconds = fitted.cached_seconds["text"]
    assert text_seconds["fit"] > 0 and text_seconds["train"] > 0 and text_seconds["test"] > 0
    (text_entry,) = hub.glob("text_tfidf@*/toy/k1/*.parquet")
    assert text_seconds == json.loads(pq.read_schema(text_entry).metadata[SECONDS_KEY])  # test rows cost their own
    assert fitted.cached_seconds["smiles"]["fit"] == 0.0 and fitted.cached_seconds["smiles"]["test"] > 0
    assert fitted.read_seconds("test") == pytest.approx(sum(fitted.test_seconds[name] for name in hits))
    assert (local / written[0]).exists()  # fetched entries stay in the local folder

    # a value the entry does not hold is computed; other sampled rows have no split entry
    unseen = dataclasses.replace(
        test_rows, X=test_rows.X.assign(mol=pd.Series(["CCCC"] * 100, index=test_rows.X.index, dtype="string"))
    )
    assert fitted.transform(unseen).X.filter(like="mol.").notna().all().all()
    fewer = rows_of(train, np.arange(250))
    with pytest.raises(LookupError, match="No feature cache entry"):
        steps.fit(fewer, cache=cache)
    use = FeatureCache(str(hub), tmp_path / "other").bound(**key)
    assert steps.fit(fewer, cache=use).cache_use == {
        "types": "off",
        "text": "miss",
        "smiles": "hit",
        "group_context": "miss",
    }
    off = FeatureCache(str(hub), local, mode="off").bound(**key)
    assert set(steps.fit(fit_rows, cache=off).cache_use.values()) == {"off", "miss"}

    # the entries a split can read are fetched by patterns, before a run and without its rows
    mirror = FeatureCache(str(hub), tmp_path / "mirror").bound(**key)
    patterns = [pattern for _, step in steps.steps for pattern in mirror.patterns(step)]
    assert not any(mirror.patterns(step) for name, step in steps.steps if name in ("types", "datetime"))
    fetched = mirror.prefetch(patterns)
    assert sorted(path for path in fetched if not path.endswith("step.json")) == sorted(written)
    assert sum(path.endswith("step.json") for path in fetched) == 3 and mirror.prefetch(patterns) == []
    with pytest.raises(LookupError, match="is bound to a split"):  # nothing can be read without one
        FeatureCache(None, tmp_path / "mirror", mode="require").lookup(TfidfText(), ["note"], upstream=[], rows_hash="")
    alone = FeatureCache(None, tmp_path / "mirror", mode="require").bound(**key)
    assert set(steps.fit(fit_rows, cache=alone).cache_use.values()) == {"off", "hit"}
    # a run that requires its cached steps fails on a missing entry and says how to get it
    with pytest.raises(LookupError, match=r"No feature cache entry for TfidfText at .*text_tfidf@1-.*tabflow features"):
        steps.swap("text", TfidfText(n_components=8)).fit(fit_rows, cache=alone)
    # a step that has no entry where it stands (an earlier step wrote its column) is computed there too
    after = FeatureSteps((("first", SmilesDescriptors(blocks=("maccs",))), *steps.steps))
    assert alone.paths(after["smiles"], ["mol"], upstream=[ref_of(after["first"])], rows_hash="x") == {}
    assert alone.lookup(after["smiles"], ["mol"], upstream=[ref_of(after["first"])], rows_hash="x") is None
    other_split = FeatureCache(str(hub), tmp_path / "elsewhere").bound(**{**key, "fold": 1})
    for_other = other_split.prefetch(pattern for _, step in steps.steps for pattern in other_split.patterns(step))
    assert [path for path in for_other if "/k1/" in path] == []  # the split entries of fold 2 are not for fold 1
    assert any("/d1/values-mol.parquet" in path for path in for_other)  # entries by value are for every split
    assert off.prefetch(patterns) == [] and FeatureCache(None, local).bound(**key).prefetch(patterns) == []
    # other parameters are another entry
    assert steps.swap("text", TfidfText(n_components=8)).fit(fit_rows, cache=use).cache_use["text"] == "miss"


def test_prefetch_names_its_patterns_to_a_hub_repository(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError

    calls = []

    def download(repo, **options):
        calls.append((repo, options))
        file = Path(options["local_dir"]) / "text_tfidf@1-abc/toy/k1/r0_f2-0123456789abcdef.parquet"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"entry")
        state = Path(options["local_dir"]) / ".cache/huggingface/download/r0_f2-0123456789abcdef.parquet.lock"
        state.parent.mkdir(parents=True)
        state.write_bytes(b"")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    local = tmp_path / "local"
    cache = FeatureCache("org/features", local).bound(dataset="toy", data_fp="d1", fit_key="k1", repeat=0, fold=2)
    patterns = cache.patterns(TfidfText())
    entry = "text_tfidf@1-*/toy/k1/r0_f2-"
    whole = f"{entry}{'?' * 16}.parquet"  # any train rows, and the whole test side
    assert patterns == ["text_tfidf@1-*/step.json", whole, f"{entry}*.unused"]
    sampled = cache.on_test_rows("fedcba9876543210").patterns(TfidfText())
    assert sampled[1] == f"{entry}{'?' * 16}-tfedcba9876543210.parquet", "the entries of one sample of the test side"
    name = "r0_f2-0123456789abcdef-tfedcba9876543210.parquet"
    assert fnmatch.fnmatch(name, sampled[1].rsplit("/", 1)[1]) and not fnmatch.fnmatch(name, whole.rsplit("/", 1)[1])
    assert cache.prefetch(patterns) == ["text_tfidf@1-abc/toy/k1/r0_f2-0123456789abcdef.parquet"]
    options = {"repo_type": "dataset", "revision": None, "local_dir": local, "allow_patterns": sorted(patterns)}
    assert calls == [("org/features", options)]
    # the bookkeeping of the download stays, so a second prefetch downloads nothing again; a ship leaves it home
    assert sorted(path.name for path in local.iterdir()) == [".cache", "text_tfidf@1-abc"]

    def missing(repo, **options):
        raise RepositoryNotFoundError.__new__(RepositoryNotFoundError)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    assert cache.prefetch(patterns) == []  # a repository that does not exist holds no entry


def test_smiles_step_encodes_rows_without_a_molecule_to_missing_values():
    """A cache entry that misses only the rows without a SMILES string asks the step for them alone."""
    pytest.importorskip("rdkit")
    step = SmilesDescriptors()
    out = step.transform(pd.DataFrame({"mol": pd.Series([None, "not a molecule"], dtype="string")}))
    assert out.shape == (2, 217 + 166 + 1024) and out.isna().all().all()


@pytest.mark.parametrize("past", [True, False])
def test_no_group_aggregate_moves_with_the_order_of_rows_that_share_a_time(past):
    from tabarena.pipeline.elements.features import NUMERIC_AGGREGATES, OTHER_AGGREGATES, TIME_KEY, UNIT_KEY, _aggregate

    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            UNIT_KEY: rng.integers(0, 5, 200),
            TIME_KEY: rng.integers(0, 10, 200),  # about four rows of a unit share each time
            "a": rng.normal(size=200),
            "c": pd.Categorical(rng.choice(list("xyz"), 200)),
        }
    )
    shuffled = X.iloc[rng.permutation(len(X))]
    for col, aggregates in (("a", NUMERIC_AGGREGATES), ("c", OTHER_AGGREGATES)):
        for aggregate in aggregates:
            one = _aggregate(X, col, aggregate, past=past)
            two = _aggregate(shuffled, col, aggregate, past=past).reindex(X.index)
            if pd.api.types.is_numeric_dtype(one):
                np.testing.assert_allclose(one.astype(float), two.astype(float), err_msg=f"{col} {aggregate}")
            else:
                assert one.astype(str).equals(two.astype(str)), f"{col} {aggregate}"
