"""Checks of the TabPOINT wrapper's own logic, on the CPU: the pins, the FlashAttention-4 policy, the warm-up, a bag's reading.

Run with ``pytest packages/tabarena/src/tabarena/models/tabpoint/tests``; they need tabpoint and its weights
(downloaded on the first run from a gated repository) and stay out of the default suite and CI.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tabpoint")

from tabarena.models.tabpoint import (
    info,
    model as wrapper,
)
from tabarena.models.tabpoint.model import TabPOINTModel


def _fit(
    cls,
    tmp_path,
    name,
    X,
    y,
    problem_type,
    *,
    num_classes=None,
    X_val=None,
    y_val=None,
    time_limit=None,
    **hyperparameters,
):
    model = cls(path=str(tmp_path / name) + "/", name=name, problem_type=problem_type, hyperparameters=hyperparameters)
    model.fit(
        X=X, y=y, X_val=X_val, y_val=y_val, num_classes=num_classes, time_limit=time_limit, num_cpus=4, num_gpus=0
    )
    return model


@pytest.fixture
def binary_table():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(96, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=96) > 0).astype(int))
    return X, y


def test_the_weights_and_the_package_are_pinned():
    assert re.fullmatch(r"[0-9a-f]{40}", wrapper.HF_REVISION)
    assert wrapper.weights() == f"{wrapper.HF_REPO}@{wrapper.HF_REVISION}"
    assert TabPOINTModel.hub_weights[0]["commit"] == wrapper.HF_REVISION
    requirement, kernel = info._PIP_EXTRA
    assert re.fullmatch(r"tabpoint\[fast\] @ git\+https://github\.com/[\w.-]+/tabpoint\.git@[0-9a-f]{40}", requirement)
    assert re.fullmatch(r"flash-attn-4==[0-9][\w.]*", kernel)  # the kernel of the run: one exact release
    project = Path(__file__).resolve().parents[5] / "pyproject.toml"
    extras = tomllib.loads(project.read_text())["project"]["optional-dependencies"]
    assert tuple(extras["tabpoint"]) == info._PIP_EXTRA


@pytest.fixture
def unchecked(monkeypatch):
    """A process that has not checked FlashAttention-4 yet and has logged no fallback."""
    monkeypatch.setattr(TabPOINTModel, "_flash_attention_checked", False)
    monkeypatch.setattr(TabPOINTModel, "_fallback_logged", False)


@pytest.mark.parametrize("state", ["not installed", "failed"])
def test_a_gpu_fit_without_flash_attention_stops(monkeypatch, unchecked, state):
    import tabpoint

    monkeypatch.delenv(wrapper.ALLOW_PLAIN_ATTENTION_ENV, raising=False)
    monkeypatch.setattr(tabpoint, "speed_status", lambda: {"compile": "on", "flash_attention": state})
    with pytest.raises(RuntimeError, match=f"FlashAttention-4 is {state}"):
        TabPOINTModel._require_flash_attention("cuda")
    TabPOINTModel._require_flash_attention("cpu")  # both options act on a GPU only


def test_the_switch_allows_the_plain_kernel_and_a_working_one_passes(monkeypatch, unchecked):
    import tabpoint

    monkeypatch.setattr(tabpoint, "speed_status", lambda: {"compile": "on", "flash_attention": "not installed"})
    monkeypatch.setenv(wrapper.ALLOW_PLAIN_ATTENTION_ENV, "1")
    TabPOINTModel._require_flash_attention("cuda")
    assert not TabPOINTModel._flash_attention_checked  # the switch is no passed check
    monkeypatch.delenv(wrapper.ALLOW_PLAIN_ATTENTION_ENV)
    monkeypatch.setattr(tabpoint, "speed_status", lambda: {"compile": "on", "flash_attention": "on"})
    TabPOINTModel._require_flash_attention("cuda:0")
    assert TabPOINTModel._flash_attention_checked


def test_a_failure_after_the_check_is_the_fallback_and_stops_no_later_fit(monkeypatch, unchecked, caplog):
    """One policy: the check runs once per process, before its first GPU fit; a later failed call is logged, once."""
    import tabpoint

    monkeypatch.delenv(wrapper.ALLOW_PLAIN_ATTENTION_ENV, raising=False)
    monkeypatch.setattr(tabpoint, "speed_status", lambda: {"compile": "on", "flash_attention": "on"})
    TabPOINTModel._require_flash_attention("cuda")  # the warm-up, or the first fit
    TabPOINTModel._log_fallback("cuda")
    assert not TabPOINTModel._fallback_logged
    monkeypatch.setattr(tabpoint, "speed_status", lambda: {"compile": "on", "flash_attention": "failed"})
    with caplog.at_level("WARNING", logger=wrapper.logger.name):
        TabPOINTModel._log_fallback("cuda")  # after the prediction in which a call failed
        TabPOINTModel._log_fallback("cuda")
    assert sum("fell back" in record.getMessage() for record in caplog.records) == 1
    TabPOINTModel._require_flash_attention("cuda")  # the next fold, the refit, the next task: not stopped


@pytest.mark.parametrize(
    ("num_gpus", "cuda", "runs"), [(None, True, True), (None, False, False), (0, True, False), (1, True, True)]
)
def test_the_warm_up_takes_an_unknown_gpu_count_as_a_gpu_if_cuda_is_there(monkeypatch, num_gpus, cuda, runs):
    import tabpoint

    from tabarena.models import warmup

    calls = []
    monkeypatch.setattr(warmup, "_cuda_available", lambda: cuda)
    monkeypatch.setattr(tabpoint, "warm_up", lambda weights, device: calls.append((weights, device)))
    monkeypatch.setattr(TabPOINTModel, "_speed_options", staticmethod(lambda device: None))
    monkeypatch.setattr(TabPOINTModel, "_require_flash_attention", classmethod(lambda cls, device: None))
    monkeypatch.setattr(TabPOINTModel, "_require_compile", staticmethod(lambda: None))
    TabPOINTModel.warmup(num_gpus=num_gpus)
    assert calls == ([(wrapper.weights(), "cuda")] if runs else [])


def test_a_warm_up_whose_compilation_failed_stops(monkeypatch):
    import tabpoint

    monkeypatch.delenv(wrapper.ALLOW_UNCOMPILED_ENV, raising=False)
    monkeypatch.setattr(tabpoint, "speed_status", lambda: {"compile": "failed", "flash_attention": "on"})
    with pytest.raises(RuntimeError, match=wrapper.ALLOW_UNCOMPILED_ENV):
        TabPOINTModel._require_compile()
    monkeypatch.setenv(wrapper.ALLOW_UNCOMPILED_ENV, "1")
    TabPOINTModel._require_compile()  # the switch continues uncompiled
    monkeypatch.delenv(wrapper.ALLOW_UNCOMPILED_ENV)
    monkeypatch.setattr(tabpoint, "speed_status", lambda: {"compile": "on", "flash_attention": "on"})
    TabPOINTModel._require_compile()


def test_a_cpu_fit_predicts_and_pickles(tmp_path, binary_table):
    X, y = binary_table
    model = _fit(TabPOINTModel, tmp_path, "cpu", X, y, "binary")
    expected = model.predict_proba(X)
    assert expected.shape == (len(X),)
    assert np.all((expected >= 0) & (expected <= 1))
    model.save()
    assert (Path(model.path) / "model.pkl").stat().st_size < 1_000_000  # the network stays in the library's cache
    reloaded = TabPOINTModel.load(model.path)
    np.testing.assert_allclose(reloaded.predict_proba(X), expected, rtol=1e-5, atol=1e-6)


def test_a_fold_is_told_the_rows_of_the_whole_table(tmp_path, binary_table):
    X, y = binary_table
    fold = _fit(
        TabPOINTModel, tmp_path, "fold", X.iloc[:72], y.iloc[:72], "binary", X_val=X.iloc[72:], y_val=y.iloc[72:]
    )
    refit = _fit(TabPOINTModel, tmp_path, "refit", X, y, "binary")
    assert fold.model.rule_rows == refit.model.rule_rows == len(X)


def test_the_entry_reads_with_the_default_mode(tmp_path, binary_table):
    X, y = binary_table
    assert _fit(TabPOINTModel, tmp_path, "default", X, y, "binary").model.mode == "default"


def test_a_class_missing_from_the_fold_keeps_its_column(tmp_path):
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(90, 3)), columns=list("abc"))
    y = pd.Series(np.arange(90) % 3)
    X["a"] += 3.0 * y
    seen = y != 2  # the fold holds the classes 0 and 1 of the table's three
    proba = _fit(TabPOINTModel, tmp_path, "classes", X[seen], y[seen], "multiclass", num_classes=3).predict_proba(
        X.iloc[:6]
    )
    assert proba.shape == (6, 3)
    np.testing.assert_array_equal(proba[:, 2], 0.0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_the_first_fit_of_a_bag_decides_how_large_tables_are_read(tmp_path):
    def child(bag, name):
        return TabPOINTModel(path=str(tmp_path / bag), name=name, problem_type="binary", hyperparameters={})

    # a short limit: the size rule, and the bag's later fits follow the first whatever limit they are given
    assert child("short", "S1F1")._large_tables(300.0, 40_000, 25) == "rule"
    assert child("short", "S1F8")._large_tables(9_000.0, 40_000, 25) == "rule"
    assert child("short", "S1F1")._large_tables(None, 40_000, 25) == "rule"  # the refit is given no limit
    # a long limit: the full protocol, for the whole bag
    assert child("long", "S1F1")._large_tables(float(wrapper.FULL_READING_FROM_SECONDS), 40_000, 25) == "full"
    assert child("long", "S1F8")._large_tables(900.0, 40_000, 25) == "full"
    assert child("free", "S1F1")._large_tables(None, 40_000, 25) == "full"
    # tables read in column subsets keep the size rule
    assert child("wide", "S1F1")._large_tables(50_000.0, 40_000, wrapper.WIDE_COLUMNS + 1) == "rule"
    assert child("edge", "S1F1")._large_tables(50_000.0, 40_000, wrapper.WIDE_COLUMNS) == "full"


def test_the_first_fit_of_a_bag_decides_whether_more_rows_are_read_per_pass(tmp_path):
    def child(bag, name):
        return TabPOINTModel(path=str(tmp_path / bag), name=name, problem_type="binary", hyperparameters={})

    # a short limit: the library's default reading, for the whole bag
    assert child("short_rows", "S1F1")._more_rows(300.0, 40_000, 25) is False
    assert child("short_rows", "S1F8")._more_rows(9_000.0, 40_000, 25) is False
    assert child("short_rows", "S1F1")._more_rows(None, 40_000, 25) is False  # the refit is given no limit
    # a long limit: more rows per pass, for the whole bag
    assert child("long_rows", "S1F1")._more_rows(float(wrapper.FULL_READING_FROM_SECONDS), 40_000, 25) is True
    assert child("long_rows", "S1F8")._more_rows(900.0, 40_000, 25) is True
    assert child("free_rows", "S1F1")._more_rows(None, 40_000, 25) is True


def test_a_fit_hands_its_reading_to_the_refit(tmp_path, binary_table):
    X, y = binary_table
    fold = _fit(TabPOINTModel, tmp_path, "limited", X, y, "binary", time_limit=300)
    assert fold.model.large_tables == "rule"
    assert fold.get_trained_params()["large_tables"] == "rule"
    roomy = _fit(TabPOINTModel, tmp_path, "roomy", X, y, "binary")
    assert roomy.model.large_tables == "full"
    refit = _fit(
        TabPOINTModel, tmp_path, "refit", X, y, "binary", large_tables=fold.get_trained_params()["large_tables"]
    )
    assert (
        refit.model.large_tables == "rule"
    )  # the hyperparameter a refit template carries wins over its own (absent) limit
