from __future__ import annotations

import pandas as pd
import pytest

from tabarena.method import history
from tabarena.method.history import Version
from tabarena.run.fallback_carry import UnmappedFallbackError, carried_steps

CAP = {"ag.keep_top_features": 1000}
HOLDOUT = {"pipe.validation": {"id": "holdout", "params": {"fraction": 0.2}, "version": 2}}
ROWS = {"pipe.sampler": {"id": "stratified_subsample", "params": {"max_rows": 100000}, "version": 2}}


def _version(name: str, steps: list[dict]) -> Version:
    return Version(name, "2026-12-22", "", "", {"settings": {"fallbacks": steps}})


@pytest.fixture
def ladders(monkeypatch):
    """Version 1 had a column cap then a row cap; version 2, the one of now, puts a holdout between them."""
    old, new = [CAP, ROWS], [CAP, HOLDOUT, ROWS]
    monkeypatch.setattr(history, "read_history", lambda name, folder=None: [_version("1", old), _version("2", new)])
    monkeypatch.setattr(history, "frozen", lambda name: {"settings": {"fallbacks": new}})


def _records(*rows: tuple) -> pd.DataFrame:
    columns = ["dataset", "repeat", "fold", "attempt", "fallback", "status", "governs", "exit_cause", "method_version"]
    return pd.DataFrame(list(rows), columns=columns)


def test_a_dataset_starts_at_the_step_its_earlier_run_passed_at(ladders):
    records = _records(
        ("big", 0, 0, 0, 0, "failed", False, "predict_timeout", "2"),
        ("big", 0, 0, 1, 1, "failed", False, "oom_gpu", "2"),
        ("big", 0, 0, 2, 2, "ok", True, None, "2"),
        ("big", 0, 1, 0, 0, "failed", False, "predict_timeout", "2"),
        ("big", 0, 1, 1, 1, "ok", True, None, "2"),
        ("small", 0, 0, 0, 0, "ok", True, None, "2"),
    )
    carried = carried_steps(records, "M")
    assert set(carried) == {"big"}, "a dataset that needed no step starts at 0 and is not listed"
    step = carried["big"]
    assert (step.step, step.from_version, step.from_step) == (2, "2", 2), "the highest step any split needed"
    assert step.splits == 1
    assert step.causes == ("oom_gpu", "predict_timeout"), "what made the step needed is kept"
    assert step.to_dict()["source"] == "carried"


def test_a_step_of_an_earlier_version_is_carried_by_what_it_does(ladders):
    records = _records(("big", 0, 0, 1, 2, "ok", True, None, "1"))
    assert carried_steps(records, "M")["big"].step == 3, "version 1's row cap is step 3 of the ladder now"
    records = _records(("wide", 0, 0, 1, 1, "ok", True, None, "1"))
    assert carried_steps(records, "M")["wide"].step == 1


def test_a_step_the_method_no_longer_holds_is_a_persons_call(ladders, monkeypatch):
    monkeypatch.setattr(history, "frozen", lambda name: {"settings": {"fallbacks": [CAP, HOLDOUT]}})
    records = _records(("big", 0, 0, 1, 2, "ok", True, None, "1"), ("gone", 0, 0, 1, 1, "ok", True, None, "9"))
    with pytest.raises(UnmappedFallbackError, match=r"big \(version 1, step 2\).*gone \(version 9, step 1\)"):
        carried_steps(records, "M")
    assert carried_steps(records, "M", decided={"big", "gone"}) == {}, "datasets a person decided are left to them"


def test_no_records_carry_nothing(ladders):
    assert carried_steps(_records(), "M") == {}


def test_the_arena_carries_steps_from_earlier_results_and_keeps_a_persons_pick_with_its_reason(ladders, monkeypatch):
    from tabarena import method
    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context

    monkeypatch.setattr(method, "method_entry", lambda name: type("Entry", (), {"kind": "model"})())
    records = _records(
        ("big", 0, 0, 0, 0, "failed", False, "predict_timeout", "2"),
        ("big", 0, 0, 1, 1, "ok", True, None, "2"),
        ("wide", 0, 0, 1, 1, "ok", True, None, "2"),
        ("elsewhere", 0, 0, 1, 1, "ok", True, None, "2"),
    )
    results = type("Results", (), {"records": staticmethod(lambda name: records)})()
    start = TabArenaV0pt2Context._start_steps

    steps, why = start(["M"], ["big", "wide"], results, None, None)
    assert steps == {"M": {"big": 1, "wide": 1}}, "only the datasets of the plan"
    assert why["M"]["big"]["causes"] == ["predict_timeout"]
    with pytest.raises(ValueError, match="start_reason"):
        start(["M"], ["big"], results, {"M": {"big": 0}}, None)
    steps, why = start(["M"], ["big", "wide"], results, {"M": {"big": 0}}, "the version predicts 5x faster")
    assert steps == {"M": {"big": 0, "wide": 1}}
    assert why["M"]["big"] == {
        "dataset": "big",
        "step": 0,
        "source": "picked",
        "reason": "the version predicts 5x faster",
        "carried": 1,
    }
    assert start(["M"], ["big"], None, None, None) == ({}, {}), "no earlier results: every dataset starts at 0"


def test_a_method_without_earlier_results_starts_at_step_0_and_a_wrong_store_is_an_error(
    ladders, monkeypatch, tmp_path
):
    from tabarena import method
    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.store import ResultStore

    monkeypatch.setattr(method, "method_entry", lambda name: type("Entry", (), {"kind": "model"})())
    start, store = TabArenaV0pt2Context._start_steps, ResultStore(tmp_path, "Toy-Arena")
    with pytest.raises(FileNotFoundError, match="holds no results of Toy-Arena"):
        start(["M"], ["big"], store, None, None)
    (tmp_path / "current" / "Toy-Arena").mkdir(parents=True)
    with pytest.warns(UserWarning, match="No earlier results of M"):
        assert start(["M"], ["big"], store, None, None) == ({}, {})
