"""The machine hours of a batch: the bound from its limits, and the hours a finished run measured."""

from __future__ import annotations

import dataclasses

import pytest
from tabflow.cli import main
from tabflow.estimate import WALL_PARTS, estimate, limit_s, measured_seconds, wall_s

from tabarena.run import Budget, deadline
from tabflow import Queue, RunStore, work
from tests.tabflow.conftest import FAST


def test_an_item_holds_its_machine_for_its_two_clocks_and_two_set_ups_at_most():
    budget = Budget(fit_s=3_600.0, predict_s=600.0, setup_s=900.0)

    assert limit_s(budget) == deadline(3_600.0) + deadline(600.0) + 2 * deadline(900.0)
    assert limit_s(dataclasses.replace(budget, predict_s=None)) == float("inf")


def test_the_bound_of_a_batch_is_every_item_at_its_limit_by_method_and_kind_of_machine(flow):
    short = {"fit_s": 3_600.0, "predict_s": 3_600.0, "setup_s": 900.0}
    long = {"fit_s": 36_000.0, "predict_s": 36_000.0, "setup_s": 900.0}
    items = [flow.item(fold=fold, **short) for fold in range(3)]
    items.append(dataclasses.replace(flow.item(1, **long), preemptible=False))
    items.append(flow.item(method="FlowToy", **short))

    found = estimate(flow.batch(*items))

    assert [(line.method, line.preemptible, line.items) for line in found.lines] == [
        ("ForkToy", True, 3),
        ("ForkToy", False, 1),
        ("FlowToy", True, 1),
    ]
    one_short, one_long = limit_s(Budget(**short)) / 3600, limit_s(Budget(**long)) / 3600
    assert found.lines[0].limit_h == pytest.approx(3 * one_short)
    assert found.hours(preemptible=True) == pytest.approx(4 * one_short)
    assert found.hours(preemptible=False) == pytest.approx(one_long)
    assert found.cost({True: 0.5, False: 2.0}) == pytest.approx(4 * one_short * 0.5 + one_long * 2.0)
    assert all(line.expected_h is None and line.measured == 0 for line in found.lines)
    assert "expected" not in str(found)

    only = estimate(flow.batch(*items), methods=["FlowToy"])
    assert [line.method for line in only.lines] == ["FlowToy"]


def test_a_finished_run_states_what_the_items_of_a_method_on_a_task_take(flow):
    pilot = flow.batch(flow.item(method="FlowToy"))
    work(
        Queue(flow.store, pilot, owner="one"),
        None,
        local=flow.tmp / "local",
        verify_environment=False,
        benchmark_s=0.02,
        handle_signals=False,
        **FAST,
    )
    record = flow.store.record(pilot.items[0])
    assert record.status == "ok"
    took = wall_s(record)
    assert took == pytest.approx(sum(record.timing.parts.get(part, 0.0) for part in WALL_PARTS))
    assert took >= record.timing.parts["fit"] + record.timing.parts["predict"]

    seconds = measured_seconds(flow.store, pilot)
    assert seconds == {("FlowToy", flow.task.ref.name): pytest.approx(took)}

    full = flow.batch(*(flow.item(method="FlowToy", fold=fold) for fold in range(3)), flow.item(fold=0))
    found = estimate(full, seconds=seconds)
    measured, unmeasured = found.lines
    assert (measured.method, measured.items, measured.measured) == ("FlowToy", 3, 3)
    assert measured.expected_h == pytest.approx(3 * took / 3600)
    assert measured.expected_h < measured.limit_h
    assert (unmeasured.method, unmeasured.measured) == ("ForkToy", 0)
    assert unmeasured.expected_h == unmeasured.limit_h, "an item without a measurement counts with its limit"
    assert found.hours(preemptible=True, expected=True) == pytest.approx(measured.expected_h + unmeasured.limit_h)
    assert "expected h" in str(found)


def test_a_measured_item_is_expected_to_take_its_limit_at_most(flow):
    item = flow.item(method="FlowToy")

    found = estimate(flow.batch(item), seconds={("FlowToy", item.task.name): 10 * limit_s(item.budget)})

    assert found.lines[0].expected_h == pytest.approx(found.lines[0].limit_h)


def test_the_command_prints_the_hours_and_what_they_cost(flow, capsys):
    store = flow.tmp / "run"
    budget = {"fit_s": 3_600.0, "predict_s": 3_600.0, "setup_s": 900.0}
    items = [flow.item(method="FlowToy", fold=fold, **budget) for fold in range(2)]
    RunStore.open(store).save_batch(flow.batch(*items))
    hours = 2 * limit_s(Budget(**budget)) / 3600

    assert main(["estimate", "--store", str(store), "--price-preemptible", "0.5", "--workers", "2"]) == 0
    out = capsys.readouterr().out
    assert "FlowToy" in out and "preemptible" in out
    assert f"at most {hours:,.1f} machine hours" in out
    assert f"${hours * 0.5:,.0f}" in out
    assert f"{hours / 2:,.1f} hours with 2 workers" in out

    # A run store with nothing finished measures nothing: the expected hours are the bound.
    assert main(["estimate", "--store", str(store), "--measured", str(store)]) == 0
    assert "0 of 2 items are measured" in capsys.readouterr().out
