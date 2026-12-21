"""The machine and the price of a record of TabArena-v0.2."""

from __future__ import annotations

import math

from tabarena.contexts.tabarena_v0pt2.arena.prices import PRICES, SNAPSHOT, machine_of, usd_per_hour


def test_a_record_maps_to_its_machine_by_its_cpus_and_gpus():
    assert machine_of(16, 0) == "t2d-standard-16" and machine_of(32.0, 0.0) == "t2d-standard-32"
    assert machine_of(24, 1) == "g4-standard-48", "a GPU item states the CPUs it got, not those of the machine"
    assert usd_per_hour(16, 0) == PRICES["t2d-standard-16"].usd_per_hour == 0.364
    assert usd_per_hour(24, 1) == 2.176 and SNAPSHOT == "2026-12-18", "the GPU machine with its GPU"


def test_a_record_of_no_known_machine_has_no_price():
    for cpus, gpus in ((8, 0), (16, 2), (None, 0), (16, None), (float("nan"), 0)):
        assert machine_of(cpus, gpus) is None
        assert math.isnan(usd_per_hour(cpus, gpus))
