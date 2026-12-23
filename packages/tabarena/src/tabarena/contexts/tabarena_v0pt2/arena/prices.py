"""What an hour of the machines of TabArena-v0.2 costs, for the cost of an entry.

The prices are fixed: the spot price in USD per hour of each machine type, computed once on 2026-12-21 as the mean
over the two weeks from 2026-12-07 to 2026-12-20 and over every zone that offers the type, from the versions of
SkyPilot's catalog of Google Cloud (``catalogs/v8/gcp/vms.csv`` of github.com/skypilot-org/skypilot-catalog,
column ``SpotPrice``) in force on each day. The catalog prices a GPU machine and its GPU in two rows (the machine
type, and the accelerator by zone); the price of the GPU machine here is their sum per zone, so it includes its
GPU. The on-demand mean of the same catalog is kept next to it for reference. A cost is the seconds of a record
times the price of its machine; it is a rough comparison of the methods, not what a run was billed.

A record names no machine type, so its machine is read from the CPUs and GPUs it states (:func:`machine_of`).
A record that matches no machine of the table has no cost. The features an item read from the cache were computed
on another machine than its own, and their stored seconds have the price of that one (:data:`FEATURE_MACHINES`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

PRICED = "2026-12-21"
"""The day the prices were computed. They stay as they are until a decision prices the machines again."""
PRICED_OVER = ("2026-12-07", "2026-12-20")
"""The days whose catalog prices the mean is over."""
SOURCE = "SkyPilot catalog of Google Cloud (catalogs/v8/gcp/vms.csv), mean SpotPrice over every zone and day"
"""Where the prices are from."""


@dataclass(frozen=True)
class MachinePrice:
    """The price of one machine type."""

    machine: str
    """The machine type of Google Cloud."""
    usd_per_hour: float
    """The spot price, the mean over the zones that offer the type and the days of :data:`PRICED_OVER`."""
    on_demand_usd_per_hour: float
    """The on-demand price, the mean over the same zones; for reference."""
    zones: int
    regions: int


PRICES: dict[str, MachinePrice] = {
    price.machine: price
    for price in (
        MachinePrice("t2d-standard-16", 0.363, 0.813, zones=118, regions=39),
        MachinePrice("t2d-standard-32", 0.725, 1.625, zones=118, regions=39),
        # the machine plus its RTX PRO 6000
        MachinePrice("g4-standard-48", 2.166, 5.147, zones=48, regions=24),
    )
}
"""The machines of the run, by type."""
CPU_MACHINES = {16: "t2d-standard-16", 32: "t2d-standard-32"}
"""The CPU machine of a record without a GPU, by the CPUs it states."""
GPU_MACHINE = "g4-standard-48"
"""The machine of a record with one GPU. Such a record states the CPUs its item got, fewer than the machine has."""

FEATURE_MACHINES = {"cpu": "t2d-standard-16", "gpu": GPU_MACHINE}
"""The machine whose price the stored seconds of a cached feature step have, by the kind of machine the step is
computed on. The entry was computed once and is read by every method, so its cost is the same for all of them."""


def machine_of(cpus: float | None, gpus: float | None) -> str | None:
    """The machine type of a record from the CPUs and GPUs it states; ``None`` when no machine matches."""
    if cpus is None or gpus is None or math.isnan(cpus) or math.isnan(gpus):
        return None
    if gpus == 1:
        return GPU_MACHINE
    return CPU_MACHINES.get(int(cpus)) if gpus == 0 else None


def usd_per_hour(cpus: float | None, gpus: float | None) -> float:
    """The spot price of the machine of a record (:func:`machine_of`); missing when no machine matches."""
    machine = machine_of(cpus, gpus)
    return float("nan") if machine is None else PRICES[machine].usd_per_hour


def feature_usd_per_hour(kind: str) -> float:
    """The spot price of the stored seconds of a cached feature step (:data:`FEATURE_MACHINES`)."""
    return PRICES[FEATURE_MACHINES[kind]].usd_per_hour
