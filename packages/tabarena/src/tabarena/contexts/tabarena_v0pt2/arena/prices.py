"""What an hour of the machines of TabArena-v0.2 costs, for the cost of an entry.

The prices are a snapshot: the spot price in USD per hour of each machine type, as the mean over every zone that
offers it in SkyPilot's catalog of Google Cloud (``~/.sky/catalogs/v8/gcp/vms.csv``, column ``SpotPrice``) of
2026-12-18. The catalog prices a GPU machine and its GPU in two rows (the machine type, and the accelerator by
zone); the price of the GPU machine here is their sum per zone, so it includes its GPU, as ``sky gpus list``
shows it. The on-demand mean of the same catalog is kept next to it for reference. A cost is the seconds of a record times the price of its machine; it is a rough comparison
of the methods, not what a run was billed.

A record names no machine type, so its machine is read from the CPUs and GPUs it states (:func:`machine_of`).
A record that matches no machine of the table has no cost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SNAPSHOT = "2026-12-18"
"""The date of the catalog the prices are from."""
SOURCE = "SkyPilot catalog of Google Cloud (~/.sky/catalogs/v8/gcp/vms.csv), mean SpotPrice over every zone"
"""Where the prices are from."""


@dataclass(frozen=True)
class MachinePrice:
    """The price of one machine type."""

    machine: str
    """The machine type of Google Cloud."""
    usd_per_hour: float
    """The spot price, the mean over the zones that offer the type."""
    on_demand_usd_per_hour: float
    """The on-demand price, the mean over the same zones; for reference."""
    zones: int
    regions: int


PRICES: dict[str, MachinePrice] = {
    price.machine: price
    for price in (
        MachinePrice("t2d-standard-16", 0.364, 0.813, zones=118, regions=39),
        MachinePrice("t2d-standard-32", 0.728, 1.625, zones=118, regions=39),
        # the machine (1.613, on demand 3.898) plus its RTX PRO 6000 (0.563, on demand 1.254)
        MachinePrice("g4-standard-48", 2.176, 5.152, zones=48, regions=24),
    )
}
"""The machines of the run, by type."""
CPU_MACHINES = {16: "t2d-standard-16", 32: "t2d-standard-32"}
"""The CPU machine of a record without a GPU, by the CPUs it states."""
GPU_MACHINE = "g4-standard-48"
"""The machine of a record with one GPU. Such a record states the CPUs its item got, fewer than the machine has."""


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
