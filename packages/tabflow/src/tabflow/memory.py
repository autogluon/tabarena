"""The memory an item's machine has left, and whether the kernel killed a process for memory."""

from __future__ import annotations

from pathlib import Path

import psutil

from tabarena.run.machine import cgroup_number, limited_cgroups


def memory_use() -> tuple[float, float]:
    """Bytes in use and the limit they count against.

    Inside a cgroup with a memory limit (a SLURM job, a container) these are the cgroup's: its usage without the
    file cache the kernel can drop, against its limit. Otherwise they are the machine's.
    """
    machine = psutil.virtual_memory()
    for folder, limit in limited_cgroups(machine.total):
        current = cgroup_number(folder / "memory.current")
        if current is not None:
            return float(current - (cgroup_number(folder / "memory.stat", "inactive_file") or 0)), float(limit)
    return float(machine.total - machine.available), float(machine.total)


def oom_kills() -> int | None:
    """How many processes the kernel has killed for memory on this machine since it started; ``None`` when unknown."""
    return cgroup_number(Path("/proc/vmstat"), "oom_kill")
