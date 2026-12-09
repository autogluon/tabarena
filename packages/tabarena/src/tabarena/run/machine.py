"""Where a work item runs: its folders, and the cores, memory and GPUs it may use."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import psutil

ENV_OUT, ENV_MIRROR, ENV_SCRATCH = "TABARENA_RUN_OUT", "TABARENA_RUN_MIRROR", "TABARENA_RUN_SCRATCH"
ENV_FEATURES, ENV_FEATURES_MODE = "TABARENA_FEATURE_CACHE", "TABARENA_FEATURE_CACHE_MODE"
ENV_HUB = "TABARENA_RUN_HUB"
FEATURE_CACHE_MODES = ("use", "require", "off")
ENV_CPUS, ENV_MEMORY, ENV_GPUS, ENV_GPU_MEMORY = (
    "TABARENA_CPUS",
    "TABARENA_MEMORY_GB",
    "TABARENA_GPUS",
    "TABARENA_GPU_MEMORY_GB",
)
ENV_MACHINE = "TABARENA_MACHINE"
GB = 1024**3
METHOD_MEMORY = 0.85
"""The share of an item's memory a method is told it has.

The rest is for what runs next to the fit (the worker, the processes of the scheduler, a few gigabytes) and for
the distance to the memory guards. A launcher counts an item as nearly out of memory from 90 percent, the Ray of
a SkyPilot node ends a job at 95 percent, and the launcher ends an item at 98 percent.
"""
LIMITED_BELOW = 0.95
"""An item counts as limited when its memory is below this share of the host's (:func:`memory_is_limited`)."""
CGROUP_ROOT = Path("/sys/fs/cgroup")


@dataclass(frozen=True)
class Machine:
    """The resources of one work item. A launcher states them through the environment; unset ones are detected."""

    cpus: int
    """Physical cores the item may use."""
    gpus: int
    memory_gb: float
    gpu_memory_gb: float | None
    """The memory of one GPU; ``None`` without a GPU."""
    disk_gb: float
    name: str = ""
    """A reference to the machine profile that is written once per VM or job."""

    @property
    def method_memory_gb(self) -> float:
        """The memory a method is told it has: :data:`METHOD_MEMORY` of the item's."""
        return self.memory_gb * METHOD_MEMORY

    @classmethod
    def detect(cls, scratch: Path | None = None) -> Machine:
        """The resources of this process: environment variables first, then what the machine reports."""
        env = os.environ
        allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        physical, logical = psutil.cpu_count(logical=False) or allowed, psutil.cpu_count() or allowed
        cpus = max(1, round(allowed * physical / logical))
        gpus, gpu_memory = _gpus()
        return cls(
            cpus=int(env.get(ENV_CPUS, cpus)),
            gpus=int(env.get(ENV_GPUS, gpus)),
            memory_gb=float(env.get(ENV_MEMORY, _memory_limit() / GB)),
            gpu_memory_gb=float(env[ENV_GPU_MEMORY]) if ENV_GPU_MEMORY in env else gpu_memory,
            disk_gb=shutil.disk_usage(scratch or tempfile.gettempdir()).free / GB,
            name=env.get(ENV_MACHINE, ""),
        )


def cgroup_number(path: Path, name: str | None = None) -> int | None:
    """A number in a cgroup file: its whole content, or the value after ``name`` in a file of ``name value`` lines."""
    try:
        text = path.read_text()
    except OSError:
        return None
    if name is None:
        return int(text) if text.strip().isdigit() else None
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key == name and value.strip().isdigit():
            return int(value)
    return None


def limited_cgroups(total: int) -> list[tuple[Path, int]]:
    """The cgroups of this process with a memory limit below ``total`` bytes, the innermost first.

    A SLURM job states its limit in the cgroup of the job, some folders above the one of the process, and a
    container in the root of the tree it sees. Each is given with its limit.
    """
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return []
    own = next((CGROUP_ROOT / line[3:].lstrip("/") for line in lines if line.startswith("0::")), None)
    found = []
    while own is not None and CGROUP_ROOT in (own, *own.parents):
        limit = cgroup_number(own / "memory.max")
        if limit is not None and limit < total:
            found.append((own, limit))
        if own == CGROUP_ROOT:
            break
        own = own.parent
    return found


def _memory_limit() -> float:
    """The memory this process may use, in bytes: the limit of its cgroup when there is one, else the machine's."""
    total = psutil.virtual_memory().total
    limited = limited_cgroups(total)
    if limited:
        return min(limit for _, limit in limited)
    first = cgroup_number(CGROUP_ROOT / "memory" / "memory.limit_in_bytes")  # cgroup v1
    return total if first is None else min(total, first)


def memory_is_limited(method_memory_gb: float) -> bool:
    """Whether a method's memory is clearly less than its share of the whole host.

    That is an item inside a SLURM job or a container with a memory limit, or one whose launcher states less
    memory than the host has. A library that reads the free memory of the host by itself is wrong there. A job
    that gets nearly the whole node (above :data:`LIMITED_BELOW` of it) counts as the whole machine, where the
    free memory of the host is the better reading: it knows what every process holds.
    """
    return method_memory_gb < LIMITED_BELOW * METHOD_MEMORY * psutil.virtual_memory().total / GB


def _gpus() -> tuple[int, float | None]:
    """The visible CUDA GPUs and the memory of the smallest one in GB, read from ``nvidia-smi``."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return 0, None
    query = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=20, check=True).stdout  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return 0, None
    sizes = [float(line) / 1024 for line in out.splitlines() if line.strip()]
    if visible is not None:
        sizes = sizes[: len([d for d in visible.split(",") if d.strip()])]
    return (len(sizes), min(sizes)) if sizes else (0, None)


def peak_gpu_memory_gb() -> float | None:
    """The most GPU memory torch allocated in this process, or ``None`` when torch is not loaded or has no GPU."""
    import sys

    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return max(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / GB


@dataclass(frozen=True)
class RunEnv:
    """The folders of a run on one worker."""

    out: Path
    """Where records and arrays are written: ``<out>/<method>/<item key>/``."""
    mirror: Path | None = None
    """The run mirror that ``prepare`` filled: tasks, feature cache, weights. ``None`` reads tasks by their path."""
    scratch: Path | None = None
    """Local disk a method may write to; a temporary folder per item when ``None``."""
    feature_cache: str | None = None
    """The feature cache behind the local one: a Hub repository or a folder; ``None`` reads only the mirror."""
    feature_cache_mode: str = field(default_factory=lambda: os.environ.get(ENV_FEATURES_MODE) or "use")
    """``use`` computes a cached step whose entry is missing, ``require`` fails the item on it, ``off`` reads no
    entry. From ``TABARENA_FEATURE_CACHE_MODE``, which ``tabflow work --require-features`` sets, when not given.
    A run without a mirror and without a cache behind it has no entry to read and computes every step in any
    mode, which is why ``tabflow launch`` and ``tabflow work`` take ``--require-features`` with a mirror only."""
    hub: Path | None = None
    """The Hub cache with the weights methods declare; ``<mirror>/hub`` when ``None`` and a mirror is named."""

    def __post_init__(self) -> None:
        """The mode of the feature cache is one of the three there are."""
        if self.feature_cache_mode not in FEATURE_CACHE_MODES:
            raise ValueError(
                f"The feature cache mode is one of {', '.join(FEATURE_CACHE_MODES)}, not "
                f"{self.feature_cache_mode!r} (RunEnv.feature_cache_mode, or {ENV_FEATURES_MODE})."
            )

    @property
    def hub_cache(self) -> Path | None:
        """The Hub cache an item with declared weights reads, or ``None`` for a run that reads the Hub itself."""
        if self.hub is not None:
            return self.hub
        return None if self.mirror is None else self.mirror / "hub"

    @classmethod
    def from_environment(cls) -> RunEnv:
        """The folders the launcher named through the environment; the results go to ``./tabarena_runs`` otherwise."""
        env = os.environ

        def path(name: str) -> Path | None:
            return Path(env[name]).expanduser() if env.get(name) else None

        return cls(
            out=path(ENV_OUT) or Path("tabarena_runs"),
            mirror=path(ENV_MIRROR),
            scratch=path(ENV_SCRATCH),
            feature_cache=env.get(ENV_FEATURES) or None,
            hub=path(ENV_HUB),
        )

    def item_dir(self, method: str, key: str) -> Path:
        """The folder of one item."""
        return self.out / method / key
