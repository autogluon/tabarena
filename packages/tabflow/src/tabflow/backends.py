"""Where the workers of a run start: this machine, a SLURM array, or SkyPilot managed jobs.

Every backend starts the same command, ``tabflow work``, once per worker. The workers share the run store
and need no other coordination, so a launch can be repeated to add workers or to pick up what is left. A
SkyPilot machine shares no disk with the launcher, so its launch is shipped first (:mod:`tabflow.ship`).
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml

from tabarena.run import code_shas, lock_hash
from tabflow.store import LAUNCHES

CARDS = {"T4": 75, "A100": 80, "A100-80GB": 80, "L4": 89, "H100": 90, "B200": 100, "RTXPRO6000": 120}
"""The CUDA compute capability of the cards a SkyPilot launch names: ten times the major version plus the minor."""


def torch_kernels() -> tuple[str, tuple[int, ...] | None] | None:
    """The version of the installed torch and the compute capabilities it holds kernels for.

    ``None`` without torch. The capabilities are ``None`` for a build without CUDA, and empty for a CUDA build
    that names none on this machine.
    """
    try:
        import torch
    except ImportError:
        return None
    if torch.version.cuda is None:
        return torch.__version__, None
    flags = torch.cuda.get_arch_list()  # of the build: torch 2.13 answers on a machine without a GPU too
    return torch.__version__, tuple(int(f[3:]) for f in flags if f.startswith("sm_") and f[3:].isdigit())


DEFAULT_ACCELERATOR = "L4"
"""SkyPilot: the card of a launch with GPUs that names none."""


def card_problem(accelerator: str | None) -> str | None:
    """Why the installed torch cannot compute on a card; ``None`` when it can, and when that is not known here.

    A build without CUDA computes on no card. Kernels run on a card of their major compute capability and of
    their minor version or a later one; ``accelerator`` is ``None`` for a launch that names no card, which is
    then asked about the build alone. The check needs no machine, so a launch asks before it starts one. A
    worker computes on the card it got (:func:`tabflow.worker.check_gpus`), whatever its name.
    """
    found = torch_kernels()
    if found is None:
        return None
    version, built = found
    if built is None:
        return (
            f"torch {version} of this environment is built without CUDA: no item would compute on the GPU of "
            "this launch. Install the CUDA build of this torch version (its tag, such as +cu129, names the "
            "wheel index), then plan and launch again."
        )
    card = CARDS.get(accelerator) if accelerator else None
    if card is None or not built or any(arch // 10 == card // 10 and arch <= card for arch in built):
        return None
    return (
        f"torch {version} of this environment holds kernels for {', '.join(f'sm_{arch}' for arch in built)} and "
        f"none that runs on {accelerator} (sm_{card}): every item would fail on that card. Install the build of "
        "this torch version for a later CUDA (its tag, such as +cu129, names the wheel index), then plan and "
        "launch again."
    )


if TYPE_CHECKING:
    from collections.abc import Callable

    from tabflow.store import RunStore


def _passed_env() -> tuple[tuple[str, str], ...]:
    """The variables of this process a launch passes on to its machines."""
    from tabarena.method.registry import ENV_METHOD_MODULES

    value = os.environ.get(ENV_METHOD_MODULES, "")
    return ((ENV_METHOD_MODULES, value),) if value else ()


SKY_NAME_LIMIT = 35 - len("-a2c58dae") - len("-12345678")
"""The longest name of a SkyPilot launch whose clusters keep their job id on GCP.

GCP takes cluster names of at most 35 characters. SkyPilot names a managed job's cluster ``<name>-<job id>``,
appends the user's hash of 8 characters, and cuts a longer name to its start and a hash of 2 characters of the
whole name (``make_cluster_name_on_cloud``). Two jobs whose cut names are the same are one cluster on the cloud:
the second job runs on the machine of the first. 1,296 hashes collide quickly in a launch of 200 jobs, and the
room left here keeps job ids of up to 8 digits.
"""


@dataclass(frozen=True)
class Launch:
    """One launch of workers on a backend."""

    store: str
    """The run store: a folder or an object-store URL that every worker can reach."""
    mirror: str | None
    """The run mirror as the workers see it."""
    backend: Literal["local", "slurm", "skypilot"] = "local"
    workers: int = 1
    cpus: int = 16
    """CPUs per worker as the backend counts them: virtual CPUs, so 16 are the 8 physical cores of the CPU track."""
    memory_gb: int = 64
    gpus: int = 0
    disk_gb: int | None = None
    """SkyPilot: the size of a machine's disk; the size SkyPilot gives a machine when ``None``."""
    hours: float = 24.0
    """The backend's limit on a worker's job; the deadlines of an item are the launcher's."""
    preemptible: bool = True
    """Whether the machines may be preempted. The workers then take the items planned for such machines."""
    all_items: bool = False
    """Whether the workers of machines that are not preempted also take the items planned for preemptible ones:
    for an item that lost its machine in every attempt. Machines that may be preempted never take the others,
    and the workers still take the items of their machine tier only."""
    methods: tuple[str, ...] = ()
    """The methods to work on; every method of the batch when empty."""
    datasets: tuple[str, ...] = ()
    """The datasets to work on; every dataset of the batch when empty."""
    machine: str = "default"
    """The machine tier of the launch's machines: its workers take the items planned for that tier."""
    python: str = sys.executable
    stage_to: str | None = None
    """A folder on each worker's local disk that an item's task is copied to before it is read."""
    require_features: bool = False
    """Whether an item fails on a cached feature step that has no entry in the mirror, in place of computing it."""
    instance_type: str | None = None
    """SkyPilot: the machine type; the cores and memory above are requested when ``None``."""
    accelerator: str = DEFAULT_ACCELERATOR
    """SkyPilot: the GPU, when ``gpus`` is not 0. ``L4`` is the card of the GPU track; a larger one
    (``RTXPRO6000``) is the one of the ``large`` machine tier, and a record names the machine it ran on."""
    setup: str = ""
    """Shell lines that make the environment on a new machine (SkyPilot) or activate it (SLURM)."""
    workdir: str | None = None
    """SkyPilot: the folder a worker starts in, as the machine's shell reads it. A shipped run starts in the
    folder it was built in, and names its interpreter and its mirror from there."""
    options: tuple[str, ...] = ()
    """SLURM: more ``#SBATCH`` lines, such as ``--partition=...``."""
    command: str | None = None
    """What each machine runs in place of a worker, as a shell command: certify of a method, for one."""
    env: tuple[tuple[str, str], ...] = field(default_factory=_passed_env)
    """Environment variables the machine's command runs with. By default the modules that register methods outside
    TabArena's registry (``TABARENA_METHOD_MODULES``) of the launching process, so its items know those methods."""
    name: str = field(default_factory=lambda: time.strftime("tf-%m%d-%H%M%S"))
    """The name of the launch's jobs. A SkyPilot launch's is at most :data:`SKY_NAME_LIMIT` characters."""

    def run_command(self, rank: str = "0") -> str:
        """What one machine of the launch runs: its ``command``, or a worker of the run store."""
        command = self.command if self.command is not None else self.worker_command(rank)
        if not self.env:
            return command
        return "env " + " ".join(shlex.quote(f"{name}={value}") for name, value in self.env) + " " + command

    def __post_init__(self):
        if self.backend == "skypilot" and len(self.name) > SKY_NAME_LIMIT:
            raise ValueError(
                f"The launch name {self.name!r} is longer than {SKY_NAME_LIMIT} characters. SkyPilot names a "
                "managed job's cluster '<name>-<job id>' and cuts a cluster name longer than GCP allows down to "
                "its start and a hash of two characters, so jobs of one launch would share machines."
            )
        if self.all_items and self.preemptible:
            raise ValueError(
                "all_items is for machines that are not preempted: an item planned to avoid preemptible machines "
                "must not run on one."
            )

    def worker_command(self, rank: str = "0") -> str:
        """The shell command of one worker; ``rank`` may be a shell expression."""
        parts = [self.python, "-P", "-m", "tabflow", "work", "--store", self.store]
        if not self.all_items:
            parts += ["--preemptible", str(int(self.preemptible))]
        parts += ["--machine", self.machine]
        if self.gpus:  # a worker that was given none still checks a card its machine has
            parts += ["--gpus", str(self.gpus)]
        if self.mirror is not None:
            parts += ["--mirror", self.mirror]
        if self.stage_to is not None:
            parts += ["--stage-to", self.stage_to]
        if self.require_features:
            parts += ["--require-features"]
        for method in self.methods:
            parts += ["--method", method]
        for dataset in self.datasets:
            parts += ["--dataset", dataset]
        return " ".join(shlex.quote(part) for part in parts) + f" --rank {rank}"


def render_slurm(launch: Launch, logs: str | Path) -> str:
    """The batch script of a SLURM array with one task per worker.

    SLURM signals a task two minutes before its time limit and at a preemption, so the worker can write the
    record of the item it is on.
    """
    seconds = int(launch.hours * 3600)
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={launch.name}",
        f"#SBATCH --array=0-{launch.workers - 1}",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={launch.cpus}",
        f"#SBATCH --mem={launch.memory_gb}G",
        f"#SBATCH --time={seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}",
        f"#SBATCH --output={Path(logs) / '%A_%a.out'}",
        "#SBATCH --signal=B:TERM@120",
    ]
    if launch.gpus:
        lines.append(f"#SBATCH --gres=gpu:{launch.gpus}")
    lines += [f"#SBATCH {option}" for option in launch.options]
    lines += ["set -euo pipefail", *([launch.setup] if launch.setup else [])]
    # The worker runs in the background of the batch shell, which gets the signal and passes it on.
    lines += [
        f"{launch.run_command('$SLURM_ARRAY_TASK_ID')} &",
        "worker=$!",
        'trap "kill -TERM $worker" TERM',
        "code=0",
        "wait $worker || code=$?",
        "wait $worker 2>/dev/null || true  # after a signal the first wait returns before the worker has ended",
        "exit $code",
    ]
    return "\n".join(lines) + "\n"


def render_skypilot(launch: Launch) -> str:
    """The task file of a SkyPilot managed job that runs one worker."""
    resources: dict = {"use_spot": launch.preemptible}
    if launch.gpus:
        resources["accelerators"] = {launch.accelerator: launch.gpus}
    if launch.instance_type is not None:
        resources["instance_type"] = launch.instance_type
    else:
        resources.update(cpus=f"{launch.cpus}+", memory=f"{launch.memory_gb}+")
    if launch.disk_gb is not None:
        resources["disk_size"] = launch.disk_gb
    task = {
        "name": launch.name,
        "resources": resources,
        "setup": launch.setup or "true",
        "run": (f'cd "{launch.workdir}"\n' if launch.workdir else "")
        + launch.run_command("${SKYPILOT_JOB_RANK:-0}")
        + "\n",
    }
    return yaml.safe_dump(task, sort_keys=False, width=1_000)


def commands(launch: Launch, folder: str | Path) -> list[list[str]]:
    """The commands that start a launch, after its files are written into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if launch.backend == "slurm":
        script = folder / f"{launch.name}.sbatch"
        (folder / "logs").mkdir(exist_ok=True)
        script.write_text(render_slurm(launch, folder / "logs"))
        return [["sbatch", str(script)]]
    if launch.backend == "skypilot":
        task = folder / f"{launch.name}.yaml"
        task.write_text(render_skypilot(launch))
        return [["sky", "jobs", "launch", "-y", "-d", "-n", launch.name, "--num-jobs", str(launch.workers), str(task)]]
    return [["bash", "-c", launch.run_command(str(rank))] for rank in range(launch.workers)]


def run_local_workers(todo: list[list[str]]) -> None:
    """Start the workers of a local launch and wait for them.

    A launch that is told to end (SIGTERM or SIGINT) tells its workers, which end their items as preempted and
    return. Workers that were not told would run on without their launch. Once they have ended the launch ends
    as the signal would have ended it, so a command after it does not run as if the queue were done.
    """
    running: list[subprocess.Popen] = []
    told: list[int] = []

    def tell_workers(number: int, _: object) -> None:
        told.append(number)
        for process in running:
            if process.poll() is None:
                process.terminate()

    # A signal handler is set in the main thread only; a launch from another thread waits as before.
    numbers = (signal.SIGTERM, signal.SIGINT) if threading.current_thread() is threading.main_thread() else ()
    previous = {number: signal.signal(number, tell_workers) for number in numbers}
    try:
        for command in todo:
            if told:
                break  # told to end while it started its workers: the ones that run are told, no more start
            running.append(subprocess.Popen(command))  # noqa: S603
        if told:
            tell_workers(told[0], None)
        for process in running:
            process.wait()
    finally:
        for number, handler in previous.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)  # None: set outside Python
    if told:
        os.kill(os.getpid(), told[0])


def submit(
    launch: Launch,
    store: RunStore,
    folder: str | Path,
    *,
    dry_run: bool = False,
    run: Callable[[list[str]], object] | None = None,
) -> list[list[str]]:
    """Write the launch into the run store and start its workers.

    Args:
        launch: What to start.
        store: The run store, which gets ``launches/<name>.json`` with the lock hash and the code shas of
            the environment the launch was made in.
        folder: Where the launch's files go: the batch script, the task file, the workers' logs.
        dry_run: Write the files and return the commands without running them.
        run: Runs one command of a SLURM or SkyPilot launch; a checked ``subprocess.run`` when ``None``.

    Returns:
        The commands of the launch. A local launch waits for its workers.
    """
    todo = commands(launch, folder)
    if dry_run:
        return todo
    record = {
        **asdict(launch),
        "time": time.time(),
        "lock_hash": lock_hash(),
        "code_shas": code_shas(),
        "commands": todo,
    }
    store.write_json(f"{LAUNCHES}/{launch.name}.json", record)
    if launch.backend == "local":
        run_local_workers(todo)
    else:
        for command in todo:
            if run is None:
                subprocess.run(command, check=True)  # noqa: S603
            else:
                run(command)
    return todo
