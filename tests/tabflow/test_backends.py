"""The backends: one worker command, as a SLURM array, as SkyPilot jobs, or as local processes."""

from __future__ import annotations

import dataclasses
import os
import shlex
import signal
import subprocess
import sys
import threading

import pytest
import yaml

from tabflow import (
    Launch,
    submit,
)
from tabflow.backends import (
    SKY_NAME_LIMIT,
    card_problem,
    commands,
    render_skypilot,
    render_slurm,
    run_local_workers,
)


def _launch(**changes) -> Launch:
    values = {
        "store": "gs://bucket/run 1",
        "mirror": "/mnt/mirror",
        "name": "tabflow-test",
        "python": "/venv/bin/python",
    }
    return Launch(**{**values, **changes})


def test_every_backend_starts_the_same_worker_command():
    launch = _launch(methods=("LightGBM", "RealMLP"), stage_to="/local/tasks", preemptible=False)

    command = launch.worker_command("$RANK")

    assert command == (
        "/venv/bin/python -P -m tabflow work --store 'gs://bucket/run 1' --preemptible 0 --machine default "
        "--mirror /mnt/mirror "
        "--stage-to /local/tasks --method LightGBM --method RealMLP --rank $RANK"
    )
    # a worker that was given no GPU is told nothing, and checks a card its machine has all the same
    assert "--gpus" not in command
    assert "--mirror" not in _launch(mirror=None).worker_command()
    assert " --gpus 1 " in _launch(gpus=1).worker_command(), "a worker knows that its launch gave it a GPU"
    assert (
        "--require-features" not in command
        and " --require-features " in _launch(require_features=True).worker_command()
    )


def test_machines_that_are_not_preempted_can_take_every_item():
    """An item that lost its preemptible machine in every attempt finishes on one that is not preempted."""
    planned, every = _launch(preemptible=False), _launch(preemptible=False, all_items=True)

    assert " --preemptible 0 " in planned.worker_command()
    assert "--preemptible" not in every.worker_command(), "a worker that is told no kind takes both"
    assert (
        yaml.safe_load(render_skypilot(dataclasses.replace(every, backend="skypilot")))["resources"]["use_spot"]
        is False
    )
    with pytest.raises(ValueError, match="must not run on one"):
        _launch(all_items=True)  # the items planned to avoid preemptible machines stay off them


def test_a_slurm_launch_is_an_array_that_passes_the_end_signal_to_the_worker(tmp_path):
    launch = _launch(
        backend="slurm", workers=50, cpus=16, memory_gb=64, gpus=1, hours=36.5, options=("--partition=gpu",)
    )

    script = render_slurm(launch, tmp_path / "logs")

    for line in (
        "#SBATCH --array=0-49",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=64G",
        "#SBATCH --time=36:30:00",
        "#SBATCH --gres=gpu:1",
        "#SBATCH --partition=gpu",
        "#SBATCH --signal=B:TERM@120",
        f"#SBATCH --output={tmp_path / 'logs'}/%A_%a.out",
    ):
        assert line in script.splitlines()
    assert "--rank $SLURM_ARRAY_TASK_ID &" in script
    assert 'trap "kill -TERM $worker" TERM' in script
    assert subprocess.run(["bash", "-n"], input=script, text=True, check=False).returncode == 0  # noqa: S607
    assert "--gres" not in render_slurm(_launch(backend="slurm"), tmp_path)


def test_the_slurm_script_waits_for_a_worker_that_was_told_to_end(tmp_path):
    worker = tmp_path / "worker.sh"
    worker.write_text('trap "sleep 0.3; echo recorded > $1; exit 143" TERM\nsleep 30 &\nwait $!\n')
    launch = _launch(backend="slurm", python="bash")
    script = render_slurm(launch, tmp_path).replace(
        launch.worker_command("$SLURM_ARRAY_TASK_ID"), f"bash {worker} {tmp_path}/out"
    )
    path = tmp_path / "job.sh"
    path.write_text(script)

    job = subprocess.Popen(["bash", str(path)])  # noqa: S603, S607
    subprocess.run(["sleep", "0.5"], check=True)  # noqa: S607
    job.terminate()

    assert job.wait(timeout=20) == 143
    assert (tmp_path / "out").read_text().strip() == "recorded"


def test_a_skypilot_launch_is_one_task_file_for_every_job():
    spot = yaml.safe_load(render_skypilot(_launch(backend="skypilot", gpus=1, setup="uv pip install tabarena")))
    on_demand = yaml.safe_load(
        render_skypilot(_launch(backend="skypilot", preemptible=False, instance_type="n2-standard-16"))
    )

    assert spot["resources"] == {"use_spot": True, "accelerators": {"L4": 1}, "cpus": "16+", "memory": "64+"}
    assert spot["setup"] == "uv pip install tabarena"
    assert spot["run"].strip().endswith("--rank ${SKYPILOT_JOB_RANK:-0}")
    assert on_demand["resources"] == {"use_spot": False, "instance_type": "n2-standard-16"}
    assert not spot["run"].startswith("cd ")
    shipped = _launch(backend="skypilot", workdir="$HOME/tabflow_run", python="venv/bin/python", mirror="mirror")
    assert yaml.safe_load(render_skypilot(shipped))["run"].startswith(
        'cd "$HOME/tabflow_run"\nvenv/bin/python -P -m tabflow work --store '
    )


def test_a_launch_passes_the_modules_of_methods_outside_the_registry_on_to_its_machines(monkeypatch):
    monkeypatch.delenv("TABARENA_METHOD_MODULES", raising=False)
    assert _launch().env == ()
    assert _launch().run_command().startswith("/venv/bin/python -P -m tabflow work ")

    monkeypatch.setenv("TABARENA_METHOD_MODULES", "private_methods,more_methods")
    worker, certify = _launch(backend="skypilot"), _launch(command="tabflow certify --method X")
    assert worker.env == (("TABARENA_METHOD_MODULES", "private_methods,more_methods"),)
    run = yaml.safe_load(render_skypilot(worker))["run"]
    assert run.startswith(
        "env TABARENA_METHOD_MODULES=private_methods,more_methods /venv/bin/python -P -m tabflow work"
    )
    assert (
        certify.run_command() == "env TABARENA_METHOD_MODULES=private_methods,more_methods tabflow certify --method X"
    )


def test_commands_and_what_a_launch_leaves_in_the_store(flow, tmp_path):
    slurm, sky = _launch(backend="slurm", workers=3), _launch(backend="skypilot", workers=3)

    assert commands(slurm, tmp_path) == [["sbatch", str(tmp_path / "tabflow-test.sbatch")]]
    assert commands(sky, tmp_path)[0][:8] == ["sky", "jobs", "launch", "-y", "-d", "-n", "tabflow-test", "--num-jobs"]
    assert (tmp_path / "tabflow-test.yaml").is_file()
    assert [c[:2] for c in commands(_launch(workers=2), tmp_path)] == [["bash", "-c"]] * 2

    assert submit(slurm, flow.store, tmp_path, dry_run=True) == commands(slurm, tmp_path)
    assert not [key for key in flow.storage.files if key.startswith("launches/")]

    ran = []
    submit(slurm, flow.store, tmp_path, run=ran.append)
    record = flow.store.read_json("launches/tabflow-test.json")
    assert ran == [["sbatch", str(tmp_path / "tabflow-test.sbatch")]]
    assert (record["backend"], record["workers"], record["commands"]) == ("slurm", 3, ran)
    assert record["lock_hash"] and "tabarena" in record["code_shas"]


def test_a_local_launch_that_is_told_to_end_tells_its_workers(tmp_path):
    """Workers that were not told would run on after their launch, with their items."""
    worker = (
        "import signal, sys, time, pathlib\n"
        "def end(*_):\n"
        "    pathlib.Path(sys.argv[1]).write_text('told')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, end)\n"
        "pathlib.Path(sys.argv[1] + '.up').write_text('')\n"
        "time.sleep(120)\n"
    )
    notes = [tmp_path / "worker-0", tmp_path / "worker-1"]
    # a local launch starts each worker through a shell, as `commands` writes it
    todo = [["bash", "-c", shlex.join([sys.executable, "-c", worker, str(note)])] for note in notes]

    def end_the_launch() -> None:
        while not all(note.with_name(note.name + ".up").is_file() for note in notes):
            threading.Event().wait(0.05)
        os.kill(os.getpid(), signal.SIGTERM)

    ended_as = []  # what the launch does once its workers have ended: here the handler of the test gets the signal

    def before(number: int, _: object) -> None:
        ended_as.append((number, [note.is_file() for note in notes]))

    default = signal.signal(signal.SIGTERM, before)
    try:
        threading.Thread(target=end_the_launch, daemon=True).start()
        run_local_workers(todo)

        assert [note.read_text() for note in notes] == ["told", "told"]
        assert ended_as == [(signal.SIGTERM, [True, True])], "the launch ends as the signal ends it, after its workers"
        assert signal.getsignal(signal.SIGTERM) is before
    finally:
        signal.signal(signal.SIGTERM, default)


def test_a_card_needs_kernels_of_its_generation_in_the_installed_torch(monkeypatch):
    builds = {
        "cu126": ("2.13.0+cu126", (50, 60, 70, 75, 80, 86, 90)),
        "cu129": ("2.13.0+cu129", (75, 80, 86, 90, 100, 120)),
        "cpu": ("2.13.0+cpu", None),
        "unnamed": ("2.0.0+cu118", ()),
        "none": None,
    }

    def problem(card: str, build: str) -> str | None:
        monkeypatch.setattr("tabflow.backends.torch_kernels", lambda: builds[build])
        return card_problem(card)

    assert problem("L4", "cu126") is None and problem("L4", "cu129") is None, "sm_86 kernels run on sm_89"
    assert problem("H100", "cu126") is None and problem("T4", "cu129") is None
    refused = problem("RTXPRO6000", "cu126")
    assert "torch 2.13.0+cu126" in refused and "none that runs on RTXPRO6000 (sm_120)" in refused
    assert problem("RTXPRO6000", "cu129") is None
    assert problem("B200", "cu126") is not None and problem("B200", "cu129") is None
    assert problem("a card of tomorrow", "cu126") is None, "a card without a known capability is the worker's to check"
    assert problem("RTXPRO6000", "none") is None, "no torch: nothing to compare"
    assert problem("RTXPRO6000", "unnamed") is None, "a CUDA build that names no kernels here: the worker's to check"
    assert "built without CUDA" in problem("L4", "cpu"), "a build without CUDA computes on no card"
    assert "built without CUDA" in problem(None, "cpu") and problem(None, "cu126") is None, (
        "a launch without a card name"
    )
    monkeypatch.undo()
    # the build of this environment, asked in a process of its own: a test process that imported torch cannot
    # fork an item any more, as a worker cannot
    asks = "from tabflow.backends import torch_kernels as k; f = k(); assert f is None or (f[0] and all(a >= 30 for a in f[1] or ())), f"
    subprocess.run([sys.executable, "-P", "-c", asks], check=True)  # noqa: S603


def test_a_skypilot_launch_name_leaves_room_for_the_job_id_in_the_cluster_name():
    name = Launch(store="gs://b/r", mirror=None, backend="skypilot").name
    assert len(f"{name}-12345678-a2c58dae") <= 35, "GCP's limit, past which SkyPilot cuts the job id away"
    assert len(name) <= SKY_NAME_LIMIT
    with pytest.raises(ValueError, match="share machines"):
        _launch(backend="skypilot", name="tabflow-20261217-105109")
    assert _launch(backend="slurm", name="tabflow-20261217-105109").name == "tabflow-20261217-105109"
