"""Shipping a run: the environment and the mirror go into the run store, and a new machine builds both from it."""

from __future__ import annotations

import dataclasses
import gzip
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import pytest
import yaml

from tabarena.run import WorkBatch, code_sha, lock_hash
from tabarena.run.environment import CODE_STAMP, checkout_sha
from tabflow import RunStore
from tabflow.cli import main
from tabflow.ship import (
    MIRROR_FILES,
    MIRROR_LINKS,
    REPLICA_MARKER,
    SETUP_LOCK_HELD,
    SETUP_LOCK_S,
    SHIPPED,
    ShipError,
    Shipped,
    pack,
    parse_freeze,
    parse_replicas,
    replica_url,
    replicate,
    ship,
)
from tabflow.storage import FolderStorage
from tabflow.worker import EnvironmentMismatchError

UV = """#!/bin/bash
# Stands in for uv: writes down each call and makes the interpreter of a venv, which loads every library but one.
echo "$*" >> "$UV_CALLS"
if [ "$1" = venv ]; then
    mkdir -p "${@: -1}/bin"
    printf '#!/bin/bash\\ncase "$*" in *libnothere*) exit 1 ;; esac\\nexit 0\\n' > "${@: -1}/bin/python"
    chmod +x "${@: -1}/bin/python"
fi
"""
SUDO = '#!/bin/bash\necho "sudo $*" >> "$UV_CALLS"\n'
LIBRARIES = {"libthere.so.1": "there1", "libnothere.so.9": "nothere9"}


def _checkout(folder: Path) -> Path:
    """A git checkout with a package folder, a new file and an ignored file."""

    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.org"]
        subprocess.run(["git", "-C", str(folder), *identity, *args], check=True, capture_output=True)  # noqa: S603, S607

    (folder / "pkg").mkdir(parents=True)
    (folder / "pkg" / "a.py").write_text("a = 1\n")
    (folder / "tool.sh").write_text("#!/bin/bash\n")
    (folder / "tool.sh").chmod(0o755)
    (folder / ".gitignore").write_text("*.log\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "first")
    (folder / "pkg" / "new.py").write_text("b = 1\n")
    (folder / "run.log").write_text("not shipped\n")
    return folder


def _frozen(checkout: Path) -> str:
    return f"numpy==2.3.4\ntorch==2.15.0+cpu\n-e file://{checkout}/pkg\n"


def test_the_lines_of_a_freeze_are_sorted_by_what_a_machine_does_with_them():
    frozen = parse_freeze(
        "# a comment\nnumpy==2.3.4\n-e file:///work/tabarena/packages/tabarena\n"
        "data-foundry @ file:///work/data%20foundry\nsome @ https://example.org/some-1.0-py3-none-any.whl\n"
    )

    assert frozen.pins == ("numpy==2.3.4", "some @ https://example.org/some-1.0-py3-none-any.whl")
    assert frozen.editable == (Path("/work/tabarena/packages/tabarena"),)
    assert frozen.installs == (Path("/work/data foundry"),)
    with pytest.raises(ShipError, match="only local folders"):
        parse_freeze("-e git+https://example.org/repo.git#egg=repo\n")


def test_a_checkout_is_packed_as_it_is_on_disk_and_keeps_its_identity(tmp_path):
    checkout = _checkout(tmp_path / "repo")
    sent = checkout_sha(checkout / "pkg")

    data, shas = pack(checkout, ["pkg"])

    assert "+" in sent  # the new file is a difference to the commit
    assert shas == {"pkg": sent}
    assert pack(checkout, ["pkg"])[0] == data
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data))) as archive:
        members = {member.name: member for member in archive.getmembers()}
        archive.extractall(tmp_path / "there", filter="data")
    assert sorted(members) == [".gitignore", f"pkg/{CODE_STAMP}", "pkg/a.py", "pkg/new.py", "tool.sh"]
    assert (members["tool.sh"].mode, members["pkg/a.py"].mode) == (0o755, 0o644)
    assert checkout_sha(tmp_path / "there" / "pkg") == sent
    assert checkout_sha(tmp_path / "there") is None

    with pytest.raises(ShipError, match="itself a shipped checkout"):
        pack(_checkout_from(tmp_path / "there"), ["pkg"])


def _checkout_from(folder: Path) -> Path:
    """Make an unpacked archive a git checkout of its own."""
    subprocess.run(["git", "-C", str(folder), "init", "-q"], check=True, capture_output=True)  # noqa: S603, S607
    return folder


def test_a_new_machine_builds_what_was_shipped(tmp_path, monkeypatch):
    checkout = _checkout(tmp_path / "repo")
    mirror = tmp_path / "mirror"
    (mirror / "tasks" / "small").mkdir(parents=True)
    (mirror / "tasks" / "small" / "data.parquet").write_bytes(b"rows")
    # A Hub cache holds a file once and names it by links; a link that leaves the mirror is a file of its own.
    (mirror / "hub" / "blobs").mkdir(parents=True)
    (mirror / "hub" / "snapshots" / "c1").mkdir(parents=True)
    (mirror / "hub" / "blobs" / "abc").write_bytes(b"weights")
    (mirror / "hub" / "snapshots" / "c1" / "net.ckpt").symlink_to("../../blobs/abc")
    (tmp_path / "outside.txt").write_bytes(b"outside")
    (mirror / "hub" / "outside.txt").symlink_to(tmp_path / "outside.txt")
    storage = FolderStorage(tmp_path / "store")

    sent = ship(storage, frozen=_frozen(checkout), mirror=mirror, python_version="3.12", libraries=LIBRARIES)

    assert json.loads(storage.read(f"{SHIPPED}/{MIRROR_LINKS}")) == {"hub/snapshots/c1/net.ckpt": "../../blobs/abc"}
    shipped_mirror = sorted(key for key in storage.list(f"{SHIPPED}/mirror/"))
    assert [key.removeprefix(f"{SHIPPED}/mirror/") for key in shipped_mirror] == [
        "hub/blobs/abc",  # the bytes go up once
        "hub/outside.txt",
        "tasks/small/data.parquet",
    ]

    manifest = json.loads(storage.read(sent.manifest))
    assert sent.code == {"repo/pkg": checkout_sha(checkout / "pkg")} == manifest["code"]
    assert [entry["index"] for entry in manifest["requirements"]] == [None, "https://download.pytorch.org/whl/cpu"]
    assert storage.read(manifest["requirements"][1]["key"]) == b"torch==2.15.0+cpu\n"
    assert storage.read(f"{SHIPPED}/mirror/tasks/small/data.parquet") == b"rows"
    same = ship(storage, frozen=_frozen(checkout), python_version="3.12", libraries=LIBRARIES)
    assert same.manifest == sent.manifest
    assert ship(storage, frozen=_frozen(checkout), python_version="3.12").manifest != sent.manifest

    home, tools, calls = tmp_path / "home", tmp_path / "tools", tmp_path / "uv_calls"
    home.mkdir()
    tools.mkdir()
    for name, text in (("uv", UV), ("sudo", SUDO)):
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    env = {**os.environ, "HOME": str(home), "UV_CALLS": str(calls), "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}
    script = sent.setup(str(tmp_path / "store"))

    built = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)  # noqa: S603, S607

    root = home / "tabflow_run"
    python = f"--python {root}/venv/bin/python"
    assert built.returncode == 0, built.stderr[-2000:]
    assert calls.read_text().splitlines() == [
        f"venv --python 3.12 {root}/venv",
        "sudo apt-get update -q",
        "sudo apt-get install -y -q -o DPkg::Lock::Timeout=300 nothere9",
        f"pip install {python} --no-deps -r {root}/requirements.txt",
        f"pip install {python} --no-deps --index-url https://download.pytorch.org/whl/cpu -r {root}/requirements.txt",
        f"pip install {python} --no-deps -e {root}/src/repo/pkg",
    ]
    assert checkout_sha(root / "src" / "repo" / "pkg") == sent.code["repo/pkg"]
    assert (root / "src" / "repo" / "pkg" / "new.py").is_file() and not (root / "src" / "repo" / "run.log").exists()
    assert (root / "mirror" / "tasks" / "small" / "data.parquet").read_bytes() == b"rows"
    link = root / "mirror" / "hub" / "snapshots" / "c1" / "net.ckpt"
    assert os.readlink(link) == "../../blobs/abc" and link.read_bytes() == b"weights"
    assert (root / "mirror" / "hub" / "outside.txt").read_bytes() == b"outside"

    (root / "mirror" / "tasks" / "small" / "data.parquet").unlink()
    again = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)  # noqa: S603, S607

    assert again.returncode == 0, again.stderr[-2000:]
    assert "is built" in again.stdout and len(calls.read_text().splitlines()) == 6  # a job that starts again
    assert (root / "mirror" / "tasks" / "small" / "data.parquet").is_file()
    assert link.read_bytes() == b"weights"  # the links are made again over the ones that are there


def test_a_second_setup_on_a_machine_leaves_the_mirror_files_it_holds_in_place(tmp_path):
    """A worker of the machine may be reading them while a job that starts there runs its setup."""
    store = tmp_path / "store"
    (store / SHIPPED / "mirror" / "data").mkdir(parents=True)
    (store / SHIPPED / "mirror" / "data" / "blob").write_bytes(b"rows")
    (store / SHIPPED / MIRROR_LINKS).write_text("{}")
    lines = Shipped(manifest="", mirror=True, code={}).setup(str(store)).splitlines()
    tree = next(line for line in lines if line.startswith("fetch_tree()"))
    mirror = "\n".join(lines[lines.index('mkdir -p "$ROOT/mirror"') :])
    script = f'set -euo pipefail\nSTORE="$1"\nSRC="$1"\nROOT="$2"\nfetch() {{ cp "$SRC/$1" "$2"; }}\nagain() {{ "$@"; }}\n{tree}\n{mirror}'
    run = ["bash", "-c", script, "setup", str(store), str(tmp_path / "root")]

    assert subprocess.run(run, capture_output=True, text=True, check=False).returncode == 0  # noqa: S603
    blob = tmp_path / "root" / "mirror" / "data" / "blob"
    before = blob.stat().st_ctime_ns
    time.sleep(0.01)
    assert subprocess.run(run, capture_output=True, text=True, check=False).returncode == 0  # noqa: S603
    assert blob.stat().st_ctime_ns == before and blob.read_bytes() == b"rows"  # not written again


def test_the_setup_reads_a_bucket_or_a_folder_and_refuses_what_a_machine_cannot_read():
    sent = Shipped(manifest=f"{SHIPPED}/env/abc/env.json", mirror=True, code={})

    bucket = sent.setup("gs://bucket/run 1/")

    assert "STORE='gs://bucket/run 1'" in bucket.splitlines()
    assert 'fetch() { gcloud storage cp "$SRC/$1" "$2"; }' in bucket.splitlines()
    assert 'fetch_tree() { gcloud storage rsync -r "$SRC/$1" "$2"; }' in bucket.splitlines()  # cp removes first
    assert subprocess.run(["bash", "-n"], input=bucket, text=True, check=False).returncode == 0  # noqa: S607
    assert "mirror" not in Shipped(manifest=sent.manifest, mirror=False, code={}).setup("/data/run")
    with pytest.raises(ShipError, match="neither"):
        sent.setup("s3://bucket/run")


def test_what_cannot_be_built_on_a_machine_is_refused(tmp_path):
    one, two = _checkout(tmp_path / "a" / "repo"), _checkout(tmp_path / "b" / "repo")
    storage = FolderStorage(tmp_path / "store")
    (tmp_path / "plain").mkdir()

    with pytest.raises(ShipError, match="one folder name"):
        ship(storage, frozen=f"-e file://{one}/pkg\n-e file://{two}/pkg\n")
    with pytest.raises(ShipError, match="no git checkout"):
        ship(storage, frozen=f"-e file://{tmp_path}/plain\n")
    with pytest.raises(ShipError, match="holds no file"):
        ship(storage, frozen="numpy==2.3.4\n", mirror=tmp_path / "plain")


def test_a_shipped_launch_starts_its_worker_in_the_folder_the_machine_built(tmp_path, monkeypatch, capsys):
    checkout = _checkout(tmp_path / "repo")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "file").write_text("x")
    monkeypatch.setattr("tabflow.ship.freeze", lambda python: _frozen(checkout))
    store = tmp_path / "run"
    launch = [
        *("launch", "--store", str(store), "--backend", "skypilot", "--workers", "2", "--mirror", str(mirror)),
        *("--ship", "--dry-run", "--folder", str(tmp_path / "launch")),
    ]

    RunStore.open(store).save_batch(WorkBatch(items=(), release="none", lock_hash="other", code_sha="other"))
    with pytest.raises(EnvironmentMismatchError):
        main(launch)
    assert not (store / SHIPPED).exists()

    planned = tmp_path / "planned"
    RunStore.open(planned).save_batch(WorkBatch(items=(), release="none", lock_hash=lock_hash(), code_sha=code_sha()))
    launch[2] = str(planned)
    assert main(launch) == 0

    (task,) = (yaml.safe_load(path.read_text()) for path in (tmp_path / "launch").glob("*.yaml"))
    (manifest,) = (planned / SHIPPED / "env").glob("*/env.json")
    assert f"fetch {manifest.relative_to(planned).as_posix()}" in task["setup"]
    assert task["run"].startswith('cd "$HOME/tabflow_run"\nvenv/bin/python -P -m tabflow work --store ')
    assert " --mirror mirror " in task["run"]
    assert (planned / SHIPPED / "mirror" / "file").read_text() == "x"
    assert "shipped the environment" in capsys.readouterr().out


class _Recording(FolderStorage):
    """A folder store that writes down every key it is asked to write."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.written: list[str] = []

    def write(self, key: str, data: bytes) -> None:
        self.written.append(key)
        super().write(key, data)

    def put(self, local: Path, key: str) -> None:
        self.written.append(key)
        super().put(local, key)


def test_a_second_launch_into_a_run_writes_nothing_that_its_store_holds(tmp_path):
    """The machines of the first launch may be copying these files while the second one ships."""
    checkout = _checkout(tmp_path / "repo")
    mirror = tmp_path / "mirror"
    (mirror / "tasks").mkdir(parents=True)
    (mirror / "tasks" / "a.parquet").write_bytes(b"rows")
    (mirror / "tasks" / "b.parquet").write_bytes(b"more rows")
    storage = _Recording(tmp_path / "store")
    options = {"frozen": _frozen(checkout), "mirror": mirror, "python_version": "3.12", "libraries": LIBRARIES}

    first = ship(storage, **options)
    assert f"{SHIPPED}/mirror/tasks/a.parquet" in storage.written and first.manifest in storage.written
    storage.written.clear()
    assert ship(storage, **options).manifest == first.manifest
    assert storage.written == []

    # a file that was only written again (another prepare) has its content, so it stays as it is in the store
    kept = mirror / "tasks" / "a.parquet"
    kept.write_bytes(b"rows")
    os.utime(kept, (kept.stat().st_mtime + 60, kept.stat().st_mtime + 60))
    ship(storage, **options)
    assert storage.written == [f"{SHIPPED}/{MIRROR_FILES}"]  # only the time of the local file in the list of files
    storage.written.clear()

    # the content decides and not the time: a file with other content goes up, also when it is the older file
    # (another mirror, a restored copy), and so does a new file; the state of a Hub download stays home
    changed = mirror / "tasks" / "b.parquet"
    changed.write_bytes(b"other rows")
    os.utime(changed, (changed.stat().st_mtime - 3600, changed.stat().st_mtime - 3600))
    (mirror / "tasks" / "c.parquet").write_bytes(b"new")
    for state in ("features/.cache/huggingface/download/x.parquet.lock", "hub/.locks/models--toy--net/abc.lock"):
        (mirror / state).parent.mkdir(parents=True)
        (mirror / state).write_bytes(b"")
    ship(storage, **options)
    assert sorted(storage.written) == [
        f"{SHIPPED}/{MIRROR_FILES}",
        f"{SHIPPED}/mirror/tasks/b.parquet",
        f"{SHIPPED}/mirror/tasks/c.parquet",
    ]
    assert storage.read(f"{SHIPPED}/mirror/tasks/b.parquet") == b"other rows"
    assert sorted(json.loads(storage.read(f"{SHIPPED}/{MIRROR_FILES}"))) == [f"tasks/{n}.parquet" for n in "abc"]

    # a file someone removed from the store is shipped again, whatever the list of files says
    (tmp_path / "store" / SHIPPED / "mirror" / "tasks" / "a.parquet").unlink()
    storage.written.clear()
    ship(storage, **options)
    assert storage.written == [f"{SHIPPED}/mirror/tasks/a.parquet"]


def test_the_setup_of_a_machine_tries_again_what_fails_for_a_moment(tmp_path):
    """A new machine holds the lock of its package manager for its first minutes, and a read can fail once."""
    checkout = _checkout(tmp_path / "repo")
    storage = FolderStorage(tmp_path / "store")
    sent = ship(storage, frozen=_frozen(checkout), python_version="3.12", libraries=LIBRARIES)
    home, tools, calls = tmp_path / "home", tmp_path / "tools", tmp_path / "uv_calls"
    home.mkdir()
    tools.mkdir()
    locked = '#!/bin/bash\necho "sudo $*" >> "$UV_CALLS"\n[ "$(grep -c "^sudo" "$UV_CALLS")" -gt 2 ] || exit 100\n'
    # the first read from the store fails: the store is a folder here, so the read is a `cp`
    flaky = f'#!/bin/bash\necho x >> "{tmp_path}/cp_calls"\n[ "$(wc -l < "{tmp_path}/cp_calls")" -gt 1 ] || exit 1\n'
    flaky += f'exec {shutil.which("cp")} "$@"\n'
    sleep = '#!/bin/bash\necho "sleep $*" >> "$UV_CALLS"\n'
    for name, text in (("uv", UV), ("sudo", locked), ("sleep", sleep), ("cp", flaky)):
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    env = {**os.environ, "HOME": str(home), "UV_CALLS": str(calls), "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}

    built = subprocess.run(  # noqa: S603
        ["bash", "-c", sent.setup(str(tmp_path / "store"))],  # noqa: S607
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert built.returncode == 0, built.stderr[-2000:]
    assert [line for line in calls.read_text().splitlines() if line.startswith(("sudo", "sleep"))] == [
        "sleep 10",  # the read of the manifest failed
        "sudo apt-get update -q",  # the lock is held
        "sleep 10",
        "sudo apt-get update -q",
        "sleep 20",
        "sudo apt-get update -q",
        "sudo apt-get install -y -q -o DPkg::Lock::Timeout=300 nothere9",
    ]
    assert "try 1 of 'sudo apt-get update -q' failed" in built.stdout and "try 1 of 'fetch " in built.stdout

    always = '#!/bin/bash\necho "sudo $*" >> "$UV_CALLS"\nexit 100\n'
    (tools / "sudo").write_text(always)
    (home / "tabflow_run" / "env.done").unlink()
    failed = subprocess.run(  # noqa: S603
        ["bash", "-c", sent.setup(str(tmp_path / "store"))],  # noqa: S607
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0  # a lock that never frees ends the setup, after eight tries
    assert calls.read_text().splitlines().count("sleep 70") == 1


def test_two_setups_at_once_on_one_machine_build_the_venv_once(tmp_path):
    """A scheduler that submits a job twice to a machine that is up runs two setups in one folder at the same time."""
    if shutil.which("flock") is None:
        pytest.skip("the lock of the setup is flock")
    checkout = _checkout(tmp_path / "repo")
    storage = FolderStorage(tmp_path / "store")
    (tmp_path / "mirror" / "tasks").mkdir(parents=True)
    (tmp_path / "mirror" / "tasks" / "a.parquet").write_bytes(b"rows")
    (tmp_path / "mirror" / "tasks" / "b.parquet").symlink_to("a.parquet")
    sent = ship(storage, frozen=_frozen(checkout), python_version="3.12", libraries={}, mirror=tmp_path / "mirror")
    home, tools, calls = tmp_path / "home", tmp_path / "tools", tmp_path / "uv_calls"
    home.mkdir()
    tools.mkdir()
    # a build that takes a moment: without the lock the second setup removes the venv the first one fills
    slow = UV + 'if [ "$1" = venv ]; then sleep 1; fi\n'
    for name, body in (("uv", slow), ("sudo", SUDO)):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    env = {**os.environ, "HOME": str(home), "UV_CALLS": str(calls), "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}
    script = sent.setup(str(tmp_path / "store"))

    both = [
        subprocess.Popen(["bash", "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # noqa: S603, S607
        for _ in range(2)
    ]
    ended = [process.communicate(timeout=120) for process in both]

    assert [process.returncode for process in both] == [0, 0], [err[-1500:] for _, err in ended]
    assert sum(line.startswith("venv ") for line in calls.read_text().splitlines()) == 1
    assert sum("is built" in out for out, _ in ended) == 1  # the second one found what the first one built
    root = home / "tabflow_run"
    assert (root / "mirror" / "tasks" / "b.parquet").is_symlink()
    assert (root / "mirror" / "tasks" / "b.parquet").read_bytes() == b"rows"
    assert sorted(path.name for path in (root / "mirror" / "tasks").iterdir()) == ["a.parquet", "b.parquet"]
    assert script.rstrip().endswith("exec 9>&-")  # the worker that runs after the setup holds no lock


@pytest.mark.parametrize(("flock_exit", "ends", "says"), [(1, 0, "goes on without it"), (75, 1, "has held")])
def test_a_setup_goes_on_without_locks_and_ends_behind_a_lock_that_stays_held(tmp_path, flock_exit, ends, says):
    """A file system without locks must not end every setup, and a waiting setup must not remove a venv in the making."""
    checkout = _checkout(tmp_path / "repo")
    storage = FolderStorage(tmp_path / "store")
    (tmp_path / "mirror" / "tasks").mkdir(parents=True)
    (tmp_path / "mirror" / "tasks" / "a.parquet").write_bytes(b"rows")
    sent = ship(storage, frozen=_frozen(checkout), python_version="3.12", libraries={}, mirror=tmp_path / "mirror")
    home, tools, calls = tmp_path / "home", tmp_path / "tools", tmp_path / "uv_calls"
    home.mkdir()
    tools.mkdir()
    flock = f'#!/bin/bash\necho "flock $*" >> "$UV_CALLS"\nexit {flock_exit}\n'
    for name, body in (("uv", UV), ("sudo", SUDO), ("flock", flock)):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    env = {**os.environ, "HOME": str(home), "UV_CALLS": str(calls), "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}

    done = subprocess.run(  # noqa: S603
        ["bash", "-c", sent.setup(str(tmp_path / "store"))],  # noqa: S607
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    seen = calls.read_text().splitlines()
    assert done.returncode == ends, done.stderr[-1500:]
    assert says in done.stdout
    assert seen[0] == f"flock -w {SETUP_LOCK_S} -E {SETUP_LOCK_HELD} 9"
    assert any(line.startswith("venv ") for line in seen) == (ends == 0), "behind a held lock nothing is built"


def _machine(tmp_path: Path, zone: str | None = None) -> dict[str, str]:
    """The environment of a new machine: uv and sudo stand in, and curl answers the zone of the machine."""
    home, tools = tmp_path / "home", tmp_path / "tools"
    home.mkdir(exist_ok=True)
    tools.mkdir(exist_ok=True)
    curl = "#!/bin/bash\nexit 7\n" if zone is None else f"#!/bin/bash\necho projects/1/zones/{zone}\n"
    for name, text in (("uv", UV), ("sudo", SUDO), ("curl", curl)):
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    calls = str(tmp_path / "uv_calls")
    return {**os.environ, "HOME": str(home), "UV_CALLS": calls, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}


def _shipped_run(tmp_path: Path) -> tuple[Path, Shipped]:
    checkout = _checkout(tmp_path / "repo")
    mirror = tmp_path / "mirror"
    (mirror / "tasks").mkdir(parents=True)
    (mirror / "tasks" / "data.parquet").write_bytes(b"rows")
    store = tmp_path / "eu" / "me" / "run"
    sent = ship(FolderStorage(store), frozen=_frozen(checkout), mirror=mirror, python_version="3.12", libraries={})
    return store, sent


def test_a_copy_is_named_by_the_path_of_the_store_below_its_root():
    assert replica_url("gs://cache-eu/me/run 1/", "gs://cache-us/") == "gs://cache-us/me/run 1"
    assert replica_url("/data/me/run", "/copies") == "/copies/data/me/run"
    assert parse_replicas(["us=gs://cache-us", "asia=gs://cache-asia"]) == {
        "us": "gs://cache-us",
        "asia": "gs://cache-asia",
    }
    with pytest.raises(ShipError, match="continent=root"):
        parse_replicas(["gs://cache-us"])
    with pytest.raises(ShipError, match="no continent"):
        parse_replicas(["mars=gs://cache-mars"])


def test_a_machine_reads_the_complete_copy_on_its_continent_and_the_run_store_elsewhere(tmp_path):
    store, sent = _shipped_run(tmp_path)
    replicas = replicate(str(store), sent.token, {"us": str(tmp_path / "us")})
    copy = tmp_path / "us" / str(store).strip("/")
    assert replicas == {"us": str(copy)}
    assert (copy / SHIPPED / REPLICA_MARKER).read_text() == sent.token
    script = dataclasses.replace(sent, replicas=replicas).setup(str(store))
    # the run store's copy of the mirror says another thing, so the file a machine gets tells where it read
    (store / SHIPPED / "mirror" / "tasks" / "data.parquet").write_bytes(b"from the run store")

    def build(zone: str | None, **extra: str) -> tuple[str, bytes]:
        root = tmp_path / "home" / "tabflow_run"
        shutil.rmtree(root, ignore_errors=True)
        env = {**_machine(tmp_path, zone), **extra}
        built = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)  # noqa: S603, S607
        assert built.returncode == 0, built.stderr[-2000:]
        return built.stdout, (root / "mirror" / "tasks" / "data.parquet").read_bytes()

    out, data = build("us-south1-b")
    assert data == b"rows" and "the copy on us" in out
    assert build("northamerica-northeast1-a")[1] == b"rows"
    assert build("europe-west2-c")[1] == b"from the run store"  # no copy on eu
    assert build("asia-east1-a")[1] == b"from the run store"
    assert build(None)[1] == b"from the run store"  # no metadata server: no continent
    assert build(None, TABFLOW_CONTINENT="us")[1] == b"rows"

    (copy / SHIPPED / REPLICA_MARKER).write_text("an earlier ship")  # a copy being written, or of an earlier ship
    out, data = build("us-south1-b")
    assert data == b"from the run store" and "not complete for this ship" in out


def test_a_copy_keeps_the_files_of_an_earlier_ship_and_a_new_ship_has_a_new_token(tmp_path):
    """A machine of the earlier ship may be reading them."""
    store, sent = _shipped_run(tmp_path)
    replicate(str(store), sent.token, {"us": str(tmp_path / "us")})
    copy = tmp_path / "us" / str(store).strip("/")
    (copy / SHIPPED / "mirror" / "kept.bin").write_bytes(b"held")
    (tmp_path / "mirror" / "tasks" / "data.parquet").write_bytes(b"new rows")

    again = ship(FolderStorage(store), frozen=_frozen(tmp_path / "repo"), mirror=tmp_path / "mirror", libraries={})
    replicate(str(store), again.token, {"us": str(tmp_path / "us")})

    assert again.token != sent.token
    assert (copy / SHIPPED / REPLICA_MARKER).read_text() == again.token
    assert (copy / SHIPPED / "mirror" / "tasks" / "data.parquet").read_bytes() == b"new rows"
    assert (copy / SHIPPED / "mirror" / "kept.bin").read_bytes() == b"held"
    with pytest.raises(ShipError, match="neither"):
        dataclasses.replace(sent, replicas={"us": "s3://bucket"}).setup(str(store))
    bucket = dataclasses.replace(sent, replicas={"us": "gs://cache-us/me/run"}).setup("gs://cache-eu/me/run")
    assert subprocess.run(["bash", "-n"], input=bucket, text=True, check=False).returncode == 0  # noqa: S607
