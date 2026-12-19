"""Ship a run to machines that share no disk with the launcher.

A SkyPilot machine starts empty: it has neither the launcher's venv nor the run mirror. :func:`ship` writes
both into the run store, which every worker can reach anyway. The environment goes there as the pins of
``uv pip freeze`` and one archive per checkout that a distribution is installed from. An archive has no git
history, so each folder of it with an editable install carries the identity :func:`tabarena.run.code_shas`
gives it on the launcher. :meth:`Shipped.setup` is the shell that turns the files back into a venv and a
mirror on a new machine, so a worker there computes the lock hash and the code sha the batch was planned with.

Every new machine reads the whole of ``shipped/`` (about 120 GB with the mirror of a full run). Read across
continents, each machine pays for that transfer. :func:`ship` therefore copies ``shipped/`` into a store per
continent (``replicas``), bucket to bucket, and a machine reads the copy on its own continent once that copy is
complete for this ship; otherwise it reads the run store as before.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlparse

from tabarena.run.environment import CODE_STAMP, checkout_sha

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tabflow.storage import Storage

SHIPPED = "shipped"
"""The prefix of the run store that holds what was shipped."""
REMOTE_ROOT = "$HOME/tabflow_run"
"""Where a machine builds the run, as its shell reads it: ``venv``, ``src`` and ``mirror`` below it."""
REMOTE_PYTHON = "venv/bin/python"
REMOTE_MIRROR = "mirror"
"""The interpreter and the mirror of a shipped run, below :data:`REMOTE_ROOT`."""
SETUP_TRIES = 8
"""How often the setup of a machine tries a read from the store or a call of the package manager, with a longer
wait after each failure: 10 seconds, then 20, up to 70."""
SETUP_LOCK_S = 7200
"""Seconds the setup of a machine waits for another setup in the same folder: longer than a setup takes with every
retry of the package manager, after which the waiting setup ends."""
SETUP_LOCK_HELD = 75
"""The exit code ``flock`` is asked to give when the wait ran out, which tells it from a file system without locks."""
MIRROR_LINKS = "mirror.links.json"
"""Below the shipped files: the links of the mirror, by name with their target."""
MIRROR_FILES = "mirror.files.json"
"""Below the shipped files: the sha256 of every shipped file of the mirror, with the size and the time of the local
file it was read from. A later ship reads a file again only when its size or time differs."""
PACKAGE_LOCK_S = 300
"""How long one call of the package manager waits for its lock on a machine."""
TORCH_INDEX = "https://download.pytorch.org/whl/{tag}"
SYSTEM_LIBRARIES = {"libgomp.so.1": "libgomp1"}
"""Shared libraries that a pinned wheel loads and does not bring, with the Debian package of each. LightGBM
loads the OpenMP runtime of the system, and the image of a cloud machine has none."""
_TORCH_BUILD = re.compile(r"==[^+\s]+\+(cpu|cu\d+)$")
REPLICA_MARKER = "replica.json"
"""Below the shipped files of a copy: the token of the ship it is complete for, written after every other file."""
CONTINENTS = {
    "us": "us",
    "northamerica": "us",
    "southamerica": "us",
    "europe": "eu",
    "me": "eu",
    "africa": "eu",
    "asia": "asia",
    "australia": "asia",
}
"""The continent of a GCP region by the first part of its name (``us-south1``, ``europe-north1``), as a machine
finds the copy of the shipped files to read."""
ZONE_URL = "http://metadata.google.internal/computeMetadata/v1/instance/zone"
"""Where a GCP machine reads its zone (``projects/<number>/zones/us-south1-b``)."""


class ShipError(RuntimeError):
    """The environment cannot be shipped as it is."""


@dataclass(frozen=True)
class Frozen:
    """The lines of ``uv pip freeze``, by what a new machine does with them."""

    pins: tuple[str, ...]
    """Requirements to install as they are."""
    editable: tuple[Path, ...]
    """Folders that are installed with ``-e``."""
    installs: tuple[Path, ...]
    """Folders that are installed from their path without ``-e``."""


def _folder(spec: str) -> Path | None:
    spec = spec.strip()
    return Path(unquote(urlparse(spec).path)) if spec.startswith("file://") else None


def parse_freeze(text: str) -> Frozen:
    """Sort the lines of ``uv pip freeze``.

    Raises:
        ShipError: An editable install that is not a local folder.
    """
    pins, editable, installs = [], [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-e "):
            folder = _folder(line[3:])
            if folder is None:
                raise ShipError(f"Cannot ship the editable requirement {line!r}: only local folders are shipped.")
            editable.append(folder)
        elif " @ " in line and _folder(line.split(" @ ", 1)[1]) is not None:
            installs.append(_folder(line.split(" @ ", 1)[1]))
        else:
            pins.append(line)
    return Frozen(tuple(pins), tuple(editable), tuple(installs))


def freeze(python: str | Path) -> str:
    """``uv pip freeze`` of the environment of an interpreter."""
    uv = shutil.which("uv")
    if uv is None:
        raise ShipError("Shipping an environment needs uv on the PATH of the launcher.")
    done = subprocess.run(  # noqa: S603
        [uv, "pip", "freeze", "--python", str(python)], check=True, capture_output=True, text=True
    )
    return done.stdout


def _checkout(folder: Path) -> Path:
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "-C", str(folder), "rev-parse", "--show-toplevel"],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ShipError(
            f"{folder} is installed from a folder that is no git checkout; it cannot be shipped."
        ) from error
    return Path(done.stdout.strip())


def pack(root: Path, stamped: Sequence[str] = ()) -> tuple[bytes, dict[str, str]]:
    """A checkout as a gzip tar archive.

    The archive holds the tracked files as they are on disk and the new files that are not ignored. Each folder
    of ``stamped`` gets one more file, :data:`tabarena.run.environment.CODE_STAMP`, with the identity of its code.
    The same tree packs to the same bytes.

    Args:
        root: The top folder of the checkout.
        stamped: The folders that get a stamp, relative to ``root``.

    Returns:
        The archive and the identity of each stamped folder.

    Raises:
        ShipError: A folder without a commit to name its code by, or a checkout that already holds a stamp.
    """
    listed = subprocess.run(  # noqa: S603
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
        check=True,
        capture_output=True,
    ).stdout
    names = sorted({name for name in listed.decode().split("\0") if name and (root / name).is_file()})
    stamps: dict[str, str] = {}
    for folder in sorted(stamped):
        sha = checkout_sha(root / folder)
        if sha is None:
            raise ShipError(f"{root / folder} has no commit to name its code by.")
        stamps[(Path(folder) / CODE_STAMP).as_posix()] = sha
    held = sorted(name for name in names if Path(name).name == CODE_STAMP)
    if held:
        raise ShipError(f"{root} holds {held}: it is itself a shipped checkout.")
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:

        def add(name: str, data: bytes, mode: int) -> None:
            member = tarfile.TarInfo(name)
            member.size, member.mode, member.mtime = len(data), mode, 0
            archive.addfile(member, io.BytesIO(data))

        for name in names:
            path = root / name
            add(name, path.read_bytes(), 0o755 if path.stat().st_mode & 0o100 else 0o644)
        for name, sha in stamps.items():
            add(name, (sha + "\n").encode(), 0o644)
    packed = io.BytesIO()
    with gzip.GzipFile(fileobj=packed, mode="wb", mtime=0) as file:
        file.write(raw.getvalue())
    return packed.getvalue(), {str(Path(name).parent): sha for name, sha in stamps.items()}


@dataclass(frozen=True)
class Shipped:
    """What :func:`ship` wrote into a run store."""

    manifest: str
    """The key of the environment's manifest."""
    mirror: bool
    """Whether the run mirror was shipped."""
    code: dict[str, str]
    """The identity of each folder with an editable install, by its path below the folder of the checkouts."""
    replicas: dict[str, str] = field(default_factory=dict)
    """The copies of the shipped files: per continent (a value of :data:`CONTINENTS`), the store that holds them."""
    token: str = ""
    """What the marker of a complete copy says (:data:`REPLICA_MARKER`): the digest of this ship's files."""

    def setup(self, store: str) -> str:
        """The shell that builds the venv, and the mirror when one was shipped, below :data:`REMOTE_ROOT`.

        A machine that has built this manifest before keeps its venv, which a job that starts again after a
        preemption relies on. Two setups at once on one machine run one after the other: a scheduler that
        submits a job a second time to a machine that is up starts the second while the first builds, and the
        second waits for the lock and finds the venv built. The mirror is synced each time, and the sync leaves
        a file alone that the machine holds already: a worker of the machine may be reading it. A copy over it
        would not do: ``gcloud storage cp`` removes the file before it writes it again, and a reader in between
        finds no file (a 5 GB dataset is gone for half a minute). A link in the mirror is swapped in one step, so
        a reader finds it at any moment. A read
        from the store and a call of the package manager are tried again when they fail: a new machine runs its
        own package updates for its first minutes and holds the lock meanwhile, and an object that a later
        launch writes again cannot be read for a moment.

        With ``replicas`` the machine reads the shipped files from the copy on its continent, which it takes from
        its zone (``TABFLOW_CONTINENT`` names the continent in place of the zone), when that copy's marker states
        the token of this ship. Without a copy on its continent, or with an incomplete or older one, it reads
        the run store.

        Args:
            store: The run store as the machine reaches it: ``gs://bucket/prefix`` or a folder.

        Raises:
            ShipError: A store the machine has no command to read from.
        """
        store = store.rstrip("/")
        if store.startswith("gs://"):
            # rsync compares the size and the modification time, which it sets to the object's on a file it writes
            one, tree = 'gcloud storage cp "$SRC/$1" "$2"', 'gcloud storage rsync -r "$SRC/$1" "$2"'
        elif "://" not in store:
            # rsync writes a file it changes under another name and renames it; cp would empty it first
            one = 'cp "$SRC/$1" "$2"'
            tree = (
                'if command -v rsync >/dev/null 2>&1; then rsync -a "$SRC/$1/" "$2/"; else cp -r "$SRC/$1/." "$2"; fi'
            )
        else:
            raise ShipError(f"A new machine can read a run store on gs:// or in a folder, and {store!r} is neither.")
        lines = [
            "set -euo pipefail",
            'export PATH="$HOME/.local/bin:$PATH"',
            f"STORE={shlex.quote(store)}",
            'SRC="$STORE"',
            f'ROOT="{REMOTE_ROOT}"',
            f"fetch() {{ {one}; }}",
            f"fetch_tree() {{ {tree}; }}",
            f'again() {{ local n=0; until "$@"; do n=$((n + 1)); [ $n -lt {SETUP_TRIES} ] || return 1; '
            "echo \"try $n of '$*' failed, waiting\"; sleep $((10 * n)); done; }",
            'mkdir -p "$ROOT"',
            *self._replica_lines(store),
            'exec 9>"$ROOT/setup.lock"',
            # Without flock, or on a file system that has no locks, the setup goes on without the lock. Behind
            # a setup that holds the lock for longer than a setup can take, it ends: going on would remove the
            # environment the other one is building.
            "if command -v flock >/dev/null 2>&1; then",
            f"    locked=0; flock -w {SETUP_LOCK_S} -E {SETUP_LOCK_HELD} 9 || locked=$?",
            f'    if [ "$locked" = {SETUP_LOCK_HELD} ]; then',
            f'        echo "another setup has held $ROOT/setup.lock for {SETUP_LOCK_S} seconds"; exit 1',
            "    fi",
            '    [ "$locked" = 0 ] || echo "no lock on $ROOT/setup.lock (flock: $locked), the setup goes on without it"',
            "fi",
            f'again fetch {shlex.quote(self.manifest)} "$ROOT/env.json"',
            'if [ -f "$ROOT/env.done" ] && cmp -s "$ROOT/env.json" "$ROOT/env.done"; then',
            '    echo "the environment of $ROOT/env.json is built"',
            "else",
            "    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh",
            '    rm -rf "$ROOT/src" "$ROOT/venv" "$ROOT/env.done"',
            '    mkdir -p "$ROOT/src"',
            '    python3 - "$ROOT/env.json" > "$ROOT/env.sh" <<\'PY\'',
            "import json, shlex, sys",
            "m = json.load(open(sys.argv[1]))",
            "print(f\"PYTHON_VERSION={shlex.quote(m['python'])}\")",
            'for r in m["requirements"]:',
            "    print(f\"REQUIREMENTS+=({shlex.quote(r['key'])} {shlex.quote(r['index'] or '-')})\")",
            'for r in m["checkouts"]:',
            "    print(f\"CHECKOUTS+=({shlex.quote(r['name'])} {shlex.quote(r['key'])})\")",
            '    print("".join(f"EDITABLE+=({shlex.quote(r[\'name\'] + \'/\' + rel)})\\n" for rel in r["editable"]), end="")',
            '    print("".join(f"INSTALL+=({shlex.quote(r[\'name\'] + \'/\' + rel)})\\n" for rel in r["install"]), end="")',
            'for file, package in m["libraries"].items():',
            '    print(f"LIBRARIES+=({shlex.quote(file)} {shlex.quote(package)})")',
            "PY",
            "    REQUIREMENTS=(); CHECKOUTS=(); EDITABLE=(); INSTALL=(); LIBRARIES=(); MISSING=()",
            '    source "$ROOT/env.sh"',
            '    uv venv --python "$PYTHON_VERSION" "$ROOT/venv"',
            # The interpreter of the venv is asked: another one on the machine can find libraries of its own.
            "    for ((i = 0; i < ${#LIBRARIES[@]}; i += 2)); do",
            '        "$ROOT/venv/bin/python" -c "import ctypes, sys; ctypes.CDLL(sys.argv[1])" "${LIBRARIES[i]}" \\',
            '            2>/dev/null || MISSING+=("${LIBRARIES[i + 1]}")',
            "    done",
            "    if [ ${#MISSING[@]} -gt 0 ]; then",
            "        again sudo apt-get update -q",
            f'        again sudo apt-get install -y -q -o DPkg::Lock::Timeout={PACKAGE_LOCK_S} "${{MISSING[@]}}"',
            "    fi",
            "    for ((i = 0; i < ${#REQUIREMENTS[@]}; i += 2)); do",
            '        again fetch "${REQUIREMENTS[i]}" "$ROOT/requirements.txt"',
            '        index=(); [ "${REQUIREMENTS[i + 1]}" = "-" ] || index=(--index-url "${REQUIREMENTS[i + 1]}")',
            '        uv pip install --python "$ROOT/venv/bin/python" --no-deps ${index[@]+"${index[@]}"} \\',
            '            -r "$ROOT/requirements.txt"',
            "    done",
            "    for ((i = 0; i < ${#CHECKOUTS[@]}; i += 2)); do",
            '        mkdir -p "$ROOT/src/${CHECKOUTS[i]}"',
            '        again fetch "${CHECKOUTS[i + 1]}" "$ROOT/checkout.tar.gz"',
            '        tar -xzf "$ROOT/checkout.tar.gz" -C "$ROOT/src/${CHECKOUTS[i]}"',
            "    done",
            '    for rel in ${EDITABLE[@]+"${EDITABLE[@]}"}; do',
            '        uv pip install --python "$ROOT/venv/bin/python" --no-deps -e "$ROOT/src/$rel"',
            "    done",
            '    for rel in ${INSTALL[@]+"${INSTALL[@]}"}; do',
            '        uv pip install --python "$ROOT/venv/bin/python" --no-deps "$ROOT/src/$rel"',
            "    done",
            '    rm -f "$ROOT/checkout.tar.gz"',
            '    "$ROOT/venv/bin/python" -P -c "import tabflow"',
            '    cp "$ROOT/env.json" "$ROOT/env.done"',
            "fi",
        ]
        if self.mirror:
            lines += [
                'mkdir -p "$ROOT/mirror"',
                f'again fetch_tree {shlex.quote(f"{SHIPPED}/mirror")} "$ROOT/mirror"',
                f'again fetch {shlex.quote(f"{SHIPPED}/{MIRROR_LINKS}")} "$ROOT/mirror.links.json"',
                'python3 - "$ROOT/mirror" "$ROOT/mirror.links.json" <<\'PY\'',
                "import json, os, sys",
                "for name, target in json.load(open(sys.argv[2])).items():",
                "    path = os.path.join(sys.argv[1], name)",
                "    os.makedirs(os.path.dirname(path), exist_ok=True)",
                '    fresh = f"{path}.{os.getpid()}.new"',
                "    os.symlink(target, fresh)",
                "    os.replace(fresh, path)",
                "PY",
            ]
        lines.append("exec 9>&-")  # the lock ends with the setup, not with the shell that runs the worker after it
        return "\n".join(lines) + "\n"

    def _replica_lines(self, store: str) -> list[str]:
        """The shell that points ``SRC`` at the copy on the machine's continent when that copy is complete."""
        replicas = {continent: url.rstrip("/") for continent, url in sorted(self.replicas.items())}
        if not replicas:
            return []
        for url in replicas.values():
            if not url.startswith("gs://") and "://" in url:
                raise ShipError(f"A new machine can read a copy on gs:// or in a folder, and {url!r} is neither.")
        regions = " ".join(f"{prefix}) continent={continent} ;;" for prefix, continent in CONTINENTS.items())
        cases = " ".join(f"{continent}) REPLICA={shlex.quote(url)} ;;" for continent, url in replicas.items())
        return [
            'continent="${TABFLOW_CONTINENT:-}"',
            'if [ -z "$continent" ]; then',
            f'    zone=$(curl -sf -m 5 -H "Metadata-Flavor: Google" {ZONE_URL} 2>/dev/null || true)',
            '    region="${zone##*/}"',
            f'    case "${{region%%-*}}" in {regions} *) continent="" ;; esac',
            "fi",
            f'REPLICA=""; case "$continent" in {cases} *) ;; esac',
            'if [ -n "$REPLICA" ] && [ "$REPLICA" != "$STORE" ]; then',
            '    SRC="$REPLICA"',
            f'    marker=""; fetch {shlex.quote(f"{SHIPPED}/{REPLICA_MARKER}")} "$ROOT/replica.$$" >/dev/null 2>&1 \\',
            '        && marker=$(cat "$ROOT/replica.$$"); rm -f "$ROOT/replica.$$"',
            f'    if [ "$marker" = {shlex.quote(self.token)} ]; then',
            '        echo "reading the shipped files from $REPLICA, the copy on $continent"',
            "    else",
            '        echo "the copy on $continent ($REPLICA) is not complete for this ship: reading $STORE"',
            '        SRC="$STORE"',
            "    fi",
            "fi",
        ]


def replica_url(store: str, root: str) -> str:
    """The copy of ``store`` below ``root``: the path of the store below its bucket or folder, appended to ``root``.

    ``gs://cache-eu/me/run`` has its copy below ``gs://cache-us`` at ``gs://cache-us/me/run``. A folder store
    keeps its whole path below a folder root.
    """
    parsed = urlparse(str(store))
    path = parsed.path if parsed.scheme else os.path.abspath(store)
    return f"{root.rstrip('/')}/{path.strip('/')}"


def parse_replicas(specs: Sequence[str]) -> dict[str, str]:
    """``continent=root`` pairs (``us=gs://cache-us``) by continent.

    Raises:
        ShipError: A pair without ``=`` or a continent that is no value of :data:`CONTINENTS`.
    """
    roots = {}
    for spec in specs:
        continent, sep, root = spec.partition("=")
        if not sep or not root:
            raise ShipError(f"A copy is named as continent=root, such as us=gs://bucket, and {spec!r} is not.")
        if continent not in set(CONTINENTS.values()):
            raise ShipError(f"{continent!r} is no continent of a copy: one of {sorted(set(CONTINENTS.values()))}.")
        roots[continent] = root
    return roots


def _sync_tree(source: str, target: str) -> None:
    """Copy the files of ``source`` that ``target`` lacks or holds with other content; bucket to bucket in GCS.

    Nothing is removed from ``target``: a machine may be reading the files of an earlier ship there.
    """
    if source.startswith("gs://") and target.startswith("gs://"):
        subprocess.run(["gcloud", "storage", "rsync", "-r", source, target], check=True)  # noqa: S603, S607
    elif "://" not in source and "://" not in target:
        shutil.copytree(source, target, dirs_exist_ok=True, symlinks=True)
    else:
        raise ShipError(f"The shipped files are copied bucket to bucket or folder to folder, not {source} to {target}.")


def replicate(store: str, token: str, roots: Mapping[str, str]) -> dict[str, str]:
    """Copy the shipped files of ``store`` into the store below each root, with the marker of ``token`` last.

    A machine reads a copy only when its marker states the token of the ship that wrote its setup, so a copy
    that is being written, or that holds an earlier ship, is not read.

    Args:
        store: The run store that :func:`ship` wrote into.
        token: :attr:`Shipped.token` of that ship.
        roots: Per continent, the root of its copy (:func:`replica_url`).

    Returns:
        Per continent, the store that holds the copy.
    """
    from tabflow.storage import open_storage

    replicas = {}
    for continent, root in roots.items():
        target = replica_url(store, root)
        if target.rstrip("/") == store.rstrip("/"):
            continue
        _sync_tree(f"{store.rstrip('/')}/{SHIPPED}", f"{target}/{SHIPPED}")
        open_storage(target).write(f"{SHIPPED}/{REPLICA_MARKER}", token.encode())
        replicas[continent] = target
    return replicas


def _write_changed(storage: Storage, key: str, data: bytes) -> None:
    """Write a file unless the store holds it with this content."""
    if storage.read(key) != data:
        storage.write(key, data)


def _download_state(name: str) -> bool:
    """Whether a file of a mirror is a lock or the bookkeeping of a Hub download, which no machine reads."""
    parts = PurePosixPath(name).parts
    return ".locks" in parts or any(pair == (".cache", "huggingface") for pair in itertools.pairwise(parts))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _link_inside(path: Path, mirror: Path) -> str | None:
    """The target of ``path`` when it is a relative link to a file of the mirror; ``None`` for any other file.

    A Hub cache holds a file once and names it by links (``snapshots/<commit>/<file>`` to ``blobs/<hash>``), so
    the bytes are shipped once and a machine makes the links again.
    """
    if not path.is_symlink():
        return None
    target = os.readlink(path)
    inside = (path.parent / target).resolve().is_relative_to(mirror.resolve())
    return target if inside and not os.path.isabs(target) else None


def ship(
    storage: Storage,
    *,
    python: str | Path = sys.executable,
    python_version: str | None = None,
    mirror: str | Path | None = None,
    frozen: str | None = None,
    libraries: Mapping[str, str] = SYSTEM_LIBRARIES,
) -> Shipped:
    """Write the environment of ``python``, and a run mirror, into a run store.

    A file the store holds with the content it would get is left alone, by its sha256 for a file of the mirror
    (:data:`MIRROR_FILES`). A second launch with the same mirror therefore writes nothing again, and the
    machines of the first one, which may be copying these files, read them whole. A file whose content differs
    is written again, whatever its time says. The locks and the bookkeeping a Hub download leaves in a mirror
    are not shipped.

    Args:
        storage: The storage of the run store.
        python: The interpreter whose environment is shipped.
        python_version: The Python version a machine builds the venv with; the launcher's when ``None``.
        mirror: The run mirror that ``prepare`` filled; nothing is shipped when ``None``.
        frozen: The output of ``uv pip freeze``; taken from ``python`` when ``None``.
        libraries: Shared libraries the environment loads from the system, with the Debian package of each. A
            machine installs the packages of those its interpreter cannot load.

    Returns:
        Where the files are, and the identity of the shipped code.

    Raises:
        ShipError: A local install that is no git checkout, two checkouts with one folder name, or a mirror
            without a file.
    """
    spec = parse_freeze(freeze(python) if frozen is None else frozen)
    roots: dict[Path, dict[str, list[str]]] = {}
    for kind, folders in (("editable", spec.editable), ("install", spec.installs)):
        for folder in folders:
            root = _checkout(folder)
            kinds = roots.setdefault(root, {"editable": [], "install": []})
            kinds[kind].append(str(folder.resolve().relative_to(root.resolve())))
    if len({root.name for root in roots}) != len(roots):
        raise ShipError(f"Two shipped checkouts have one folder name: {sorted(str(root) for root in roots)}.")
    checkouts, code = [], {}
    held = storage.list(f"{SHIPPED}/checkouts/")  # an archive is named by its content, so one that is there is whole
    for root, kinds in roots.items():
        data, shas = pack(root, kinds["editable"])
        key = f"{SHIPPED}/checkouts/{root.name}-{hashlib.sha256(data).hexdigest()[:16]}.tar.gz"
        if key not in held:
            storage.write(key, data)
        checkouts.append({"name": root.name, "key": key, **kinds})
        code.update({(Path(root.name) / folder).as_posix(): sha for folder, sha in shas.items()})
    by_index: dict[str | None, list[str]] = {}
    for pin in spec.pins:
        build = _TORCH_BUILD.search(pin)
        by_index.setdefault(None if build is None else TORCH_INDEX.format(tag=build.group(1)), []).append(pin)
    texts = {index: "\n".join(pins) + "\n" for index, pins in by_index.items()}
    version = python_version or f"{sys.version_info.major}.{sys.version_info.minor}"
    described = {"python": version, "libraries": dict(libraries), "checkouts": checkouts}
    identity = json.dumps({**described, "requirements": sorted(texts.values())}, sort_keys=True)
    base = f"{SHIPPED}/env/{hashlib.sha256(identity.encode()).hexdigest()[:16]}"
    requirements = []
    for k, (index, text) in enumerate(sorted(texts.items(), key=lambda entry: entry[0] or "")):
        key = f"{base}/requirements-{k}.txt"
        _write_changed(storage, key, text.encode())
        requirements.append({"key": key, "index": index})
    manifest = {**described, "requirements": requirements, "code": code}
    _write_changed(storage, f"{base}/env.json", json.dumps(manifest, indent=1).encode())
    if mirror is not None:
        files = sorted(path for path in Path(mirror).rglob("*") if path.is_file())
        files = [path for path in files if not _download_state(path.relative_to(mirror).as_posix())]
        if not files:
            raise ShipError(f"The mirror {mirror} holds no file; `tabflow prepare` fills it.")
        links, held = {}, storage.list(f"{SHIPPED}/mirror/")
        before = json.loads(storage.read(f"{SHIPPED}/{MIRROR_FILES}") or b"{}")
        now: dict[str, dict] = {}
        for path in files:
            name = path.relative_to(mirror).as_posix()
            target = _link_inside(path, Path(mirror))
            if target is not None:
                links[name] = target
                continue
            stat, was = path.stat(), before.get(name, {})
            same_file = (was.get("size"), was.get("mtime_ns")) == (stat.st_size, stat.st_mtime_ns)
            entry = {"sha256": was["sha256"] if same_file else _sha256(path)}
            now[name] = {**entry, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            key = f"{SHIPPED}/mirror/{name}"
            if key not in held or was.get("sha256") != entry["sha256"]:
                storage.put(path, key)
        _write_changed(storage, f"{SHIPPED}/{MIRROR_LINKS}", json.dumps(links, indent=1, sort_keys=True).encode())
        _write_changed(storage, f"{SHIPPED}/{MIRROR_FILES}", json.dumps(now, indent=1, sort_keys=True).encode())
    # the token of the ship that a complete copy states: the manifest, and the files and links of the mirror
    digest = hashlib.sha256(f"{base}/env.json".encode())
    keys = [f"{base}/env.json"] + (
        [f"{SHIPPED}/{MIRROR_LINKS}", f"{SHIPPED}/{MIRROR_FILES}"] if mirror is not None else []
    )
    for key in keys:
        digest.update(storage.read(key) or b"")
    return Shipped(manifest=f"{base}/env.json", mirror=mirror is not None, code=code, token=digest.hexdigest()[:16])
