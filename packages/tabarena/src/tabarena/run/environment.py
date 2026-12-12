"""The identity of the environment a run executes in: its installed packages and the code of its checkouts.

A work batch carries both hashes, and a worker that computes other values refuses to run its items. A checkout
that was shipped to a machine as an archive has no git history. Each folder of it that a distribution is installed
from carries the identity its sender computed, in the file :data:`CODE_STAMP`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import site
import subprocess
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlparse

THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "OMP_PROC_BIND",
    "OMP_PLACES",
)
"""Thread-pool variables a login shell or a scheduler's job may carry. An item runs without them, because a method
sizes its pools from the item's cores; SkyPilot starts the commands of a job with ``OMP_NUM_THREADS=1``."""
CODE_STAMP = ".code_sha"
"""The file in a shipped folder that holds the identity of its code."""


def _installed() -> list[importlib.metadata.Distribution]:
    """The distributions in the interpreter's site folders.

    ``sys.path`` is not read, because imports change it: Ray, for one, adds a folder with the packages it ships, and a
    process that imported Ray would then see another environment than one that did not.
    """
    folders = list(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        folders.append(site.getusersitepackages())
    return [dist for dist in importlib.metadata.distributions(path=folders) if dist.name]


@cache
def lock_hash() -> str:
    """A hash of every installed distribution with its version."""
    pins = sorted({f"{dist.name.lower()}=={dist.version}" for dist in _installed()})
    return hashlib.sha256("\n".join(pins).encode()).hexdigest()[:16]


def _git(folder: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=30, check=True)  # noqa: S603, S607
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


def _difference(folder: Path) -> bytes:
    """What a checkout holds beyond its commit: the diff of its tracked files and the content of its new files."""
    root = (_git(folder, "rev-parse", "--show-toplevel") or "").strip()
    parts = [(_git(folder, "diff", "HEAD") or "").encode()]
    for name in sorted((_git(folder, "ls-files", "--others", "--exclude-standard", "--full-name") or "").splitlines()):
        try:
            parts.append(name.encode() + b"\0" + (Path(root) / name).read_bytes())
        except OSError:
            continue
    return b"\0".join(parts).strip(b"\0")


def _stamp(folder: Path) -> str | None:
    """The identity a shipped folder carries, or ``None`` for a folder without a stamp."""
    try:
        return (folder / CODE_STAMP).read_text().strip() or None
    except OSError:
        return None


def checkout_sha(folder: str | Path) -> str | None:
    """The identity of the code in a folder, or ``None`` for a folder that is neither in a checkout nor shipped.

    A folder in a git checkout has the commit. When the checkout differs from its commit, in a tracked file or in a
    new file below the folder, it gets the commit, a ``+`` and a hash of the difference, so two workers with other
    uncommitted changes do not compare equal. A shipped folder has what its stamp says.
    """
    folder = Path(folder)
    stamped = _stamp(folder)
    if stamped is not None:
        return stamped
    head = _git(folder, "rev-parse", "HEAD")
    if head is None:
        return None
    sha = head.strip()
    difference = _difference(folder)
    if difference:
        sha += "+" + hashlib.sha256(difference).hexdigest()[:8]
    return sha


@cache
def code_shas() -> dict[str, str]:
    """The identity (:func:`checkout_sha`) of each distribution that is installed from a checkout."""
    shas: dict[str, str] = {}
    for dist in _installed():
        try:
            origin = json.loads(dist.read_text("direct_url.json") or "{}")
        except ValueError:
            continue
        if not origin.get("dir_info", {}).get("editable"):
            continue
        sha = checkout_sha(Path(unquote(urlparse(origin.get("url", "")).path)))
        if sha is not None:
            shas[dist.name.lower()] = sha
    return dict(sorted(shas.items()))


def code_sha() -> str:
    """One hash over :func:`code_shas`; empty when no distribution is installed from a checkout."""
    shas = code_shas()
    if not shas:
        return ""
    return hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest()[:16]
