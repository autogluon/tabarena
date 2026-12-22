"""The files a method reads from the Hugging Face Hub, pinned to a commit.

A library that downloads a checkpoint by its file name reads the branch ``main`` of a Hub repository, so two runs
of one lock can read different bytes when the authors replace a file. A method therefore declares each repository
it reads with a commit (:class:`HubWeights`, ``MethodSettings.weights``):

- ``prepare`` fetches the declared commits into ``<mirror>/hub``, a Hub cache of its own, and points the branch
  names the library asks for at the declared commit (:func:`fetch_weights`).
- An item of a run with a mirror reads that cache with the Hub offline (:func:`pinned`), so the unchanged library
  resolves ``main`` to the declared commit and cannot fetch anything else.
- Certify fails a method that reads a Hub file it did not declare (``pinned_files``).

Some libraries keep their checkpoints in a folder of their own and download into it, outside the Hub cache (TabPFN,
iLTM). Such a declaration names the environment variable the library reads the folder from (``folder_env``). The
mirror then holds the declared files by their names in one folder, and an item runs with the variable set to it,
so the library finds every file and downloads nothing.

A run without a mirror, such as a fit on a laptop, reads the Hub as the library does.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

HUB_FOLDER = "hub"
"""The Hub cache of a run mirror: ``<mirror>/hub``."""
FETCHED_FILE = "tabarena_fetched.json"
"""Written into a repository's cache folder after a fetch: the commits that are complete, with their files."""
PLACED_FOLDER = "placed"
"""In a repository's cache folder: ``placed/<commit>/<file>``, the declared files by name for ``folder_env``."""
HUB_ENV = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HUB_OFFLINE")
_COMMIT = re.compile(r"[0-9a-f]{40}")


class WeightsUnavailableError(RuntimeError):
    """Declared weights cannot be fetched, or an item's mirror does not hold them."""


@dataclass(frozen=True)
class HubWeights:
    """One Hub repository a method reads, at one commit.

    Args:
        repo: The repository id, ``"jingang/TabICL"``.
        commit: The full commit hash. A branch or a tag moves and is refused.
        files: Glob patterns of the files the method reads; every file of the commit when empty.
        refs: The branch names the method's library asks for. In the mirror they resolve to ``commit``. Empty
            when the method's code names the commit in every read.
        repo_type: ``model``, ``dataset`` or ``space``.
        folder_env: For a library that keeps the files in a folder of its own: the environment variable that names
            the folder. An item runs with it set to :meth:`placed`. The library has to read the variable when it
            loads a file, or the method's code has to (a library that reads it once at import keeps the folder of
            the first import).
    """

    repo: str
    commit: str
    files: tuple[str, ...] = ()
    refs: tuple[str, ...] = ("main",)
    repo_type: str = "model"
    folder_env: str = ""

    def __post_init__(self) -> None:
        if not _COMMIT.fullmatch(self.commit):
            raise ValueError(
                f"{self.repo}: {self.commit!r} is no full commit hash. A branch or a tag moves; name the commit."
            )

    @property
    def folder(self) -> str:
        """The repository's folder in a Hub cache, ``models--jingang--TabICL``."""
        return f"{self.repo_type}s--{self.repo.replace('/', '--')}"

    def snapshot(self, cache: str | Path) -> Path:
        """The folder of the commit's files in a Hub cache."""
        return Path(cache) / self.folder / "snapshots" / self.commit

    def placed(self, cache: str | Path) -> Path:
        """The folder of a Hub cache that holds the declared files by their names, for ``folder_env``."""
        return Path(cache) / self.folder / PLACED_FOLDER / self.commit

    def place(self, cache: str | Path) -> Path:
        """Put the declared files of a fetched commit into :meth:`placed` as files of their own names.

        A placed file is a hard link to the file of the snapshot, or a copy where the cache spans two file systems.
        A symbolic link would not do: a library that resolves the path of a file it was handed (TabPFN picks its
        loader by the suffix of the resolved path) ends at a blob of the cache, which has no suffix. A symbolic
        link an older mirror placed is replaced.
        """
        files, folder, snapshot = self.fetched(cache) or {}, self.placed(cache), self.snapshot(cache)
        for name in files:
            target = folder / name
            if self.files and not any(fnmatch.fnmatch(name, p) for p in self.files):
                continue
            source = (snapshot / name).resolve()
            if target.exists() and not target.is_symlink() and os.path.samefile(target, source):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            fresh = target.parent / f".{target.name}.{os.getpid()}.new"
            fresh.unlink(missing_ok=True)
            try:
                os.link(source, fresh)
            except OSError:
                shutil.copyfile(source, fresh)
            os.replace(fresh, target)
        return folder

    def fetched(self, cache: str | Path) -> dict[str, str] | None:
        """The files of the commit a fetch completed in ``cache``, by name with their sha256; ``None`` without one."""
        path = Path(cache) / self.folder / FETCHED_FILE
        try:
            entry = json.loads(path.read_text()).get(self.commit)
        except (OSError, ValueError):
            return None
        if entry is None:
            return None
        whole, named = not entry["patterns"], bool(self.files) and set(self.files) <= set(entry["patterns"])
        return entry["files"] if whole or named else None

    def mark_fetched(self, cache: str | Path) -> dict[str, str]:
        """Record the commit's files in ``cache`` as complete and point the declared branch names at the commit.

        Several methods may declare one commit with other files each (the sizes of one model). The record of the
        commit then names the files of all of them, so the fetch of one does not undo the fetch of another.
        """
        root, snapshot = Path(cache) / self.folder, self.snapshot(cache)
        files = {
            path.relative_to(snapshot).as_posix(): _sha256(path)
            for path in sorted(snapshot.rglob("*"))
            if path.is_file()
        }
        missing = [pattern for pattern in self.files if not fnmatch.filter(files, pattern)]
        if not files or missing:
            what = f"no file that matches {missing}" if missing else "no file"
            raise WeightsUnavailableError(f"{self.repo}@{self.commit} has {what}.")
        (root / "refs").mkdir(parents=True, exist_ok=True)
        for ref in self.refs:
            target = root / "refs" / ref
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.commit)
        path = root / FETCHED_FILE
        known = json.loads(path.read_text()) if path.is_file() else {}
        earlier = known.get(self.commit)
        whole = not self.files or (earlier is not None and not earlier["patterns"])
        patterns = [] if whole else sorted({*self.files, *(earlier["patterns"] if earlier else ())})
        known[self.commit] = {"patterns": patterns, "files": files}
        path.write_text(json.dumps(known, indent=1, sort_keys=True))
        return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def one_commit_per_ref(weights: Iterable[HubWeights]) -> tuple[HubWeights, ...]:
    """The declarations without repeats.

    Raises:
        ValueError: Two declarations point one branch name of a repository at different commits. A cache resolves
            a branch name to one commit. Two commits of a repository fit into one mirror when at most one of them
            claims a branch name (``refs=()`` for a method whose code names the commit in every read).
    """
    by_ref: dict[tuple[str, str, str], HubWeights] = {}
    out = []
    for w in weights:
        for ref in w.refs:
            seen = by_ref.setdefault((w.repo_type, w.repo, ref), w)
            if seen.commit != w.commit:
                raise ValueError(
                    f"{w.repo}: `{ref}` is declared at {seen.commit} and at {w.commit}. One run mirror resolves a "
                    "branch name to one commit; run the methods in separate runs, or declare `refs=()` for a "
                    "method whose code names the commit in every read."
                )
        if w not in out:
            out.append(w)
    return tuple(out)


def fetch_weights(weights: Iterable[HubWeights], cache: str | Path) -> dict[str, dict[str, str]]:
    """Fetch the declared commits into the Hub cache ``cache``; a commit a fetch completed is not fetched again.

    Returns:
        The fetched files with their sha256, by ``repo@commit``.

    Raises:
        WeightsUnavailableError: The Hub has no such repository or commit (authors can rewrite the history of a
            repository), or the commit lacks a declared file.
        ValueError: Two declarations point one branch name of a repository at different commits.
    """
    cache, out = Path(cache), {}
    for w in one_commit_per_ref(weights):
        files = w.fetched(cache)
        if files is None:
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import HfHubHTTPError

            try:
                snapshot_download(
                    w.repo,
                    repo_type=w.repo_type,
                    revision=w.commit,
                    allow_patterns=list(w.files) or None,
                    cache_dir=cache,
                )
            except (HfHubHTTPError, OSError) as error:
                raise WeightsUnavailableError(
                    f"{w.repo}@{w.commit} cannot be fetched ({type(error).__name__}). The pin is wrong, the "
                    "repository needs a token, or its history was rewritten and the commit is gone."
                ) from error
            files = w.mark_fetched(cache)
        if w.folder_env:
            w.place(cache)
        out[f"{w.repo}@{w.commit}"] = files
    return out


def folder_environment(weights: Iterable[HubWeights], cache: str | Path) -> dict[str, str]:
    """The folder variables of an item: each declared ``folder_env`` with the mirror's folder of its files.

    Raises:
        ValueError: Two declarations of a method name one variable. A variable names one folder.
        WeightsUnavailableError: The mirror holds no such folder; ``prepare`` makes it.
    """
    env: dict[str, str] = {}
    for w in weights:
        if not w.folder_env:
            continue
        if w.folder_env in env:
            raise ValueError(
                f"{w.repo}: `{w.folder_env}` is named by two declarations of one method. The variable names one "
                "folder, so one declaration can use it."
            )
        if not w.placed(cache).is_dir():
            raise WeightsUnavailableError(
                f"The run mirror holds no folder for `{w.folder_env}` ({w.repo}@{w.commit}). `prepare` makes it."
            )
        env[w.folder_env] = str(w.placed(cache))
    return env


def hub_environment(cache: str | Path) -> dict[str, str]:
    """The environment of a process that reads the Hub cache ``cache`` and nothing else."""
    return {"HF_HUB_CACHE": str(cache), "HUGGINGFACE_HUB_CACHE": str(cache), "HF_HUB_OFFLINE": "1"}


@contextlib.contextmanager
def pinned(weights: Iterable[HubWeights], cache: str | Path | None) -> Iterator[None]:
    """Run a block with the Hub offline and ``cache`` as the only Hub cache, when weights are declared.

    A declared ``folder_env`` names the mirror's folder of that declaration's files inside the block.

    Without declared weights or without a cache the block runs as it is. The environment and the settings of a
    loaded ``huggingface_hub`` are set back afterwards.

    Raises:
        WeightsUnavailableError: The mirror lacks a declared commit; ``prepare`` fetches them.
    """
    weights = tuple(weights)
    if not weights or cache is None:
        yield
        return
    cache = Path(cache)
    missing = [f"{w.repo}@{w.commit}" for w in weights if w.fetched(cache) is None]
    if missing:
        raise WeightsUnavailableError(
            f"The run mirror holds no complete fetch of {missing}. `prepare` fetches the weights a method declares."
        )
    env = {**hub_environment(cache), **folder_environment(weights, cache)}
    held_env = {name: os.environ.get(name) for name in env}
    held_constants = _hub_constants()
    os.environ.update(env)
    _set_hub_constants({"HF_HUB_CACHE": str(cache), "HUGGINGFACE_HUB_CACHE": str(cache), "HF_HUB_OFFLINE": True})
    try:
        yield
    finally:
        for name, value in held_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if held_constants is None and _hub_constants() is not None:
            # The library was first imported inside the block and read the pinned environment. Give it what a
            # process outside the block reads.
            constants = sys.modules["huggingface_hub"].constants
            default = os.environ.get("HF_HUB_CACHE") or str(
                Path(getattr(constants, "HF_HOME", "~/.cache/huggingface")) / "hub"
            )
            offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
            held_constants = {"HF_HUB_CACHE": default, "HUGGINGFACE_HUB_CACHE": default, "HF_HUB_OFFLINE": offline}
        _set_hub_constants(held_constants or {})


def _hub_constants() -> dict[str, object] | None:
    """The cache and offline settings of a loaded ``huggingface_hub``; ``None`` when it is not imported."""
    constants = getattr(sys.modules.get("huggingface_hub"), "constants", None)
    if constants is None:
        return None
    return {name: getattr(constants, name) for name in HUB_ENV if hasattr(constants, name)}


def _set_hub_constants(values: dict[str, object]) -> None:
    constants = getattr(sys.modules.get("huggingface_hub"), "constants", None)
    for name, value in values.items():
        if constants is not None and hasattr(constants, name):
            setattr(constants, name, value)
