"""Where a run keeps its files: a folder or a prefix of an object store, behind six calls.

Keys are paths below the run's root, with ``/`` between their parts.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol


class Storage(Protocol):
    """What a run store needs from a file system."""

    def read(self, key: str) -> bytes | None:
        """The content of a file, or ``None`` when it does not exist."""

    def write(self, key: str, data: bytes) -> None:
        """Create or replace a file in one step: a reader sees the old content or the new one."""

    def create(self, key: str, data: bytes) -> bool:
        """Create a file only when none exists. ``True`` when this call created it; of several callers, one wins."""

    def list(self, prefix: str = "") -> dict[str, float]:
        """Every file below a prefix, with the time of its last write in seconds since the epoch."""

    def put(self, local: Path, key: str) -> None:
        """Copy a local file to a key, in one step."""

    def get(self, key: str, local: Path) -> bool:
        """Copy a file to a local path. ``False`` when it does not exist."""


class FolderStorage:
    """A folder on a file system that every worker mounts."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()

    def __repr__(self) -> str:
        return f"FolderStorage({str(self.root)!r})"

    def _temp(self, target: Path, data: bytes) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as file:
            file.write(data)
        return Path(file.name)

    def read(self, key: str) -> bytes | None:
        """The content of a file, or ``None`` when it does not exist."""
        try:
            return (self.root / key).read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            return None

    def write(self, key: str, data: bytes) -> None:
        """Write next to the target and rename, which replaces it in one step."""
        target = self.root / key
        os.replace(self._temp(target, data), target)

    def create(self, key: str, data: bytes) -> bool:
        """Write next to the target and link the target to it: a link fails when the target exists."""
        target = self.root / key
        temp = self._temp(target, data)
        try:
            os.link(temp, target)
        except FileExistsError:
            return False
        finally:
            temp.unlink(missing_ok=True)
        return True

    def list(self, prefix: str = "") -> dict[str, float]:
        """Every file below a prefix; files that a write has not renamed yet are left out."""
        base = self.root / prefix
        if base.is_file():
            return {prefix: base.stat().st_mtime}
        found = {}
        for folder, _, names in os.walk(base):
            for name in names:
                if name.startswith("."):
                    continue
                path = Path(folder) / name
                with contextlib.suppress(OSError):
                    found[path.relative_to(self.root).as_posix()] = path.stat().st_mtime
        return found

    def put(self, local: Path, key: str) -> None:
        """Copy next to the target and rename."""
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as file:
            pass
        shutil.copyfile(local, file.name)
        os.replace(file.name, target)

    def get(self, key: str, local: Path) -> bool:
        """Copy a file to a local path."""
        try:
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / key, local)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return True


def _seconds(info: dict[str, Any]) -> float:
    """The time of the last write in a listing entry of fsspec, whose name and type differ by file system."""
    for name in ("mtime", "LastModified", "updated", "created"):
        value = info.get(name)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, datetime):
            return value.timestamp()
        if isinstance(value, str):
            with contextlib.suppress(ValueError):
                return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return 0.0


class ObjectStorage:
    """A prefix of an object store that fsspec reads: ``gs://bucket/prefix``, ``s3://bucket/prefix``.

    One instance holds one client, so a worker pays for the connection once. ``create`` relies on the file
    system's exclusive write (a generation precondition on Google Cloud Storage, ``If-None-Match`` on S3).
    """

    def __init__(self, url: str, **options: Any):
        import fsspec

        self.url = url.rstrip("/")
        self.fs, root = fsspec.core.url_to_fs(self.url, **options)
        self.root = root.rstrip("/")

    def __repr__(self) -> str:
        return f"ObjectStorage({self.url!r})"

    def _path(self, key: str) -> str:
        return f"{self.root}/{key}" if key else self.root

    def read(self, key: str) -> bytes | None:
        """The content of an object, or ``None`` when it does not exist."""
        try:
            return self.fs.cat_file(self._path(key))
        except FileNotFoundError:
            return None

    def write(self, key: str, data: bytes) -> None:
        """One upload, which replaces the object in one step."""
        self.fs.pipe_file(self._path(key), data)

    def create(self, key: str, data: bytes) -> bool:
        """One upload that the store refuses when the object exists."""
        try:
            self.fs.pipe_file(self._path(key), data, mode="create")
        except FileExistsError:
            return False
        return True

    def list(self, prefix: str = "") -> dict[str, float]:
        """Every object below a prefix, from one listing."""
        try:
            found = self.fs.find(self._path(prefix), detail=True)
        except FileNotFoundError:
            return {}
        base = self.root + "/"
        return {path[len(base) :]: _seconds(info) for path, info in found.items() if path.startswith(base)}

    def put(self, local: Path, key: str) -> None:
        """Upload one file."""
        self.fs.put_file(str(local), self._path(key))

    def get(self, key: str, local: Path) -> bool:
        """Download one object."""
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fs.get_file(self._path(key), str(local))
        except FileNotFoundError:
            return False
        return True


def open_storage(url: str | Path) -> Storage:
    """The storage of a run: a folder for a path, an object store for a URL with a scheme."""
    text = str(url)
    if "://" not in text:
        return FolderStorage(text)
    if text.startswith("file://"):
        return FolderStorage(text[len("file://") :])
    return ObjectStorage(text)
