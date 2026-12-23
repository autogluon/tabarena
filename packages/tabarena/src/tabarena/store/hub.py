"""A Hugging Face storage bucket as the results bucket.

:func:`hub_bucket` gives a :class:`~tabarena.store.r2.Bucket` whose keys are the files of a storage bucket on the
Hub (``huggingface.co/buckets/<namespace>/<name>``), so a packed run goes through the same upload as into R2
(``python -m tabarena.store upload --hub NAMESPACE/NAME``): a new prefix, every key created once, the copy held
against the manifest, then the pointer. A :class:`~tabarena.store.ResultStore` reads the bucket as it reads R2,
through the :class:`HubBucket` or through the URL ``hf://buckets/<namespace>/<name>``, and :meth:`HubBucket.pull`
copies the tiers an evaluation reads into a folder in one call.

A storage bucket is not a repository: it has no commits and no limit on its number of files, which an upload of one
method (thousands of small files) needs. It also has no conditional write and no lock, so the two rules of the
results bucket are kept by this client alone. A key that exists is not written again: it is accepted when the
bucket holds the same bytes and refused otherwise. Nothing here deletes a key. A second writer that does not go
through this module is not stopped, which is why R2 with its bucket lock stays the store of record.

The bucket states the size and the Xet hash of every file. The same hash is computed from a local file without
an upload, so an upload is held against the manifest's files without reading them back.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from tabarena.store import layout
from tabarena.store.r2 import PART_BYTES, Bucket, KeyExistsError

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

BATCH_FILES = 500
"""The files of one write call. A call is not transactional, so a broken upload is resumed, not rolled back."""
PULL_TIERS = (layout.RECORDS, layout.FAILURES)
"""The tiers :meth:`HubBucket.pull` copies by default: what the state of a method and its default entry read."""


def xet_hashes(paths: Sequence[Path]) -> list[str]:
    """The Xet hash of every file, as a storage bucket states it of the same bytes; nothing is uploaded."""
    import hf_xet

    return [found.hash for found in hf_xet.hash_files([str(path) for path in paths])] if paths else []


@dataclass(frozen=True)
class HubBucket(Bucket):
    """A storage bucket on the Hub and the client that reaches it.

    ``client`` is a ``huggingface_hub.HfApi`` (or an object with its bucket calls) and ``name`` the id of the
    bucket, ``<namespace>/<name>``.
    """

    read_back: ClassVar[tuple[str, ...]] = ()
    """No tier is read back after an upload: the Xet hash the bucket states is one of the bytes it holds, and
    :meth:`compare` holds it against the hash of every local file. The manifest, the certificate and the triage
    worklist are still read back."""

    def _info(self, keys: Iterable[str]) -> dict[str, Any]:
        return {found.path: found for found in self.client.get_bucket_paths_info(self.name, list(keys))}

    def head(self, key: str) -> dict | None:
        """The size and the Xet hash of a key, or ``None`` when the bucket does not hold it."""
        found = self._info([key]).get(key)
        return None if found is None else {"bytes": int(found.size), "etag": str(found.xet_hash)}

    def missing(self, keys: Sequence[str]) -> list[str]:
        """The keys of ``keys`` that the bucket does not hold, asked in one call per 1,000 keys."""
        held = self._info(keys)
        return [key for key in keys if key not in held]

    def fetch(self, key: str, path: Path) -> None:
        """Write the bytes of a key to ``path``.

        Raises:
            FileNotFoundError: The bucket does not hold the key.
        """
        from huggingface_hub.errors import EntryNotFoundError

        try:
            self.client.download_bucket_files(self.name, [(key, str(path))], raise_on_missing_files=True)
        except EntryNotFoundError as error:
            raise FileNotFoundError(f"{self.name} holds no {key}.") from error

    def fetch_many(self, files: Sequence[tuple[str, Path]]) -> None:
        """Write the bytes of every key of ``files`` to its path in one call; a key the bucket does not hold is
        skipped. A call per file took hours for the thousands of files one method's records read.
        """
        if files:
            self.client.download_bucket_files(
                self.name, [(key, str(path)) for key, path in files], raise_on_missing_files=False
            )

    def read(self, key: str) -> bytes:
        """The bytes of a key.

        Raises:
            FileNotFoundError: The bucket does not hold the key.
        """
        with tempfile.TemporaryDirectory() as folder:
            self.fetch(key, Path(folder) / "body")
            return (Path(folder) / "body").read_bytes()

    def sha256(self, key: str) -> str:
        """The sha256 of a key's bytes, read back."""
        return hashlib.sha256(self.read(key)).hexdigest()

    def compare(
        self, files: Sequence[tuple[str, Path | bytes]], *, part_bytes: int = PART_BYTES
    ) -> dict[str, bool | None]:
        """Per key of ``files``, whether the bucket holds it with the bytes of its source, by size and Xet hash;
        ``None`` without the key. The bucket is asked once per 1,000 keys and the local files are hashed together.
        """
        held = self._info(key for key, _ in files)
        with tempfile.TemporaryDirectory() as folder:
            paths = {}
            for number, (key, source) in enumerate(files):
                if key in held and isinstance(source, bytes):
                    paths[key] = Path(folder) / str(number)
                    paths[key].write_bytes(source)
                elif key in held:
                    paths[key] = Path(source)
            sized = {key: path for key, path in paths.items() if path.stat().st_size == int(held[key].size)}
            hashes = dict(zip(sized, xet_hashes(list(sized.values())), strict=True))
        return {key: None if key not in held else hashes.get(key) == str(held[key].xet_hash) for key, _ in files}

    def holds(self, key: str, source: Path | bytes, *, part_bytes: int = PART_BYTES) -> bool | None:
        """Whether the bucket holds ``key`` with the bytes of ``source``, by size and Xet hash; ``None`` without it."""
        return self.compare([(key, source)])[key]

    def create(self, key: str, source: Path | bytes, *, part_bytes: int = PART_BYTES) -> None:
        """Create ``key`` from a file or from bytes; a key that exists is never replaced.

        Raises:
            KeyExistsError: The bucket holds the key.
        """
        if key in self._info([key]):
            raise KeyExistsError(f"{self.name} holds {key} already; it was not replaced.")
        self.client.batch_bucket_files(self.name, add=[(source if isinstance(source, bytes) else str(source), key)])

    def replace(self, key: str, body: bytes) -> None:
        """Write ``key`` whether it exists or not: for the pointer, the one key that is overwritten.

        Raises:
            KeyExistsError: The key is below a write-once prefix.
        """
        if key.split("/", maxsplit=1)[0] in layout.WRITE_ONCE:
            raise KeyExistsError(f"{key} is written once; only a pointer below {layout.CURRENT}/ is replaced.")
        self.client.batch_bucket_files(self.name, add=[(body, key)])

    def put_many(self, files: Sequence[tuple[str, Path | bytes]], *, part_bytes: int = PART_BYTES) -> int:
        """Create every key of ``files`` in calls of :data:`BATCH_FILES` files; a key that exists with the same
        bytes is kept, so an upload that broke off is run again.

        Returns:
            The keys written now.

        Raises:
            KeyExistsError: A key exists with other bytes; nothing is written then.
        """
        same = self.compare(files)
        other = [key for key, held in same.items() if held is False]
        if other:
            raise KeyExistsError(
                f"{self.name} holds {len(other)} of the keys with other bytes, such as {other[0]}; none was replaced."
            )
        new = [(key, source) for key, source in files if same[key] is None]
        for start in range(0, len(new), BATCH_FILES):
            batch = new[start : start + BATCH_FILES]
            self.client.batch_bucket_files(
                self.name, add=[(source if isinstance(source, bytes) else str(source), key) for key, source in batch]
            )
        return len(new)

    def pull(
        self,
        folder: str | Path,
        *,
        arena: str,
        methods: Sequence[str] | None = None,
        tiers: Sequence[str] = PULL_TIERS,
        references: bool = False,
    ) -> int:
        """Copy the live uploads of an arena into ``folder``, which then stands for the bucket.

        A :class:`~tabarena.store.ResultStore` on the folder reads what one on the bucket reads, without a call
        per file. The pointers, and of every live upload the manifest, the certificate, the triage worklist and
        the files of ``tiers`` are copied; a file the folder holds with the size the bucket states is kept.

        Args:
            folder: The folder; it is created.
            arena: The arena, or the key of a study of it (:func:`tabarena.store.layout.study_arena`).
            methods: The methods to copy; every method with a pointer when ``None``.
            tiers: The tiers of an upload to copy. The default is enough for the state of a method and its
                default entry; the tuned and ensembled entries also read ``core`` and the reference files.
            references: Copy the reference files (``reference/``) too.

        Returns:
            The files copied now.
        """
        import json

        folder = Path(folder)
        current = f"{layout.CURRENT}/{arena}/"
        pointers = [found for found in self.client.list_bucket_tree(self.name, prefix=current) if found.type == "file"]
        if methods is not None:
            wanted = {f"{current}{method}.json" for method in methods}
            lacked = sorted(wanted - {found.path for found in pointers})
            if lacked:
                raise FileNotFoundError(f"{self.name} has no live upload at {lacked}.")
            pointers = [found for found in pointers if found.path in wanted]
        files = list(pointers)
        for pointer in pointers:
            stated = json.loads(self.read(pointer.path))
            ref = layout.UploadRef(stated["arena"], stated["method"], stated["upload"])
            for found in self.client.list_bucket_tree(self.name, prefix=f"{ref.prefix}/", recursive=True):
                part = found.path[len(ref.prefix) + 1 :].split("/", maxsplit=1)[0]
                if found.type == "file" and part in (*tiers, layout.MANIFEST_FILE, *layout.SMALL_FILES):
                    files.append(found)
        if references:
            listed = self.client.list_bucket_tree(self.name, prefix=f"{layout.REFERENCE}/", recursive=True)
            files += [found for found in listed if found.type == "file"]
        new = []
        for found in files:
            path = folder / found.path
            pointer = found.path.startswith(f"{layout.CURRENT}/")  # the one key that changes
            if pointer or not path.is_file() or path.stat().st_size != int(found.size):
                path.parent.mkdir(parents=True, exist_ok=True)
                new.append((found, str(path)))
        if new:
            self.client.download_bucket_files(self.name, new, raise_on_missing_files=True)
        return len(new)


def hub_bucket(bucket_id: str, *, token: str | bool | None = None) -> HubBucket:
    """The storage bucket ``bucket_id`` on the Hub as a results bucket, reached with the saved token.

    Args:
        bucket_id: ``<namespace>/<name>``.
        token: A token of the Hub; the one of the environment or of ``hf auth login`` when ``None``.
    """
    from huggingface_hub import HfApi

    return HubBucket(HfApi(token=token), bucket_id)
