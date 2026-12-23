"""Uploads to the results bucket that never replace a key.

Every upload goes to a new prefix, and every key is created with ``If-None-Match: *``, so a key that exists is
reported and left as it is. The bucket lock on the write-once prefixes (:func:`lock_rules`) is the server-side
half of the same rule: it also stops a delete, and a writer that does not send the header. The one key that is
overwritten is the pointer ``current/<arena>/<method>.json``, and every value it had is kept under ``pointers/``.

The client is a ``boto3`` S3 client pointed at R2, or any object with the same calls. A store without those
calls is a subclass of :class:`Bucket` that overrides how a key is created, replaced and compared
(:class:`tabarena.store.hub.HubBucket`); every function here reaches a store through those methods.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from tabarena.run.arrays import sha256_file
from tabarena.store import layout
from tabarena.store.pack import read_manifest

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

PART_BYTES = 64 * 1024 * 1024
"""A file above this size is uploaded in parts of this size."""
EXISTS_CODES = frozenset({"PreconditionFailed", "ObjectLockedByBucketPolicy", "412", "409"})
"""What a store answers to a conditional write of a key that exists: 412 elsewhere, 409 under a bucket lock."""
MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})
ENV = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


class KeyExistsError(FileExistsError):
    """A key that an upload wanted to create is there already, with other bytes or under a lock."""


class RemoteMismatchError(ValueError):
    """What the bucket holds is not what was uploaded."""


def _code(error: Exception) -> str:
    return str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))


@dataclass(frozen=True)
class Bucket:
    """One bucket and the client that reaches it."""

    client: Any
    name: str
    read_back: ClassVar[tuple[str, ...]] = layout.SMALL_TIERS
    """The tiers of an upload whose files are read back and held against their sha256 after an upload."""

    @classmethod
    def from_env(cls, name: str) -> Bucket:
        """A bucket of the R2 account that ``R2_ACCOUNT_ID``, ``R2_ACCESS_KEY_ID`` and ``R2_SECRET_ACCESS_KEY`` name.

        Raises:
            KeyError: A variable is not set.
        """
        missing = [var for var in ENV if not os.environ.get(var)]
        if missing:
            raise KeyError(f"set {', '.join(missing)} to reach the bucket {name}.")
        import boto3

        client = boto3.client(
            "s3",
            endpoint_url=f"https://{os.environ[ENV[0]]}.r2.cloudflarestorage.com",
            aws_access_key_id=os.environ[ENV[1]],
            aws_secret_access_key=os.environ[ENV[2]],
            region_name="auto",
        )
        return cls(client, name)

    def head(self, key: str) -> dict | None:
        """The size and ETag of a key, or ``None`` when the bucket does not hold it."""
        try:
            answer = self.client.head_object(Bucket=self.name, Key=key)
        except Exception as error:
            if _code(error) in MISSING_CODES:
                return None
            raise
        return {"bytes": int(answer["ContentLength"]), "etag": str(answer["ETag"]).strip('"')}

    def _body(self, key: str) -> Any:
        try:
            return self.client.get_object(Bucket=self.name, Key=key)["Body"]
        except Exception as error:
            if _code(error) in MISSING_CODES:
                raise FileNotFoundError(f"{self.name} holds no {key}.") from error
            raise

    def read(self, key: str) -> bytes:
        """The bytes of a key.

        Raises:
            FileNotFoundError: The bucket does not hold the key.
        """
        return self._body(key).read()

    def fetch(self, key: str, path: Path) -> None:
        """Write the bytes of a key to ``path``.

        Raises:
            FileNotFoundError: The bucket does not hold the key.
        """
        body = self._body(key)
        with Path(path).open("wb") as file:
            for chunk in iter(lambda: body.read(1 << 20), b""):
                file.write(chunk)

    def fetch_many(self, files: Sequence[tuple[str, Path]]) -> None:
        """Write the bytes of every key of ``files`` to its path; a key the bucket does not hold is skipped.

        One request per key here; a bucket with a batched download overrides it (:class:`~tabarena.store.hub.HubBucket`).
        """
        for key, path in files:
            try:
                self.fetch(key, path)
            except FileNotFoundError:
                continue

    def sha256(self, key: str) -> str:
        """The sha256 of a key's bytes, read back in chunks."""
        digest = hashlib.sha256()
        body = self.client.get_object(Bucket=self.name, Key=key)["Body"]
        for chunk in iter(lambda: body.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()

    def create(self, key: str, source: Path | bytes, *, part_bytes: int = PART_BYTES) -> None:
        """Create ``key`` from a file or from bytes; a key that exists is never replaced.

        The condition ``If-None-Match: *`` is sent with a single write and with the completion of a write in parts.

        Raises:
            KeyExistsError: The bucket holds the key.
        """
        client, name = self.client, self.name
        try:
            if isinstance(source, bytes) or source.stat().st_size <= part_bytes:
                body = source if isinstance(source, bytes) else source.read_bytes()
                client.put_object(Bucket=name, Key=key, Body=body, IfNoneMatch="*")
                return
            upload = client.create_multipart_upload(Bucket=name, Key=key)["UploadId"]
            try:
                parts = []
                with source.open("rb") as file:
                    for number, part in enumerate(iter(lambda: file.read(part_bytes), b""), start=1):
                        answer = client.upload_part(Bucket=name, Key=key, UploadId=upload, PartNumber=number, Body=part)
                        parts.append({"PartNumber": number, "ETag": answer["ETag"]})
                client.complete_multipart_upload(
                    Bucket=name, Key=key, UploadId=upload, MultipartUpload={"Parts": parts}, IfNoneMatch="*"
                )
            except BaseException:
                client.abort_multipart_upload(Bucket=name, Key=key, UploadId=upload)
                raise
        except Exception as error:
            if _code(error) in EXISTS_CODES:
                raise KeyExistsError(f"{name} holds {key} already; it was not replaced.") from error
            raise

    def replace(self, key: str, body: bytes) -> None:
        """Write ``key`` whether it exists or not: for the pointer, the one key that is overwritten."""
        self.client.put_object(Bucket=self.name, Key=key, Body=body)

    def holds(self, key: str, source: Path | bytes, *, part_bytes: int = PART_BYTES) -> bool | None:
        """Whether the bucket holds ``key`` with the bytes of ``source``, by size and ETag; ``None`` without the key."""
        held = self.head(key)
        if held is None:
            return None
        size = len(source) if isinstance(source, bytes) else source.stat().st_size
        return held["bytes"] == size and held["etag"] == etag_of(source, part_bytes=part_bytes)

    def compare(
        self, files: Sequence[tuple[str, Path | bytes]], *, part_bytes: int = PART_BYTES
    ) -> dict[str, bool | None]:
        """:meth:`holds` of every key of ``files``, by key."""
        return {key: self.holds(key, source, part_bytes=part_bytes) for key, source in files}

    def missing(self, keys: Sequence[str]) -> list[str]:
        """The keys of ``keys`` that the bucket does not hold."""
        return [key for key in keys if self.head(key) is None]

    def put_many(self, files: Sequence[tuple[str, Path | bytes]], *, part_bytes: int = PART_BYTES) -> int:
        """Create every key of ``files``, or accept the key that exists when it holds the same bytes.

        Returns:
            The keys written now.

        Raises:
            KeyExistsError: A key exists with other bytes.
        """
        return sum(put_same_or_absent(self, key, source, part_bytes=part_bytes) for key, source in files)


def etag_of(source: Path | bytes, *, part_bytes: int = PART_BYTES) -> str:
    """The ETag S3 and R2 give an object that :func:`put_if_absent` wrote from ``source``.

    The md5 of the bytes for a single write; for a write in parts the md5 of the parts' md5 digests, a hyphen and
    the number of parts.
    """
    if isinstance(source, bytes):
        return hashlib.md5(source).hexdigest()  # noqa: S324 - the store's own checksum, no security use
    if source.stat().st_size <= part_bytes:
        return hashlib.md5(source.read_bytes()).hexdigest()  # noqa: S324
    digests = []
    with source.open("rb") as file:
        for part in iter(lambda: file.read(part_bytes), b""):
            digests.append(hashlib.md5(part).digest())  # noqa: S324
    return f"{hashlib.md5(b''.join(digests)).hexdigest()}-{len(digests)}"  # noqa: S324


def put_if_absent(bucket: Bucket, key: str, source: Path | bytes, *, part_bytes: int = PART_BYTES) -> None:
    """Create ``key`` from a file or from bytes; a key that exists is never replaced (:meth:`Bucket.create`).

    Raises:
        KeyExistsError: The bucket holds the key.
    """
    bucket.create(key, source, part_bytes=part_bytes)


def put_same_or_absent(bucket: Bucket, key: str, source: Path | bytes, *, part_bytes: int = PART_BYTES) -> bool:
    """Create ``key``, or accept the key that exists when it holds the same bytes.

    Returns:
        Whether the key was written now.

    Raises:
        KeyExistsError: The key exists with other bytes (:meth:`Bucket.holds`).
    """
    try:
        put_if_absent(bucket, key, source, part_bytes=part_bytes)
    except KeyExistsError:
        if not bucket.holds(key, source, part_bytes=part_bytes):
            raise
        return False
    return True


def verify_remote(
    bucket: Bucket,
    ref: layout.UploadRef,
    run_dir: Path,
    *,
    read_back: tuple[str, ...] | None = None,
    part_bytes: int = PART_BYTES,
) -> None:
    """Hold what the bucket has of an upload against the manifest in ``run_dir``.

    Every file is checked by size and by the checksum the store states of it (:meth:`Bucket.holds`: the ETag of
    R2). The files of the tiers in ``read_back`` (the bucket's :attr:`Bucket.read_back` when ``None``), the certificate, the triage
    worklist and the manifest are also read back and checked by sha256.

    Raises:
        RemoteMismatchError: A file is missing or differs; the message lists up to ten.
    """
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)
    files = {**manifest["files"], layout.MANIFEST_FILE: None}
    read_back = bucket.read_back if read_back is None else read_back
    wrong = []
    same = bucket.compare([(ref.key(file), run_dir / file) for file in files], part_bytes=part_bytes)
    for file, stated in files.items():
        path, key = run_dir / file, ref.key(file)
        held = same[key]
        if held is None:
            wrong.append(f"{key}: missing")
        elif not held:
            wrong.append(f"{key}: another size or ETag")
        elif stated is None or file.split("/", 1)[0] in (*read_back, *layout.SMALL_FILES):
            sha256 = sha256_file(path) if stated is None else stated["sha256"]
            if bucket.sha256(key) != sha256:
                wrong.append(f"{key}: another sha256")
    if wrong:
        raise RemoteMismatchError(f"{len(wrong)} files of {ref.prefix} are not as uploaded: " + "; ".join(wrong[:10]))


def copy_small_tiers(backup: Bucket, ref: layout.UploadRef, run_dir: Path) -> int:
    """Give the manifest, the certificate, the triage worklist and the small tiers of an upload a second copy in the
    backup bucket.

    Returns:
        The files the backup holds of the upload.
    """
    run_dir = Path(run_dir)
    second = (*layout.SMALL_TIERS, *layout.SMALL_FILES)
    files = [f for f in read_manifest(run_dir)["files"] if f.split("/", 1)[0] in second]
    backup.put_many([(ref.key(file), run_dir / file) for file in [*files, layout.MANIFEST_FILE]])
    return len(files) + 1


def is_data_checked(pointer: Mapping[str, Any]) -> bool:
    """Whether a pointer states that every record of its upload held against the rows of its split. A pointer written
    before the field was ``data_checked`` states it as ``verified``.
    """
    return bool(pointer.get("data_checked", pointer.get("verified", False)))


def write_pointer(
    bucket: Bucket, ref: layout.UploadRef, *, data_checked: bool = False, now: float | None = None
) -> dict:
    """Make an upload the live one of its method: one more entry of the history, then the pointer itself.

    Args:
        bucket: The results bucket.
        ref: The upload.
        data_checked: Whether every record of the upload held against the rows of its split; a later call with
            ``True`` records it.
        now: The time of the entry, in seconds; the clock when ``None``.

    Returns:
        The pointer as written.
    """
    now = time.time() if now is None else now
    pointer = {
        "arena": ref.arena,
        "method": ref.method,
        "upload": ref.upload,
        "data_checked": data_checked,
        "at": layout.stamp(now),
    }
    body = (json.dumps(pointer, sort_keys=True) + "\n").encode()
    put_if_absent(bucket, layout.pointer_key(ref.arena, ref.method, pointer["at"]), body)
    bucket.replace(layout.current_key(ref.arena, ref.method), body)
    return pointer


def read_pointer(bucket: Bucket, arena: str, method: str) -> dict | None:
    """The pointer of a method, or ``None`` when the arena has no upload of it."""
    key = layout.current_key(arena, method)
    return None if bucket.head(key) is None else json.loads(bucket.read(key))


def upload(
    run_dir: str | Path,
    *,
    arena: str,
    method: str,
    bucket: Bucket,
    backup: Bucket | None = None,
    resume: layout.UploadRef | None = None,
    now: float | None = None,
    references: bool = True,
) -> layout.UploadRef:
    """Upload the packed results in ``run_dir`` under a new prefix and make them the live upload of the method.

    The manifest goes last, so a prefix with a manifest is complete. The pointer is written after the bucket's
    copy was held against the manifest, and it starts as not data checked. Before the pointer, the bucket gets the
    reference file of every split of the results that it does not hold yet (:func:`upload_split_references`):
    the tuned and ensembled entries of an evaluation score against them.

    The results of a study go under the keys of the study (:func:`tabarena.store.layout.study_arena`). The
    manifest decides that and the caller cannot: a study never becomes the live upload of a method on the leaderboard.

    Args:
        run_dir: The folder :func:`tabarena.store.pack` wrote.
        arena: The arena the results belong to; for a study too, the name of the arena alone.
        method: The method; it has to be the method of the manifest.
        bucket: The results bucket.
        backup: The bucket of the second copy of the small tiers; no second copy when ``None``.
        resume: The reference of an upload that broke off: files the bucket holds with the same bytes are kept.
        now: The time of the upload id and the pointer; the clock when ``None``.
        references: Write the missing reference files of the results' splits, which reads the labels of their
            releases. ``False`` leaves them to :func:`upload_references`.

    Raises:
        KeyExistsError: A key exists with other bytes.
        RemoteMismatchError: The bucket's copy is not what was uploaded.
        ValueError: The manifest is of another method.
    """
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)
    if manifest["method"] != method:
        raise ValueError(f"{run_dir} holds results of {manifest['method']}, not of {method}.")
    held = layout.study_arena(arena, manifest.get("study") or "")
    ref = layout.UploadRef.new(held, method, now=now) if resume is None else resume
    if (ref.arena, ref.method) != (held, method):
        raise ValueError(f"the upload to resume is {ref.arena}/{ref.method}, not {held}/{method}.")
    bucket.put_many([(ref.key(file), run_dir / file) for file in manifest["files"]])
    bucket.put_many([(ref.key(layout.MANIFEST_FILE), run_dir / layout.MANIFEST_FILE)])
    verify_remote(bucket, ref, run_dir)
    if backup is not None:
        copy_small_tiers(backup, ref, run_dir)
    if references:
        upload_split_references(bucket, run_dir, backup=backup)
    write_pointer(bucket, ref, data_checked=False, now=now)
    return ref


def upload_split_references(bucket: Bucket, run_dir: str | Path, *, backup: Bucket | None = None) -> int:
    """Write the reference files of the splits of packed results that ``bucket`` (or ``backup``) does not hold.

    A reference file is a function of its release, so a key that exists is kept; a missing one is written from
    the release (:func:`tabarena.store.pack.write_split_references`).

    Returns:
        The files written to ``bucket`` or ``backup``.
    """
    import tempfile

    from tabarena.store.pack import split_references, write_split_references

    splits = split_references(run_dir)
    targets = [target for target in (bucket, backup) if target is not None]
    keys = {layout.reference_key(*split): split for split in splits}
    lacked = {key for target in targets for key in target.missing(list(keys))}
    missing = [split for key, split in keys.items() if key in lacked]
    if not missing:
        return 0
    with tempfile.TemporaryDirectory() as folder:
        write_split_references(missing, folder)
        files = [(key, Path(folder) / key) for key in (layout.reference_key(*split) for split in missing)]
        return sum(target.put_many(files) for target in targets)


def upload_references(bucket: Bucket, folder: str | Path, *, backup: Bucket | None = None) -> int:
    """Upload the reference files below ``folder``, which mirrors the ``reference/`` prefix.

    A reference file is a function of its release, so a key that exists with the same bytes is kept.

    Returns:
        The files below ``folder``.
    """
    return _upload_mirror(bucket, folder, layout.REFERENCE, backup)


def upload_rescored(bucket: Bucket, folder: str | Path, *, backup: Bucket | None = None) -> int:
    """Upload the score files below ``folder``, which mirrors the ``rescored/`` prefix.

    A rescore of one upload under one score fingerprint gives the same file every time, so a key that exists
    with the same bytes is kept.

    Returns:
        The files below ``folder``.
    """
    return _upload_mirror(bucket, folder, layout.RESCORED, backup)


def _upload_mirror(bucket: Bucket, folder: str | Path, prefix: str, backup: Bucket | None) -> int:
    folder = Path(folder)
    paths = sorted(path for path in folder.rglob("*.parquet") if path.is_file())
    files = [(f"{prefix}/{path.relative_to(folder).as_posix()}", path) for path in paths]
    for target in (bucket, backup):
        if target is not None:
            target.put_many(files)
    return len(paths)


def lock_rules() -> list[dict[str, Any]]:
    """The bucket lock rules of the results bucket, as R2's lock configuration takes them.

    One rule without an end per write-once prefix. Setting them needs a token that can edit the bucket's
    configuration, which no upload has: a maintainer applies them once (``PUT
    /accounts/<account>/r2/buckets/<bucket>/lock`` with ``{"rules": lock_rules()}``).
    """
    return [
        {"id": f"write-once-{prefix}", "enabled": True, "prefix": f"{prefix}/", "condition": {"type": "Indefinite"}}
        for prefix in layout.WRITE_ONCE
    ]
