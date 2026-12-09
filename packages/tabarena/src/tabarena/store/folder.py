"""A folder that stands for the results bucket.

:func:`folder_bucket` gives a :class:`~tabarena.store.r2.Bucket` whose keys are files below a folder, so a packed
run goes through the same upload as into R2 (``python -m tabarena.store upload --root FOLDER``): a new prefix, every
key created once, the copy held against the manifest, then the pointer. A :class:`~tabarena.store.ResultStore`
reads the folder as it reads the bucket. It is how a run is checked and evaluated before anything is written to R2,
and how a contributor without access to the bucket evaluates a run of their own.

The folder keeps the two rules of the bucket. A write with ``If-None-Match: *`` of a key that exists is refused,
and so is every other write of a key that exists below a write-once prefix, which is what the bucket lock does.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from tabarena.store import layout
from tabarena.store.r2 import PART_BYTES, Bucket, etag_of

_UPLOADS = ".uploads"
"""The folder below the root that holds the parts of writes that are not completed."""


class FolderStoreError(OSError):
    """What a folder answers in place of an S3 error; ``response`` names the code as an S3 client's error does."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.response = {"Error": {"Code": code}}


class _Body:
    """The bytes of a file, read in pieces; the file is closed once it is read to its end."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("rb")

    def read(self, size: int = -1) -> bytes:
        if self._file.closed:
            return b""
        data = self._file.read(size)
        if size < 0 or len(data) < size:
            self._file.close()
        return data


class FolderClient:
    """The calls of an S3 client that the store uses, on the files below a folder.

    Args:
        root: The folder that stands for the bucket; it is created with the first write.
        part_bytes: The part size of the writer, which the ETag of a file written in parts depends on.
    """

    def __init__(self, root: str | Path, *, part_bytes: int = PART_BYTES) -> None:
        self.root, self.part_bytes = Path(root), part_bytes

    def _path(self, key: str) -> Path:
        parts = key.split("/")
        if any(part in ("", ".", "..") or "\\" in part for part in parts) or parts[0] == _UPLOADS:
            raise ValueError(f"{key!r} is no key of a folder store: a key is a relative path of plain segments.")
        return self.root.joinpath(*parts)

    def _held(self, key: str, operation: str) -> Path:
        path = self._path(key)
        if not path.is_file():
            raise FolderStoreError("404", f"{operation}: {self.root} holds no {key}")
        return path

    def _create(self, key: str, source: Path, condition: str | None) -> None:
        """Move the finished file ``source`` to ``key``: all of its bytes are there, or the key is as it was."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_once = key.split("/", maxsplit=1)[0] in layout.WRITE_ONCE
        try:
            if condition == "*" or write_once:
                try:
                    os.link(source, path)  # fails when the key exists, also against a second writer
                except FileExistsError:
                    if condition == "*":
                        raise FolderStoreError("PreconditionFailed", f"{key} exists") from None
                    raise FolderStoreError("ObjectLockedByBucketPolicy", f"{key} is written once") from None
            else:
                os.replace(source, path)
        finally:
            source.unlink(missing_ok=True)

    def _scratch(self) -> Path:
        folder = self.root / _UPLOADS / uuid.uuid4().hex
        folder.mkdir(parents=True)
        return folder

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, IfNoneMatch: str | None = None) -> dict:
        scratch = self._scratch()
        try:
            (scratch / "body").write_bytes(Body)
            self._create(Key, scratch / "body", IfNoneMatch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return {"ETag": f'"{etag_of(bytes(Body))}"'}

    def head_object(self, *, Bucket: str, Key: str) -> dict:
        path = self._held(Key, "HeadObject")
        return {"ContentLength": path.stat().st_size, "ETag": f'"{etag_of(path, part_bytes=self.part_bytes)}"'}

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        return {"Body": _Body(self._held(Key, "GetObject"))}

    def create_multipart_upload(self, *, Bucket: str, Key: str) -> dict:
        self._path(Key)
        return {"UploadId": self._scratch().name}

    def upload_part(self, *, Bucket: str, Key: str, UploadId: str, PartNumber: int, Body: bytes) -> dict:
        (self.root / _UPLOADS / UploadId / f"{int(PartNumber):06d}").write_bytes(Body)
        return {"ETag": f'"{etag_of(bytes(Body))}"'}

    def complete_multipart_upload(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        MultipartUpload: dict,
        IfNoneMatch: str | None = None,
    ) -> dict:
        scratch = self.root / _UPLOADS / UploadId
        whole = scratch / "body"
        try:
            with whole.open("wb") as out:
                for part in MultipartUpload["Parts"]:
                    with (scratch / f"{int(part['PartNumber']):06d}").open("rb") as file:
                        shutil.copyfileobj(file, out)
            etag = etag_of(whole, part_bytes=self.part_bytes)
            self._create(Key, whole, IfNoneMatch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return {"ETag": f'"{etag}"'}

    def abort_multipart_upload(self, *, Bucket: str, Key: str, UploadId: str) -> dict:
        shutil.rmtree(self.root / _UPLOADS / UploadId, ignore_errors=True)
        return {}


def folder_bucket(root: str | Path, **options: Any) -> Bucket:
    """The folder ``root`` as a results bucket: what :func:`~tabarena.store.upload` writes to in place of R2.

    Args:
        root: The folder; ``ResultStore(root, arena)`` reads what an upload wrote.
        **options: Passed to :class:`FolderClient`.
    """
    return Bucket(FolderClient(root, **options), str(root))
