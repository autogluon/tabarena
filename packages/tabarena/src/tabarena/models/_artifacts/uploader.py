from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from tabarena.models._artifacts.uploader_utils import zip_dir_stream

if TYPE_CHECKING:
    import io
    from collections.abc import Iterable, Sequence

    from tabarena.models._method_metadata import MethodMetadata

BACKUP_DIR = "_backup"
"""The folder below the cache prefix that keeps the objects an upload replaced: ``_backup/<stamp>/<key>``."""
_MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


class ArtifactExistsError(FileExistsError):
    """An upload would replace objects that the store holds, and it was not told to."""


def _md5(source: Path | bytes) -> str:
    digest = hashlib.md5()  # noqa: S324 - the store's own checksum of an object, no security use
    if isinstance(source, bytes):
        digest.update(source)
    else:
        with source.open("rb") as file:
            for chunk in iter(lambda: file.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _transfer_config():
    """Multipart transfer settings for artifact uploads (boto3 imported lazily).

    64 MiB parts, 8 concurrent: parallel part uploads saturate the link, buffered memory for
    the non-seekable zip streams stays bounded (~parts x concurrency = 512 MiB), and even
    multi-TiB archives stay far below the S3/R2 10k-part limit.
    """
    from boto3.s3.transfer import TransferConfig

    part_size = 64 * 1024 * 1024
    return TransferConfig(
        multipart_threshold=part_size,
        multipart_chunksize=part_size,
        max_concurrency=8,
    )


class MethodUploader(ABC):
    """Uploads a method's cached artifacts to an S3-compatible object store.

    Holds all the backend-independent logic: which artifacts to upload (metadata, raw, processed,
    results, HPO trajectories), how local paths map to remote keys, and the low-level put calls.
    Concrete subclasses (:class:`~tabarena.models._artifacts.uploader_s3.MethodUploaderS3`,
    :class:`~tabarena.models._artifacts.uploader_r2.MethodUploaderR2`) supply only the backend
    specifics — the boto3 client via :meth:`_make_client`, and any per-upload extra args via
    :meth:`_extra_args` (e.g. a public-read ACL).

    An upload never replaces an object silently. A key that the store holds with other bytes than the
    upload writes is refused with :class:`ArtifactExistsError`. With ``overwrite=True`` the object is
    first copied to ``<prefix>/_backup/<stamp>/<key>`` inside the bucket and then replaced.
    :meth:`prepare` runs the same check for a whole upload before its first write.
    """

    def __init__(self, method_metadata: MethodMetadata, *, bucket: str, prefix: str = "cache", overwrite: bool = False):
        self.method_metadata = method_metadata
        self.method = method_metadata.method
        self.bucket = bucket
        # ``prefix`` is the cache-root prefix only (e.g. "cache"); ``key_prefix`` is this method's
        # *full* key prefix within the bucket, e.g. "cache/artifacts/<suite>/methods/<method>".
        # NOTE: this differs from the pre-refactor subclasses, where ``self.prefix`` held the full
        # per-method key path now stored in ``key_prefix`` — use ``key_prefix`` for object keys.
        self.prefix = prefix
        self.key_prefix = Path(prefix) / method_metadata.relative_to_cache_root(method_metadata.path)
        self.overwrite = overwrite
        self.backup_stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        """Names the backup folder of this uploader, so the objects one upload replaced stay together."""
        self._backed_up: dict[str, str] = {}
        self._client = None

    # -- backend-specific hooks ---------------------------------------------------------------
    @abstractmethod
    def _make_client(self):
        """Create and return the boto3 (S3-compatible) client used for uploads."""

    def _extra_args(self) -> dict:
        """Extra args passed to ``upload_file`` / ``upload_fileobj`` (e.g. an ACL). Default: none."""
        return {}

    @property
    def client(self):
        """The lazily-created, cached boto3 client (see :meth:`_make_client`)."""
        if self._client is None:
            self._client = self._make_client()
        return self._client

    # -- remote location ----------------------------------------------------------------------
    def local_to_key(self, path_local: str | Path) -> str:
        """Remote object key for a local cache path: ``prefix`` joined with the path's location
        relative to the cache root.

        Computed directly (no ``s3://`` URI is built or parsed), the same way :attr:`key_prefix`
        is — keeping it consistent with the raw/processed zip keys.
        """
        rel = self.method_metadata.relative_to_cache_root(Path(path_local))
        return (Path(self.prefix) / rel).as_posix()

    # -- objects the store holds already -------------------------------------------------------
    @property
    def backup_prefix(self) -> str:
        """Where this uploader keeps the objects it replaces: ``<prefix>/_backup/<stamp>``."""
        return (Path(self.prefix) / BACKUP_DIR / self.backup_stamp).as_posix()

    def backup_key(self, key: str) -> str:
        """The key of the backup copy of ``key``: its path below the cache prefix, in the backup folder."""
        return (Path(self.backup_prefix) / Path(key).relative_to(self.prefix)).as_posix()

    def planned(self, parts: Sequence[str]) -> dict[str, Path | bytes | None]:
        """The keys an upload of ``parts`` writes, each with what it is a copy of.

        Args:
            parts: Any of ``metadata``, ``results``, ``processed``, ``hpo_trajectories`` and ``raw``.

        Returns:
            Per key the local file, the bytes of the metadata, or ``None`` for an archive, which is made
            while it is uploaded.
        """
        metadata = self.method_metadata
        keys: dict[str, Path | bytes | None] = {}
        if "metadata" in parts:
            keys[self.local_to_key(metadata.path_metadata)] = metadata.to_yaml_fileobj().getvalue()
        if "results" in parts:
            keys.update({self.local_to_key(path): Path(path) for path in metadata.path_results_files()})
        if "processed" in parts:
            keys[(self.key_prefix / "processed.zip").as_posix()] = None
            configs = metadata.path_configs_hyperparameters()
            keys[self.local_to_key(configs)] = Path(configs)
        if "hpo_trajectories" in parts:
            trajectories = metadata.path_results_hpo_trajectories()
            keys[self.local_to_key(trajectories)] = Path(trajectories)
        if "raw" in parts:
            keys[(self.key_prefix / "raw.zip").as_posix()] = None
        return keys

    def _held(self, key: str) -> dict | None:
        """The size and ETag of a key, or ``None`` when the store does not hold it."""
        try:
            answer = self.client.head_object(Bucket=self.bucket, Key=key)
        except Exception as error:
            if str(getattr(error, "response", {}).get("Error", {}).get("Code", "")) in _MISSING_CODES:
                return None
            raise
        return {"bytes": int(answer["ContentLength"]), "etag": str(answer.get("ETag", "")).strip('"')}

    def replaced(self, keys: dict[str, Path | bytes | None]) -> dict[str, int]:
        """The objects an upload of ``keys`` would replace, with their sizes in bytes.

        A key counts when the store holds it with other bytes than the upload writes. The bytes are compared
        by the object's ETag, which is the MD5 of an object written in one request. An archive and an object
        that was written in parts cannot be compared, so one that exists always counts.

        Args:
            keys: Keys with what each is a copy of, as :meth:`planned` gives them.
        """
        found = {}
        for key, source in keys.items():
            held = self._held(key)
            if held is None:
                continue
            same = (
                source is not None
                and "-" not in held["etag"]
                and (not isinstance(source, Path) or source.is_file())
                and held["etag"] == _md5(source)
            )
            if not same:
                found[key] = held["bytes"]
        return found

    def _refusal(self, found: dict[str, int]) -> str:
        lines = "\n".join(f"  - {key} ({size:,} bytes)" for key, size in found.items())
        return (
            f"The bucket {self.bucket!r} holds {len(found)} object(s) that this upload of "
            f"'{self.method}' would replace:\n{lines}\n"
            "Nothing was replaced. Pass overwrite=True (`--overwrite` of scripts/run_upload_results.py) to "
            f"replace them; each one is first copied to {self.bucket}/{Path(self.prefix) / BACKUP_DIR}/<stamp>/."
        )

    def back_up(self, keys: Iterable[str]) -> dict[str, str]:
        """Copy objects to the backup folder inside the bucket, and check every copy by its size.

        Returns:
            The key of the copy per key.

        Raises:
            OSError: A copy has another size than its object.
        """
        copies = {}
        for key in keys:
            if key in self._backed_up:
                copies[key] = self._backed_up[key]
                continue
            target = self.backup_key(key)
            self.client.copy(
                CopySource={"Bucket": self.bucket, "Key": key},
                Bucket=self.bucket,
                Key=target,
                Config=_transfer_config(),
            )
            held, copied = self._held(key), self._held(target)
            if held is None or copied is None or held["bytes"] != copied["bytes"]:
                raise OSError(f"The backup copy {target} of {key} is not complete; {key} was not replaced.")
            self._backed_up[key] = copies[key] = target
        return copies

    def prepare(self, parts: Sequence[str]) -> dict[str, str]:
        """Check an upload of ``parts`` before its first write, so an upload is never left half replaced.

        Returns:
            The backup copy of every object the upload replaces; empty when it replaces none.

        Raises:
            ArtifactExistsError: The upload would replace objects and ``overwrite`` is not set.
        """
        found = self.replaced(self.planned(parts))
        if found and not self.overwrite:
            raise ArtifactExistsError(self._refusal(found))
        return self.back_up(found)

    def _guard(self, key: str, source: Path | bytes | None) -> None:
        """Called before every write of ``key``: refuse to replace an object, or back it up first."""
        if key in self._backed_up:
            return
        found = self.replaced({key: source})
        if found and not self.overwrite:
            raise ArtifactExistsError(self._refusal(found))
        self.back_up(found)

    # -- artifact uploads ---------------------------------------------------------------------
    def upload_all(self):
        self.upload_metadata()
        self.upload_raw()
        self.upload_processed()
        self.upload_results()
        if self.method_metadata.method_type == "config":
            self.upload_results_hpo_trajectories()

    def upload_metadata(self):
        fileobj = self.method_metadata.to_yaml_fileobj()
        key = self.local_to_key(path_local=self.method_metadata.path_metadata)
        self._upload_fileobj(fileobj=fileobj, key=key)

    def upload_raw(self):
        self._upload_dir_zipped(path_local=self.method_metadata.path_raw, key=self.key_prefix / "raw.zip")

    def upload_processed(self):
        self._upload_dir_zipped(
            path_local=self.method_metadata.path_processed,
            key=self.key_prefix / "processed.zip",
        )

        # Upload configs_hyperparameters as a standalone file for fast access
        self.upload_configs_hyperparameters()

    def _upload_dir_zipped(self, path_local: str | Path, key: str | Path):
        """Upload a directory as one ZIP object, zipping and uploading concurrently.

        The archive is streamed (see :func:`zip_dir_stream`): compression runs in a background
        thread while the multipart upload consumes the stream, so wall time is ~max(zip, upload)
        rather than their sum, and the archive is never held in memory or written to disk.
        """
        print(f"Uploading {path_local} as a streamed zip to: {key}")
        progress_desc = f"Uploading {Path(key).name} ({self.method})"
        with zip_dir_stream(path=path_local, progress_desc=progress_desc) as fileobj:
            self._upload_fileobj(fileobj=fileobj, key=key)

    def upload_configs_hyperparameters(self):
        self._upload_file(path_local=self.method_metadata.path_configs_hyperparameters())

    def upload_results(self):
        for path_local in self.method_metadata.path_results_files():
            self._upload_file(path_local=path_local)

    def upload_results_hpo_trajectories(self):
        self._upload_file(path_local=self.method_metadata.path_results_hpo_trajectories())

    # -- low-level put ------------------------------------------------------------------------
    def _upload_fileobj(self, fileobj: io.IOBase, key: str | Path):
        if isinstance(key, Path):
            key = key.as_posix()
        getvalue = getattr(fileobj, "getvalue", None)
        self._guard(key, getvalue() if callable(getvalue) else None)
        extra_args = self._extra_args()
        kwargs = {"ExtraArgs": extra_args} if extra_args else {}
        self.client.upload_fileobj(Fileobj=fileobj, Bucket=self.bucket, Key=key, Config=_transfer_config(), **kwargs)

    def _upload_file(self, path_local: str | Path, key: str | Path | None = None):
        if key is None:
            key = self.local_to_key(path_local=path_local)
        if isinstance(key, Path):
            key = key.as_posix()
        self._guard(key, Path(path_local))
        extra_args = self._extra_args()
        kwargs = {"ExtraArgs": extra_args} if extra_args else {}
        self.client.upload_file(
            Filename=str(path_local), Bucket=self.bucket, Key=key, Config=_transfer_config(), **kwargs
        )
