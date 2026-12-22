"""Hosted results: the layout of an upload, the reader, rescoring, and the write-once upload.

A run leaves item folders in a run store. :func:`pack` merges them into the files of one upload, :func:`upload`
puts them under a new prefix of the results bucket, and a :class:`ResultStore` reads records, arrays and the
rows they belong to from the bucket or a mirror of it. :class:`RecordSource` hands the same results to the
evaluation repository. ``python -m tabarena.store`` runs pack, upload, verify and rescore from a shell.
Results are read for a release: :func:`for_release` holds the dataset build and the scorer of every
record against it, and :func:`rescore_upload` scores an upload again under a release's scorer.
:func:`folder_bucket` makes a folder stand for the bucket, so a run goes through the same upload and is
read by the same store before anything is written to R2. :func:`hub_bucket` makes a storage bucket on the Hugging
Face Hub stand for it, for results that are shared before they are final.
"""

from __future__ import annotations

from tabarena.store.folder import FolderClient, folder_bucket
from tabarena.store.hub import HubBucket, hub_bucket
from tabarena.store.layout import UploadRef
from tabarena.store.pack import PackError, pack, read_manifest, write_references
from tabarena.store.r2 import (
    Bucket,
    KeyExistsError,
    RemoteMismatchError,
    lock_rules,
    put_if_absent,
    upload,
    upload_references,
    upload_rescored,
    verify_remote,
    write_pointer,
)
from tabarena.store.rescore import (
    NeedsRefitError,
    Rescored,
    final_prediction,
    rescore,
    rescore_upload,
    write_rescored,
)
from tabarena.store.result_store import ResultStore, VerificationError, mismatches
from tabarena.store.source import (
    PredictionSource,
    RecordSource,
    ReleaseRecords,
    SplitSide,
    charged_seconds,
    for_release,
    record_times,
    repository_of,
    sides_of,
)

__all__ = [
    "Bucket",
    "FolderClient",
    "HubBucket",
    "KeyExistsError",
    "NeedsRefitError",
    "PackError",
    "PredictionSource",
    "RecordSource",
    "ReleaseRecords",
    "RemoteMismatchError",
    "Rescored",
    "ResultStore",
    "SplitSide",
    "UploadRef",
    "VerificationError",
    "charged_seconds",
    "final_prediction",
    "folder_bucket",
    "for_release",
    "hub_bucket",
    "lock_rules",
    "mismatches",
    "pack",
    "put_if_absent",
    "read_manifest",
    "record_times",
    "repository_of",
    "rescore",
    "rescore_upload",
    "sides_of",
    "upload",
    "upload_references",
    "upload_rescored",
    "verify_remote",
    "write_pointer",
    "write_references",
    "write_rescored",
]
