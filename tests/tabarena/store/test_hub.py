"""A storage bucket of the Hub as the results bucket: the same upload, the rules kept by the client, and a pull."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from tabarena.store import (
    KeyExistsError,
    RemoteMismatchError,
    ResultStore,
    hub as hub_module,
    layout,
    upload,
    verify_remote,
)
from tabarena.store.cli import main
from tabarena.store.hub import HubBucket
from tabarena.store.r2 import put_if_absent, put_same_or_absent, read_pointer

from .helpers import ARENA

NOW = 1_796_000_000.0


@dataclass
class _File:
    path: str
    size: int
    xet_hash: str
    type: str = "file"


class FakeHub:
    """The bucket calls of ``HfApi`` that the store uses, on a dict. A write replaces a key, as on the Hub."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, int]] = []
        self.fail_after: int | None = None

    def _file(self, key: str) -> _File:
        return _File(key, len(self.objects[key]), hashlib.sha256(self.objects[key]).hexdigest())

    def get_bucket_paths_info(self, bucket_id: str, paths) -> list[_File]:
        paths = list(paths)
        self.calls.append(("info", len(paths)))
        return [self._file(key) for key in paths if key in self.objects]

    def batch_bucket_files(self, bucket_id: str, *, add=None, delete=None) -> None:
        assert delete is None, "the store deletes nothing"
        self.calls.append(("add", len(add)))
        for number, (source, key) in enumerate(add):
            if self.fail_after is not None and number >= self.fail_after:
                raise ConnectionError("the write broke off")
            self.objects[key] = source if isinstance(source, bytes) else Path(source).read_bytes()

    def download_bucket_files(self, bucket_id: str, files, *, raise_on_missing_files: bool = False) -> None:
        from huggingface_hub.errors import EntryNotFoundError

        self.calls.append(("download", len(files)))
        for remote, local in files:
            key = remote if isinstance(remote, str) else remote.path
            if key not in self.objects:
                if raise_on_missing_files:
                    raise EntryNotFoundError(key)
                continue
            Path(local).write_bytes(self.objects[key])

    def list_bucket_tree(self, bucket_id: str, prefix: str | None = None, *, recursive: bool | None = None):
        return [self._file(key) for key in sorted(self.objects) if key.startswith(prefix or "")]


@pytest.fixture
def bucket(monkeypatch) -> HubBucket:
    def sha256s(paths):
        return [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths]

    monkeypatch.setattr(hub_module, "xet_hashes", sha256s)
    return HubBucket(FakeHub(), "team/results")


def test_the_client_keeps_the_rules_of_the_bucket(bucket, tmp_path):
    file = tmp_path / "file.bin"
    file.write_bytes(b"a" * 10)
    put_if_absent(bucket, "artifacts/a/b/c/file", file)
    put_if_absent(bucket, "artifacts/a/b/c/bytes", b"first")
    size, sha256 = 10, hashlib.sha256(b"a" * 10).hexdigest()
    assert bucket.head("artifacts/a/b/c/file") == {"bytes": size, "etag": sha256}
    assert bucket.head("artifacts/missing") is None and bucket.missing(["artifacts/a/b/c/file", "x"]) == ["x"]
    assert bucket.read("artifacts/a/b/c/bytes") == b"first" and bucket.sha256("artifacts/a/b/c/file") == sha256
    with pytest.raises(FileNotFoundError):
        bucket.read("artifacts/missing")

    # the Hub would replace a key; the client does not
    for source in (b"second", file):
        with pytest.raises(KeyExistsError, match="was not replaced"):
            put_if_absent(bucket, "artifacts/a/b/c/bytes", source)
    assert put_same_or_absent(bucket, "artifacts/a/b/c/file", file) is False, "the same bytes are accepted"
    with pytest.raises(KeyExistsError):
        put_same_or_absent(bucket, "artifacts/a/b/c/file", b"a" * 11)
    assert bucket.holds("artifacts/a/b/c/file", b"b" * 10) is False, "the same size with other bytes"
    assert bucket.holds("artifacts/missing", file) is None

    # only a pointer is replaced
    for body in (b"one", b"two"):
        bucket.replace("current/a/b.json", body)
    assert bucket.read("current/a/b.json") == b"two"
    with pytest.raises(KeyExistsError, match="written once"):
        bucket.replace("artifacts/a/b/c/bytes", b"second")

    # many keys: asked once, written in batches, and nothing is written when one key holds other bytes
    files = [(f"artifacts/many/{number}", bytes([number]) * 4) for number in range(5)]
    monkey = hub_module.BATCH_FILES
    try:
        hub_module.BATCH_FILES = 2
        bucket.client.calls.clear()
        assert bucket.put_many(files) == 5
        assert [call for call in bucket.client.calls if call[0] == "add"] == [("add", 2), ("add", 2), ("add", 1)]
        assert [call for call in bucket.client.calls if call[0] == "info"] == [("info", 5)]
        assert bucket.put_many(files) == 0, "an upload that is run again writes nothing"
        with pytest.raises(KeyExistsError, match="none was replaced"):
            bucket.put_many([("artifacts/many/new", b"new"), ("artifacts/many/0", b"other")])
        assert bucket.head("artifacts/many/new") is None
    finally:
        hub_module.BATCH_FILES = monkey


def test_a_run_uploaded_to_a_hub_bucket_reads_as_the_hosted_run(hosted, bucket, tmp_path):
    ref = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, now=NOW)
    assert read_pointer(bucket, ARENA, "ToySystem")["upload"] == ref.upload
    assert ref.key(layout.MANIFEST_FILE) in bucket.client.objects
    adds = [call for call in bucket.client.calls if call[0] == "add"]
    assert len(adds) < 8, "the files of an upload go in a few calls, the manifest in one of its own after them"
    verify_remote(bucket, ref, hosted.packed)

    held, here = ResultStore(bucket, ARENA, cache=tmp_path / "cache"), ResultStore(hosted.root, ARENA)
    pd.testing.assert_frame_equal(
        held.records("ToySystem").drop(columns="upload"), here.records("ToySystem").drop(columns="upload")
    )

    # a file that changed in the bucket is found by its hash, without reading it back
    key = next(key for key in bucket.client.objects if "/records/" in key)
    body = bucket.client.objects[key]
    bucket.client.objects[key] = body[:-1] + bytes([body[-1] ^ 1])
    with pytest.raises(RemoteMismatchError, match="another size or ETag"):
        verify_remote(bucket, ref, hosted.packed)
    bucket.client.objects[key] = body

    # an upload that broke off is resumed under its id: what the bucket holds is kept
    broken = HubBucket(FakeHub(), "team/broken")
    broken.client.fail_after = 3
    with pytest.raises(ConnectionError):
        upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=broken, now=NOW)
    started = sorted(broken.client.objects)
    assert len(started) == 3 and layout.current_key(ARENA, "ToySystem") not in started
    broken.client.fail_after = None
    resume = layout.UploadRef(ARENA, "ToySystem", started[0].split("/")[3])
    again = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=broken, resume=resume, now=NOW)
    assert again == resume and read_pointer(broken, ARENA, "ToySystem")["upload"] == resume.upload


def test_a_pull_gives_a_folder_that_reads_as_the_bucket(hosted, bucket, tmp_path, capsys):
    fake = bucket.client
    command = ["--arena", ARENA, "--method", "ToySystem", "--hub", "team/results"]
    by_id = {"team/results": bucket}.__getitem__
    assert main(["upload", "--run", str(hosted.packed), *command], hub_of=by_id) == 0
    assert "dry run" in capsys.readouterr().out and fake.objects == {}, "the default writes nothing"
    references = ["--references", str(hosted.root / layout.REFERENCE)]
    assert main(["upload", "--run", str(hosted.packed), *command, "--no-dry-run", *references], hub_of=by_id) == 0
    assert "team/results" in capsys.readouterr().out
    fake.calls.clear()
    assert main(["verify", *command, "--cache", str(tmp_path / "cache")], hub_of=by_id) == 0
    assert "records of ToySystem hold against the reference" in capsys.readouterr().out
    downloads = [count for call, count in fake.calls if call == "download"]
    assert len(downloads) <= 4 and sum(downloads) > 3, "the files are copied in batches, not one call each"

    mirror = tmp_path / "mirror"
    assert main(["pull", "--hub", "team/results", "--arena", ARENA, "--out", str(mirror)], hub_of=by_id) == 0
    assert "Read it with --root" in capsys.readouterr().out
    pulled = sorted(path.relative_to(mirror).as_posix() for path in mirror.rglob("*") if path.is_file())
    assert layout.current_key(ARENA, "ToySystem") in pulled
    assert any("/records/" in key for key in pulled) and not any("/core/" in key for key in pulled)
    assert not any(key.startswith(layout.REFERENCE) for key in pulled)
    pd.testing.assert_frame_equal(
        ResultStore(mirror, ARENA).records("ToySystem"),
        ResultStore(bucket, ARENA, cache=tmp_path / "c").records("ToySystem"),
    )

    # the tiers of the tuned entries on request; a second pull copies the pointer alone
    everything = ["--tier", "records", "--tier", "core", "--tier", "failures", "--references"]
    assert (
        main(["pull", "--hub", "team/results", "--arena", ARENA, "--out", str(mirror), *everything], hub_of=by_id) == 0
    )
    assert main(["verify", "--arena", ARENA, "--method", "ToySystem", "--root", str(mirror)]) == 0
    fake.calls.clear()
    assert bucket.pull(mirror, arena=ARENA, tiers=("records", "core", "failures"), references=True) == 1
    with pytest.raises(FileNotFoundError, match="no live upload"):
        bucket.pull(mirror, arena=ARENA, methods=["Other"])
    shutil.rmtree(mirror)
