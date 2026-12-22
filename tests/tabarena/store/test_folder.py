"""A folder as the results bucket: the same upload, the same rules, and a store that reads what it wrote."""

from __future__ import annotations

import pandas as pd
import pytest

from tabarena.store import (
    KeyExistsError,
    RemoteMismatchError,
    ResultStore,
    layout,
    put_if_absent,
    upload,
    upload_references,
    verify_remote,
)
from tabarena.store.cli import main
from tabarena.store.folder import folder_bucket
from tabarena.store.r2 import etag_of, put_same_or_absent, read_pointer

from .helpers import ARENA

NOW = 1_796_000_000.0


def _files(root) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_a_folder_keeps_the_rules_of_the_bucket(tmp_path):
    root = tmp_path / "bucket"
    bucket = folder_bucket(root, part_bytes=4096)
    small, large = tmp_path / "small.bin", tmp_path / "large.bin"
    small.write_bytes(b"a" * 10)
    large.write_bytes(bytes(range(256)) * 40)
    put_if_absent(bucket, "scratch/small", small, part_bytes=4096)
    put_if_absent(bucket, "scratch/large", large, part_bytes=4096)
    put_if_absent(bucket, "artifacts/a/b/c/file", b"first")
    assert (root / "scratch" / "large").read_bytes() == large.read_bytes() == bucket.read("scratch/large")
    assert bucket.head("scratch/large") == {"bytes": 10_240, "etag": etag_of(large, part_bytes=4096)}
    assert bucket.head("scratch/large")["etag"].endswith("-3") and bucket.head("scratch/missing") is None
    assert bucket.sha256("scratch/small") == "bf2cb58a68f684d95a3b78ef8f661c9a4e5b09e82cc8f9cc88cce90528caeb27"
    with pytest.raises(FileNotFoundError):
        bucket.read("scratch/missing")

    # a key that exists is not replaced by a conditional write, in one write or in parts
    for key, source in (("scratch/small", large), ("scratch/large", small), ("artifacts/a/b/c/file", b"second")):
        with pytest.raises(KeyExistsError, match="was not replaced"):
            put_if_absent(bucket, key, source, part_bytes=4096)
    assert bucket.read("scratch/small") == b"a" * 10
    assert put_same_or_absent(bucket, "scratch/small", small, part_bytes=4096) is False, "the same bytes are accepted"
    with pytest.raises(KeyExistsError):
        put_same_or_absent(bucket, "scratch/small", b"a" * 11)

    # below a write-once prefix no write replaces a key, as under the bucket lock; the pointer's prefix is replaced
    with pytest.raises(OSError, match="ObjectLockedByBucketPolicy"):
        bucket.client.put_object(Bucket=bucket.name, Key="artifacts/a/b/c/file", Body=b"second")
    assert bucket.read("artifacts/a/b/c/file") == b"first"
    for body in (b"one", b"two"):
        bucket.client.put_object(Bucket=bucket.name, Key="current/a/b.json", Body=body)
    assert bucket.read("current/a/b.json") == b"two"

    assert _files(root) == ["artifacts/a/b/c/file", "current/a/b.json", "scratch/large", "scratch/small"], (
        "no part of a refused or finished write is left"
    )
    for key in ("../outside", "a//b", ".uploads/x", "a/./b", ""):
        with pytest.raises(ValueError, match="no key of a folder store"):
            put_if_absent(bucket, key, b"x")
    assert not (tmp_path / "outside").exists()


def test_a_run_uploaded_to_a_folder_reads_as_the_hosted_run(hosted, tmp_path):
    root = tmp_path / "folder-bucket"
    bucket = folder_bucket(root)
    ref = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, now=NOW)
    assert upload_references(bucket, hosted.root / "reference") == 6
    assert _files(root / ref.prefix) == sorted([*hosted.manifest["files"], "manifest.json"])
    assert read_pointer(bucket, ARENA, "ToySystem")["upload"] == ref.upload

    store, expected = ResultStore(root, ARENA), hosted.store()
    assert store.live("ToySystem") == ref
    records = store.records("ToySystem")
    assert set(records.upload) == {ref.upload}
    same = [column for column in records.columns if column != "upload"]
    pd.testing.assert_frame_equal(records[same], expected.records("ToySystem")[same])
    ok = next(records[records.status == "ok"].itertuples())
    record = store.record(
        method="ToySystem",
        config=int(ok.config),
        dataset=ok.dataset,
        repeat=int(ok.repeat),
        fold=int(ok.fold),
        seed_replicate=int(ok.seed_replicate),
    )
    store.verify(record)

    again = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, now=NOW + 60)
    assert again.upload != ref.upload and store.live("ToySystem") == again
    assert len(_files(root / "pointers")) == 2, "what was live stays on record"

    name = next(name for name in hosted.manifest["files"] if name.startswith("records/"))
    path = root / ref.key(name)
    body = path.read_bytes()
    path.write_bytes(body[:-1] + bytes([body[-1] ^ 1]))
    with pytest.raises(RemoteMismatchError, match="another size or ETag"):
        verify_remote(bucket, ref, hosted.packed)


def test_upload_to_a_folder_and_verify_from_the_command_line(hosted, tmp_path, capsys):
    root = tmp_path / "folder-bucket"
    to_folder = ["upload", "--run", str(hosted.packed), "--arena", ARENA, "--method", "ToySystem", "--root", str(root)]
    assert main(to_folder) == 0
    assert "dry run" in capsys.readouterr().out and not root.exists(), "the default writes nothing"
    assert main([*to_folder, "--backup", "backup", "--no-dry-run"]) == 2, "a second copy needs a bucket"
    assert "--backup" in capsys.readouterr().err and not root.exists()

    references = ["--references", str(hosted.root / layout.REFERENCE)]
    assert main([*to_folder, "--no-dry-run", *references]) == 0
    out = capsys.readouterr().out
    assert "6 reference files" in out and f"{root}/artifacts/{ARENA}/ToySystem/" in out
    assert main(["verify", "--root", str(root), "--arena", ARENA, "--method", "ToySystem"]) == 0
    assert "6 of 6 records of ToySystem hold against the reference" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([*to_folder, "--bucket", "results"])  # a folder or a bucket, not both
