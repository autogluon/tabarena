"""The upload never replaces a key: on a bucket in memory that answers as R2's documentation says."""

from __future__ import annotations

import json

import pytest

from tabarena.store import (
    Bucket,
    KeyExistsError,
    RemoteMismatchError,
    ResultStore,
    layout,
    lock_rules,
    put_if_absent,
    upload,
    upload_references,
    verify_remote,
    write_pointer,
)
from tabarena.store.pack import split_references
from tabarena.store.r2 import copy_small_tiers, etag_of, is_data_checked, put_same_or_absent, read_pointer

from .helpers import ARENA, FakeS3

NOW = 1_796_000_000.0


@pytest.fixture
def bucket() -> Bucket:
    return Bucket(FakeS3(locked=tuple(f"{prefix}/" for prefix in layout.WRITE_ONCE)), "results")


def test_a_key_is_created_once_in_one_write_or_in_parts(bucket, tmp_path):
    small, large = tmp_path / "small.bin", tmp_path / "large.bin"
    small.write_bytes(b"a" * 10)
    large.write_bytes(bytes(range(256)) * 40)
    put_if_absent(bucket, "scratch/small", small, part_bytes=4096)
    put_if_absent(bucket, "scratch/large", large, part_bytes=4096)
    put_if_absent(bucket, "scratch/bytes", b"plain")
    assert bucket.read("scratch/large") == large.read_bytes()
    assert bucket.head("scratch/large") == {"bytes": 10_240, "etag": etag_of(large, part_bytes=4096)}
    assert bucket.head("scratch/large")["etag"].endswith("-3") and bucket.head("scratch/missing") is None
    assert [call for call, key in bucket.client.calls if key == "scratch/large"] == ["CompleteMultipartUpload"]

    for key, source in (("scratch/small", large), ("scratch/large", small), ("scratch/bytes", b"other")):
        with pytest.raises(KeyExistsError, match="was not replaced"):
            put_if_absent(bucket, key, source, part_bytes=4096)
    assert bucket.read("scratch/small") == b"a" * 10 and bucket.read("scratch/bytes") == b"plain"
    assert bucket.client.parts == {}, "a refused write in parts is aborted"

    assert put_same_or_absent(bucket, "scratch/small", small) is False, "the same bytes are accepted"
    with pytest.raises(KeyExistsError):
        put_same_or_absent(bucket, "scratch/small", b"a" * 11)


def test_under_the_lock_a_key_is_neither_replaced_nor_deleted(bucket):
    key = "artifacts/a/b/c/file"
    put_if_absent(bucket, key, b"first")
    with pytest.raises(KeyExistsError):
        put_if_absent(bucket, key, b"second")
    with pytest.raises(Exception, match="ObjectLockedByBucketPolicy"):
        bucket.client.put_object(Bucket="results", Key=key, Body=b"second")
    with pytest.raises(Exception, match="ObjectLockedByBucketPolicy"):
        bucket.client.delete_object(Bucket="results", Key=key)
    assert bucket.read(key) == b"first"
    assert [(rule["prefix"], rule["condition"]) for rule in lock_rules()] == [
        (f"{prefix}/", {"type": "Indefinite"}) for prefix in ("artifacts", "rescored", "pointers", "reference")
    ]


def test_an_upload_goes_to_a_new_prefix_and_becomes_live_after_the_check(hosted, bucket):
    backup = Bucket(FakeS3(), "backup")
    ref = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, backup=backup, now=NOW)
    assert ref.prefix == f"artifacts/{ARENA}/ToySystem/{ref.upload}" and ref.upload.startswith("20261130T")
    held = bucket.client.keys("results", ref.prefix)
    assert held == sorted(ref.key(name) for name in [*hosted.manifest["files"], "manifest.json"])
    puts = [key for call, key in bucket.client.calls if key.startswith("artifacts/")]
    assert puts[-1] == ref.key("manifest.json"), "the manifest goes last: a prefix with a manifest is complete"

    pointer = read_pointer(bucket, ARENA, "ToySystem")
    assert pointer == {
        "arena": ARENA,
        "method": "ToySystem",
        "upload": ref.upload,
        "data_checked": False,
        "at": layout.stamp(NOW),
    }
    assert bucket.client.keys("results", "pointers/") == [f"pointers/{ARENA}/ToySystem/{layout.stamp(NOW)}.json"]
    small = [name for name in hosted.manifest["files"] if name.split("/")[0] in layout.SMALL_TIERS]
    references = [layout.reference_key(*split) for split in split_references(hosted.packed)]
    assert references, "the splits' reference files go to both buckets"
    assert backup.client.keys("backup") == sorted([*(ref.key(name) for name in [*small, "manifest.json"]), *references])
    assert not any("children/" in key for key in backup.client.keys("backup"))

    again = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, now=NOW + 60)
    assert again.upload != ref.upload and bucket.client.keys("results", ref.prefix) == held
    assert read_pointer(bucket, ARENA, "ToySystem")["upload"] == again.upload
    assert len(bucket.client.keys("results", "pointers/")) == 2, "what was live stays on record"
    checked = write_pointer(bucket, ref, data_checked=True, now=NOW + 120)
    assert is_data_checked(checked) and read_pointer(bucket, ARENA, "ToySystem")["upload"] == ref.upload
    with pytest.raises(ValueError, match="results of ToySystem"):
        upload(hosted.packed, arena=ARENA, method="Other", bucket=bucket)


def test_a_pointer_with_the_first_name_of_the_data_check_is_read_as_one():
    assert is_data_checked({"verified": True}) and not is_data_checked({"verified": False})
    assert not is_data_checked({"data_checked": False, "verified": True}), "the field itself comes first"
    assert not is_data_checked({})


def test_the_bucket_copy_is_held_against_the_manifest(hosted, bucket):
    ref = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, now=NOW)
    verify_remote(bucket, ref, hosted.packed)
    records = next(name for name in hosted.manifest["files"] if name.startswith("records/"))
    key = ("results", ref.key(records))
    body = bucket.client.objects[key]
    bucket.client.objects[key] = body[:-1] + bytes([body[-1] ^ 1])  # same size and ETag: only the bytes tell
    with pytest.raises(RemoteMismatchError, match="another sha256"):
        verify_remote(bucket, ref, hosted.packed)
    del bucket.client.objects[key]
    with pytest.raises(RemoteMismatchError, match="missing"):
        verify_remote(bucket, ref, hosted.packed)


def test_an_upload_that_broke_off_is_resumed_under_its_prefix(hosted, bucket):
    bucket.client.fail_put_of = "records/"  # the last tier in the order of the manifest
    with pytest.raises(Exception, match="InternalError"):
        upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, now=NOW)
    assert read_pointer(bucket, ARENA, "ToySystem") is None, "no pointer before every file is there and checked"
    prefix = f"artifacts/{ARENA}/ToySystem/"
    started = bucket.client.keys("results", prefix)
    broken = layout.UploadRef(ARENA, "ToySystem", started[0][len(prefix) :].split("/")[0])
    bucket.client.fail_put_of = None
    ref = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, resume=broken, now=NOW)
    assert ref == broken and read_pointer(bucket, ARENA, "ToySystem")["upload"] == ref.upload
    assert len(bucket.client.keys("results", ref.prefix)) == len(hosted.manifest["files"]) + 1


def test_a_result_store_reads_the_bucket_and_checks_what_it_fetches(hosted, bucket, tmp_path):
    ref = upload(hosted.packed, arena=ARENA, method="ToySystem", bucket=bucket, now=NOW)
    assert upload_references(bucket, hosted.root / "reference") == 6
    assert upload_references(bucket, hosted.root / "reference") == 6, (
        "a reference that is there with the same bytes is kept"
    )
    assert copy_small_tiers(Bucket(FakeS3(), "backup"), ref, hosted.packed) > 1

    store = ResultStore(bucket, ARENA, cache=tmp_path / "cache")
    assert store.live("ToySystem") == ref
    record = store.record(method="ToySystem", config=1, dataset="toy_binary", repeat=0, fold=0)
    local = hosted.store().arrays(
        hosted.store().record(method="ToySystem", config=1, dataset="toy_binary", repeat=0, fold=0)
    )
    assert store.arrays(record).pred_test.values.tobytes() == local.pred_test.values.tobytes()
    store.verify(record)
    assert (tmp_path / "cache" / ref.key("manifest.json")).is_file()
    assert not (tmp_path / "cache" / layout.current_key(ARENA, "ToySystem")).is_file(), "the pointer is never cached"

    test_file = next(name for name in hosted.manifest["files"] if name.endswith("r0_f1.test.parquet"))
    bucket.client.objects[("results", ref.key(test_file))] = b"something else"
    fresh = ResultStore(bucket, ARENA, cache=tmp_path / "cache2")
    from tabarena.store import VerificationError

    with pytest.raises(VerificationError, match="not the file its manifest states"):
        fresh.arrays(fresh.record(method="ToySystem", config=0, dataset="toy_binary", repeat=0, fold=1))
    assert json.loads(bucket.read(layout.current_key(ARENA, "ToySystem")))["upload"] == ref.upload
