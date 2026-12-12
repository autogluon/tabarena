"""The six calls of a storage, on a folder, on an fsspec file system and on the fake of the tests."""

from __future__ import annotations

import uuid

import pytest

from tabflow import FolderStorage, ObjectStorage, open_storage
from tests.tabflow.toys import FakeStorage


@pytest.fixture(params=["folder", "object", "fake"])
def storage(request, tmp_path):
    if request.param == "folder":
        return FolderStorage(tmp_path / "run")
    if request.param == "object":
        return ObjectStorage(f"memory://tabflow-{uuid.uuid4().hex}/run")
    return FakeStorage()


def test_a_storage_reads_what_was_written_and_creates_a_file_once(storage, tmp_path):
    assert storage.read("items/a/record.json") is None
    assert storage.list("items/") == {}
    assert not storage.get("items/a/record.json", tmp_path / "missing")

    storage.write("items/a/heartbeat.json", b"one")
    storage.write("items/a/heartbeat.json", b"two")
    assert storage.read("items/a/heartbeat.json") == b"two"

    assert storage.create("items/b/heartbeat.json", b"mine")
    assert not storage.create("items/b/heartbeat.json", b"yours")
    assert storage.read("items/b/heartbeat.json") == b"mine"

    local = tmp_path / "local.bin"
    local.write_bytes(b"\x00\x01")
    storage.put(local, "items/a/test.parquet")
    assert storage.get("items/a/test.parquet", tmp_path / "back" / "copy.bin")
    assert (tmp_path / "back" / "copy.bin").read_bytes() == b"\x00\x01"

    listed = storage.list("items/a/")
    assert sorted(listed) == ["items/a/heartbeat.json", "items/a/test.parquet"]
    assert all(isinstance(stamp, float) for stamp in listed.values())
    assert sorted(storage.list("items/")) == [*sorted(listed), "items/b/heartbeat.json"]
    assert sorted(storage.list()) == sorted(storage.list("items/"))


def test_a_folder_lists_no_file_that_a_write_has_not_finished(tmp_path):
    storage = FolderStorage(tmp_path)
    storage.write("a/b.json", b"{}")
    (tmp_path / "a" / ".b.json.tmp123").write_bytes(b"half")

    assert sorted(storage.list("a/")) == ["a/b.json"]
    assert storage.list("a/b.json") == {"a/b.json": (tmp_path / "a" / "b.json").stat().st_mtime}
    assert storage.read("a/b.json/c") is None


def test_open_storage_reads_a_path_as_a_folder_and_a_url_as_an_object_store(tmp_path):
    assert isinstance(open_storage(tmp_path), FolderStorage)
    assert open_storage(f"file://{tmp_path}").root == tmp_path
    assert isinstance(open_storage("memory://bucket/run"), ObjectStorage)
