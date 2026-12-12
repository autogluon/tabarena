"""Tests for the artifact uploader: streamed zip uploads, and objects the store holds already (no real object
store involved).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tabarena.models._artifacts.uploader import ArtifactExistsError, MethodUploader
from tabarena.models._artifacts.uploader_utils import _ZipPipe, zip_dir_stream
from tabarena.models._method_metadata import MethodMetadata


class _MissingError(Exception):
    """What a store answers for a key it does not hold, with the error code where boto3 has it."""

    response = {"Error": {"Code": "404"}}


class _FakeClient:
    """Captures uploads; reads fileobj streams fully like a real transfer would.

    An object written in one request has the MD5 of its bytes as its ETag, and an archive, which is streamed in
    parts, an ETag with a part count, as S3 and R2 give them.
    """

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.kwargs: dict[str, dict] = {}
        self.etags: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []
        self.copied_bytes: int | None = None

    def _put(self, call: str, key: str, data: bytes, *, parts: bool = False) -> None:
        digest = hashlib.md5(data).hexdigest()  # noqa: S324
        self.objects[key] = data
        self.etags[key] = f"{digest}-2" if parts else digest
        self.calls.append((call, key))

    def upload_fileobj(self, Fileobj, Bucket, Key, **kwargs):
        self._put("put", Key, Fileobj.read(), parts=not hasattr(Fileobj, "getvalue"))
        self.kwargs[Key] = kwargs

    def upload_file(self, Filename, Bucket, Key, **kwargs):
        self._put("put", Key, Path(Filename).read_bytes())
        self.kwargs[Key] = kwargs

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _MissingError(Key)
        return {"ContentLength": len(self.objects[Key]), "ETag": f'"{self.etags[Key]}"'}

    def copy(self, CopySource, Bucket, Key, **kwargs):
        data = self.objects[CopySource["Key"]]
        self._put("copy", Key, data if self.copied_bytes is None else data[: self.copied_bytes])


class _FakeUploader(MethodUploader):
    def _make_client(self):
        return _FakeClient()


@pytest.fixture
def uploader(tmp_path) -> _FakeUploader:
    method_metadata = MethodMetadata.config(method="Dummy", suite="dummy-suite", cache_root=tmp_path)
    return _FakeUploader(method_metadata, bucket="bucket")


def _write_tree(root: Path) -> dict[str, bytes]:
    """A nested file tree incl. a file large enough to span many pipe chunks."""
    rng = np.random.default_rng(0)
    files = {
        "Dummy_c1/3901/0_0/results.pkl": rng.bytes(300_000),
        "Dummy_c1/3902/0_0/results.pkl": b"small",
        "Dummy_c2/3901/0_0/results.pkl": rng.bytes(1_000),
    }
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return files


class TestUploadRaw:
    def test_roundtrip(self, uploader):
        files = _write_tree(uploader.method_metadata.path_raw)
        uploader.upload_raw()

        key = "cache/artifacts/dummy-suite/methods/Dummy/raw.zip"
        assert key in uploader.client.objects
        with zipfile.ZipFile(io.BytesIO(uploader.client.objects[key])) as zf:
            assert zf.testzip() is None
            assert sorted(zf.namelist()) == sorted(files)
            for rel, data in files.items():
                assert zf.read(rel) == data
        # The tuned multipart transfer config is passed through to the client.
        assert "Config" in uploader.client.kwargs[key]

    def test_empty_dir_raises(self, uploader):
        uploader.method_metadata.path_raw.mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="No files found to zip"):
            uploader.upload_raw()

    def test_unreadable_file_fails_upload(self, uploader):
        files = _write_tree(uploader.method_metadata.path_raw)
        blocked = uploader.method_metadata.path_raw / next(iter(files))
        blocked.chmod(0o000)
        try:
            with pytest.raises(PermissionError):
                uploader.upload_raw()
        finally:
            blocked.chmod(0o644)
        # The failed stream must not have produced a stored object.
        assert not uploader.client.objects


class TestUploadResults:
    def test_uploads_result_files_with_config(self, uploader):
        results_dir = uploader.method_metadata.path_results
        results_dir.mkdir(parents=True)
        (results_dir / "model_results.parquet").write_bytes(b"model")
        (results_dir / "hpo_results.parquet").write_bytes(b"hpo")
        uploader.upload_results()

        prefix = "cache/artifacts/dummy-suite/methods/Dummy/results"
        assert uploader.client.objects[f"{prefix}/model_results.parquet"] == b"model"
        assert uploader.client.objects[f"{prefix}/hpo_results.parquet"] == b"hpo"
        assert all("Config" in kwargs for kwargs in uploader.client.kwargs.values())


PREFIX = "cache/artifacts/dummy-suite/methods/Dummy"


def _write_results(uploader: MethodUploader, model: bytes = b"model", hpo: bytes = b"hpo") -> None:
    results_dir = uploader.method_metadata.path_results
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "model_results.parquet").write_bytes(model)
    (results_dir / "hpo_results.parquet").write_bytes(hpo)


def _overwriting(uploader: MethodUploader) -> _FakeUploader:
    """A second uploader of the same method and store that may replace objects."""
    other = _FakeUploader(uploader.method_metadata, bucket="bucket", overwrite=True)
    other._client = uploader.client
    other.backup_stamp = "20261205T120000Z"
    return other


class TestObjectsTheStoreHolds:
    def test_an_object_with_other_bytes_is_not_replaced(self, uploader):
        _write_results(uploader)
        uploader.upload_results()
        again = _FakeUploader(uploader.method_metadata, bucket="bucket")
        again._client = uploader.client
        again.upload_results()  # the same bytes: nothing to protect
        assert [call for call, _ in uploader.client.calls] == ["put"] * 4

        _write_results(uploader, model=b"another model")
        with pytest.raises(ArtifactExistsError, match="would replace") as refused:
            again.upload_results()
        assert f"{PREFIX}/results/model_results.parquet (5 bytes)" in str(refused.value)
        assert "--overwrite" in str(refused.value) and "bucket/cache/_backup/<stamp>/" in str(refused.value)
        assert uploader.client.objects[f"{PREFIX}/results/model_results.parquet"] == b"model"
        assert not any("_backup" in key for key in uploader.client.objects)

    def test_overwrite_copies_the_object_before_it_is_replaced(self, uploader):
        _write_results(uploader)
        uploader.upload_results()
        _write_results(uploader, model=b"another model")
        other = _overwriting(uploader)
        other.upload_results()

        key = f"{PREFIX}/results/model_results.parquet"
        backup = "cache/_backup/20261205T120000Z/artifacts/dummy-suite/methods/Dummy/results/model_results.parquet"
        objects = uploader.client.objects
        assert objects[key] == b"another model" and objects[backup] == b"model"
        assert uploader.client.calls[-3:-1] == [("copy", backup), ("put", key)], "the copy comes first"
        assert [key for key in objects if "_backup" in key] == [backup], "the unchanged table has no copy"
        assert other.backup_prefix == "cache/_backup/20261205T120000Z"

    def test_an_archive_that_exists_always_counts(self, uploader):
        _write_tree(uploader.method_metadata.path_raw)
        uploader.upload_raw()
        first = uploader.client.objects[f"{PREFIX}/raw.zip"]
        again = _FakeUploader(uploader.method_metadata, bucket="bucket")
        again._client = uploader.client
        with pytest.raises(ArtifactExistsError, match="raw.zip"):
            again.upload_raw()
        _overwriting(uploader).upload_raw()
        backup = "cache/_backup/20261205T120000Z/artifacts/dummy-suite/methods/Dummy/raw.zip"
        assert uploader.client.objects[backup] == first

    def test_a_whole_upload_is_checked_before_its_first_write(self, uploader):
        metadata = uploader.method_metadata
        _write_results(uploader)
        _write_tree(metadata.path_raw)
        parts = ["metadata", "results", "raw"]
        planned = uploader.planned(parts)
        assert list(planned) == [
            f"{PREFIX}/metadata.yaml",
            f"{PREFIX}/results/model_results.parquet",
            f"{PREFIX}/results/hpo_results.parquet",
            f"{PREFIX}/raw.zip",
        ]
        assert planned[f"{PREFIX}/raw.zip"] is None and isinstance(planned[f"{PREFIX}/metadata.yaml"], bytes)
        assert uploader.replaced(planned) == {} and uploader.prepare(parts) == {}
        uploader.upload_metadata()
        uploader.upload_results()
        uploader.upload_raw()

        _write_results(uploader, hpo=b"another hpo table")
        again = _FakeUploader(metadata, bucket="bucket")
        again._client = uploader.client
        held = len(uploader.client.objects[f"{PREFIX}/raw.zip"])
        assert again.replaced(again.planned(parts)) == {
            f"{PREFIX}/results/hpo_results.parquet": 3,
            f"{PREFIX}/raw.zip": held,
        }
        puts = len(uploader.client.calls)
        with pytest.raises(ArtifactExistsError, match="2 object"):
            again.prepare(parts)
        assert len(uploader.client.calls) == puts, "nothing is written or copied by a refused upload"

        other = _overwriting(uploader)
        copies = other.prepare(parts)
        assert sorted(copies) == [f"{PREFIX}/raw.zip", f"{PREFIX}/results/hpo_results.parquet"]
        other.upload_results()
        other.upload_raw()
        copied = [key for call, key in uploader.client.calls if call == "copy"]
        assert copied == list(copies.values()), "every object is copied once, by the check before the upload"

    def test_a_backup_copy_of_another_size_stops_the_upload(self, uploader):
        _write_results(uploader)
        uploader.upload_results()
        _write_results(uploader, model=b"another model")
        other = _overwriting(uploader)
        uploader.client.copied_bytes = 2
        with pytest.raises(OSError, match="is not complete"):
            other.upload_results()
        assert uploader.client.objects[f"{PREFIX}/results/model_results.parquet"] == b"model"

    def test_a_store_error_that_is_no_missing_key_is_raised(self, uploader, monkeypatch):
        _write_results(uploader)

        def head_object(Bucket, Key):
            raise PermissionError("403")

        monkeypatch.setattr(uploader.client, "head_object", head_object)
        with pytest.raises(PermissionError):
            uploader.upload_results()
        assert uploader.client.objects == {}


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "run_upload_results.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_upload_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestUploadScript:
    """``scripts/run_upload_results.py`` on a store in memory; the checksum file of the repository is not written."""

    @pytest.fixture
    def hosted(self, script, tmp_path, monkeypatch) -> _FakeClient:
        """A method with cached results whose uploader writes to one store in memory."""
        client, recorded = _FakeClient(), []
        cache = {"cache_type": "r2", "cache_kwargs": {"bucket": "bucket", "prefix": "cache"}}
        self.metadata = MethodMetadata.config(method="Dummy", suite="dummy-suite", cache_root=tmp_path, **cache)

        def method_uploader(metadata, cache_type="auto", *, overwrite=False):
            uploader = _FakeUploader(metadata, bucket="bucket", overwrite=overwrite)
            uploader._client = client
            uploader.backup_stamp = "20261205T120000Z"
            return uploader

        monkeypatch.setattr(MethodMetadata, "method_uploader", method_uploader)
        monkeypatch.setattr(script, "record_results_checksums", recorded.append)
        for var in script.R2_ENV_VARS:
            monkeypatch.delenv(var, raising=False)
        client.recorded = recorded
        _write_results(_FakeUploader(self.metadata, bucket="bucket"))
        return client

    def test_an_upload_that_would_replace_objects_uploads_nothing(self, script, hosted, capsys):
        script.upload_method(self.metadata, upload_raw=False, dry_run=False)
        assert sorted(hosted.objects) == [
            f"{PREFIX}/metadata.yaml",
            f"{PREFIX}/results/hpo_results.parquet",
            f"{PREFIX}/results/model_results.parquet",
        ]
        script.upload_method(self.metadata, upload_raw=False, dry_run=False)  # the same bytes again
        assert len(hosted.recorded) == 2 and not any(call == "copy" for call, _ in hosted.calls)

        _write_results(_FakeUploader(self.metadata, bucket="bucket"), model=b"another model", hpo=b"another hpo")
        before, calls = dict(hosted.objects), len(hosted.calls)
        with pytest.raises(ArtifactExistsError, match="2 object"):
            script.upload_method(self.metadata, upload_raw=False, dry_run=False)
        assert hosted.objects == before and len(hosted.calls) == calls and len(hosted.recorded) == 2

        capsys.readouterr()
        script.upload_method(self.metadata, upload_raw=False, dry_run=False, overwrite=True)
        assert "2 object(s) copied to bucket/cache/_backup/20261205T120000Z/" in capsys.readouterr().out
        backup = "cache/_backup/20261205T120000Z/artifacts/dummy-suite/methods/Dummy/results"
        assert hosted.objects[f"{backup}/model_results.parquet"] == b"model"
        assert hosted.objects[f"{backup}/hpo_results.parquet"] == b"hpo"
        assert hosted.objects[f"{PREFIX}/results/model_results.parquet"] == b"another model"
        copies = [index for index, (call, _) in enumerate(hosted.calls) if call == "copy"]
        assert max(copies) < min(i for i, (call, _) in enumerate(hosted.calls) if call == "put" and i > calls)

    def test_a_dry_run_lists_what_would_be_replaced_when_it_can_reach_the_store(
        self, script, hosted, capsys, monkeypatch
    ):
        script.upload_method(self.metadata, upload_raw=False, dry_run=False)
        _write_results(_FakeUploader(self.metadata, bucket="bucket"), model=b"another model")
        calls = len(hosted.calls)
        capsys.readouterr()
        script.upload_method(self.metadata, upload_raw=False, dry_run=True)
        assert "are checked at the real upload" in capsys.readouterr().out
        for var in script.R2_ENV_VARS:
            monkeypatch.setenv(var, "set")
        script.upload_method(self.metadata, upload_raw=False, dry_run=True)
        out = capsys.readouterr().out
        assert f"would replace {PREFIX}/results/model_results.parquet (5 bytes)" in out and "--overwrite" in out
        assert out.count("would replace") == 1 and len(hosted.calls) == calls, "a dry run writes nothing"


class TestZipPipe:
    def test_read_sizes_are_exact_until_eof(self):
        pipe = _ZipPipe()
        pipe.write(b"abcdef")
        pipe.write(b"ghij")
        pipe.close_writer()
        assert pipe.read(4) == b"abcd"
        assert pipe.read(4) == b"efgh"
        assert pipe.read(100) == b"ij"
        assert pipe.read(100) == b""

    def test_writer_exception_raised_at_eof(self):
        pipe = _ZipPipe()
        pipe.write(b"partial")
        pipe.close_writer(exc=ValueError("boom"))
        with pytest.raises(ValueError, match="boom"):
            pipe.read()

    def test_abort_unblocks_writer(self):
        pipe = _ZipPipe(max_chunks=1)
        pipe.write(b"fills the queue")
        pipe.abort()
        with pytest.raises(BrokenPipeError):
            pipe.write(b"more")


class TestZipDirStream:
    def test_partial_consumer_surfaces_writer_state(self, tmp_path):
        # A consumer that stops reading early must not hang the writer thread on exit.
        # Incompressible data far beyond the pipe capacity guarantees the writer is still
        # mid-archive (blocked on the full pipe) when the consumer exits.
        big_dir = tmp_path / "d"
        big_dir.mkdir()
        for i in range(30):
            (big_dir / f"f{i}").write_bytes(os.urandom(500_000))
        with pytest.raises(BrokenPipeError):
            with zip_dir_stream(big_dir) as stream:
                stream.read(10)  # stop early; writer gets aborted on exit
