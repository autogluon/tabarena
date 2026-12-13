"""The certificate a method ran under and what was decided about its failures are stored with its results."""

from __future__ import annotations

import pytest
import yaml

from tabarena.certify import new_certificate
from tabarena.store import Bucket, PackError, ResultStore, layout, pack, upload

from .helpers import ARENA, FakeS3


def test_a_certificate_travels_with_the_upload_and_its_second_copy(hosted, tmp_path):
    certificate = new_certificate("ToySystem", (0,), modules={"tabarena.run.item": ""}, packages={"numpy": ""})
    path = tmp_path / "certificate.json"
    path.write_text(certificate.model_dump_json())

    manifest = pack(hosted.items / "ToySystem", tmp_path / "packed", certificate=path)
    assert manifest["certificate"] == certificate.key
    assert layout.CERTIFICATE_FILE in manifest["files"]
    assert hosted.manifest["certificate"] is None

    bucket, backup = Bucket(FakeS3(), "results"), Bucket(FakeS3(), "backup")
    ref = upload(tmp_path / "packed", arena=ARENA, method="ToySystem", bucket=bucket, backup=backup)
    assert ref.key(layout.CERTIFICATE_FILE) in backup.client.keys("backup")
    held = ResultStore(bucket, ARENA, cache=tmp_path / "cache").certificate("ToySystem")
    assert held == certificate
    assert hosted.store().certificate("ToySystem") is None

    other = new_certificate("LightGBM", (0,))
    path.write_text(other.model_dump_json())
    with pytest.raises(PackError, match="certificate of LightGBM"):
        pack(hosted.items / "ToySystem", tmp_path / "again", certificate=path)


def test_a_triage_worklist_travels_with_the_upload_and_its_second_copy(hosted, tmp_path):
    entries = [
        {"signature": "7c1e9a", "count": 2, "class": "unsupported_input", "status": "unfixable", "decided_by": "me"},
        {"signature": "03bd55", "count": 1, "status": "open"},
    ]
    path = tmp_path / "ToySystem.yaml"
    path.write_text(yaml.safe_dump(entries, sort_keys=False))

    manifest = pack(hosted.items / "ToySystem", tmp_path / "packed", triage=path)
    assert manifest["triage"] == 2 and layout.TRIAGE_FILE in manifest["files"]
    assert hosted.manifest["triage"] is None and hosted.store().triage("ToySystem") == []

    bucket, backup = Bucket(FakeS3(), "results"), Bucket(FakeS3(), "backup")
    ref = upload(tmp_path / "packed", arena=ARENA, method="ToySystem", bucket=bucket, backup=backup)
    assert ref.key(layout.TRIAGE_FILE) in backup.client.keys("backup")
    assert ResultStore(bucket, ARENA, cache=tmp_path / "cache").triage("ToySystem") == entries

    path.write_text(yaml.safe_dump({"signature": "7c1e9a"}))
    with pytest.raises(PackError, match="is no triage worklist"):
        pack(hosted.items / "ToySystem", tmp_path / "again", triage=path)
    path.write_text("")
    assert pack(hosted.items / "ToySystem", tmp_path / "empty", triage=path)["triage"] == 0
