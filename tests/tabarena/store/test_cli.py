"""The command line of the result store: pack, the dry run of an upload, the upload, and verify."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from tabarena.store import Bucket, layout, r2
from tabarena.store.cli import main
from tabarena.store.r2 import read_pointer

from .helpers import ARENA, RELEASE, FakeS3


def test_pack_upload_and_verify_from_the_command_line(hosted, tmp_path, capsys, monkeypatch):
    packed = tmp_path / "packed-cli"
    assert main(["pack", "--items", str(hosted.items / "ToySystem"), "--out", str(packed)]) == 0
    out = capsys.readouterr().out
    assert "9 records of 7 items (6 ok)" in out and "triage worklist: none" in out
    worklist = tmp_path / "ToySystem.yaml"
    worklist.write_text("- signature: 7c1e9a\n  status: open\n")
    again = ["pack", "--items", str(hosted.items / "ToySystem"), "--out", str(tmp_path / "packed-triaged")]
    assert main([*again, "--triage", str(worklist)]) == 0
    assert "triage worklist: 1 entries" in capsys.readouterr().out

    fake = FakeS3()
    buckets = {"results": Bucket(fake, "results"), "backup": Bucket(FakeS3(), "backup")}
    upload = ["upload", "--run", str(packed), "--arena", ARENA, "--method", "ToySystem", "--bucket", "results"]
    assert main([*upload, "--backup", "backup"], bucket_of=buckets.__getitem__) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and "second copy" in out and fake.objects == {}, "the default writes nothing"
    assert main([*upload[:6], "Other", *upload[7:]], bucket_of=buckets.__getitem__) == 1

    mirror = tmp_path / "mirror"
    assert main(["references", "--release", RELEASE, "--out", str(mirror), "--dataset", "toy_binary"]) == 0
    assert main(["references", "--release", RELEASE, "--out", str(mirror), "--dataset", "toy_reg"]) == 0
    references = ["--references", str(mirror / layout.REFERENCE)]
    assert main([*upload, "--backup", "backup", "--no-dry-run", *references], bucket_of=buckets.__getitem__) == 0
    pointer = read_pointer(buckets["results"], ARENA, "ToySystem")
    assert pointer["data_checked"] is False and fake.keys("results", f"{layout.ARTIFACTS}/{ARENA}/ToySystem/")
    assert buckets["backup"].client.keys("backup")

    verify = ["verify", "--arena", ARENA, "--method", "ToySystem"]
    assert main([*verify, "--root", str(hosted.root)]) == 0
    assert "6 of 6 records of ToySystem hold against the reference" in capsys.readouterr().out
    capsys.readouterr()
    cache = ["--cache", str(tmp_path / "cache")]
    assert main([*verify, "--bucket", "results", *cache], bucket_of=buckets.__getitem__) == 0
    assert "6 of 6 records" in capsys.readouterr().out
    live = read_pointer(buckets["results"], ARENA, "ToySystem")["upload"]
    stale = ["--upload", "20000101T000000Z-000000"]
    assert main([*verify, "--bucket", "results", *cache, *stale, "--mark-checked"], bucket_of=buckets.__getitem__)
    assert read_pointer(buckets["results"], ARENA, "ToySystem")["data_checked"] is False
    later = time.time() + 60  # the history names an entry by its second, and the upload may be of this one
    monkeypatch.setattr(r2, "time", SimpleNamespace(time=lambda: later))
    assert main([*verify, "--bucket", "results", *cache, "--mark-checked"], bucket_of=buckets.__getitem__) == 0
    assert "marked data checked" in capsys.readouterr().out
    pointer = read_pointer(buckets["results"], ARENA, "ToySystem")
    assert pointer["data_checked"] is True and pointer["upload"] == live
    with pytest.raises(SystemExit):
        main(verify)  # neither a root nor a bucket
