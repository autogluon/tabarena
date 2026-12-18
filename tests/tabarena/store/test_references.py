"""Reference files: an upload writes those of the splits it uploads, and a store says which it lacks."""

from __future__ import annotations

from tabarena.store import ResultStore, layout, pack, upload
from tabarena.store.folder import folder_bucket
from tabarena.store.pack import split_references
from tabarena.store.r2 import upload_split_references

from .helpers import ARENA, RELEASE, run


def test_an_upload_writes_the_reference_files_of_its_splits_once(toys):
    for fold in (0, 1):
        run(toys, "ToySystem", "toy_binary", fold=fold)
    run(toys, "ToySystem", "toy_reg")
    pack(toys / "items" / "ToySystem", toys / "packed")
    splits = split_references(toys / "packed")
    assert [(s[0], s[1], s[3], s[4]) for s in splits] == [
        (RELEASE, "toy_binary", 0, 0),
        (RELEASE, "toy_binary", 0, 1),
        (RELEASE, "toy_reg", 0, 0),
    ]
    store = ResultStore(toys / "bucket", ARENA)
    assert store.missing_references(splits) == [layout.reference_key(*split) for split in splits]

    bucket = folder_bucket(toys / "bucket")
    upload(toys / "packed", arena=ARENA, method="ToySystem", bucket=bucket)
    assert store.missing_references(splits) == []
    record = store.record(method="ToySystem", config=0, dataset="toy_reg", repeat=0, fold=0)
    store.verify(record)  # holds the record's labels against the reference file
    assert upload_split_references(bucket, toys / "packed") == 0, "a reference file the bucket holds is kept"


def test_an_upload_without_references_leaves_them_to_the_maintainer(toys):
    run(toys, "ToySystem", "toy_binary")
    pack(toys / "items" / "ToySystem", toys / "packed")
    upload(toys / "packed", arena=ARENA, method="ToySystem", bucket=folder_bucket(toys / "bucket"), references=False)
    splits = split_references(toys / "packed")
    assert ResultStore(toys / "bucket", ARENA).missing_references(splits) == [layout.reference_key(*splits[0])]
