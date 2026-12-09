"""Tests for the seeded dataset cache (`tabflow_slurm.setup.sky_cache`), with the bucket replaced by a directory."""

from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("tabflow_slurm.setup", reason="tabflow_slurm is not installed")

from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection
from tabflow_slurm.setup.sky_cache import (
    CacheEntry,
    CacheSeedReport,
    collect_cache_entries,
    collect_weight_entries,
    dataset_id_from_task_xml,
    is_portable_user_task,
    mirror_local_weights,
    model_weights_fingerprint,
    openml_task_entries,
    prefetch_weights_into,
    seed_dataset_cache,
    seed_model_weights,
    upgrade_legacy_user_task,
    user_task_entries,
    weight_cache_env,
)

_TASK_XML = """<oml:task xmlns:oml="http://openml.org/openml"><oml:task_id>363612</oml:task_id>
<oml:input name="source_data"><oml:data_set><oml:data_set_id>46904</oml:data_set_id></oml:data_set></oml:input></oml:task>"""


def _openml_root(tmp_path: Path, tid: int = 363612, did: int = 46904) -> Path:
    root = tmp_path / "openml"
    task_dir = root / "org/openml/www/tasks" / str(tid)
    task_dir.mkdir(parents=True)
    (task_dir / "task.xml").write_text(_TASK_XML)
    (task_dir / "datasplits.arff").write_text("splits")
    dataset_dir = root / "org/openml/www/datasets" / str(did)
    dataset_dir.mkdir(parents=True)
    for name in ("description.xml", "features.xml", f"dataset_{did}.pq"):
        (dataset_dir / name).write_text(name)
    return root


def _collection(tid: int = 363612, dataset: str = "anneal") -> TaskMetadataCollection:
    df = pd.DataFrame(
        {
            "tid": [tid],
            "dataset": [dataset],
            "problem_type": ["binary"],
            "n_folds": [1],
            "n_repeats": [1],
            "n_features": [5],
            "n_classes": [2],
            "NumberOfInstances": [100],
            "n_samples_train_per_fold": [80.0],
            "n_samples_test_per_fold": [20.0],
        }
    )
    return TaskMetadataCollection.from_legacy_df(df)


class TestEntries:
    def test_dataset_id_from_task_xml(self, tmp_path):
        path = tmp_path / "task.xml"
        path.write_text(_TASK_XML)
        assert dataset_id_from_task_xml(path) == 46904

    def test_openml_task_entries_name_the_task_and_dataset_dirs(self, tmp_path):
        root = _openml_root(tmp_path)
        entries = openml_task_entries(363612, openml_root=root)
        assert [(e.rel, e.is_dir) for e in entries] == [
            ("openml/org/openml/www/tasks/363612", True),
            ("openml/org/openml/www/datasets/46904", True),
        ]
        assert entries[1].local == root / "org/openml/www/datasets/46904"

    def test_a_task_not_cached_locally_has_no_entries(self, tmp_path):
        assert openml_task_entries(1, openml_root=tmp_path / "empty") == []

    def test_user_task_entries_take_portable_pickles_and_their_text_cache(self, tmp_path):
        from tabarena.legacy.benchmark.preprocessing.text_cache import embedding_id
        from tabarena.legacy.benchmark.task.user_task import UserTask

        task = UserTask(task_name="airfoil/uuid-1")
        openml_root, tabarena_root = tmp_path / "openml", tmp_path / "tabarena"
        (openml_root / "tabarena_tasks").mkdir(parents=True)
        pickle.dump(
            {"format": "tabarena-user-task-v1", "dataset": None},
            (openml_root / "tabarena_tasks" / f"{task.slug}.pkl").open("wb"),
        )
        text_dir = tabarena_root / "text_cache" / embedding_id()
        text_dir.mkdir(parents=True)
        (text_dir / f"{task.slug}_cache.parquet").write_bytes(b"pq")
        entries = user_task_entries(task.task_id_str, openml_root=openml_root, tabarena_root=tabarena_root)
        assert [e.rel for e in entries] == [
            f"openml/tabarena_tasks/{task.slug}.pkl",
            f"tabarena/text_cache/{embedding_id()}/{task.slug}_cache.parquet",
        ]
        assert all(not e.is_dir for e in entries)

    def test_a_legacy_user_task_pickle_is_skipped_with_a_warning(self, tmp_path):
        from tabarena.legacy.benchmark.task.user_task import UserTask

        task = UserTask(task_name="mice/uuid-2")
        openml_root = tmp_path / "openml"
        (openml_root / "tabarena_tasks").mkdir(parents=True)
        path = openml_root / "tabarena_tasks" / f"{task.slug}.pkl"
        pickle.dump({"data_pickle_file": "/home/head/.cache/openml/local/datasets/abc/data.pkl.py3"}, path.open("wb"))
        assert is_portable_user_task(path) is False
        with pytest.warns(UserWarning, match="legacy task pickle"):
            assert user_task_entries(task.task_id_str, openml_root=openml_root, tabarena_root=tmp_path / "t") == []

    def test_collect_groups_entries_per_dataset(self, tmp_path):
        root = _openml_root(tmp_path)
        by_dataset = collect_cache_entries(_collection(), openml_root=root, tabarena_root=tmp_path / "tabarena")
        assert list(by_dataset) == ["anneal"]
        assert [e.rel for e in by_dataset["anneal"]] == [
            "openml/org/openml/www/tasks/363612",
            "openml/org/openml/www/datasets/46904",
        ]


class TestSeedDatasetCache:
    def test_uploads_missing_files_verifies_and_writes_the_manifest(self, tmp_path, local_storage):
        root = _openml_root(tmp_path)
        entries = collect_cache_entries(_collection(), openml_root=root, tabarena_root=tmp_path / "tabarena")
        manifest, report = seed_dataset_cache(entries, storage=local_storage, cache_uri="gs://b/tabarena/cache/")
        assert manifest == {
            "cache_uri": "gs://b/tabarena/cache",
            "datasets": {"anneal": ["openml/org/openml/www/tasks/363612", "openml/org/openml/www/datasets/46904"]},
        }
        assert (report.datasets, report.files, report.uploaded_files) == (1, 5, 5)
        assert report.unverified == [] and report.not_cached_locally == []
        assert local_storage.read_text("gs://b/tabarena/cache/openml/org/openml/www/tasks/363612/task.xml") == _TASK_XML
        assert "5 file(s) uploaded now" in report.summary()

        # Datasets are immutable: a second setup uploads nothing and verifies the same manifest.
        uploads_before = len(local_storage.uploads)
        manifest_again, report_again = seed_dataset_cache(
            entries, storage=local_storage, cache_uri="gs://b/tabarena/cache"
        )
        assert manifest_again == manifest
        assert report_again.uploaded_files == 0
        assert len(local_storage.uploads) == uploads_before

    def test_read_only_mode_only_verifies_and_leaves_missing_datasets_to_the_workers(self, tmp_path, local_storage):
        root = _openml_root(tmp_path)
        entries = collect_cache_entries(_collection(), openml_root=root, tabarena_root=tmp_path / "tabarena")
        manifest, report = seed_dataset_cache(
            entries, storage=local_storage, cache_uri="gs://curated/cache", upload=False
        )
        assert manifest["datasets"] == {}
        assert report.uploaded_files == 0
        assert report.unverified == ["openml/org/openml/www/tasks/363612", "openml/org/openml/www/datasets/46904"]
        assert "MISSING remotely" in report.summary()

    def test_a_dataset_without_local_entries_is_reported(self, local_storage):
        manifest, report = seed_dataset_cache({"anneal": []}, storage=local_storage, cache_uri="gs://b/c")
        assert manifest["datasets"] == {}
        assert report.not_cached_locally == ["anneal"]

    def test_single_file_entries_are_uploaded_once(self, tmp_path, local_storage):
        path = tmp_path / "slug.pkl"
        path.write_bytes(b"x")
        entries = {"ds": [CacheEntry(rel="openml/tabarena_tasks/slug.pkl", local=path, is_dir=False)]}
        seed_dataset_cache(entries, storage=local_storage, cache_uri="gs://b/c")
        _, report = seed_dataset_cache(entries, storage=local_storage, cache_uri="gs://b/c")
        assert local_storage.exists("gs://b/c/openml/tabarena_tasks/slug.pkl")
        assert report.uploaded_files == 0


class _UpgradableCollection:
    """A collection stand-in for one data-foundry dataset whose materialize writes a portable pickle
    into whatever OpenML root is active (as the real DataFoundryTaskMetadataSource does).
    """

    def __init__(self, task_id_str: str, dataset: str, *, portable: bool = True, preset: str | None = "BeyondArena"):
        import types

        self.preset = preset
        self._ttm = types.SimpleNamespace(
            task_id_str=task_id_str, tabarena_task_name=dataset, data_foundry_uri="x/uuid"
        )
        self.materialized = 0
        self.portable = portable

    def __iter__(self):
        return iter([self._ttm])

    def __len__(self):
        return 1

    def subset_tasks(self, *, task_ids):
        # The real collection filters by ``task_id_str``; a dataset-name filter would not know the slug.
        assert task_ids == [self._ttm.task_id_str]
        return self

    def materialize(self):
        import openml

        self.materialized += 1
        root = Path(openml.config._root_cache_directory) / "tabarena_tasks"
        root.mkdir(parents=True, exist_ok=True)
        payload = {"format": "tabarena-user-task-v1", "dataset": None} if self.portable else {"legacy": True}
        pickle.dump(payload, (root / f"{self._ttm.tabarena_task_name}.pkl").open("wb"))
        return self


class TestLegacyUpgrade:
    @staticmethod
    def _legacy(tmp_path):
        from tabarena.legacy.benchmark.task.user_task import UserTask

        task = UserTask(task_name="mice/uuid-2")
        openml_root = tmp_path / "openml"
        (openml_root / "tabarena_tasks").mkdir(parents=True)
        pickle.dump(
            {"data_pickle_file": "/head/local/datasets/abc/data.pkl.py3"},
            (openml_root / "tabarena_tasks" / f"{task.slug}.pkl").open("wb"),
        )
        return task, openml_root

    def test_replaces_the_legacy_pickle_atomically_and_restores_the_openml_root(self, tmp_path):
        import openml

        task, openml_root = self._legacy(tmp_path)
        collection = _UpgradableCollection(task.task_id_str, task.slug)
        saved_root = openml.config._root_cache_directory
        assert upgrade_legacy_user_task(collection, task.slug, openml_root=openml_root) is True
        assert collection.materialized == 1
        assert openml.config._root_cache_directory == saved_root
        assert is_portable_user_task(openml_root / "tabarena_tasks" / f"{task.slug}.pkl")
        assert not list(openml_root.glob(".upgrade_*"))  # scratch root removed

    def test_no_preset_means_no_upgrade(self, tmp_path):
        task, openml_root = self._legacy(tmp_path)
        collection = _UpgradableCollection(task.task_id_str, task.slug, preset=None)
        assert upgrade_legacy_user_task(collection, task.slug, openml_root=openml_root) is False
        assert collection.materialized == 0
        assert not is_portable_user_task(openml_root / "tabarena_tasks" / f"{task.slug}.pkl")

    def test_a_failed_conversion_keeps_the_legacy_pickle(self, tmp_path):
        task, openml_root = self._legacy(tmp_path)
        collection = _UpgradableCollection(task.task_id_str, task.slug, portable=False)
        with pytest.warns(UserWarning, match="no portable task pickle"):
            assert upgrade_legacy_user_task(collection, task.slug, openml_root=openml_root) is False
        assert not is_portable_user_task(openml_root / "tabarena_tasks" / f"{task.slug}.pkl")

    def test_collect_upgrades_then_seeds_the_dataset(self, tmp_path):
        task, openml_root = self._legacy(tmp_path)
        collection = _UpgradableCollection(task.task_id_str, task.slug)
        by_dataset = collect_cache_entries(collection, openml_root=openml_root, tabarena_root=tmp_path / "t")
        assert [e.rel for e in by_dataset[task.slug]] == [f"openml/tabarena_tasks/{task.slug}.pkl"]
        assert collection.materialized == 1


def _fake_prefetch(models, *, python, cache_root):
    """Populate a scratch cache root like a real prefetch would: an HF repo with symlinked snapshots, a tabpfn ckpt."""
    repo = Path(cache_root) / "huggingface" / "hub" / "models--Prior-Labs--tabpfn_3"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc").write_bytes(b"weights")
    (repo / "snapshots" / "rev1").mkdir(parents=True)
    (repo / "snapshots" / "rev1" / "model.ckpt").symlink_to(repo / "blobs" / "abc")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("rev1")
    (repo / "trees").mkdir()
    (repo / "trees" / "rev1.json").write_text("{}")
    (repo / ".locks").mkdir()
    (repo / ".locks" / "x.lock").write_text("")
    (Path(cache_root) / "xdg" / "tabpfn").mkdir(parents=True)
    (Path(cache_root) / "xdg" / "tabpfn" / "tabpfn-v3.ckpt").write_bytes(b"ckpt")
    (Path(cache_root) / "xdg" / "tabpfn" / ".download.lock").write_text("")


class TestWeights:
    def test_weight_cache_env_points_every_cache_under_the_root(self, tmp_path):
        assert weight_cache_env(tmp_path) == {
            "HF_HOME": str(tmp_path / "huggingface"),
            "XDG_CACHE_HOME": str(tmp_path / "xdg"),
            "TORCH_HOME": str(tmp_path / "torch"),
        }

    def test_collect_weight_entries_takes_snapshots_refs_and_plain_files(self, tmp_path):
        _fake_prefetch(["TabPFN-3"], python="x", cache_root=tmp_path)
        rels = [(e.rel, e.is_dir) for e in collect_weight_entries(tmp_path)]
        assert rels == [
            ("huggingface/hub/models--Prior-Labs--tabpfn_3/snapshots", True),
            ("huggingface/hub/models--Prior-Labs--tabpfn_3/refs", True),
            ("huggingface/hub/models--Prior-Labs--tabpfn_3/trees", True),
            ("xdg/tabpfn/tabpfn-v3.ckpt", False),
        ]

    def test_seed_model_weights_prefetches_once_and_reuses_the_remote_manifest(self, tmp_path, local_storage):
        calls: list = []

        def prefetch(models, *, python, cache_root):
            calls.append(list(models))
            _fake_prefetch(models, python=python, cache_root=cache_root)

        kwargs = {
            "python": "/venv/bin/python",
            "storage": local_storage,
            "cache_uri": "gs://b/tabarena/cache",
            "scratch_dir": tmp_path / "scratch",
            "prefetch": prefetch,
            "has_prefetcher": lambda m: m == "TabPFN-3",
        }
        manifest, report = seed_model_weights(["TabPFN-3", "Linear"], **kwargs)
        assert calls == [["TabPFN-3"]]
        assert manifest == {
            "weights": {
                "TabPFN-3": [
                    "huggingface/hub/models--Prior-Labs--tabpfn_3/snapshots",
                    "huggingface/hub/models--Prior-Labs--tabpfn_3/refs",
                    "huggingface/hub/models--Prior-Labs--tabpfn_3/trees",
                    "xdg/tabpfn/tabpfn-v3.ckpt",
                ],
                "Linear": [],
            },
            "offline_weights": True,
        }
        # Symlinked snapshot files were uploaded as real content; the per-model manifest was written.
        assert (
            local_storage.read_text(
                "gs://b/tabarena/cache/huggingface/hub/models--Prior-Labs--tabpfn_3/snapshots/rev1/model.ckpt"
            )
            == "weights"
        )
        assert local_storage.exists("gs://b/tabarena/cache/weights/TabPFN-3.json")
        assert report.uploaded_files == 4 and not list((tmp_path / "scratch").glob("*"))
        # A second setup takes the remote manifest and never prefetches again.
        manifest_again, report_again = seed_model_weights(["TabPFN-3"], **kwargs)
        assert calls == [["TabPFN-3"]]
        assert manifest_again["weights"]["TabPFN-3"] == manifest["weights"]["TabPFN-3"]
        assert report_again.uploaded_files == 0

    def test_read_only_mode_leaves_unseeded_weights_to_the_workers(self, tmp_path, local_storage):
        manifest, report = seed_model_weights(
            ["TabPFN-3"],
            python="x",
            storage=local_storage,
            cache_uri="gs://curated",
            upload=False,
            scratch_dir=tmp_path,
            prefetch=lambda *a, **k: pytest.fail("must not prefetch"),
            has_prefetcher=lambda m: True,
        )
        assert manifest == {"weights": {}, "offline_weights": False}
        assert report.unverified == ["weights of TabPFN-3"]
        assert isinstance(report, CacheSeedReport)


class TestLocalFirstSeeding:
    def test_seed_model_weights_reseeds_a_model_whose_remote_manifest_is_empty(self, tmp_path, local_storage):
        calls: list = []

        def prefetch(models, *, python, cache_root):
            calls.append(list(models))
            _fake_prefetch(models, python=python, cache_root=cache_root)

        # A manifest without entries records a seeding whose prefetch produced nothing.
        local_storage.write_text("gs://b/tabarena/cache/weights/TabPFN-3.json", '{"model": "TabPFN-3", "entries": []}')
        manifest, _ = seed_model_weights(
            ["TabPFN-3"],
            python="x",
            storage=local_storage,
            cache_uri="gs://b/tabarena/cache",
            scratch_dir=tmp_path / "scratch",
            prefetch=prefetch,
            has_prefetcher=lambda m: True,
        )
        assert calls == [["TabPFN-3"]]
        assert manifest["offline_weights"] is True
        rels = manifest["weights"]["TabPFN-3"]
        assert rels[0] == "huggingface/hub/models--Prior-Labs--tabpfn_3/snapshots"
        remote = json.loads(local_storage.read_text("gs://b/tabarena/cache/weights/TabPFN-3.json"))
        assert remote["entries"] == rels

    def test_seed_model_weights_reseeds_when_the_fingerprint_changes_and_keeps_the_old_revision(
        self, tmp_path, local_storage
    ):
        state = {"fingerprint": "a", "revision": "rev1"}
        calls: list = []

        def prefetch(models, *, python, cache_root):
            calls.append(state["revision"])
            snapshot = Path(cache_root) / "huggingface" / "hub" / "models--org--m" / "snapshots" / state["revision"]
            snapshot.mkdir(parents=True)
            (snapshot / "model.safetensors").write_text(state["revision"])

        kwargs = {
            "python": "x",
            "storage": local_storage,
            "cache_uri": "gs://b/tabarena/cache",
            "scratch_dir": tmp_path / "scratch",
            "prefetch": prefetch,
            "has_prefetcher": lambda m: True,
            "fingerprint": lambda m: state["fingerprint"],
        }
        first, _ = seed_model_weights(["M"], **kwargs)
        again, _ = seed_model_weights(["M"], **kwargs)
        assert calls == ["rev1"] and again == first
        # The wrapper pins another revision: the next setup seeds it next to the first one.
        state.update(fingerprint="b", revision="rev2")
        moved, report = seed_model_weights(["M"], **kwargs)
        assert calls == ["rev1", "rev2"]
        assert (
            moved == first == {"weights": {"M": ["huggingface/hub/models--org--m/snapshots"]}, "offline_weights": True}
        )
        assert report.uploaded_files == 1
        snapshots = "gs://b/tabarena/cache/huggingface/hub/models--org--m/snapshots"
        assert local_storage.read_text(f"{snapshots}/rev1/model.safetensors") == "rev1"
        assert local_storage.read_text(f"{snapshots}/rev2/model.safetensors") == "rev2"
        assert json.loads(local_storage.read_text("gs://b/tabarena/cache/weights/M.json"))["fingerprint"] == "b"

    def test_seed_model_weights_reseeds_a_manifest_written_without_a_fingerprint(self, tmp_path, local_storage):
        local_storage.write_text(
            "gs://b/tabarena/cache/weights/TabPFN-3.json",
            '{"model": "TabPFN-3", "entries": ["huggingface/hub/models--Prior-Labs--tabpfn_3/snapshots"]}',
        )
        calls: list = []

        def prefetch(models, *, python, cache_root):
            calls.append(list(models))
            _fake_prefetch(models, python=python, cache_root=cache_root)

        manifest, _ = seed_model_weights(
            ["TabPFN-3"],
            python="x",
            storage=local_storage,
            cache_uri="gs://b/tabarena/cache",
            scratch_dir=tmp_path / "scratch",
            prefetch=prefetch,
            has_prefetcher=lambda m: True,
            fingerprint=lambda m: "f1",
        )
        assert calls == [["TabPFN-3"]] and manifest["offline_weights"] is True
        remote = json.loads(local_storage.read_text("gs://b/tabarena/cache/weights/TabPFN-3.json"))
        assert remote["fingerprint"] == "f1" and remote["entries"] == manifest["weights"]["TabPFN-3"]

    def test_read_only_mode_leaves_weights_seeded_under_another_fingerprint_to_the_workers(
        self, tmp_path, local_storage
    ):
        local_storage.write_text(
            "gs://curated/weights/TabPFN-3.json",
            '{"model": "TabPFN-3", "entries": ["huggingface/hub/x/snapshots"], "fingerprint": "old"}',
        )
        manifest, report = seed_model_weights(
            ["TabPFN-3"],
            python="x",
            storage=local_storage,
            cache_uri="gs://curated",
            upload=False,
            scratch_dir=tmp_path,
            prefetch=lambda *a, **k: pytest.fail("must not prefetch"),
            has_prefetcher=lambda m: True,
            fingerprint=lambda m: "new",
        )
        assert manifest == {"weights": {}, "offline_weights": False}
        assert report.unverified == ["weights of TabPFN-3 (seeded under another fingerprint)"]

    def test_model_weights_fingerprint_follows_the_pin_and_the_prefetcher_folder(self, tmp_path, monkeypatch):
        import importlib.util
        import sys
        from types import SimpleNamespace

        import tabarena.models.utils as model_utils

        folder = tmp_path / "mymodel"
        (folder / "tests").mkdir(parents=True)
        model_file = folder / "model.py"
        model_file.write_text('REVISION = "rev1"\n\n\ndef prefetch():\n    return []\n')
        (folder / "tests" / "test_model.py").write_text("x = 1\n")
        spec = importlib.util.spec_from_file_location("mymodel_model", model_file)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "mymodel_model", module)
        spec.loader.exec_module(module)
        info = SimpleNamespace(prefetch_weights=module.prefetch, pip_extra=("lib==1.0",))

        def lookup(name):
            if name != "M":
                raise ValueError(name)
            return info

        monkeypatch.setattr(model_utils, "get_model_info_from_name", lookup)
        first = model_weights_fingerprint("M")
        assert first is not None and model_weights_fingerprint("M") == first
        assert model_weights_fingerprint("unknown") is None
        (folder / "tests" / "test_model.py").write_text("x = 2\n")
        assert model_weights_fingerprint("M") == first  # the wrapper's own tests do not count
        model_file.write_text(model_file.read_text().replace("rev1", "rev2"))
        moved = model_weights_fingerprint("M")
        assert moved not in (None, first)
        info.pip_extra = ("lib==1.1",)
        assert model_weights_fingerprint("M") not in (None, first, moved)

    def test_mirror_local_weights_links_the_node_cache_into_the_scratch_root(self, tmp_path):
        node = tmp_path / "node"  # this node's caches, laid out as the libraries keep them
        _fake_prefetch(["TabPFN-3"], python="x", cache_root=node)
        repo = node / "huggingface" / "hub" / "models--Prior-Labs--tabpfn_3"
        plan = {"hf_repo_dirs": [str(repo)], "tabpfn_files": [str(node / "xdg" / "tabpfn" / "tabpfn-v3.ckpt")]}
        root = tmp_path / "scratch"
        assert mirror_local_weights(plan, root) == 2
        mirrored = root / "huggingface" / "hub" / "models--Prior-Labs--tabpfn_3"
        assert (mirrored / "snapshots" / "rev1" / "model.ckpt").is_symlink()
        assert (mirrored / "snapshots" / "rev1" / "model.ckpt").read_bytes() == b"weights"
        assert (mirrored / "blobs" / "abc").read_bytes() == b"weights"
        assert (mirrored / "refs" / "main").read_text() == "rev1"
        assert not (mirrored / ".locks").exists()
        assert (root / "xdg" / "tabpfn" / "tabpfn-v3.ckpt").read_bytes() == b"ckpt"
        # The root then seeds exactly like one a prefetch downloaded into.
        assert [e.rel for e in collect_weight_entries(root)] == [
            "huggingface/hub/models--Prior-Labs--tabpfn_3/snapshots",
            "huggingface/hub/models--Prior-Labs--tabpfn_3/refs",
            "huggingface/hub/models--Prior-Labs--tabpfn_3/trees",
            "xdg/tabpfn/tabpfn-v3.ckpt",
        ]
        assert (mirrored / "trees" / "rev1.json").read_text() == "{}"
        assert mirror_local_weights(plan, root) == 2  # files already present are kept

    def test_prefetch_weights_into_mirrors_before_it_downloads(self, tmp_path, monkeypatch):
        node = tmp_path / "node"
        _fake_prefetch(["TabPFN-3"], python="x", cache_root=node)
        plan = {
            "hf_repo_dirs": [str(node / "huggingface" / "hub" / "models--Prior-Labs--tabpfn_3")],
            "tabpfn_files": [],
        }
        root = tmp_path / "scratch"
        seen: dict = {}

        def fake_run(argv, *, env=None, check=False, **kwargs):
            seen["env"] = env
            seen["mirrored"] = (
                root / "huggingface" / "hub" / "models--Prior-Labs--tabpfn_3" / "refs" / "main"
            ).exists()
            return subprocess.CompletedProcess(argv, 0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        prefetch_weights_into(["TabPFN-3"], python="x", cache_root=root, resolve=lambda names, *, python: plan)
        assert seen["mirrored"] is True
        assert seen["env"]["HF_HOME"] == str(root / "huggingface")
        assert seen["env"]["XDG_CACHE_HOME"] == str(root / "xdg")
        assert "HF_HUB_OFFLINE" not in seen["env"]
