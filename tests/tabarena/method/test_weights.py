"""Declared Hub weights: one commit per branch name, fetched once, and read with the Hub offline."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tabarena.method import HubWeights, MethodSettings, class_settings
from tabarena.method.weights import (
    WeightsUnavailableError,
    fetch_weights,
    folder_environment,
    hub_environment,
    one_commit_per_ref,
    pinned,
)

COMMIT, OTHER = "a" * 40, "b" * 40
WEIGHTS = HubWeights("toy/net", COMMIT, files=("*.ckpt",))


class FakeHub:
    """Stands in for ``snapshot_download``: writes the files of a commit into the cache it is given."""

    def __init__(self, files: dict[str, bytes], commits: tuple[str, ...] = (COMMIT,)):
        self.files, self.commits, self.calls = files, commits, []

    def __call__(self, repo_id, *, repo_type, revision, allow_patterns, cache_dir):
        self.calls.append((repo_id, revision, allow_patterns))
        if revision not in self.commits:
            raise OSError(f"{repo_id} has no revision {revision}")
        snapshot = Path(cache_dir) / f"{repo_type}s--{repo_id.replace('/', '--')}" / "snapshots" / revision
        snapshot.mkdir(parents=True, exist_ok=True)
        for name, content in self.files.items():
            (snapshot / name).write_bytes(content)
        return str(snapshot)


@pytest.fixture
def hub(monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    fake = FakeHub({"net-v1.ckpt": b"weights", "README.md": b"card"})
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return fake


def test_a_declaration_names_a_commit_and_one_commit_per_branch_name():
    with pytest.raises(ValueError, match="no full commit hash"):
        HubWeights("toy/net", "main")
    assert WEIGHTS.folder == "models--toy--net"
    assert one_commit_per_ref([WEIGHTS, WEIGHTS]) == (WEIGHTS,)
    with pytest.raises(ValueError, match="resolves a branch name to one commit"):
        one_commit_per_ref([WEIGHTS, HubWeights("toy/net", OTHER)])
    # A method whose code names the commit in every read claims no branch name, so a second commit fits.
    by_commit = HubWeights("toy/net", OTHER, refs=())
    assert one_commit_per_ref([WEIGHTS, by_commit]) == (WEIGHTS, by_commit)


def test_a_model_class_states_its_weights_and_its_settings_hold_them():
    class Declares:
        ag_key, ag_name = "DECLARES", "Declares"
        hub_weights = (WEIGHTS,)

    assert class_settings(Declares).weights == (WEIGHTS,)
    assert MethodSettings().weights == ()


def test_a_fetch_is_complete_once_and_points_the_branch_at_the_commit(tmp_path, hub):
    fetched = fetch_weights([WEIGHTS], tmp_path)
    assert list(fetched) == [f"toy/net@{COMMIT}"]
    assert sorted(fetched[f"toy/net@{COMMIT}"]) == ["README.md", "net-v1.ckpt"]
    assert (tmp_path / "models--toy--net" / "refs" / "main").read_text() == COMMIT
    assert fetch_weights([WEIGHTS], tmp_path) == fetched and len(hub.calls) == 1  # nothing is fetched twice
    assert WEIGHTS.fetched(tmp_path) is not None
    assert HubWeights("toy/net", COMMIT, files=("*.bin",)).fetched(tmp_path) is None  # other files, another fetch
    assert HubWeights("toy/net", OTHER).fetched(tmp_path) is None


def test_two_methods_that_declare_one_commit_with_other_files_are_both_fetched(tmp_path, hub):
    """The sizes of one model: each names its own file of the same commit, and one mirror serves them all."""
    small = HubWeights("toy/net", COMMIT, files=("*.ckpt",))
    card = HubWeights("toy/net", COMMIT, files=("README.md",))
    fetch_weights([small], tmp_path)
    fetch_weights([card], tmp_path)
    assert small.fetched(tmp_path) is not None and card.fetched(tmp_path) is not None
    assert len(hub.calls) == 2
    with pinned([small], tmp_path), pinned([card], tmp_path):
        pass
    assert HubWeights("toy/net", COMMIT).fetched(tmp_path) is None  # every file of the commit is another fetch
    whole = HubWeights("toy/net", COMMIT)
    fetch_weights([whole], tmp_path)
    fetch_weights([small], tmp_path)  # fetched already: nothing is asked of the Hub and nothing is undone
    assert len(hub.calls) == 3 and all(w.fetched(tmp_path) is not None for w in (small, card, whole))


def test_a_commit_the_hub_lacks_or_that_lacks_a_declared_file_is_reported(tmp_path, hub):
    with pytest.raises(WeightsUnavailableError, match="history was rewritten"):
        fetch_weights([HubWeights("toy/net", OTHER)], tmp_path)
    with pytest.raises(WeightsUnavailableError, match="no file that matches"):
        fetch_weights([HubWeights("toy/net", COMMIT, files=("*.safetensors",))], tmp_path)


def test_the_pinned_block_reads_one_cache_offline_and_sets_everything_back(tmp_path, hub, monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants

    monkeypatch.setenv("HF_HUB_CACHE", "/somewhere/else")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    before = (constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE)
    with pinned([], tmp_path):  # a method without declared weights reads the Hub as its library does
        assert os.environ["HF_HUB_CACHE"] == "/somewhere/else"
    with pytest.raises(WeightsUnavailableError, match="prepare"), pinned([WEIGHTS], tmp_path):
        pass
    fetch_weights([WEIGHTS], tmp_path)
    with pinned([WEIGHTS], tmp_path):
        assert {name: os.environ[name] for name in hub_environment(tmp_path)} == hub_environment(tmp_path)
        assert (str(tmp_path), True) == (constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE)
        # The library is asked for the file by name, as a model library does: it finds the declared commit.
        path = huggingface_hub.hf_hub_download("toy/net", "net-v1.ckpt")
        assert Path(path) == WEIGHTS.snapshot(tmp_path) / "net-v1.ckpt"
        with pytest.raises(Exception, match="(?i)offline|outgoing|cannot find|locate"):
            huggingface_hub.hf_hub_download("toy/net", "not-fetched.ckpt")
    assert os.environ["HF_HUB_CACHE"] == "/somewhere/else" and "HF_HUB_OFFLINE" not in os.environ
    assert before == (constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE)


def test_a_library_with_a_folder_of_its_own_finds_the_declared_files_by_name(tmp_path, hub, monkeypatch):
    """``folder_env``: the mirror holds the declared files in one folder, and the variable names it in an item."""
    own = HubWeights("toy/net", COMMIT, files=("*.ckpt",), refs=(), folder_env="TOY_CKPT_DIR")
    monkeypatch.setenv("TOY_CKPT_DIR", "/the/machine's/folder")
    fetch_weights([own], tmp_path)
    placed = own.placed(tmp_path)

    assert sorted(path.name for path in placed.iterdir()) == ["net-v1.ckpt"]  # the declared files, nothing else
    assert (placed / "net-v1.ckpt").read_bytes() == b"weights"
    # a file of its own name, so a library that resolves the path still sees the suffix
    assert not (placed / "net-v1.ckpt").is_symlink()
    assert (placed / "net-v1.ckpt").resolve().name == "net-v1.ckpt"
    assert os.path.samefile(placed / "net-v1.ckpt", own.snapshot(tmp_path) / "net-v1.ckpt")  # no second copy
    (placed / "net-v1.ckpt").unlink()
    (placed / "net-v1.ckpt").symlink_to(os.path.relpath(own.snapshot(tmp_path) / "net-v1.ckpt", placed))
    fetch_weights([own], tmp_path)  # the link an older mirror placed is replaced
    assert not (placed / "net-v1.ckpt").is_symlink()
    assert fetch_weights([own], tmp_path) and len(hub.calls) == 1
    with pinned([own], tmp_path):
        assert os.environ["TOY_CKPT_DIR"] == str(placed)
    assert os.environ["TOY_CKPT_DIR"] == "/the/machine's/folder"


def test_a_folder_variable_names_one_folder_and_the_mirror_has_to_hold_it(tmp_path, hub):
    own = HubWeights("toy/net", COMMIT, files=("*.ckpt",), refs=(), folder_env="TOY_CKPT_DIR")
    other = HubWeights("toy/other", COMMIT, refs=(), folder_env="TOY_CKPT_DIR")
    fetch_weights([own, other], tmp_path)

    assert folder_environment([WEIGHTS], tmp_path) == {}
    assert folder_environment([own], tmp_path) == {"TOY_CKPT_DIR": str(own.placed(tmp_path))}
    with pytest.raises(ValueError, match="names one folder"):
        folder_environment([own, other], tmp_path)
    # A fetch made for a declaration without the folder leaves none; the item says what makes it.
    fetch_weights([WEIGHTS], tmp_path / "plain")
    with pytest.raises(WeightsUnavailableError, match="prepare"):
        folder_environment([own], tmp_path / "plain")
