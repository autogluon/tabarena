"""The Hub weights the registry's models and systems declare (``tabarena.method.weights``).

Every model and system that fetches weights declares the repository and commit a TabArena-v0.2 run reads. The
``network`` test holds each declaration against the Hub: the commit exists and has every declared file.
"""

from __future__ import annotations

import fnmatch

import pytest

from tabarena.method.settings import class_settings, declared_weights
from tabarena.method.weights import HubWeights, one_commit_per_ref
from tabarena.systems._registry import get_system_registry

from .smoke_configs import registry_or_fail

_REGISTRY = registry_or_fail()


def _declared() -> dict[str, tuple[HubWeights, ...]]:
    """The declarations by method: the registry's models, then its systems."""
    models = {name: class_settings(info.model_cls).weights for name, info in _REGISTRY.items()}
    systems = {name: declared_weights(info.system_cls) for name, info in get_system_registry().items()}
    return {**models, **systems}


def _fetching() -> set[str]:
    infos = {**_REGISTRY, **get_system_registry()}
    return {name for name, info in infos.items() if info.prefetch_weights is not None}


def test_a_model_or_system_that_fetches_weights_declares_their_commit():
    declared = _declared()

    assert {name for name in _fetching() if not declared[name]} == set()
    # A method that reads no weights declares none.
    assert {name for name, weights in declared.items() if weights} <= _fetching()


def test_a_library_with_a_checkpoint_folder_of_its_own_is_declared_with_its_variable():
    """TabPFN and iLTM download into a folder of their own; an item names the mirror's folder through it."""
    declared = _declared()
    by_variable = {
        "TABPFN_MODEL_CACHE_DIR": {"RealTabPFN-v2.5", "TabPFN-v2.6", "TabPFN-3", "TabPFN-3.5", "TabPFN-3.5-Fast"},
        "ILTM_CKPT_DIR": {"iLTM"},
    }

    for variable, names in by_variable.items():
        assert {name for name, weights in declared.items() if any(w.folder_env == variable for w in weights)} == names
        for name in names:
            (only,) = declared[name]
            assert only.refs == () and only.files  # no read through the Hub cache; the files are named


def test_the_tabpfn_wrappers_read_the_folder_variable_when_they_build_a_checkpoint_path(tmp_path, monkeypatch):
    """Tabpfn reads its variable once at import; an item sets it later, so the wrappers read it at each load."""
    from tabarena.models._tabpfn_checkpoints import CACHE_DIR_ENV, checkpoint_dir, checkpoint_path

    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / "first"))
    assert checkpoint_dir() == tmp_path / "first"
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / "of_the_item"))
    assert checkpoint_path("net.ckpt") == str(tmp_path / "of_the_item" / "net.ckpt")
    assert checkpoint_path("/a/full/path.ckpt") == "/a/full/path.ckpt"


def test_a_registered_system_states_its_weights_in_the_settings_of_its_method():
    from tabarena.systems._method import system_method

    for name, info in get_system_registry().items():
        assert system_method(info.system_cls, name=name).settings.weights == declared_weights(info.system_cls)


def test_the_declarations_of_the_whole_registry_fit_into_one_run_mirror():
    every = [w for weights in _declared().values() for w in weights]

    assert one_commit_per_ref(every)  # raises when two models point one branch name at two commits


def test_two_versions_of_a_model_read_two_commits_of_one_repository():
    declared = _declared()
    (old,), (new,) = declared["TabDPT-Turbo"], declared["TabDPT-1.3"]

    assert old.repo == new.repo
    assert old.commit != new.commit
    assert old.refs == new.refs == ()


@pytest.mark.network
def test_every_declared_commit_exists_on_the_hub_and_holds_its_files():
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    problems = []
    for w in one_commit_per_ref(w for weights in _declared().values() for w in weights):
        try:
            info = api.model_info(w.repo, revision=w.commit, token=False)
            files = [
                entry.path
                for entry in api.list_repo_tree(w.repo, revision=w.commit, recursive=True, token=False)
                if hasattr(entry, "size")
            ]
        except Exception as error:
            problems.append(f"{w.repo}@{w.commit}: {type(error).__name__}")
            continue
        if info.sha != w.commit:
            # The Hub serves the id of a tag too, but a cache files a download under the commit.
            problems.append(f"{w.repo}@{w.commit} is no commit; the Hub resolves it to {info.sha}")
        problems += [
            f"{w.repo}@{w.commit} has no file {pattern}" for pattern in w.files if not fnmatch.filter(files, pattern)
        ]

    assert not problems, "\n".join(problems)
