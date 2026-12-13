"""The toy systems of the certify tests, known to this process and to every child it starts."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from . import systems

REPO = Path(__file__).resolve().parents[3]


def child_environment(patch: pytest.MonkeyPatch) -> None:
    """Let a child process import the toy systems."""
    patch.setenv("TABARENA_METHOD_MODULES", "tests.tabarena.certify.systems")
    patch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))


@pytest.fixture(autouse=True)
def toy_systems(monkeypatch):
    child_environment(monkeypatch)
    systems.register()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A hub cache with one repository: a branch, a snapshot and a file of weights."""
    root = tmp_path / "hub" / systems.HUB_REPO
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text(systems.COMMIT)
    snapshot = root / "snapshots" / systems.COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(b"toy weights")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    return tmp_path / "hub"
