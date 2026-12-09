"""Where the TabPFN wrappers read their checkpoints, and the Hub commits a TabArena-v0.2 run reads them from.

tabpfn keeps checkpoints in a folder of its own, outside the Hub cache, and downloads a missing one from the
branch ``main`` of its Hub repository. It reads ``TABPFN_MODEL_CACHE_DIR`` once, when ``tabpfn.settings`` is
imported. The wrappers pass the checkpoint to tabpfn as a full path and read the variable when they build that
path (:func:`checkpoint_dir`), so a folder set after the import is used too. A TabArena-v0.2 item sets the variable
to the folder of its run mirror that holds the declared files (``tabarena.method.weights``).
"""

from __future__ import annotations

import os
from pathlib import Path

CACHE_DIR_ENV = "TABPFN_MODEL_CACHE_DIR"

#: The head of ``main`` of each repository on 2026-12-07. tabpfn names no commit, so these are the pins.
HF_COMMITS: dict[str, str] = {
    "Prior-Labs/tabpfn_2_5": "6c45f3a6d0d07c6c5f62572e04a0c2929de91b8b",
    "Prior-Labs/tabpfn_2_6": "24148873a9a5992b429833d07363690dcffd02a8",
    "Prior-Labs/tabpfn_3": "24a16a89d245878b846555110985634aa2e656d7",
    "Prior-Labs/tabpfn_3_5": "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e",
}


def checkpoint_dir() -> Path:
    """The folder the checkpoints are read from: ``TABPFN_MODEL_CACHE_DIR`` as it is now, else tabpfn's own."""
    folder = os.environ.get(CACHE_DIR_ENV)
    if folder:
        return Path(folder)
    from tabpfn.model_loading import resolve_model_path

    _, model_dir, _, _ = resolve_model_path(model_path=None, which="classifier")
    return Path(model_dir[0])


def checkpoint_path(name: str | os.PathLike) -> str:
    """The full path of the checkpoint ``name`` in :func:`checkpoint_dir`; a full path stays as it is."""
    return str(checkpoint_dir() / name)


def declare_weights(repo: str, *files: str) -> tuple[dict, ...]:
    """The declaration of a wrapper that reads ``files`` of ``repo``: plain data for ``hub_weights``."""
    return ({"repo": repo, "commit": HF_COMMITS[repo], "files": files, "refs": (), "folder_env": CACHE_DIR_ENV},)
