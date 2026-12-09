"""tabflow: runs the work items of a TabArena plan, one process per item, on any backend.

tabflow knows nothing about what a run computes. It calls seven functions of ``tabarena.run`` (``plan``, the
batch's ``save`` and ``load``, ``prepare``, ``stage``, ``item_status``, ``run_item`` and ``record_failure``)
and adds what a cluster needs around them: a queue, deadlines enforced from outside the item's process, the
run store, progress and the triage worklist.

The names below load on first use, so importing one submodule of ``tabflow`` loads only what that submodule
imports.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tabflow.backends import Launch, submit
    from tabflow.launcher import NodeNotCleanError, fork_in_own_session, launch, start_in_own_session, watch
    from tabflow.progress import Progress, progress
    from tabflow.storage import FolderStorage, ObjectStorage, Storage, open_storage
    from tabflow.store import ItemState, RunStore
    from tabflow.triage import failures, rerun_batch, triage, untriaged
    from tabflow.worker import EnvironmentMismatchError, Queue, check_environment, work

_EXPORTS = {
    "EnvironmentMismatchError": "tabflow.worker",
    "FolderStorage": "tabflow.storage",
    "ItemState": "tabflow.store",
    "Launch": "tabflow.backends",
    "NodeNotCleanError": "tabflow.launcher",
    "ObjectStorage": "tabflow.storage",
    "Progress": "tabflow.progress",
    "Queue": "tabflow.worker",
    "RunStore": "tabflow.store",
    "Storage": "tabflow.storage",
    "check_environment": "tabflow.worker",
    "failures": "tabflow.triage",
    "fork_in_own_session": "tabflow.launcher",
    "launch": "tabflow.launcher",
    "open_storage": "tabflow.storage",
    "progress": "tabflow.progress",
    "rerun_batch": "tabflow.triage",
    "start_in_own_session": "tabflow.launcher",
    "submit": "tabflow.backends",
    "triage": "tabflow.triage",
    "untriaged": "tabflow.triage",
    "watch": "tabflow.launcher",
    "work": "tabflow.worker",
}
"""The module each public name is defined in."""

__all__ = [
    "EnvironmentMismatchError",
    "FolderStorage",
    "ItemState",
    "Launch",
    "NodeNotCleanError",
    "ObjectStorage",
    "Progress",
    "Queue",
    "RunStore",
    "Storage",
    "check_environment",
    "failures",
    "fork_in_own_session",
    "launch",
    "open_storage",
    "progress",
    "rerun_batch",
    "start_in_own_session",
    "submit",
    "triage",
    "untriaged",
    "watch",
    "work",
]


def __getattr__(name: str) -> object:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'tabflow' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
