"""The scopes of TabArena-v0.2: the parts of its datasets an entrant can differ from its parent on.

A scope is a rule over tasks, so a new dataset falls into the scopes it belongs to without an edit here. An
entrant that changes the handling of text columns states ``scope="text"`` and runs on the tasks with one; on every
other task its results are its parent's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tabarena.contexts.tabarena_v0pt2.ledger.model import Scope

if TYPE_CHECKING:
    from collections.abc import Callable

    from data_foundry.task import TaskSpec


def _with_kind(kind: str) -> Callable[[TaskSpec], bool]:
    def has(spec: TaskSpec) -> bool:
        return any(found == kind for _, found in spec.info.feature_kinds or ())

    return has


def _temporal(spec: TaskSpec) -> bool:
    return spec.info.column_roles.time is not None


def _grouped(spec: TaskSpec) -> bool:
    return bool(spec.info.column_roles.group)


def _classification(spec: TaskSpec) -> bool:
    return spec.info.problem_type != "regression"


def _regression(spec: TaskSpec) -> bool:
    return spec.info.problem_type == "regression"


SCOPES = (
    Scope("text", "tasks with a text column", _with_kind("text")),
    Scope("smiles", "tasks with a SMILES column", _with_kind("smiles")),
    Scope("datetime", "tasks with a date or time column", _with_kind("datetime")),
    Scope("temporal", "tasks whose rows a time orders", _temporal),
    Scope("grouped", "tasks whose rows come in groups", _grouped),
    Scope("classification", "binary and multiclass tasks", _classification),
    Scope("regression", "regression tasks", _regression),
)
"""The scopes an entrant of the ledger can state."""
