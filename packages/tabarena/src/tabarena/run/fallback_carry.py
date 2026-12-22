"""The fallback step a method starts at on a dataset where an earlier run of it needed one.

An item that ran out of memory or time at the method as it is passes at a later fallback step
(:attr:`tabarena.method.MethodSettings.fallbacks`). A run of the method again, or of a new version of it, starts each
dataset at the step its earlier run needed there, so it does not spend a full attempt to learn what the store already
says. The step is carried by what it does: a step of an earlier version counts only if the method's steps now hold
the same one. Starting a dataset lower again, because the method is now faster, is a person's call
(``start_steps``), as is every step the method's steps no longer hold.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import pandas as pd


@dataclasses.dataclass(frozen=True)
class CarriedStep:
    """The step a method starts at on one dataset, and the earlier records it follows from."""

    dataset: str
    step: int
    """The fallback step the plan starts the dataset's items at, counted in the method's steps as they are now."""
    from_version: str
    """The version of the method whose records needed the step."""
    from_step: int
    """The step those records ran at, counted in that version's steps."""
    splits: int
    """The splits of the dataset whose governing record ran at ``from_step``."""
    causes: tuple[str, ...]
    """The exit causes of the attempts at lower steps on the dataset, which made the step needed."""

    def to_dict(self) -> dict[str, Any]:
        """The step as plain data, as a batch keeps it."""
        return {**dataclasses.asdict(self), "causes": list(self.causes), "source": "carried"}


class UnmappedFallbackError(ValueError):
    """An earlier run needed a fallback step that the method's steps no longer hold, so a person picks the start."""


def _steps(frozen: Mapping[str, Any]) -> list[dict]:
    return list((frozen.get("settings") or {}).get("fallbacks") or [])


def carried_steps(
    records: pd.DataFrame, method: str, *, decided: Collection[str] = (), folder: Any = None
) -> dict[str, CarriedStep]:
    """Per dataset where an earlier run of ``method`` passed at a fallback step: the step to start it at now.

    Args:
        records: The method's records, as :meth:`tabarena.store.ResultStore.records` gives them: one row per
            attempt with ``dataset``, ``method_version``, ``fallback``, ``governs``, ``status`` and ``exit_cause``.
        method: The registry name.
        decided: Datasets whose start step a person picked: an unmapped step there is no error.
        folder: The folder of the histories; the one of TabArena's registries when ``None``.

    Returns:
        The datasets whose governing records ran at a step after 0, each at the highest step any of its splits
        needed. A dataset that needed no step is left out: it starts at 0.

    Raises:
        UnmappedFallbackError: A step that the earlier version needed is not one of the method's steps now, or the
            earlier version is not in the method's history. The error names every such dataset.
    """
    from tabarena.method.history import frozen, read_history

    if records.empty:
        return {}
    governing = records[records["governs"]]
    now = _steps(frozen(method))
    versions = {v.version: _steps(v.frozen) for v in read_history(method, folder)}
    out, unmapped = {}, []
    for dataset, rows in governing.groupby("dataset"):
        top = int(rows["fallback"].max())
        if top <= 0:
            continue
        at_top = rows[rows["fallback"] == top]
        version = str(at_top["method_version"].iloc[0])
        below = records[(records["dataset"] == dataset) & (records["fallback"] < top) & (records["status"] != "ok")]
        causes = tuple(sorted({str(c) for c in below["exit_cause"].dropna()}))
        was = versions.get(version)
        step = None
        if was is not None and top <= len(was):
            matches = [i + 1 for i, candidate in enumerate(now) if candidate == was[top - 1]]
            step = matches[0] if matches else None
        if step is None:
            if dataset in decided:
                continue
            unmapped.append(f"{dataset} (version {version}, step {top})")
            continue
        out[dataset] = CarriedStep(str(dataset), step, version, top, len(at_top), causes)
    if unmapped:
        raise UnmappedFallbackError(
            f"{method}: an earlier run needed a fallback step that its steps no longer hold on "
            f"{len(unmapped)} datasets: {', '.join(unmapped)}. Pick the start step of each with a person "
            "(start_steps={method: {dataset: step}} with the reason); 0 runs the method as it is first."
        )
    return out
