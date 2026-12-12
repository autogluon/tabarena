"""The weighting element: how training weights reach a method that cannot use them."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from tabarena.pipeline.element import element

if TYPE_CHECKING:
    from data_foundry.task import TrainData

    from tabarena.method import MethodSettings


class Weighting(Protocol):
    """Applied to the fit side of each inner fold, and to the rows of a fit without folds."""

    def __call__(self, fit_rows: TrainData, settings: MethodSettings, *, seed: int) -> TrainData: ...


@element("pass_or_resample", version=1)
@dataclass(frozen=True)
class PassOrResample:
    """Weights pass to a method that uses them; for any other method the rows are redrawn in proportion to them."""

    def __call__(self, fit_rows: TrainData, settings: MethodSettings, *, seed: int) -> TrainData:
        if fit_rows.sample_weight is None or settings.uses_sample_weight:
            return fit_rows
        picked = resample_positions(fit_rows.sample_weight.to_numpy(dtype=float), seed=seed)
        return take_rows(fit_rows, picked, sample_weight=None)


def resample_positions(weights: np.ndarray, *, seed: int) -> np.ndarray:
    """As many positions as there are weights, drawn with replacement in proportion to the weights, sorted."""
    if len(weights) == 0 or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Training weights have to be finite, non-negative and not all zero.")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(len(weights), size=len(weights), replace=True, p=weights / weights.sum()))


def take_rows(data: Any, positions: np.ndarray, **changes: Any) -> Any:
    """A copy of a data object with the rows at ``positions`` (repeats allowed) in every row-aligned field."""
    n = len(data.y)
    taken = {
        f.name: getattr(data, f.name).iloc[positions]
        for f in dataclasses.fields(data)
        if isinstance(getattr(data, f.name), (pd.Series, pd.DataFrame))
        and len(getattr(data, f.name)) == n
        and f.name not in changes
    }
    return dataclasses.replace(data, **taken, **changes)
