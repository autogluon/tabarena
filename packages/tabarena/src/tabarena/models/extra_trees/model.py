"""AutoGluon's ExtraTrees with the fixes of TabArena's RandomForest (:mod:`tabarena.models.random_forest.model`)."""

from __future__ import annotations

from typing import ClassVar

from autogluon.tabular.models import XTModel as _AutoGluonXTModel

from tabarena.models._fallbacks import CAPS, SEQUENTIAL_FOLDS, row_cap
from tabarena.models.random_forest.model import ForestFixes


class XTModel(ForestFixes, _AutoGluonXTModel):
    """AutoGluon's ``XTModel`` with the fit and the out-of-bag predictions of :class:`ForestFixes`."""

    #: The steps of :class:`ForestFixes` with ``max_features`` capped at 0.25 instead of 0.5: the configs of
    #: ExtraTrees that ran out of time look at 0.5 to 0.75 of the features, and a random split costs about the same
    #: per feature, so the cap halves the smallest of them.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        SEQUENTIAL_FOLDS,
        {**SEQUENTIAL_FOLDS, CAPS: {"max_features": 0.25}},
        {**SEQUENTIAL_FOLDS, CAPS: {"max_features": 0.25}, **row_cap(500_000, 1_000_000_000)},
        {**SEQUENTIAL_FOLDS, CAPS: {"max_features": 0.25}, **row_cap(250_000, 250_000_000)},
    )
