"""AutoGluon's ExtraTrees with the fixes of TabArena's RandomForest (:mod:`tabarena.models.random_forest.model`)."""

from __future__ import annotations

from autogluon.tabular.models import XTModel as _AutoGluonXTModel

from tabarena.models.random_forest.model import ForestFixes


class XTModel(ForestFixes, _AutoGluonXTModel):
    """AutoGluon's ``XTModel`` with the fit and the out-of-bag predictions of :class:`ForestFixes`."""
