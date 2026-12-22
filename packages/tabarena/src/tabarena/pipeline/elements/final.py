"""The final-model element: which model predicts the test rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from tabarena.pipeline.element import element

if TYPE_CHECKING:
    from tabarena.pipeline.elements.validation import InnerSplits


class FinalModel(Protocol):
    """Decides whether one refit on all sampled rows predicts test, or the fold models do."""

    def refit(self, folds: InnerSplits | None, declared: bool) -> bool:
        """Whether to refit. ``declared`` is the method's own ``refit_folds`` setting."""
        ...


@element("auto_final", version=1)
@dataclass(frozen=True)
class Auto:
    """The fold models predict test, unless the method states a refit or forward windows left the newest rows unfitted."""

    def refit(self, folds: InnerSplits | None, declared: bool) -> bool:
        return folds is not None and (declared or folds.kind == "forward")


@element("fold_models", version=1)
@dataclass(frozen=True)
class FoldModels:
    """The fold models predict test, whatever the method states."""

    def refit(self, folds: InnerSplits | None, declared: bool) -> bool:
        return False


@element("refit", version=1)
@dataclass(frozen=True)
class Refit:
    """One refit on all sampled rows predicts test; the fold models only validate."""

    hyperparameters: dict | None = None
    """Hyperparameters that apply to the refit only."""

    def refit(self, folds: InnerSplits | None, declared: bool) -> bool:
        return folds is not None

    def __hash__(self) -> int:
        return hash(repr(self.hyperparameters))
