"""What a fitted method reports back to the run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    import numpy as np
    from data_foundry.task import Predictions, TestData


@dataclass(frozen=True)
class Validation:
    """What a method reports about the validation it did."""

    oof: tuple[Predictions, ...]
    """Raw output, one layer per repeat; a layer's index names the rows that repeat validated."""
    fold_of: np.ndarray
    """``(repeats, train rows)``: the model that validated each row, numbered over all repeats; -1 where none did."""
    kind: Literal["kfold", "blocked", "forward", "holdout", "model_oof", "own"]
    fit_mask: np.ndarray | None = None
    """``(models, train rows)``: given when a model's fit side is not the rows it did not validate."""
    dropped: np.ndarray | None = None
    """Rows left out of every fit (a rare class under the default rule); ``fold_of`` is -1 for them."""
    pooled: Predictions | None = None
    """The method's own per-row mean of the layers, when it has one."""


@dataclass
class FitReport:
    """What a method knows about its own fit, for the record. Every field is optional; a system may fill none."""

    model_type: str = ""
    ag_key: str | None = None
    hyperparameters: dict = field(default_factory=dict)
    n_children: int = 0
    repeats_done: int = 0
    refit: bool = False
    """Whether one model fitted on all sampled rows predicts test."""
    parallel_folds: bool = False
    refit_uses_folds: bool | None = None
    trained: dict = field(default_factory=dict)
    """What the training of the one model of a fit without folds settled, such as the rounds or epochs it ran."""
    child_seeds: list[int] = field(default_factory=list)
    child_val_errors: list[float] = field(default_factory=list)
    child_fit_rows: list[int] = field(default_factory=list)
    child_fit_s: list[float] = field(default_factory=list)
    child_val_predict_s: list[float] = field(default_factory=list)
    child_test_predict_s: list[float] | None = None
    refit_s: float | None = None
    fit_no_val_s: float | None = None
    """The part of the fit seconds the test prediction depends on."""
    size_rules_fired: list[str] = field(default_factory=list)
    fit_metric_used: str | None = None
    objective_used: str | None = None
    classes_fitted: int | None = None
    n_features_model: int | None = None
    memory_estimate_gb: float | None = None
    """The most memory a model of the fit estimated its own fit to need, before it fitted; ``None`` without one."""
    gpu_memory_estimate_gb: float | None = None
    """The same for the memory of a GPU."""
    children_test: tuple[Predictions, ...] = ()
    """Each child's prediction of the test rows, filled by predict for a bag whose fold models predict test."""
    info: dict | None = None
    """The method's raw per-child info, stored beside the record."""
    method_package: str = ""
    fetched_files: dict[str, str] = field(default_factory=dict)
    api_versions: list[str] = field(default_factory=list)


class Fitted(Protocol):
    """A fitted method.

    A fitted method may also have ``report() -> FitReport``; the record takes its typed fields from it.
    """

    validation: Validation | None
    """``None``: the method did no validation, or reports none."""

    def prepare_predict(self) -> None:
        """Load for inference; not timed."""
        ...

    def predict(self, test: TestData) -> Predictions: ...

    def metadata(self) -> dict:
        """What the method reports about itself: API version, server timings."""
        ...
