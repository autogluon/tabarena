"""Compute reductions that a model's fallback steps set: fewer rows through the sampler, fewer columns in the model.

A model fits on all of its data first. Its fallback steps (``MethodSettings.fallbacks``) are the configs of the
attempts after one that failed on memory or on time, the least reduction first, and they are the same for every
dataset. :func:`row_cap` is a step's ``pipe.sampler`` key: the fit takes a stratified sample of the train rows
(whole sampling units where the task names one), so a long table shrinks. :class:`ColumnCapMixin` gives a model
the ``max_cols`` hyperparameter: a wider table keeps its columns of the highest univariate F-score on the rows the
fit is given (each bag fold its own), and the query rows get the same columns, so a wide table shrinks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from autogluon.core.constants import BINARY, MULTICLASS

from tabarena.utils.wrapper_utils import univariate_top_columns

if TYPE_CHECKING:
    import pandas as pd

MAX_COLS = "max_cols"
"""The hyperparameter that caps the columns; :class:`ColumnCapMixin` reads it and the library never sees it."""


def row_cap(max_rows: int, max_cells: int) -> dict[str, Any]:
    """The config key that fits on at most ``max_rows`` rows and ``max_cells`` cells of the train side.

    The cells count the feature columns of the task as it ships them. The value is the reference of the
    pipeline's ``stratified_subsample`` sampler, written out so that a model module does not import the pipeline.
    """
    params = {"max_rows": max_rows, "max_cells": max_cells, "min_rows": 1, "above_classes": None}
    return {"pipe.sampler": {"id": "stratified_subsample", "version": 1, "params": params}}


class ColumnCapMixin:
    """With ``max_cols`` set, a table wider than that is fitted on its ``max_cols`` columns of the highest F-score.

    Put it first in the bases. It hooks AutoGluon's ``fit`` and ``_preprocess_align_features``, which the models
    do not override, so it works the same under a model's own ``_fit`` and ``_preprocess``. The columns are picked
    on the train rows of the fit (the frame with as many rows as the labels ``fit`` was given), after AutoGluon's
    feature preprocessing, and every later frame the model preprocesses (validation rows, query rows) keeps them.
    The library never gets ``max_cols``, and the memory estimates count the kept columns only, or AutoGluon's
    memory check would stop the fit the cap makes possible.
    """

    def _max_cols(self) -> int | None:
        return (getattr(self, "params", None) or {}).get(MAX_COLS)

    def fit(self, **kwargs):
        self._keep_cols = None
        self._cap_y = kwargs.get("y")
        try:
            return super().fit(**kwargs)
        finally:
            self._cap_y = None

    def _get_model_params(self, convert_search_spaces_to_default: bool = False) -> dict:
        params = super()._get_model_params(convert_search_spaces_to_default=convert_search_spaces_to_default)
        params.pop(MAX_COLS, None)
        return params

    def _preprocess_align_features(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        X = super()._preprocess_align_features(X, **kwargs)
        max_cols, y = self._max_cols(), getattr(self, "_cap_y", None)
        if getattr(self, "_keep_cols", None) is None and max_cols is not None and y is not None:
            if X.shape[1] > max_cols and len(X) == len(y):
                classification = self.problem_type in (BINARY, MULTICLASS)
                self._keep_cols = univariate_top_columns(X, np.asarray(y), max_cols, classification=classification)
        keep = getattr(self, "_keep_cols", None)
        return X if keep is None else X[keep]

    @property
    def _features(self) -> list[str]:
        """The columns the model fits on: the kept ones once the fit picked them (EBM names its features from it)."""
        features, keep = super()._features, getattr(self, "_keep_cols", None)
        if features is None or keep is None:
            return features
        kept = set(keep)
        return [feature for feature in features if feature in kept]

    def _estimate_memory_usage(self, X: pd.DataFrame, **kwargs) -> int:
        """The estimate on the kept columns, or on as many columns as the cap keeps before the fit picked them."""
        max_cols, keep = self._max_cols(), getattr(self, "_keep_cols", None)
        if keep is not None:
            return super()._estimate_memory_usage(X=X[[c for c in keep if c in X.columns]], **kwargs)
        if max_cols is None or X.shape[1] <= max_cols:
            return super()._estimate_memory_usage(X=X, **kwargs)
        self._keep_cols = list(X.columns[:max_cols])  # the features a model names in its estimate (EBM) match X
        try:
            return super()._estimate_memory_usage(X=X[self._keep_cols], **kwargs)
        finally:
            self._keep_cols = None
