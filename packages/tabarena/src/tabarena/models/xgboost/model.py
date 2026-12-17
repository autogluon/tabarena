"""AutoGluon's XGBoostModel with an optional column cap for tables wider than XGBoost's histograms fit in memory.

XGBoost's ``hist`` method keeps gradient histograms of every column per node, about 0.29 GB per 1,000 columns at
depth 6 and 256 bins (measured on 506 rows, XGBoost 3.4.1): gse40279_methylation_age, 506 rows x 473,035 columns,
needs about 136 GB, and AutoGluon's memory check (155 GB estimated) stopped the fit on a 128 GB host.

A fit runs on all columns. The hyperparameter ``max_cols`` caps them: above ``max_cols`` columns the fit keeps the
``max_cols`` columns of the highest univariate F-score against the labels, on the train rows it is given (each bag
fold its own), and the query rows get the same columns. The cap is a reduction, so only the fallback steps set it
(``XGBoostModel.fallbacks``, the attempts after one that failed on memory or time).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from autogluon.core.constants import BINARY, MULTICLASS
from autogluon.tabular.models import XGBoostModel as _AutoGluonXGBoostModel

from tabarena.models._fallbacks import row_cap
from tabarena.utils.wrapper_utils import univariate_top_columns

if TYPE_CHECKING:
    import pandas as pd

#: The hyperparameter that caps the columns; the wrapper reads it and XGBoost never sees it.
MAX_COLS = "max_cols"


class XGBoostModel(_AutoGluonXGBoostModel):
    """AutoGluon's ``XGBoostModel``; with ``max_cols`` set, a wider table is fitted on its columns of highest F-score."""

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``). At 50,000
    #: columns the histograms of gse40279 take about 15 GB (AutoGluon estimates 21 GB; a 50-round fit on the
    #: real table peaked at 38 GB of host memory with the read buffers) and the 10,000 rounds of a fit without
    #: early stopping take about 2 h on 16 cores (0.75 to 1.5 s per round). 25,000 columns halve both.
    #: Steps 3 and 4 keep that cap and fit on a stratified sample of at most 250,000 rows and 500M cells, then
    #: 100,000 rows and 200M cells: numerai_v5_2_1m (1M rows x 2,377 columns) ran out of host memory at all of the
    #: column steps, and so did ieee_fraud_detection and meituan_food_delivery_time with the deepest configs.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {MAX_COLS: 50_000},
        {MAX_COLS: 25_000},
        {MAX_COLS: 25_000, **row_cap(250_000, 500_000_000)},
        {MAX_COLS: 25_000, **row_cap(100_000, 200_000_000)},
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._keep_cols: list | None = None
        self._max_cols: int | None = None
        self._in_fit = False

    def _fit(self, X, y, **kwargs):
        self._max_cols = self._get_model_params().get(MAX_COLS)
        self._in_fit = True
        try:
            return super()._fit(X, y, **kwargs)
        finally:
            self._in_fit = False

    def _get_model_params(self, convert_search_spaces_to_default: bool = False) -> dict:
        """The params, with the cap for the memory estimates and without it where AutoGluon's fit builds XGBoost."""
        params = super()._get_model_params(convert_search_spaces_to_default=convert_search_spaces_to_default)
        if getattr(self, "_in_fit", False):
            params.pop(MAX_COLS, None)
        return params

    def _preprocess(self, X: pd.DataFrame, is_train: bool = False, y=None, **kwargs) -> pd.DataFrame:
        if is_train:
            self._keep_cols = None
            max_cols = getattr(self, "_max_cols", None)
            if max_cols is not None and X.shape[1] > max_cols and y is not None:
                self._keep_cols = univariate_top_columns(
                    X, y.to_numpy(), max_cols, classification=self.problem_type in (BINARY, MULTICLASS)
                )
        if getattr(self, "_keep_cols", None) is not None:
            X = X[self._keep_cols]
        return super()._preprocess(X, is_train=is_train, y=y, **kwargs)

    @classmethod
    def _estimate_memory_usage_static(cls, *, X: pd.DataFrame, hyperparameters: dict | None = None, **kwargs) -> int:
        """AutoGluon's estimate, on the columns the fit keeps."""
        hyperparameters = dict(hyperparameters or {})
        max_cols = hyperparameters.pop(MAX_COLS, None)
        if max_cols is not None and X.shape[1] > max_cols:
            X = X.iloc[:, :max_cols]
        return super()._estimate_memory_usage_static(X=X, hyperparameters=hyperparameters, **kwargs)
