"""AutoGluon's CatBoostModel with fallback steps that fit on fewer columns and rows after a failure on resources."""

from __future__ import annotations

from typing import ClassVar

from autogluon.tabular.models import CatBoostModel as _AutoGluonCatBoostModel

from tabarena.models._fallbacks import MAX_COLS, SEQUENTIAL_FOLDS, ColumnCapMixin, row_cap


class CatBoostModel(ColumnCapMixin, _AutoGluonCatBoostModel):
    """AutoGluon's ``CatBoostModel``; with ``max_cols`` set, a wider table is fitted on its columns of highest F-score."""

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset, all rows first. Every step fits the folds one after the other (one copy of the data in memory
    #: instead of one per fold). Step 1 keeps the 50,000 columns of the highest F-score, which only
    #: gse40279_methylation_age (506 x 473,035) exceeds: it failed AutoGluon's memory check on the 128 GB host. Steps
    #: 2 and 3 keep 25,000 columns and fit on a stratified sample of at most 500,000 rows and 1B cells, then 250,000
    #: rows and 250M cells.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {**SEQUENTIAL_FOLDS, MAX_COLS: 50_000},
        {**SEQUENTIAL_FOLDS, MAX_COLS: 25_000, **row_cap(500_000, 1_000_000_000)},
        {**SEQUENTIAL_FOLDS, MAX_COLS: 25_000, **row_cap(250_000, 250_000_000)},
    )
