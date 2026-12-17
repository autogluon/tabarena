"""AutoGluon's CatBoostModel with fallback steps that fit on fewer columns and rows after a failure on resources."""

from __future__ import annotations

from typing import ClassVar

from autogluon.tabular.models import CatBoostModel as _AutoGluonCatBoostModel

from tabarena.models._fallbacks import MAX_COLS, ColumnCapMixin, row_cap


class CatBoostModel(ColumnCapMixin, _AutoGluonCatBoostModel):
    """AutoGluon's ``CatBoostModel``; with ``max_cols`` set, a wider table is fitted on its columns of highest F-score."""

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset: the 50,000 columns of the highest F-score and a stratified sample of at most 500,000 rows and
    #: 1B cells, then 25,000 columns, 250,000 rows and 250M cells. gse40279_methylation_age (506 x 473,035) failed
    #: AutoGluon's memory check on the 128 GB host.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {MAX_COLS: 50_000, **row_cap(500_000, 1_000_000_000)},
        {MAX_COLS: 25_000, **row_cap(250_000, 250_000_000)},
    )
