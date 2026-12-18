"""AutoGluon's XGBoostModel with the fallback steps of TabArena.

XGBoost's ``hist`` method keeps gradient histograms of every column per node, about 0.29 GB per 1,000 columns at
depth 6 and 256 bins (measured on 506 rows, XGBoost 3.4.1): gse40279_methylation_age, 506 rows x 473,035 columns,
needs about 136 GB, and AutoGluon's memory check (155 GB estimated) stopped the fit on a 128 GB host. A fit runs on
all columns; the fallback steps cap them (``max_cols``, :class:`~tabarena.models._fallbacks.ColumnCapMixin`).
"""

from __future__ import annotations

from typing import ClassVar

from autogluon.tabular.models import XGBoostModel as _AutoGluonXGBoostModel

from tabarena.models._fallbacks import CAPS, MAX_COLS, SEQUENTIAL_FOLDS, CapsMixin, ColumnCapMixin, ladder, row_cap


class XGBoostModel(ColumnCapMixin, CapsMixin, _AutoGluonXGBoostModel):
    """AutoGluon's ``XGBoostModel``; with ``max_cols`` set, a wider table is fitted on its columns of highest F-score."""

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset, all rows first. Every step fits the folds one after the other (one copy of the data in
    #: memory) and caps the columns at 50,000, which only gse40279_methylation_age (506 x 473,035) exceeds: its
    #: histograms take about 136 GB on all columns and about 15 GB at 50,000 (a 50-round fit on the real table
    #: peaked at 38 GB with the read buffers). Step 2 caps ``max_depth`` at 7: the histograms XGBoost keeps grow
    #: with the nodes of a level, and on 300,000 x 400 rows with 8 threads a depthwise fit at depth 10 took 1.1 GB
    #: above the data and 3.3 times the time of depth 7, which took none (the failed configs grow to depth 9 and
    #: 10). Steps 3 and 4 fit on a stratified sample of at most 250,000 rows and 500M cells, then 100,000 rows and
    #: 200M cells, for a table too large for the host at any depth (numerai_v5_2_1m, 1M x 2,377).
    fallbacks: ClassVar[tuple[dict, ...]] = ladder(
        {**SEQUENTIAL_FOLDS, MAX_COLS: 50_000},
        {CAPS: {"max_depth": 7}},
        {MAX_COLS: 25_000, **row_cap(250_000, 500_000_000)},
        row_cap(100_000, 200_000_000),
    )
    #: XGBoost's default depth, which a cap compares a config without ``max_depth`` against.
    cap_defaults: ClassVar[dict] = {"max_depth": 6}
