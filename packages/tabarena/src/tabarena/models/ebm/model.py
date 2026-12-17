"""AutoGluon's EBMModel with fallback steps that fit on fewer columns and rows after a failure on resources."""

from __future__ import annotations

from typing import ClassVar

from autogluon.tabular.models import EBMModel as _AutoGluonEBMModel

from tabarena.models._fallbacks import MAX_COLS, ColumnCapMixin, row_cap


class EBMModel(ColumnCapMixin, _AutoGluonEBMModel):
    """AutoGluon's ``EBMModel``; with ``max_cols`` set, a wider table is fitted on its columns of highest F-score."""

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset: the 5,000 columns of the highest F-score and a stratified sample of at most 250,000 rows and
    #: 250M cells, then 1,000 columns, 100,000 rows and 100M cells. The search for pairwise interactions grows with
    #: the square of the columns: lung_cancer_epithelial_genexp (109 x 22,223) took 56 GB of host memory, and
    #: gse40279_methylation_age, kdd_cup_09_appetency and lung_adenocarcinoma_metastasis ran out too. On the long
    #: side numerai_v5_2_1m and papyrus_bioactivity ran out of memory and maps_router_eta_1m and sarcoma past the
    #: hard time limit.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {MAX_COLS: 5_000, **row_cap(250_000, 250_000_000)},
        {MAX_COLS: 1_000, **row_cap(100_000, 100_000_000)},
    )
