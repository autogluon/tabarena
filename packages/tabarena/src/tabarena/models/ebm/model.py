"""AutoGluon's EBMModel with fallback steps that fit on fewer columns and rows after a failure on resources."""

from __future__ import annotations

from typing import ClassVar

from autogluon.core.constants import REGRESSION
from autogluon.tabular.models import EBMModel as _AutoGluonEBMModel

from tabarena.models._fallbacks import CAPS, MAX_COLS, SEQUENTIAL_FOLDS, CapsMixin, ColumnCapMixin, row_cap


class EBMModel(ColumnCapMixin, CapsMixin, _AutoGluonEBMModel):
    """AutoGluon's ``EBMModel``; with ``max_cols`` set, a wider table is fitted on its columns of highest F-score."""

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset, all rows first. Every step fits the folds one after the other (one copy of the data in memory
    #: instead of one per fold) and caps ``interactions`` at 500 pairs. A fitted EBM keeps a tensor per pair and
    #: class: on micro_mass (about 1,300 features, 20 classes) the default of 3 pairs per feature makes about 3,900
    #: pairs, and the main process held 42.8 GB of fold models before it predicted; 500 pairs hold about an eighth.
    #: Step 1 keeps the 5,000 columns of the highest F-score, steps 2 and 3 keep 1,000 and fit on a stratified sample
    #: of at most 250,000 rows and 250M cells, then 100,000 rows and 100M cells. The search for pairwise
    #: interactions grows with the square of the columns: lung_cancer_epithelial_genexp (109 x 22,223) took 56 GB of
    #: host memory, and gse40279_methylation_age, kdd_cup_09_appetency and lung_adenocarcinoma_metastasis ran out
    #: too. On the long side numerai_v5_2_1m and papyrus_bioactivity ran out of memory and maps_router_eta_1m and
    #: sarcoma past the hard time limit.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        {**SEQUENTIAL_FOLDS, CAPS: {"interactions": 500}, MAX_COLS: 5_000},
        {**SEQUENTIAL_FOLDS, CAPS: {"interactions": 500}, MAX_COLS: 1_000, **row_cap(250_000, 250_000_000)},
        {**SEQUENTIAL_FOLDS, CAPS: {"interactions": 500}, MAX_COLS: 1_000, **row_cap(100_000, 100_000_000)},
    )

    def _cap_default(self, name: str):
        """Interpret's default of ``interactions``: 3 pairs per feature on classification, 5 on regression."""
        if name == "interactions":
            return "5x" if self.problem_type == REGRESSION else "3x"
        return super()._cap_default(name)

    def _cap_value(self, name: str, value):
        """``interactions`` as a count of pairs: ``"Nx"`` is N pairs per feature of the fit, as interpret reads it."""
        features = self._features
        if name == "interactions" and isinstance(value, str) and value.endswith("x") and features is not None:
            return round(float(value[:-1]) * len(features))
        return super()._cap_value(name, value)
