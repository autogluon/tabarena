"""A bag of RealMLP below 2,000 train rows fits its folds one after the other."""

from __future__ import annotations

import pytest

pytest.importorskip("pytabkit")


def test_realmlp_fits_the_folds_of_a_small_bag_one_after_the_other():
    from tabarena.method.settings import class_settings
    from tabarena.models.realmlp.model import RealMLPModel

    settings = class_settings(RealMLPModel)
    assert settings.parallel_folds
    assert settings.parallel_folds_min_rows == 2_000
