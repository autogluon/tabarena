"""The folder layout and labels of the BeyondArena website generator (a maintainer script)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[3] / "scripts" / "run_generate_beyondarena_website_artifacts.py"


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location("beyondarena_generator", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_grid_without_imputed_methods_has_a_folder_of_its_own(generator):
    # The default grid keeps its path, which the Space's API hands out.
    assert generator.pool_root("models").as_posix() == "entrants_models"
    assert generator.pool_root("models", use_imputation=False).as_posix() == "entrants_models/imputation_no"


def test_cell_label_names_the_missing_imputation(generator):
    assert generator.cell_label(("random", "tiny", "all", "all")) == "random · tiny"
    assert (
        generator.cell_label(("random", "tiny", "all", "all"), use_imputation=False) == "random · tiny · no imputation"
    )
    assert generator.cell_label(("all",) * 4, use_imputation=False) == "all · no imputation"
