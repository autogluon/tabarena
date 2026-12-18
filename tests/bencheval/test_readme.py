"""The README of bencheval: its code runs, and what it states about the package holds."""

from __future__ import annotations

import importlib.util
import inspect
import os
import re
import warnings
from pathlib import Path

import pytest

import bencheval
from bencheval import BenchmarkEvaluator, ImputationPolicy

os.environ.setdefault("MPLBACKEND", "Agg")

PACKAGE_DIR = Path(__file__).resolve().parents[2] / "packages" / "bencheval"
README = PACKAGE_DIR / "README.md"
DEFINITIONS = PACKAGE_DIR / "docs" / "definitions.md"


def _blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> dict:
    """The names the README's Python blocks leave behind, run in order in one namespace."""
    if not README.exists():
        pytest.skip("the README is not next to the tests (an installed package without its repository)")
    blocks = _blocks(README.read_text(), "python")
    assert len(blocks) >= 6
    here = Path.cwd()
    os.chdir(tmp_path_factory.mktemp("readme"))
    namespace: dict = {"__name__": "readme"}
    try:
        for block in blocks:
            if "bencheval.plotting" in block and importlib.util.find_spec("matplotlib") is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(compile(block, str(README), "exec"), namespace)  # noqa: S102
        namespace["__files__"] = sorted(path.name for path in Path.cwd().iterdir())
    finally:
        os.chdir(here)
    return namespace


def test_the_code_of_the_readme_runs(ran):
    assert ran["leaderboard"].index.name == "method"
    assert ran["leaderboard"]["near_best"].between(0, 1).all()
    assert ran["duel"].shape[0] == 8
    assert ran["ranks"].between(1, 8).all()
    if importlib.util.find_spec("matplotlib") is not None:
        assert ran["__files__"] == ["winrate_matrix.png"]


def test_the_numbers_the_readme_prints(ran):
    text = README.read_text()
    leaderboard = BenchmarkEvaluator(seed_column="seed").leaderboard(ran["results"])

    for method, row in leaderboard.iterrows():
        printed = re.search(
            rf"^{re.escape(method)}\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", text, re.M
        )
        assert printed, f"the README has no leaderboard row for {method}"
        elo, rank, winrate, improvability = (float(value) for value in printed.groups())
        assert elo == pytest.approx(row["elo"], abs=0.5)
        assert (rank, winrate, improvability) == pytest.approx(
            (row["rank"], row["winrate"], row["improvability"]), abs=6e-4
        )
    assert "TabICL (default)     0.33" in text
    assert bencheval.imputed_share(ran["filled"])["TabICL (default)"] == pytest.approx(1 / 3)
    assert str(bencheval.mixed_metrics(bencheval.load_example_datasets())) in text
    assert bencheval.splits_needed(rho=0.5, target_reliability=0.9, cap=30) == 9


def test_the_tables_of_the_readme_name_what_exists(ran):
    text = README.read_text()
    leaderboard = BenchmarkEvaluator(seed_column="seed").leaderboard(
        ran["results"],
        include_error=True,
        include_mrr=True,
        include_rescaled_loss=True,
        include_rank_counts=True,
        include_relative_error=True,
        include_skill_score=True,
        include_baseline_advantage=True,
        include_frontier_advantage=True,
        baseline_method="RandomForest (default)",
    )
    output = text[text.index("## The output") : text.index("## Options")]
    documented = set(re.findall(r"`([\w=>+\-]+)`", output))

    undocumented = [
        column for column in leaderboard.columns if column not in documented and not column.startswith("median_")
    ]
    assert not undocumented, f"leaderboard columns the README does not describe: {undocumented}"
    flags = set(re.findall(r"`(include_\w+)=True`", output))
    assert flags <= set(inspect.signature(BenchmarkEvaluator.leaderboard).parameters)

    policy = text[text.index("The policy decides") : text.index("## The output")]
    fields = {name: field.default for name, field in ImputationPolicy.__dataclass_fields__.items()}
    for name, default in fields.items():
        shown = f'"{default}"' if isinstance(default, str) else str(default)
        assert f"| `{name}` | `{shown}` |" in policy

    for name in re.findall(r"`bencheval\.(\w+)`", text):
        assert importlib.util.find_spec(f"bencheval.{name}") is not None, name
    for name in re.findall(r"from bencheval import ([\w, ]+)", text):
        assert set(name.split(", ")) <= set(bencheval.__all__)


def test_the_definitions_page_covers_every_leaderboard_metric():
    if not DEFINITIONS.exists():
        pytest.skip("the definitions page is not next to the tests")
    from bencheval.evaluator import _LEADERBOARD_METRICS

    text = DEFINITIONS.read_text()

    for metric in _LEADERBOARD_METRICS:
        assert f"`{metric.key}`" in text, f"the definitions page has no entry for {metric.key}"
    elo = inspect.signature(BenchmarkEvaluator.compute_elo).parameters
    for name in ("INIT_RATING", "SCALE", "BOOTSTRAP_ROUNDS", "tie_tol", "bootstrap_seed", "solver", "post_calibrate"):
        assert f"| `{name}` | `{elo[name].default!r}` |".replace("'", '"') in text, name
