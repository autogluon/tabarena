"""The public surface of bencheval: what the package exports, and that every public name is documented."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import bencheval

PACKAGE = Path(bencheval.__file__).parent


def _undocumented(source: str, module: str) -> list[str]:
    """The public names of a module's source that have no docstring, the module itself included."""
    tree = ast.parse(source)
    missing = [] if ast.get_docstring(tree) else [module]

    def walk(node: ast.AST, prefix: str) -> None:
        for child in node.body:
            if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            if child.name.startswith("_"):
                continue
            name = f"{prefix}.{child.name}"
            if not ast.get_docstring(child):
                missing.append(f"{name} (line {child.lineno})")
            if isinstance(child, ast.ClassDef):
                walk(child, name)

    walk(tree, module)
    return missing


def test_every_public_name_has_a_docstring():
    missing = []
    for path in sorted(PACKAGE.glob("*.py")):
        missing += _undocumented(path.read_text(), f"bencheval.{path.stem}")

    assert not missing, "public names without a docstring:\n  " + "\n  ".join(missing)


def test_the_docstring_check_finds_what_is_missing():
    source = '"""A module."""\n\nclass A:\n    """A class."""\n\n    def b(self):\n        pass\n\n    def _c(self):\n        pass\n'

    assert _undocumented(source, "m") == ["m.A.b (line 6)"]
    assert _undocumented("def f():\n    pass\n", "m") == ["m", "m.f (line 1)"]


def test_every_exported_name_is_the_object_of_its_module():
    assert sorted(bencheval.__all__) == sorted(bencheval._EXPORTS)
    for name, module in bencheval._EXPORTS.items():
        assert getattr(bencheval, name) is getattr(importlib.import_module(f"bencheval.{module}"), name)
    assert set(bencheval.__all__) <= set(dir(bencheval))


def test_a_name_the_package_does_not_have():
    with pytest.raises(AttributeError, match="no attribute 'get_arena_leaderboard'"):
        _ = bencheval.get_arena_leaderboard


def test_importing_the_package_loads_no_solver_and_no_plotting_package():
    code = (
        "import sys, bencheval\n"
        "loaded = [m for m in ('scipy', 'sklearn', 'matplotlib', 'plotly', 'autorank') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
        "from bencheval import BenchmarkEvaluator\n"
        "loaded = [m for m in ('matplotlib', 'plotly', 'autorank') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603

    assert done.returncode == 0, done.stderr
