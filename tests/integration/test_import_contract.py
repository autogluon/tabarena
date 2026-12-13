"""The v0.2 run path and the legacy code do not import each other.

Both sides are named once, in ``[tool.importlinter]`` of the root ``pyproject.toml``. ``lint-imports`` reads the import
statements of both sides, also those inside functions. The tests here run that check and add what import statements do
not show: which modules are loaded once the v0.2 packages are imported, and what reading a search space from the model
registry loads.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_CONFIG = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["importlinter"]
_CONTRACTS = {contract["id"]: contract for contract in _CONFIG["contracts"]}
V0PT2: list[str] = _CONTRACTS["v0pt2-imports-no-legacy"]["source_modules"]
LEGACY: list[str] = _CONTRACTS["v0pt2-imports-no-legacy"]["forbidden_modules"]
BRIDGES: list[str] = _CONTRACTS["v0pt2-imports-no-legacy"]["ignore_imports"]

SHARED = {
    "_moved",
    "baselines",
    "caching",
    "contexts",
    "evaluation",
    "export",
    "loaders",
    "metrics",
    "models",
    "plot",
    "portfolio",
    "predictions",
    "repository",
    "simulation",
    "systems",
    "tools",
    "utils",
    "website",
}
"""Modules of ``tabarena`` that both sides may import. ``contexts`` is shared as a package: its v0.2 context is on the
v0.2 side, the two legacy contexts and their base class are on the legacy side."""

LEGACY_RUN = [
    "tabarena.legacy.benchmark.experiment",
    "tabarena.legacy.benchmark.exec_models",
    "tabarena.legacy.benchmark.preprocessing",
    "tabarena.legacy.end_to_end",
    "tabarena.contexts.abstract_arena_context",
    "tabarena.contexts.tabarena",
    "tabarena.contexts.beyondarena",
    "tabflow.legacy",
]
"""The legacy code that runs a benchmark. The model registry loads none of it, while its ``MethodMetadata`` still loads
the legacy result and task-metadata modules."""

_LOADED = """
import importlib, json, pkgutil, sys

packages, legacy, skip = json.loads(sys.argv[1])
roots = {name.split(".")[0] for name in packages}


def under(module, names):
    return any(module == name or module.startswith(name + ".") for name in names)


missing = {}
for package in packages:
    module = importlib.import_module(package)
    for info in pkgutil.walk_packages(getattr(module, "__path__", []), prefix=package + "."):
        if info.name in skip or info.name.endswith(".__main__"):
            continue
        try:
            importlib.import_module(info.name)
        except ModuleNotFoundError as error:
            if (error.name or "").split(".")[0] in roots:
                raise
            missing[info.name] = error.name  # an optional library that this environment does not have
print(json.dumps({"legacy": sorted(m for m in sys.modules if under(m, legacy)), "missing": missing}))
"""

_SEARCH_SPACES = """
import json, sys

legacy = json.loads(sys.argv[1])

from tabarena.method.legacy_registry import entry_from_model_registry
from tabarena.models import get_model_registry


def under(module, names):
    return any(module == name or module.startswith(name + ".") for name in names)


read = []
for name in sorted(get_model_registry()):
    entry = entry_from_model_registry(name)
    if entry is not None:
        entry.configs(0)
        read.append(name)
print(json.dumps({"legacy": sorted(m for m in sys.modules if under(m, legacy)), "read": read}))
"""


def _run(script: str, argument: list) -> dict:
    """The JSON that ``script`` prints on its last line, run in a fresh interpreter from the repo root."""
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-P", "-c", script, json.dumps(argument)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


_LINT = "import sys; from importlinter.cli import lint_imports; sys.exit(lint_imports(sys.argv[1], no_cache=True))"


def _lint(config: Path) -> int:
    """The exit code of ``lint-imports`` for ``config``: 0 when every contract is kept.

    It runs in a process of its own, because import-linter sets up logging for the process it runs in.
    """
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-P", "-c", _LINT, str(config)], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert out.returncode in (0, 1), out.stderr[-3000:]
    return out.returncode


def _ini(*, ignore: bool) -> str:
    """The first contract in import-linter's INI format, with or without its exception for the converter."""
    lines = ["[importlinter]", "root_packages ="]
    lines += [f"    {package}" for package in _CONFIG["root_packages"]]
    lines += ["[importlinter:contract:v0pt2]", "name = v0.2 imports no legacy code", "type = forbidden"]
    lines += ["allow_indirect_imports = true", "source_modules ="]
    lines += [f"    {module}" for module in V0PT2]
    lines += ["forbidden_modules ="]
    lines += [f"    {module}" for module in LEGACY]
    if ignore:
        lines += ["ignore_imports ="] + [f"    {bridge}" for bridge in BRIDGES]
    return "\n".join(lines) + "\n"


def test_both_contracts_name_the_same_two_sides():
    back = _CONTRACTS["legacy-imports-no-v0pt2"]
    assert back["source_modules"] == LEGACY
    assert back["forbidden_modules"] == V0PT2
    assert not set(V0PT2) & set(LEGACY)


def test_every_module_of_tabarena_has_a_side():
    """A new module of ``tabarena`` joins the v0.2 side, the legacy side or the shared modules before it is merged."""
    source = REPO / "packages" / "tabarena" / "src" / "tabarena"
    found = {path.stem for path in source.glob("*.py")} | {path.parent.name for path in source.glob("*/__init__.py")}
    found.discard("__init__")
    sided = {name.split(".")[1] for name in [*V0PT2, *LEGACY] if name.startswith("tabarena.")}
    assert found - sided - SHARED == set(), "add the module to a contract in pyproject.toml or to SHARED in this test"
    assert found >= SHARED, "SHARED names a module that no longer exists"


def test_every_module_of_tabflow_has_a_side():
    """A new module of ``tabflow`` joins the v0.2 side (by name) or goes into ``tabflow.legacy``."""
    source = REPO / "packages" / "tabflow" / "src" / "tabflow"
    found = {path.stem for path in source.glob("*.py")} | {path.parent.name for path in source.glob("*/__init__.py")}
    found -= {"__init__", "__main__"}
    sided = {name.split(".")[1] for name in [*V0PT2, *LEGACY] if name.startswith("tabflow.")}
    assert found - sided == set(), "add the module to both contracts in pyproject.toml"
    assert sided <= found, "a contract names a module of tabflow that no longer exists"


def test_importing_the_legacy_runner_loads_no_v0pt2_module():
    """``tabflow.legacy`` runs without the v0.2 run path, so the ``run`` extra is not needed for a legacy run."""
    pytest.importorskip("tabflow.legacy.setup")
    loaded = _run(_LOADED, [["tabflow.legacy"], V0PT2, []])
    assert loaded["legacy"] == [], f"v0.2 modules were loaded (not imported here: {loaded['missing']})"


def test_import_linter_keeps_both_contracts():
    pytest.importorskip("importlinter")
    for package in _CONFIG["root_packages"]:
        pytest.importorskip(package)
    assert _lint(REPO / "pyproject.toml") == 0


def test_import_linter_reports_a_direct_import_of_legacy_code(tmp_path):
    """Without its exception the converter's import of the legacy result classes breaks the contract."""
    pytest.importorskip("importlinter")
    for package in _CONFIG["root_packages"]:
        pytest.importorskip(package)
    kept = tmp_path / "kept.ini"
    kept.write_text(_ini(ignore=True))
    broken = tmp_path / "broken.ini"
    broken.write_text(_ini(ignore=False))
    assert _lint(kept) == 0
    assert _lint(broken) != 0


def test_importing_the_v0pt2_run_path_loads_no_legacy_module():
    """Every module of the v0.2 run path is imported; the converter of legacy results is the one exception."""
    pytest.importorskip("tabflow")
    bridges = [bridge.split("->")[0].strip() for bridge in BRIDGES]
    loaded = _run(_LOADED, [V0PT2, LEGACY, bridges])
    assert loaded["legacy"] == [], f"legacy modules were loaded (not imported here: {loaded['missing']})"


def test_reading_a_search_space_loads_no_legacy_run_module():
    """The registry gives a model's class and config list without loading the experiment runner or a legacy context."""
    loaded = _run(_SEARCH_SPACES, LEGACY_RUN)
    assert len(loaded["read"]) >= 50
    assert loaded["legacy"] == []
