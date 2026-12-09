"""The old import paths of the packages in ``tabarena.legacy``: the same modules under the names they had."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tabarena._moved import MOVED, moved_to

REPO = Path(__file__).resolve().parents[2]

_SCRIPT = """
import importlib.util, json, pickle, sys, warnings
import tabarena
from tabarena._moved import MovedFinder
found = MovedFinder().find_spec("tabarena.benchmark.task")
quiet = found is not None and not any(name.startswith("tabarena.legacy") for name in sys.modules)
import tabarena.legacy.benchmark.result.baseline_result as now
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import tabarena.benchmark.result.baseline_result as before
    from tabarena.benchmark.task import UserTask
    import tabarena.benchmark.task.user_task
    by_attribute = tabarena.end_to_end
    import tabarena.end_to_end
    from tabarena.nips2025_utils import compare
from tabarena.legacy.benchmark.task import UserTask as UserTaskNow
from tabarena.legacy.benchmark.experiment.experiment_constructor import resolve_class
import tabarena.legacy.end_to_end, tabarena.legacy.nips2025_utils.compare
stored = pickle.dumps(now.BaselineResult, protocol=0).replace(b"tabarena.legacy.benchmark", b"tabarena.benchmark")
print(json.dumps({
    "quiet": quiet,
    "warned": [str(w.message) for w in caught if "the old name stays importable" in str(w.message)],
    "same_module": before is now and sys.modules["tabarena.benchmark"] is sys.modules["tabarena.legacy.benchmark"],
    "same_class": UserTask is UserTaskNow and compare is tabarena.legacy.nips2025_utils.compare,
    "by_attribute": by_attribute is tabarena.legacy.end_to_end,
    "names": [now.__name__, now.__spec__.name, UserTask.__module__],
    "copies": sorted(n for n, m in sys.modules.items() if moved_to(n) and m.__name__ == n),
    "missing": importlib.util.find_spec("tabarena.benchmark.no_such_module") is None,
    "old_pickle": pickle.loads(stored) is now.BaselineResult,
    "old_type": resolve_class("tabarena.benchmark.result.baseline_result.BaselineResult") is now.BaselineResult,
}))
""".replace("moved_to(n)", 'n.startswith(("tabarena.benchmark", "tabarena.end_to_end", "tabarena.nips2025_utils"))')


_RACE = """
import importlib, importlib.abc, importlib.machinery, json, sys, threading, time
OLD = sys.argv[1]

class SlowLoader(importlib.abc.Loader):
    def __init__(self, real):
        self.real = real
    def create_module(self, spec):
        return self.real.create_module(spec)
    def exec_module(self, module):
        inside.set()
        time.sleep(1.0)  # the first import of tabarena stays here, before its finder is installed
        self.real.exec_module(module)

class SlowFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "tabarena._moved":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        spec.loader = SlowLoader(spec.loader)
        return spec

sys.meta_path.insert(0, SlowFinder())
inside, found = threading.Event(), {}

def first():
    import tabarena

def second():
    inside.wait()
    found["early"] = "tabarena" in sys.modules and "tabarena.legacy" not in sys.modules
    try:
        found["module"] = importlib.import_module(OLD).__name__
    except ImportError as error:
        found["error"] = repr(error)

threads = [threading.Thread(target=first), threading.Thread(target=second)]
[thread.start() for thread in threads]
[thread.join() for thread in threads]
found["copies"] = sorted(n for n, m in sys.modules.items() if moved_to(n) and m.__name__ == n)
print(json.dumps(found))
""".replace("moved_to(n)", 'n.startswith(("tabarena.benchmark", "tabarena.end_to_end", "tabarena.nips2025_utils"))')


def _python(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-P", *args], capture_output=True, text=True, check=True)  # noqa: S603


def test_a_name_inside_a_moved_package_has_its_name_of_today():
    assert set(MOVED) == {"tabarena.benchmark", "tabarena.end_to_end", "tabarena.nips2025_utils"}
    assert moved_to("tabarena.benchmark") == "tabarena.legacy.benchmark"
    assert moved_to("tabarena.end_to_end.end_to_end") == "tabarena.legacy.end_to_end.end_to_end"
    assert moved_to("tabarena.benchmarking") is None, "another name with the same start"
    assert moved_to("tabarena.legacy.benchmark") is None and moved_to("tabarena.store") is None


def test_an_old_import_path_gives_the_module_itself_and_no_second_copy():
    found = json.loads(_python("-c", _SCRIPT).stdout.strip().splitlines()[-1])

    assert found["quiet"], "the finder finds a module by its files and imports nothing"
    assert found["same_module"] and found["same_class"]
    assert found["by_attribute"], "a moved package is an attribute of tabarena under its old name"
    assert found["names"] == [
        "tabarena.legacy.benchmark.result.baseline_result",
        "tabarena.legacy.benchmark.result.baseline_result",
        "tabarena.legacy.benchmark.task.user_task",
    ], "a module keeps the name and the spec of today"
    assert found["copies"] == [], "no module is loaded a second time under its old name"
    assert found["warned"] == [
        f"{old} is {MOVED[old]} now; the old name stays importable."
        for old in ("tabarena.benchmark", "tabarena.end_to_end", "tabarena.nips2025_utils")
    ], "one warning per package"
    assert found["missing"], "a module that does not exist is not found under an old name either"
    assert found["old_pickle"], "a pickle that names a class by its old module loads"
    assert found["old_type"], "a stored experiment that names a class by its old module resolves"


@pytest.mark.parametrize("old", ["tabarena.benchmark.task", "tabarena.end_to_end", "tabarena.nips2025_utils"])
def test_an_old_name_is_found_while_another_thread_is_inside_the_first_import_of_tabarena(old):
    """The import system does not wait for a parent package that is still being imported, so the files answer."""
    found = json.loads(_python("-W", "ignore", "-c", _RACE, old).stdout.strip().splitlines()[-1])

    assert found["early"], "the second thread started inside the first import, before the finder was installed"
    assert found.get("module") == moved_to(old), found
    assert found["copies"] == [], "no module is loaded a second time under its old name"


def test_a_module_runs_under_its_old_name():
    _python("-W", "ignore", "-m", "tabarena.benchmark.task.split_hashes")


def test_no_file_of_the_repository_names_a_moved_package_by_its_old_name():
    """The import contracts name ``tabarena.legacy``, so an import under an old name would pass them unseen."""
    old = re.compile(r"\btabarena\.(?:" + "|".join(name.rpartition(".")[2] for name in MOVED) + r")\b")
    source = REPO / "packages/tabarena/src/tabarena"
    kept = {source / "_moved.py", source / "__init__.py", source / "legacy/__init__.py", Path(__file__).resolve()}
    named = [
        f"{path.relative_to(REPO)}:{number}"
        for folder in ("packages", "tests", "scripts", "examples")
        for path in sorted((REPO / folder).rglob("*.py"))
        if path not in kept
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if old.search(line)
    ]
    assert named == []
