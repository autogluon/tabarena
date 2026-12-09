"""The import paths that the packages of :mod:`tabarena.legacy` had before they moved there.

``import tabarena.benchmark.task`` gives the module ``tabarena.legacy.benchmark.task`` itself, not a second copy of
it. A class therefore has one identity under both names, and a stored pickle that names a class by its old module
loads. The first import of an old name warns once per package.

The finder that answers for the old names is installed by the first statements of ``import tabarena``. One case
reaches the files before that: a thread that imports an old name while another thread is inside the first
``import tabarena`` of the process, because the import system does not wait for a parent package that is still
being imported. For that case each moved package has an ``__init__.py`` under its old name that calls
:func:`stand_in`. No other import reads these files, because the finder answers first.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import threading
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from importlib.machinery import ModuleSpec
    from types import CodeType, ModuleType

MOVED = {
    "tabarena.benchmark": "tabarena.legacy.benchmark",
    "tabarena.end_to_end": "tabarena.legacy.end_to_end",
    "tabarena.nips2025_utils": "tabarena.legacy.nips2025_utils",
}
"""Per old name of a package, the name it has now."""
_INSTALL = threading.Lock()


def moved_to(name: str) -> str | None:
    """The name a module has now, for the old name of a moved package or of a module inside one; else ``None``."""
    for old, new in MOVED.items():
        if name == old or name.startswith(old + "."):
            return new + name[len(old) :]
    return None


def _is_package(name: str) -> bool | None:
    """Whether a module of an imported top-level package is a package, read from its files; ``None`` without one."""
    top, _, inside = name.partition(".")
    for root in getattr(sys.modules.get(top), "__path__", ()):
        at = Path(root, *inside.split("."))
        if at.is_dir():
            return True
        if at.with_suffix(".py").is_file():
            return False
    return None


class MovedFinder(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    """Finds a module under the old name of a moved package and hands out the module under its name of today."""

    def __init__(self) -> None:
        self._specs: dict[str, ModuleSpec | None] = {}

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        """The spec of an old name whose module exists under its name of today; ``None`` for every other name.

        Whether the module exists is read from the files. The import system calls a finder inside its global
        lock, where an import that waits for the import of another thread would never return.
        """
        now = moved_to(fullname)
        is_package = None if now is None else _is_package(now)
        return None if is_package is None else importlib.util.spec_from_loader(fullname, self, is_package=is_package)

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        """The module under its name of today, imported when it is not yet."""
        if spec.name in MOVED:
            _warn(spec.name)
        module = importlib.import_module(moved_to(spec.name))
        self._specs[spec.name] = module.__spec__  # the import system is about to write the spec of the old name
        return module

    def exec_module(self, module: ModuleType) -> None:
        """Nothing runs again: the module is loaded. It gets the spec of its own name back."""
        old = module.__spec__.name
        if old in self._specs:
            module.__spec__ = self._specs.pop(old)

    def get_code(self, fullname: str) -> CodeType | None:
        """The code of the module under its name of today, which ``python -m`` runs for an old name."""
        real = importlib.util.find_spec(moved_to(fullname))
        return real.loader.get_code(real.name)

    def get_source(self, fullname: str) -> str | None:
        """The source of the module under its name of today."""
        real = importlib.util.find_spec(moved_to(fullname))
        return real.loader.get_source(real.name)


def _warn(old: str) -> None:
    """Say once per import of the old name of a moved package where the package is now."""
    warnings.warn(f"{old} is {MOVED[old]} now; the old name stays importable.", DeprecationWarning, stacklevel=3)


def install() -> None:
    """Put the finder before the path finder, once: a module must not load a second time under its old name."""
    with _INSTALL:
        if not any(isinstance(finder, MovedFinder) for finder in sys.meta_path):
            sys.meta_path.insert(0, MovedFinder())


def stand_in(old: str) -> None:
    """Put a moved package into ``sys.modules`` under its old name, from the file that still has that name.

    The import system hands out what ``sys.modules`` holds under a name once the file of that name has run, so
    the import that reached the file gets the package of today. The finder is installed first: a module inside
    the package then comes from it, and not a second time from the files.

    Args:
        old: The old name of a moved package, a key of :data:`MOVED`.
    """
    install()
    _warn(old)
    sys.modules[old] = importlib.import_module(MOVED[old])
