from __future__ import annotations

from tabarena._moved import (
    MOVED as _MOVED,
    install as _install_moved_names,
)

_install_moved_names()


def __getattr__(name: str) -> object:
    """A moved package under its old name, such as ``tabarena.benchmark``, imported on first use."""
    if f"{__name__}.{name}" in _MOVED:
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
