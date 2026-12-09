"""Importing ``tabflow`` loads its names on first use."""

from __future__ import annotations

import subprocess
import sys

import tabflow


def test_every_public_name_resolves():
    for name in tabflow.__all__:
        assert getattr(tabflow, name) is not None


def test_importing_the_package_loads_no_run_path():
    script = "import sys, tabflow; print(any(m.startswith(('tabarena.run', 'tabflow.')) for m in sys.modules))"
    out = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "False"
