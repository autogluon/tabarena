"""``python -m tabarena.certify``: see :mod:`tabarena.certify.cli`."""

from __future__ import annotations

import sys

from tabarena.certify.cli import main, restart_without_thread_limits

if __name__ == "__main__":
    restart_without_thread_limits()
    sys.exit(main())
