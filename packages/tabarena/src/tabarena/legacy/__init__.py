"""The run path of TabArena-v0.1 and BeyondArena.

``benchmark`` (tasks, preprocessing, the experiment runner, the execution wrappers and the result classes),
``end_to_end`` and ``nips2025_utils`` are the code that only the two legacy arenas need. TabArena-v0.2 runs on
:mod:`tabarena.run`, :mod:`tabarena.pipeline`, :mod:`tabarena.method` and :mod:`tabarena.store`, and the two sides do
not import each other (``[tool.importlinter]`` in the root ``pyproject.toml``).

The three packages are importable under the names they had as packages of ``tabarena`` itself:
``tabarena.benchmark`` is ``tabarena.legacy.benchmark``, the same module (:mod:`tabarena._moved`).
"""

from __future__ import annotations
