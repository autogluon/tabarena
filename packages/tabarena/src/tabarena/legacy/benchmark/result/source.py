"""The raw results of TabArena-v0.1 and BeyondArena as a prediction source.

The class has the three methods of :class:`tabarena.store.PredictionSource`, so
:func:`tabarena.store.repository_of` reads old results and v0.2 records the same way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from tabarena.legacy.benchmark.result.baseline_result import BaselineResult
from tabarena.legacy.benchmark.result.config_result import ConfigResult

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


class LegacySource:
    """Raw results of the old run path: one dict per config and split."""

    def __init__(self, results: Iterable[dict[str, Any] | BaselineResult]):
        """The source of ``results``; a result without simulation artifacts is a baseline."""
        self._results = [BaselineResult.from_dict(result) for result in results]

    def results(self) -> pd.DataFrame:
        """One row per result, as the old processing computes it."""
        return pd.concat([result.compute_df_result() for result in self._results], ignore_index=True)

    def artifacts(self) -> Iterator[dict[str, dict[int, dict[str, Any]]]]:
        """The simulation artifact of every config result."""
        for result in self._results:
            if isinstance(result, ConfigResult):
                yield result.generate_old_sim_artifact()

    def hyperparameters(self) -> dict[str, dict[str, Any]]:
        """Per config name: its model type and hyperparameters."""
        return {r.framework: r.hyperparameters for r in self._results if isinstance(r, ConfigResult)}
