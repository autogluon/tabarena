"""The values of ``tabflow`` the config of TabArena-v0.2 states."""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2 import TabArenaV0pt2Alpha
from tabflow.launcher import HIGH_MEMORY, MEMORY_HEADROOM
from tabflow.worker import MAX_ATTEMPTS, RETRIED


def test_the_config_states_the_values_tabflow_runs_with():
    failures = TabArenaV0pt2Alpha.failures
    assert (failures.attempts, failures.retried) == (MAX_ATTEMPTS, RETRIED)
    assert (failures.host_nearly_full, failures.memory_headroom) == (HIGH_MEMORY, MEMORY_HEADROOM)
