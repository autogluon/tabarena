"""Repository-wide pytest configuration.

The warm-up helpers may start Ray and a worker pool in a benchmark job. No test may do that, so the
kill switch ``TABARENA_DISABLE_RAY_WARMUP`` is set for the whole session before any test module is
collected (see ``tabarena.utils.ray_utils``). Tests that exercise the Ray path inject a fake Ray and
clear the variable with ``monkeypatch.delenv``.

A fit can still start Ray inside the test process: a bag with parallel folds does. A module whose
tests started Ray has it shut down after its last test, so the next module that asks for Ray gets
the instance it asked for and not one with another CPU count.
"""

from __future__ import annotations

import contextlib
import os
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

os.environ.setdefault("TABARENA_DISABLE_RAY_WARMUP", "1")


def _ray_is_running() -> bool:
    ray = sys.modules.get("ray")
    return ray is not None and bool(ray.is_initialized())


@contextlib.contextmanager
def shut_down_ray_started_inside() -> Iterator[None]:
    """Shut down Ray on exit when it was started inside the block; an instance that ran before is left alone."""
    was_running = _ray_is_running()
    try:
        yield
    finally:
        if _ray_is_running() and not was_running:
            sys.modules["ray"].shutdown()


@pytest.fixture(autouse=True, scope="module")
def _no_ray_left_running() -> Iterator[None]:
    with shut_down_ray_started_inside():
        yield
