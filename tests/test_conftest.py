"""The shared test configuration: a test module that starts Ray leaves no instance behind."""

from __future__ import annotations

import sys

from tests.conftest import shut_down_ray_started_inside


class _FakeRay:
    def __init__(self) -> None:
        self.running, self.shutdowns = False, 0

    def is_initialized(self) -> bool:
        return self.running

    def shutdown(self) -> None:
        self.running, self.shutdowns = False, self.shutdowns + 1


def test_ray_started_inside_is_shut_down_and_an_instance_that_ran_before_is_left(monkeypatch):
    ray = _FakeRay()
    monkeypatch.setitem(sys.modules, "ray", ray)
    with shut_down_ray_started_inside():
        ray.running = True  # a fit of the module started it
    assert (ray.running, ray.shutdowns) == (False, 1)

    ray.running = True  # started by someone else, before the block
    with shut_down_ray_started_inside():
        pass
    assert (ray.running, ray.shutdowns) == (True, 1)

    ray.running = False
    with shut_down_ray_started_inside():
        pass
    assert ray.shutdowns == 1


def test_a_process_without_ray_imports_nothing(monkeypatch):
    monkeypatch.delitem(sys.modules, "ray", raising=False)
    with shut_down_ray_started_inside():
        pass
    assert "ray" not in sys.modules
