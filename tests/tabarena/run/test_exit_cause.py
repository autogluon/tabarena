from __future__ import annotations

from autogluon.core.utils.exceptions import NotEnoughCudaMemoryError, NotEnoughMemoryError, TimeLimitExceeded

from tabarena.run.recorder import exit_cause


def test_autogluons_memory_checks_count_as_running_out_of_memory_so_the_next_attempt_falls_back():
    assert exit_cause(NotEnoughCudaMemoryError("the fit needs 120 GB of the card")) == "oom_gpu"
    assert exit_cause(NotEnoughMemoryError("the fit needs 200 GB of the host")) == "oom_host"
    assert exit_cause(TimeLimitExceeded()) == "graceful_time_limit"
    assert exit_cause(ValueError("a bug")) == "exception"
