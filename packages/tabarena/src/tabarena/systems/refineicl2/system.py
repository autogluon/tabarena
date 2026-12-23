# SPDX-License-Identifier: MIT
from __future__ import annotations

import time
from typing import ClassVar

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel


class RefineICLSystem(ExternalSystemModel):
    """Pass raw rows and the arena budget to the selected RefineICL-2 evaluator."""

    warmup_modules: ClassVar[tuple[str, ...]] = ("refineicl.arena",)
    warmup_torch_device: ClassVar[bool] = True
    hub_weights = (
        {
            "repo": "inclusionAI/LingSante-Pulse-RefineICL-2",
            "commit": "f91ddf9cb99fe7d91e38b8eee359952ea00b6342",
            "files": (
                "weights/classification/config.json",
                "weights/classification/model.safetensors",
                "weights/regression/config.json",
                "weights/regression/model.safetensors",
            ),
            "refs": (),
        },
    )

    def __init__(self, *, entry: str, **kwargs):
        super().__init__(**kwargs)
        if entry not in ("tcs", "trs", "bcs", "brs"):
            raise ValueError(f"Unknown Thinking entry {entry!r}")
        self.entry = entry

    def _fit_system(
        self,
        X,
        y,
        *,
        target_name,
        problem_type,
        eval_metric,
        validation_metadata,
        num_cpus,
        num_gpus,
        memory_limit,
        time_limit,
        random_state=None,
    ):
        start = time.monotonic()
        from refineicl.arena import get_adapter

        cls = get_adapter(self.entry)
        budget = {
            "num_cpus": num_cpus,
            "num_gpus": num_gpus,
            "memory_limit": memory_limit,
            "time_limit": None if time_limit is None else max(0.0, time_limit - (time.monotonic() - start)),
        }
        context = {"problem_type": problem_type, "eval_metric": eval_metric, "validation_metadata": validation_metadata}
        self.delegate = cls(**context, fit_kwargs=budget)
        self.delegate._fit_system(X, y, target_name=target_name, random_state=random_state, **context, **budget)
        return self

    def _predict_proba(self, X):
        return self.delegate.predict_proba(X)

    def _predict(self, X):
        if self.problem_type == "regression":
            return self.delegate.predict(X)
        return self.predict_from_proba(self._predict_proba(X))

    def cleanup(self):
        delegate = self.__dict__.pop("delegate", None)
        if delegate is not None:
            delegate.cleanup()
