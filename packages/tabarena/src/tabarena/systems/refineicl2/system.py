# SPDX-License-Identifier: MIT
from __future__ import annotations

import time
from typing import ClassVar

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel


class RefineICLSystem(ExternalSystemModel):
    """Fit one Thinking system on the supplied training rows.

    The runtime checks the fit deadline between stages. Column type inference and individual tree fits
    run to completion. The runtime has no separate host memory setting.
    """

    _supported_problem_types: ClassVar[list[str]] = ["binary", "multiclass", "regression"]
    state_growth = "rows"
    # Imports and device setup belong to the timed call.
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
        {
            "repo": "Qwen/Qwen3-Embedding-8B",
            "commit": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
            "files": (
                "1_Pooling/config.json",
                "LICENSE",
                "config.json",
                "config_sentence_transformers.json",
                "generation_config.json",
                "merges.txt",
                "model-00001-of-00004.safetensors",
                "model-00002-of-00004.safetensors",
                "model-00003-of-00004.safetensors",
                "model-00004-of-00004.safetensors",
                "model.safetensors.index.json",
                "modules.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
            ),
            "refs": (),
        },
    )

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
        from refineicl_thinking.estimator import Thinking

        clock = validation_metadata.time_on
        columns = getattr(getattr(self, "task_info", None), "column_roles", None)
        if columns is not None:
            clock = columns.time or clock
        self.delegate = Thinking(problem_type, random_state, num_cpus, num_gpus).fit(
            X,
            y,
            groups=validation_metadata.group_on,
            clock=clock,
            unit=getattr(columns, "unit", None),
            entity=getattr(columns, "entity", None),
            roles=getattr(self, "fit_roles", None),
            deadline=None if time_limit is None else start + time_limit,
        )
        return self

    def _predict_proba(self, X):
        return self.delegate.predict(X)

    def _predict(self, X):
        if self.problem_type == "regression":
            return self.delegate.predict(X)
        return self.predict_from_proba(self._predict_proba(X))

    def cleanup(self):
        self.__dict__.pop("delegate", None)
