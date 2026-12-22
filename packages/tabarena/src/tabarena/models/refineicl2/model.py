# SPDX-License-Identifier: MIT
from __future__ import annotations

import time
from typing import ClassVar

import numpy as np
from autogluon.core.models import AbstractModel


def prefetch_weights() -> None:
    """Populate the same pinned cache used by the estimators."""
    from refineicl.arena import checkpoint

    checkpoint(regression=False)
    checkpoint(regression=True)


class RefineICLModel(AbstractModel):
    """Frozen native estimators from RefineICL-2: Thinking in Two Spaces.

    RefineICL-2 contributors, MITNC-1.0.
    https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2
    """

    ag_key = "REFINEICLV2"
    ag_name = "RefineICLV2"
    ag_priority = 65
    default_num_gpus = 1
    minimum_num_gpus = 1
    default_resources_physical_cores_only = True
    seed_name = "random_state"
    _supported_problem_types: ClassVar[list[str]] = ["binary", "multiclass", "regression"]
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    warmup_modules: ClassVar[tuple[str, ...]] = ("torch", "refineicl.arena", "refineicl._sdm", "safetensors.torch")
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

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    def _fit(self, X, y, *, num_gpus=0, time_limit=None, **kwargs):
        """Fit the context on this fold. The frozen model has no validation or tuning step."""
        start = time.monotonic()
        from refineicl import RefineICLClassifier, RefineICLRegressor
        from refineicl.arena import checkpoint
        from refineicl.model._time import budget, end_time

        regression = self.problem_type == "regression"
        estimator_cls = RefineICLRegressor if regression else RefineICLClassifier
        deadline = end_time(start, time_limit)
        with budget(deadline):
            self.model = estimator_cls(
                thinking=False,
                model_dir=checkpoint(regression),
                device="cuda:0" if num_gpus else "cpu",
                random_state=int(self.random_seed or 0),
            ).fit(self.preprocess(X), y)

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X, **kwargs)
        if self.problem_type == "regression":
            return self.model.predict(X)
        proba = self.model.predict_proba(X)
        if proba.shape[1] < self.num_classes:
            # The library returns one column per class seen in this fit's training rows.
            full = np.zeros((len(proba), self.num_classes), dtype=proba.dtype)
            full[:, self.model.classes_.astype(int)] = proba
            proba = full
        return self._convert_proba_to_unified_form(proba)
