from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from autogluon.core.constants import REGRESSION
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

#: Weights repo and the commit the package's own pin (the tag ``v1.0.0``) points to, so the checkpoint fetched
#: here never silently changes if the repo's default branch moves. Bump deliberately.
_HF_REPO = "PotoSacho/epicl"
_HF_REVISION = "b418110a745c716fd9cec3f54c917f63fb24881c"


def _weights_folder(size: str = "large", latent: bool = False) -> str:
    """Local folder with the Kumo-Tabular trunk and the EpICL tail of ``size`` at the pinned commit (Hub cache)."""
    from huggingface_hub import snapshot_download

    tail = f"epicl-{'lat-' if latent else ''}{size}"
    return snapshot_download(_HF_REPO, revision=_HF_REVISION, allow_patterns=[f"kumo-{size}.safetensors", f"{tail}/*"])


class EpICLModel(AbstractTorchModel):
    """EpICL: an epistemic tabular foundation model for regression (in-context, no training or tuning).

    EpICL keeps the trunk of NVIDIA's Kumo-Tabular frozen and retrains a copy of its last two in-context layers
    to output a Student-t process over the test rows, conditioned exactly on the training rows (O(n^3) time and
    O(n^2) memory, so fine up to about 10,000 rows; ``rff`` switches to random Fourier features beyond that). It is
    pretrained on synthetic tables and predicts in one forward pass. The posterior over ``P(Y | X)`` gives a
    joint law over the test rows and an epistemic / aleatoric split; this wrapper uses its predictive mean, as
    TabArena scores point predictions. Regression only. The default is the paper's main model: large, not latent,
    16 estimators (each sees the table through a different preprocessing).

    Paper: EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference (arXiv:2612.04473)
    Authors: Sacha Braun, Michael I. Jordan, Francis Bach, David Holzmuller
    Codebase: https://github.com/ElSacho/EpICL (weights: https://huggingface.co/PotoSacho/epicl)
    License: code BSD-3-Clause; the weights contain NVIDIA's Kumo-Tabular weights and are under OpenMDW-1.1.
    """

    ag_key = "TA-EPICL"
    ag_name = "TA-EpICL"
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types: ClassVar[list[str]] = [REGRESSION]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    #: A pre-trained model: one seed for every fold model and the refit, so the fold models are the refit that
    #: predicts and the validation predictions track the test predictions.
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    warmup_modules: ClassVar[tuple[str, ...]] = ("epicl",)
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs):
        """Store the training rows: an in-context model has no training loop, so ``X_val``, ``y_val`` and
        ``time_limit`` are unused, like in the other foundation-model wrappers.
        """
        import torch
        from epicl import EpICLRegressor

        device = "cuda" if num_gpus != 0 else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise AssertionError(
                "Fit specified to use GPU, but CUDA is not available on this machine. "
                "Please switch to CPU usage instead.",
            )
        hps = self._get_model_params()
        weights = _weights_folder(size=hps.get("size", "large"), latent=bool(hps.get("latent", False)))
        # The library takes categorical columns and missing values as they are.
        X = self.preprocess(X, y=y)
        self.model = EpICLRegressor(**{"weights": weights, **hps}, device=device, n_jobs=num_cpus)
        self.model.fit(X, y)

    def get_device(self) -> str:
        return self.model.device_

    def _set_device(self, device: str):
        # The network lives in the library's per-process cache; the estimator keeps the training rows on the CPU.
        self.model.device = device
        self.model.device_ = device

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def prefetch_weights(cls) -> str:
        """Download the pinned large checkpoint into the Hub cache and return its local folder."""
        return _weights_folder("large")
