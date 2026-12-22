from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.core.constants import REGRESSION
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

#: Weights repo and the commit the package's own pin (the tag ``v1.0.0``) points to, so the checkpoint fetched
#: here never silently changes if the repo's default branch moves. Bump deliberately. It is the commit and not the
#: id of the tag (``b418110a...``): the Hub serves both, but a Hub cache files a download under the id it was asked
#: for, so only the commit is found offline by every reader.
_HF_REPO = "PotoSacho/epicl"
_HF_REVISION = "55c16395cf6a4971bef88a2be5c556aba6a6e21b"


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

    Size limit: the work happens at predict time (bagging predicts ``X_val`` inside the timed fit), and ``time_limit``
    is not passed to the library. Exact conditioning on n training rows costs O(n^3) time and O(n^2) memory, so a
    task with many more than 10,000 training rows runs out its time limit (``TimeLimitExceeded`` on the first one
    with 35,960 rows); the benchmark runs it on the regression tasks with at most 10,000 training rows.

    Weights: the library keeps one network per size, variant, weights folder and device in its own per-process cache
    (``epicl.regressor._NETS``, a data-independent key), which the warm-up's dummy fit fills and every fold model
    and the refit reuse; the class therefore declares no ``shared_weights``.
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": _HF_REPO,
            "commit": _HF_REVISION,
            "files": ("kumo-large.safetensors", "epicl-large/config.json", "epicl-large/model.safetensors"),
        },
    )

    ag_key = "TA-EPICL-KUMO"
    ag_name = "TA-EpICL-Kumo"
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
        from epicl import EpICLRegressor

        device = self._resolve_fit_device(num_gpus)
        hps = self._get_model_params()
        weights = _weights_folder(size=hps.get("size", "large"), latent=bool(hps.get("latent", False)))
        # The library takes categorical columns and missing values as they are.
        X = self.preprocess(X, y=y)
        self.model = EpICLRegressor(**{"weights": weights, **hps}, device=device, n_jobs=num_cpus)
        self.model.fit(X, y)
        # Developer fix: epicl 0.1.0's EpICLRegressor keeps the raw training rows (``X_``, read only by its
        # KumoEpiRegressor subclass) and each estimator's view of them as float64 NumPy (``views_.xc``, which
        # ``EpICLNet.law`` casts to float32 on every use), so model.pkl, pickled inside the timed fit, holds 17
        # float64 copies of the training matrix (about 276 MB per fold model on QSAR-TID-11). The wrapper drops
        # ``X_`` and keeps the views in float32, which leaves every prediction unchanged. The library should keep
        # them in float32 and store ``X_`` only in the subclass that reads it.
        self.model.X_ = None
        self.model.views_.xc = [xc.astype(np.float32, copy=False) for xc in self.model.views_.xc]

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        y_pred = super()._predict_proba(X, **kwargs)
        # Developer fix: epicl 0.1.0 keeps the last call's per-row predictive laws in ``_cache`` (so its other
        # predict_* methods reuse them for the same rows), which a fold model would then save with its out-of-fold
        # laws. The wrapper only asks for the mean, so it clears the cache. The library should offer a switch.
        self.model._cache = None
        return y_pred

    def get_device(self) -> str:
        return self.model.device_

    def _set_device(self, device: str):
        # The network lives in the library's per-process cache; the estimator keeps the training rows on the CPU.
        self.model.device = device
        self.model.device_ = device

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def _class_tags(cls):
        # The network lives in the library's per-process cache, so the pickle holds no weights.
        return {"pickles_pretrained_weights": False}

    @classmethod
    def prefetch_weights(cls) -> str:
        """Download the pinned large checkpoint into the Hub cache and return its local folder."""
        return _weights_folder("large")
