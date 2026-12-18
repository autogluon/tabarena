from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd

#: Environment variables naming local v2 checkpoints. The estimator downloads from the Hub when
#: ``model_path`` is omitted, but the wrapper always passes a pinned path so the benchmarked bytes
#: are fixed. Point the two file variables at the checkpoints, or the directory variable at the
#: folder holding ``clf_v2.ckpt`` / ``reg_v2.ckpt``.
CLASSIFIER_CKPT_ENV = "TABLDM_V2_CLS_CKPT"
REGRESSOR_CKPT_ENV = "TABLDM_V2_REG_CKPT"
CKPT_DIR_ENV = "TABLDM_V2_CKPT_DIR"

#: Hub repository and the commit holding the released v2 checkpoints (``checkpoints/v2``).
_HF_REPO = "occams/Xiaomi-TabLDM"
_HF_REVISION = "c93f4fefab4994b6abab8e1f6ef8099ad1cd5ae5"
_CLASSIFIER_CHECKPOINT = "checkpoints/v2/clf_v2.ckpt"
_REGRESSOR_CHECKPOINT = "checkpoints/v2/reg_v2.ckpt"


def _unique_in_dir(directory: Path, stem: str) -> Path:
    """The one ``*.ckpt`` in ``directory`` whose name contains ``stem``."""
    matches = sorted(directory.glob(f"*{stem}*.ckpt"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one '*{stem}*.ckpt' in {CKPT_DIR_ENV}={str(directory)!r}, found {len(matches)}.",
        )
    return matches[0]


def _checkpoint_path(classification: bool) -> Path:
    """Path of the classifier or regressor checkpoint.

    The per-file environment variable wins, then the directory variable, then the pinned Hub file.
    """
    env = CLASSIFIER_CKPT_ENV if classification else REGRESSOR_CKPT_ENV
    stem = "clf" if classification else "reg"
    local = os.environ.get(env)
    if local:
        path = Path(local).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{env}={local!r} is not a file.")
        return path
    directory = os.environ.get(CKPT_DIR_ENV)
    if directory:
        return _unique_in_dir(Path(directory).expanduser(), stem)
    filename = _CLASSIFIER_CHECKPOINT if classification else _REGRESSOR_CHECKPOINT
    if not (_HF_REPO and _HF_REVISION and filename):
        raise RuntimeError(
            f"No TabLDM v2 checkpoint location configured. Set {env} to a checkpoint file, or "
            f"{CKPT_DIR_ENV} to the directory holding them.",
        )
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=_HF_REPO, filename=filename, revision=_HF_REVISION))


class TabLDMv2Model(AbstractTorchModel):
    """TabLDM v2: large tabular backbone with a sparse mixture-of-experts feed-forward.

    Runs TabLDM's ``TabLDMv2Classifier`` / ``TabLDMv2Regressor`` with the official inference
    recipe (``recipe_mode="official"``: 16 ensemble members, 500-feature cap, full context,
    categorical columns typed categorical). Its own preprocessing (``preprocess="auto"``) types
    and encodes columns, keeps missing numbers as NaN and standardizes the regression target
    inside the model.

    The library's default ``enhance="binary,multiclass"`` is not inductive: the binary arm
    (``conf_reuse``) injects confident query rows into the context and the default multiclass arm
    (``multiview_deadzone``) matches the test-batch mean prediction to the train class prior, so a
    row's prediction changes with the other rows predicted beside it. TabArena requires inductive
    predictions, so the wrapper runs the inductive part of the enhancement only
    (``enhance="multiclass"`` with ``enhance_options={"multiclass": "multiview"}``: the three
    views merged by a geometric mean, no prior matching) and leaves binary and regression plain.
    Override ``enhance`` / ``enhance_options`` to change it.

    Codebase: pip name ``Xiaomi-TabLDM``, import name ``tabldm`` (subpackage ``tabldm.v2``),
    pinned by the ``tabldm_v2`` extra to a fixed commit.
    Checkpoints: https://huggingface.co/occams/Xiaomi-TabLDM (``checkpoints/v2``), pinned to a
    commit; local files via ``TABLDM_V2_CLS_CKPT`` / ``TABLDM_V2_REG_CKPT``.
    License: Apache-2.0 (Copyright Xiaomi Corporation)
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    #: No branch name: the wrapper's own download names the commit, never ``main``.
    hub_weights = (
        {
            "repo": _HF_REPO,
            "commit": _HF_REVISION,
            "files": (_CLASSIFIER_CHECKPOINT, _REGRESSOR_CHECKPOINT),
            "refs": (),
        },
    )
    ag_key = "TA-XIAOMI-TABLDM-2"
    ag_name = "TA-Xiaomi-TabLDM-2"
    ag_priority = 65
    seed_name = "random_state"
    warmup_modules: ClassVar[tuple[str, ...]] = ("tabldm", "tabldm.v2")
    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    minimum_num_gpus = 1
    #: Cheap knobs for the warm-up's dummy fit and the smoke test. Two members instead of the
    #: recipe's 16 keeps the toy fit fast; the multiclass enhancement runs each view with them.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 2}
    # No ``shared_weights``: v2 loads the checkpoint inside ``_new_model`` on every fit and there
    # is no separable network loader yet (see the PR description).
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
    }

    def get_model_cls(self):
        if self.problem_type in ("binary", "multiclass"):
            from tabldm import TabLDMv2Classifier

            return TabLDMv2Classifier
        from tabldm import TabLDMv2Regressor

        return TabLDMv2Regressor

    def _set_default_params(self):
        # Inductive part of the library enhancement only: the binary (conf_reuse) and default
        # multiclass (prior matching) arms use the query rows, which TabArena does not allow.
        self._set_default_param_value("enhance", "multiclass")
        self._set_default_param_value("enhance_options", {"multiclass": "multiview"})

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        """Fit TabLDM v2.

        In-context learning has no training loop and no early stopping, so ``X_val`` / ``y_val``
        and ``time_limit`` are intentionally ignored, like the other foundation-model wrappers.
        """
        import torch

        available_num_gpus = ResourceManager.get_gpu_count_torch(cuda_only=True)
        if num_gpus > available_num_gpus:
            raise AssertionError(
                f"Fit specified to use {num_gpus} GPU, but only {available_num_gpus} "
                "CUDA GPUs are available. Please activate CUDA or switch to CPU usage.",
            )
        device = "cuda" if num_gpus != 0 else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise AssertionError(
                "Fit specified to use GPU, but CUDA is not available on this machine. "
                "Please switch to CPU usage instead.",
            )

        is_classification = self.problem_type in ("binary", "multiclass")
        hps = dict(self._get_model_params())
        hps.setdefault("model_path", str(_checkpoint_path(is_classification)))

        X = self.preprocess(X, y=y, is_train=True)
        self.model = self.get_model_cls()(device=device, **hps)
        self.model.fit(X, y)

    def get_device(self) -> str:
        # The enhanced classifier builds its model per view inside ``predict_proba``, so ``model_``
        # does not exist at every moment; the estimator's resolved device covers both paths.
        return self.model._resolve_device().type

    def _set_device(self, device: str):
        device = self.to_torch_device(device)
        self.model.device = device
        built = getattr(self.model, "model_", None)
        if built is not None:
            self.model.model_ = built.to(device)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def prefetch_weights(cls) -> list:
        """Download both pinned checkpoints (a no-op once cached) and return their paths."""
        return [_checkpoint_path(classification) for classification in (True, False)]
