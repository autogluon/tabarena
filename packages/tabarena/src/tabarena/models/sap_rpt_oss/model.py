from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    import pandas as pd


logger = logging.getLogger(__name__)

#: The checkpoint TabArena runs, at the commit that holds it. Bump deliberately, with a note on what changed.
_HF_REPO = "SAP/sap-rpt-1-oss"
_HF_CHECKPOINT = "2025-11-04_sap-rpt-one-oss.pt"
_HF_REVISION = "bc2c99cc541eeac9d1e10ae79da192d38b9fb27b"


# FIXME: model is for some reason super slow for 200 features and 50k samples (363616)
class SAPRPTOSSModel(AbstractTorchModel):
    """ConTextTab Model: https://github.com/SAP-samples/sap-rpt-1-oss."""

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = ({"repo": _HF_REPO, "commit": _HF_REVISION, "files": (_HF_CHECKPOINT,)},)
    ag_key = "SAP-RPT-OSS"
    warmup_modules: ClassVar[tuple[str, ...]] = ("sap_rpt_oss", "huggingface_hub")
    ag_name = "SAP-RPT-OSS"
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_num_gpus = 1
    #: Knobs that make the warm-up's dummy fit cheap.
    cheap_hyperparameters: ClassVar[dict] = {"bagging": 1}
    default_resources_physical_cores_only = True
    minimum_num_gpus = 0.5

    # TODO: Figure out if num_cpus could be used somewhere
    # TODO: Pre-download the used LM checkpoint used for the embeddings
    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        available_num_gpus = ResourceManager.get_gpu_count_torch(cuda_only=True)
        if num_gpus > available_num_gpus:
            raise AssertionError(
                f"Fit specified to use {num_gpus} GPU, but only {available_num_gpus} "
                "CUDA GPUs are available. Please activate CUDA or switch to CPU usage.",
            )

        from sap_rpt_oss import SAP_RPT_OSS_Classifier, SAP_RPT_OSS_Regressor

        if self.problem_type in ["binary", "multiclass"]:
            model_cls = SAP_RPT_OSS_Classifier
        elif self.problem_type in ["regression"]:
            model_cls = SAP_RPT_OSS_Regressor
        else:
            raise AssertionError(f"Unsupported problem_type: {self.problem_type}")

        hps = self._get_model_params()
        random_state = hps.pop(self.seed_name, 42)

        self.model = model_cls(
            **hps,
        )
        # TODO: make code support this like a normal sklearn model
        self.model.seed = random_state

        X = self.preprocess(X, y=y)  # does nothing, as no preprocessing is defined
        self.model = self.model.fit(
            X=X,
            y=y,
        )

    def _set_default_params(self):
        # Default values from the current version of the code base
        default_params = {
            "checkpoint": "2025-11-04_sap-rpt-one-oss.pt",
            "max_context_size": 8192,
            "bagging": 8,
            "test_chunk_size": 4000,  # TODO, optimize based on dataset/VRAM?
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def get_device(self) -> str:
        return self.model.model.device

    def _set_device(self, device: str):
        self.model.model.to(device)

    @classmethod
    def _get_default_ag_args_ensemble(cls, **kwargs) -> dict:
        """Set fold_fitting_strategy to sequential_local,
        as parallel folding crashes if model weights aren't pre-downloaded.
        """
        default_ag_args_ensemble = super()._get_default_ag_args_ensemble(**kwargs)
        extra_ag_args_ensemble = {
            "refit_folds": True,
            "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
        }
        default_ag_args_ensemble.update(extra_ag_args_ensemble)
        return default_ag_args_ensemble

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    # TODO: Configure the AutoGluon preprocessing to pass the raw data format to the model
    #  (without preprocessing dates or texts) and not remove it from the features.
    # def _get_default_auxiliary_params(self) -> dict:
    #     default_auxiliary_params = super()._get_default_auxiliary_params()
    #     extra_auxiliary_params = dict(
    #         get_features_kwargs=dict(
    #             valid_special_types=[S_TEXT],
    #         )
    #     )
    #     default_auxiliary_params.update(extra_auxiliary_params)
    #     return default_auxiliary_params


def prefetch_weights() -> None:
    from huggingface_hub import hf_hub_download

    # Hardcoded to the checkpoint we use in TabArena. Commit pinned so it never
    # silently changes if the repo's default branch moves; bump deliberately
    # (with a note on what changed) when picking up a newer checkpoint.
    hf_hub_download(repo_id=_HF_REPO, filename=_HF_CHECKPOINT, revision=_HF_REVISION)
