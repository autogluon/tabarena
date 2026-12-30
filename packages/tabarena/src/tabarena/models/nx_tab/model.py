from __future__ import annotations

from typing import ClassVar

from autogluon.core.models.abstract import SharedWeights

from tabarena.models.kumo_tabular.model import KumoTabularMediumModel

#: Hugging Face repository hosting the NX-Tab checkpoints.
HF_REPO_ID = "NeuralX-Lab/NX-Tab"
#: Pinned commit of :data:`HF_REPO_ID` so benchmarked checkpoints never change silently.
HF_REVISION = "93fe28f9635b14776217556023201ec9a2ad9603"


class NXTabModel(KumoTabularMediumModel):
    """NX-Tab, developed by Neural-X Lab.

    Replaces Kumo-Tabular Medium's fixed column-offset cell grouping with
    context-dependent correlation-based feature grouping and removes
    column-position rotary embeddings in row attention, while inheriting
    Kumo-Tabular Medium's TabArena inference protocol.

    Source: https://github.com/NeuralX-Lab/NX-Tab
    Weights: https://huggingface.co/NeuralX-Lab/NX-Tab
    License: NX-Tab Non-Commercial Research and Education License v1.0
    (package and checkpoints).
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": HF_REPO_ID,
            "commit": HF_REVISION,
            "files": ("classifier.pt", "regressor.pt"),
            "refs": (),
        },
    )
    ag_key = "TA-NX-TAB"
    ag_name = "TA-NX-Tab"
    warmup_modules: ClassVar[tuple[str, ...]] = ("sdm", "sdm.models.kumo.tabular", "nx_tab")
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="tabarena.models.nx_tab.model:NXTabModel._load_network",
        key=("task",),
    )

    @staticmethod
    def _load_network(*, task: str, device: str):
        from nx_tab import load_network

        return load_network(task, device=device).eval()

    @classmethod
    def prefetch_weights(cls) -> list:
        """Resolve and verify both NX-Tab checkpoints."""
        from nx_tab import checkpoint_path

        return [checkpoint_path(task) for task in ("classification", "regression")]
