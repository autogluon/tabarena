"""What the weights of a pretrained model or encoder were trained on, as its authors state it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingData:
    """Whether pretrained weights were trained on real data, and where that is said.

    A model that was trained on real tables may have seen a dataset of the benchmark, and so may a text encoder that
    was trained on text from the web. The statement is the authors' and is not a test: the ``contamination`` tier of
    certify and ``tabarena.tools.audit_encoder_memory`` are.

    Args:
        trained_on_real_data: Whether any training step of the weights read real data. Fine-tuning counts.
        source: Where it is said: a link, with the page or the section.
        note: What a reader should know beyond it, such as the real data the authors chose a checkpoint on.
    """

    trained_on_real_data: bool
    source: str
    note: str = ""

    def __post_init__(self) -> None:
        if not self.trained_on_real_data and not self.source.strip():
            raise ValueError("Weights without a source count as trained on real data; name the source, or say yes.")


UNSTATED = TrainingData(trained_on_real_data=True, source="", note="Nobody stated it, which counts as yes.")
"""What holds for pretrained weights without a statement."""
