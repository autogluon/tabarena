"""TILE: the text columns of a table as embeddings of a truncated language model that reads the whole row.

TILE (Table-Interfaced LLM Embeddings; Lefebvre et al., arXiv 2610.17065) writes each row as one text, one
sentence ``The <column> is <value>.`` per feature, lets the first blocks of a language model read it, and averages
the hidden states of the tokens of each text cell. A cell's embedding has therefore seen the cells before it in
its row. The embeddings of each text column are then standardized and reduced by a PCA of the column, both fitted
on the train rows.

The two halves are two elements. :class:`TileCells` is the model's part: a row encoder, whose output depends on
the row alone and is kept once per dataset. :class:`TileText` is the feature step: it fits the scaling and the
PCA on the train rows of a split and has an entry per split, as every split step has.

Two parts of TILE are not in the step. Its target encoding of strings that repeat reads the labels, which a
split step never sees. Its pass of string columns with few distinct values as categories is what a task does
already: such a column is typed categorical, is no text column, and stays in the table.

The serialization of a row and the pooling of its cells follow the reference implementation
(https://github.com/soda-inria/tile, BSD 3-Clause, Copyright (c) 2025 Félix Lefebvre).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from tabarena.pipeline.element import element
from tabarena.pipeline.elements.features import Cells, FeatureStep, RowEncoder, Scope
from tabarena.utils.training_data import UNSTATED, TrainingData

if TYPE_CHECKING:
    from data_foundry.task import TaskInfo

    from tabarena.method.weights import HubWeights

Reader = Callable[[list[str], np.ndarray], np.ndarray]
"""Reads texts and pools character spans: the texts and an array ``(texts, spans, 2)`` with the first and the end
character of each span give an array ``(spans, texts, width)`` in single precision."""


@dataclass(frozen=True)
class LLM:
    """A language model on the Hub, read up to one of its blocks.

    ``source`` is where its authors say what it was trained on. Every language model here read text from the web,
    which is real data, and a benchmark's tables may be in it.
    """

    repo: str
    revision: str
    layers: int
    """The blocks that are kept: the output of the last one is read, without the model's final norm."""
    source: str = ""


_LLAMA_DATA = "https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md, 'Training Data'"

LLMS = {
    # TILE's default. The repository is gated: its terms are accepted on the Hub with the account that builds.
    "llama-3.1-8b": LLM("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b", 14, _LLAMA_DATA),
    # Apache-2.0 and open, the largest such model TILE names a layer for.
    "qwen3-8b-base": LLM("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", 19),
    "qwen3-0.6b-base": LLM("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", 16),
}
"""The language models a :class:`TileCells` can name, each cut at the layer TILE's layer probing gives it."""
WEIGHT_FILES = ("*.json", "*.safetensors")
"""The files of a model's repository the reader loads: the config, the tokenizer and the weights."""
MAX_TOKENS = 65_536
"""The tokens of one batch of rows, padding included, as TILE extracts."""
NULL_VARIANCE = 1e-10
"""A component whose variance is at most this share of the largest holds rounding noise and is set to zero."""

_READERS: dict[str, Reader] = {}


def set_reader(name: str, reader: Reader | None) -> None:
    """Name the reader behind ``TileCells(llm=name)`` in this process, or forget it with ``None``.

    A model of :data:`LLMS` is loaded when it is first asked for. A test names a reader that needs no weights.
    """
    if reader is None:
        _READERS.pop(name, None)
    else:
        _READERS[name] = reader


def _reader(name: str) -> Reader:
    if name not in _READERS:
        if name not in LLMS:
            raise ValueError(f"TILE knows no language model {name!r}; it knows {sorted(LLMS)}.")
        _READERS[name] = HubReader(LLMS[name])
    return _READERS[name]


def serialize(X: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Each row as one text, and the characters of each of its cells.

    A row reads ``The <column> is <value>. The <column> is <value>. ...`` in the order of the columns, with the
    underscores of a column name as spaces, line breaks and tabs inside a value as spaces, and a missing or blank
    value as ``NaN``.

    Returns:
        The texts, and an array ``(rows, columns, 2)`` with the first character of each cell's sentence in its
        row and the one after its last.
    """
    cells, lengths = [], np.empty((len(X), X.shape[1]), dtype=np.int64)
    for j, col in enumerate(X.columns):
        name = str(col).replace("\n", "").replace("_", " ")
        values = X[col].astype(str).str.replace(r"[\n\t]", " ", regex=True).str.replace("\r", "", regex=False)
        values = values.mask((X[col].isna() | (values.str.strip() == "")).to_numpy(), "NaN")
        sentence = ("The " + name + " is " + values + ".").str.replace(r" \.\Z", ".", regex=True)
        cells.append(sentence.tolist())
        lengths[:, j] = sentence.str.len().to_numpy()
    ends = np.cumsum(lengths + 1, axis=1) - 1  # one space between two cells
    return [" ".join(row) for row in zip(*cells, strict=True)], np.stack([ends - lengths, ends], axis=2)


class HubReader:
    """The first blocks of a language model of the Hub: reads texts and averages its last states over spans."""

    def __init__(self, llm: LLM, max_tokens: int = MAX_TOKENS):
        self.llm, self.max_tokens = llm, max_tokens
        self._loaded = None

    def _load(self) -> tuple:
        if self._loaded is None:
            import torch
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            source = {"pretrained_model_name_or_path": self.llm.repo, "revision": self.llm.revision}
            config = AutoConfig.from_pretrained(**source)
            config.num_hidden_layers = self.llm.layers  # the weights of the blocks past the cut are never read
            if getattr(config, "layer_types", None) is not None:
                config.layer_types = config.layer_types[: self.llm.layers]
            model = AutoModel.from_pretrained(**source, config=config, dtype=torch.bfloat16)
            model.norm = torch.nn.Identity()  # the state of a block inside the model never passed the final norm
            model.config.use_cache = False
            tokenizer = AutoTokenizer.from_pretrained(**source)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            # under causal attention no token sees padding on its right, and positions start at 0 in every row
            tokenizer.padding_side = "right"
            self._loaded = (model.to("cuda" if torch.cuda.is_available() else "cpu").eval(), tokenizer)
        return self._loaded

    def __call__(self, texts: list[str], spans: np.ndarray) -> np.ndarray:
        import torch

        model, tokenizer = self._load()
        no_bos = len(tokenizer("")["input_ids"]) == 0
        chunks = [tokenizer(texts[i : i + 10_000])["input_ids"] for i in range(0, len(texts), 10_000)]
        lengths = np.array([len(ids) for chunk in chunks for ids in chunk], dtype=np.int64)
        limit = getattr(model.config, "max_position_embeddings", None)
        if limit is not None and len(lengths) and lengths.max() > limit:
            raise ValueError(
                f"A row is {lengths.max():,} tokens long and {self.llm.repo} reads {limit:,}: TILE reads a row whole."
            )
        order = np.argsort(-lengths, kind="stable")  # from the longest row to the shortest, so batches pad little
        pooled = np.empty((spans.shape[1], len(texts), model.config.hidden_size), dtype=np.float32)
        start = 0
        while start < len(texts):
            rows = order[start : start + max(1, self.max_tokens // lengths[order[start]])]
            inputs = tokenizer([texts[k] for k in rows], return_tensors="pt", padding=True, return_offsets_mapping=True)
            offsets = inputs.pop("offset_mapping")
            with torch.inference_mode():
                hidden = model(**inputs.to(model.device)).last_hidden_state
                offsets, cells = offsets.to(hidden.device), torch.as_tensor(spans[rows], device=hidden.device)
                first, end = offsets[:, None, :, 0], offsets[:, None, :, 1]
                # a token belongs to every cell whose characters it overlaps; special and padding tokens cover none
                in_cell = ((first < cells[:, :, 1:]) & (end > cells[:, :, :1]) & (end > first)).float()
                if no_bos:
                    in_cell[:, :, 0] = 0  # without a start token, the first token of a row is the attention sink
                means = torch.bmm(in_cell, hidden.float()) / in_cell.sum(-1, keepdim=True)
            pooled[:, rows] = means.transpose(0, 1).cpu().numpy()
            start += len(rows)
        return pooled


@element("text_tile_cells", version=1)
@dataclass(frozen=True)
class TileCells(RowEncoder):
    """The embedding of each text cell of a row by a truncated language model that reads the row (TILE).

    The model reads every feature of the row in the order of the task, numbers and dates included: they are the
    context of the text cells and get no embedding of their own. A cell's embedding changes with the cells before
    it in its row and with nothing outside the row.
    """

    llm: str = "llama-3.1-8b"
    """A model of :data:`LLMS`."""

    def reads(self, info: TaskInfo) -> list[str]:
        return list(info.features)

    def weights(self) -> tuple[HubWeights, ...]:
        from tabarena.method.weights import HubWeights

        llm = LLMS.get(self.llm)  # a reader that was set under another name reads no repository
        return () if llm is None else (HubWeights(llm.repo, llm.revision, files=WEIGHT_FILES, refs=()),)

    def training_data(self) -> TrainingData:
        llm = LLMS.get(self.llm)
        return UNSTATED if llm is None or not llm.source else TrainingData(True, llm.source)

    def encode(self, X: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
        texts, spans = serialize(X)
        at = [X.columns.get_loc(c) for c in columns]
        pooled = _reader(self.llm)(texts, spans[:, at]) if len(X) and at else np.empty((len(at), len(X), 0))
        if not np.isfinite(pooled).all():
            raise ValueError(f"A cell of {self.llm} has no token or a state that is not finite.")
        if pooled.size and np.abs(pooled).max() > np.finfo(np.float16).max:
            raise ValueError(f"The states of {self.llm} do not fit half precision; its cells need a scale per column.")
        return {c: pooled[j].astype(np.float16) for j, c in enumerate(columns)}


@element("text_tile", version=1)
@dataclass(frozen=True)
class TileText(FeatureStep):
    """TILE's features of the text columns: the cells of :class:`TileCells`, standardized and reduced per column.

    Every dimension of a column's cells is standardized and the column is reduced by a PCA of its own, both
    fitted on the train rows. Output columns are named ``<column>.<NN>`` and are in single precision; they are
    the PCA scores as they are, largest variance first.

    The components per column follow ``window``, the input widths TILE's authors found a tabular foundation model
    to handle best (200 to 800): ``n_components`` each, unless the text columns then put the whole input below or
    above the window, in which case as many as bring it to the bound it crosses. The input counts the other
    features of the task as it declares them. With ``window=None`` every column keeps ``n_components``.

    The scaling and the PCA are computed in double precision and exactly: from the Gram matrix of the dimensions,
    summed over chunks of rows, or from an SVD of the rows where they are fewer than the dimensions. A component
    without variance (a column with fewer distinct cells than components) is set to zero. Called without the
    cells of its rows, the step encodes the columns it is given on their own, which is another row and so another
    embedding than a run reads.
    """

    cells: TileCells = TileCells()
    n_components: int = 30
    window: tuple[int, int] | None = (200, 800)
    scope: ClassVar[Scope] = "split"
    cached: ClassVar[bool] = True
    computed_on: ClassVar[str] = "gpu"
    acts_on: ClassVar[str | None] = "modality-text"

    def encoder(self) -> TileCells:
        return self.cells

    def consumes(self, info: TaskInfo) -> list[str]:
        return info.columns("text")

    def components(self, info: TaskInfo) -> int:
        """The components of each text column on a task, read from what the task declares."""
        text = len(self.consumes(info))
        if not text or self.window is None:
            return self.n_components
        others, total = len(info.features) - text, self.n_components * text
        low, high = (max(0, bound - others) for bound in self.window)
        if low <= total <= high:
            return self.n_components
        return max(1, math.ceil(low / text) if total < low else math.floor(high / text))

    def width(self, info: TaskInfo) -> int:
        return self.components(info) * len(self.consumes(info))

    def fit(self, X: pd.DataFrame, info: TaskInfo, y: pd.Series | None = None, cells: Cells | None = None) -> dict:
        cells = self._cells(X, cells)
        return {col: _fit_reduction(cells, col, self.components(info)) for col in X}

    def transform(self, X: pd.DataFrame, state: dict, cells: Cells | None = None) -> pd.DataFrame:
        cells, blocks = self._cells(X, cells), []
        for col in X:
            mean, scale, components, null = state[col]
            parts = [((part.astype(np.float64) - mean) / scale) @ components.T for part in cells.chunks(col)]
            block = np.concatenate(parts) if parts else np.empty((0, len(components)))
            block[:, null] = 0.0
            digits = len(str(max(block.shape[1] - 1, 0)))
            names = [f"{col}.{i:0{digits}d}" for i in range(block.shape[1])]
            blocks.append(pd.DataFrame(block.astype("float32"), index=X.index, columns=names))
        return pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=X.index)

    def _cells(self, X: pd.DataFrame, cells: Cells | None) -> Cells:
        return Cells(self.cells.encode(X, list(X.columns))) if cells is None else cells


def _fit_reduction(
    cells: Cells, column: str, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The mean, the scale, the components and the null components of one column's cells.

    The components are the principal axes of the standardized dimensions, largest variance first, each with its
    largest entry positive. A dimension that does not vary is scaled by 1 and adds to none.
    """
    n = len(cells)
    total = low = high = None
    for part in cells.chunks(column):
        part = part.astype(np.float64)
        total = part.sum(axis=0) if total is None else total + part.sum(axis=0)
        low = part.min(axis=0) if low is None else np.minimum(low, part.min(axis=0))
        high = part.max(axis=0) if high is None else np.maximum(high, part.max(axis=0))
    mean, width = total / n, len(total)
    if n < width:  # fewer rows than dimensions: the SVD of the rows themselves
        rows = np.concatenate([part.astype(np.float64) - mean for part in cells.chunks(column)])
        scale = np.sqrt((rows**2).mean(axis=0))
        constant = (high == low) | (scale == 0)
        scale[constant] = 1.0
        rows /= scale
        rows[:, constant] = 0.0
        _, singular, components = np.linalg.svd(rows, full_matrices=False)
        variance = singular**2
    else:
        gram = np.zeros((width, width))
        for part in cells.chunks(column):
            centered = part.astype(np.float64) - mean
            gram += centered.T @ centered
        scale = np.sqrt(np.diag(gram) / n)
        constant = (high == low) | (scale == 0)
        scale[constant] = 1.0
        gram /= np.outer(scale, scale)
        gram[constant, :] = 0.0
        gram[:, constant] = 0.0
        variance, vectors = np.linalg.eigh(gram)
        variance, components = variance[::-1], vectors[:, ::-1].T
    kept = min(n_components, n, width)
    variance, components = variance[:kept], components[:kept]
    components = components * np.sign(components[np.arange(kept), np.abs(components).argmax(axis=1)])[:, None]
    null = variance <= NULL_VARIANCE * max(variance.max(initial=0.0), np.finfo(np.float64).tiny)
    return mean, scale, np.ascontiguousarray(components), null
