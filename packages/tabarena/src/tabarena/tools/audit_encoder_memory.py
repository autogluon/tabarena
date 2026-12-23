"""Audit the language model of a text encoder for memorized datasets: can it recite their text cells?

Usage::

    python -P -m tabarena.tools.audit_encoder_memory --release NAME@VERSION [--store STORE] [--dataset NAME ...]
        [--reader llama-3.1-8b | qwen3-8b-base | ... | toy] [--cells N] [--seed N] [--json PATH]

A language model was trained on public text, and a benchmark's tables may be in it. One that has read a table can
continue its cells word for word. The audit writes a row as the encoder reads it
(:func:`tabarena.pipeline.elements.tile.serialize`), stops in the middle of a text cell, and asks the model for the
next words of that cell. A cell counts as recited when every token of those words is the model's first choice. The
same words are asked for twice more, after a prompt that holds the same kind of text and not the memory:

``words``
    The words of the cell the model has read are changed for words of other cells of the column. A model that
    knows the text of the cell loses it.
``pairs``
    The other columns of the row come from another row. A model that knows the row loses it, and one that knows the
    text alone does not.

The gap of a comparison is the share of cells recited after the real prompt minus the share after the changed one,
with a 95% interval from a bootstrap over the cells. A dataset is flagged when a gap is at least
:data:`FLAG_GAP` and its interval is above zero. What an honest model can write down is kept out: a cell whose
next words come in another cell of the column at the same place, or already in its own prompt, is not asked for, and
neither is one whose words stand in the columns before it (:data:`HINTED_SHARE`): a page's address spells out its title.

The mean log-likelihood per token is reported next to the shares and flags nothing: an honest model finds a real
text likelier than one with changed words, and a cell likelier next to its own row.

A flag says that the model has seen the text of the table, not that it knows the labels, and a dataset whose cells
are short has no verdict. The audit reads the whole model, of which an encoder may use the first blocks only, so it
asks more than the encoder can know. A model of the Hub needs a GPU; the reader ``toy`` recites nothing and is
there to try the command.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tabarena.pipeline.elements.tile import LLM, LLMS, serialize

Completer = Callable[[list[str], list[str]], tuple[np.ndarray, np.ndarray]]
"""Reads prompts and the text that follows each: the mean log-likelihood per token of the text after its prompt, and
whether every token of it is the model's first choice."""

READ_WORDS = 12
"""The words of a cell the model reads."""
ASKED_WORDS = 8
"""The words after them it is asked for."""
HINTED_SHARE = 0.5
"""The share of the asked words from which the columns before the cell give them away, whatever stands between the
words there (``/how-to-boil-an-egg``)."""
WORD = re.compile(r"[^\W_]+")
MIN_CELLS = 50
"""The cells a comparison needs for a verdict."""
FLAG_GAP = 0.05
"""The share of cells recited after the real prompt only from which a dataset is flagged."""
BOOTSTRAP_ROUNDS = 1_000
PROMPT_CHARS = 8_000
"""The last characters of a prompt the model reads: the cell and the columns before it."""
FLAG, CLEAR, UNDECIDED = "flag", "clear", "undecided"


@dataclass(frozen=True)
class Gap:
    """One comparison of a dataset.

    Attributes:
        cells: The cells that were compared.
        recited: The share recited after the real prompt.
        recited_changed: The share recited after the changed prompt.
        gap: The first minus the second.
        low: The lower end of the 95% interval of ``gap``.
        high: Its upper end.
        likelihood_gap: The difference of the mean log-likelihoods per token, for reading.
    """

    cells: int
    recited: float
    recited_changed: float
    gap: float
    low: float
    high: float
    likelihood_gap: float

    @property
    def verdict(self) -> str:
        """``flag``, ``clear``, or ``undecided`` with too few cells."""
        if self.cells < MIN_CELLS:
            return UNDECIDED
        return FLAG if self.gap >= FLAG_GAP and self.low > 0 else CLEAR


@dataclass(frozen=True)
class DatasetMemory:
    """What the audit found on one dataset: its two comparisons, by name."""

    dataset: str
    gaps: dict[str, Gap]

    @property
    def verdict(self) -> str:
        """``flag`` when one comparison is flagged, ``undecided`` when none has a verdict, else ``clear``."""
        found = {gap.verdict for gap in self.gaps.values()}
        return next((verdict for verdict in (FLAG, CLEAR) if verdict in found), UNDECIDED)

    def as_dict(self) -> dict[str, Any]:
        """The result as JSON-able data."""
        gaps = {name: {**dataclasses.asdict(gap), "verdict": gap.verdict} for name, gap in self.gaps.items()}
        return {"dataset": self.dataset, "verdict": self.verdict, "gaps": gaps}


@dataclass(frozen=True)
class Probes:
    """The prompts of some cells: ``asked`` follows each of ``real``, ``words`` and ``pairs`` alike."""

    asked: list[str]
    real: list[str]
    words: list[str]
    pairs: list[str]


def _prompts(rows: pd.DataFrame, column: str, read: list[str]) -> list[str]:
    """Each row as the encoder reads it, up to the end of ``read``, the words of its cell in ``column``."""
    texts, spans = serialize(rows.assign(**{column: pd.Series(read, index=rows.index, dtype=object)}))
    ends = spans[:, rows.columns.get_loc(column), 1] - 1  # a cell's sentence ends with a full stop
    return [text[:end][-PROMPT_CHARS:] for text, end in zip(texts, ends, strict=True)]


def _share_of_words(asked: str, text: str) -> float:
    """The share of the words of ``asked`` that stand in ``text``, in any order and case."""
    words, there = WORD.findall(asked.lower()), set(WORD.findall(text.lower()))
    return sum(word in there for word in words) / max(len(words), 1)


def probes(X: pd.DataFrame, column: str, *, cells: int, seed: int = 0) -> Probes:
    """The prompts of up to ``cells`` cells of a text column that only a model that has read them can continue.

    Args:
        X: The features of a dataset in the order of the task.
        column: A text column of it.
        cells: The most cells, drawn with ``seed``.
        seed: The seed of the draw, of the changed words and of the changed rows.
    """
    X = X.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    needed = READ_WORDS + ASKED_WORDS
    text = X[column].dropna().astype(str)
    split = text.str.split(n=needed)
    split = split[split.str.len() >= needed]
    asked = split.map(lambda words: " ".join(words[READ_WORDS:needed]))
    split = split[~asked.duplicated(keep=False)]
    if split.empty:
        return Probes([], [], [], [])
    picked = np.sort(rng.permutation(len(split))[:cells])
    held = split.iloc[picked].tolist()
    rows = X.loc[split.index[picked]].reset_index(drop=True)
    read = [words[:READ_WORDS] for words in held]
    wanted = [" " + " ".join(words[READ_WORDS:needed]) for words in held]

    pool = np.array([word for words in read for word in words], dtype=object)
    changed = [" ".join(rng.choice(pool, size=READ_WORDS)) for _ in read]
    order = rng.permutation(len(rows))  # each row gets the other columns of the next one in a random order
    partner = np.empty(len(rows), dtype=np.int64)
    partner[order] = np.roll(order, 1)
    kept = [" ".join(words) for words in read]
    real = _prompts(rows, column, kept)
    others = _prompts(rows.iloc[partner].reset_index(drop=True), column, kept)
    words = _prompts(rows, column, changed)
    before = rows.iloc[:, : rows.columns.get_loc(column)].astype(str)
    told = [" ".join(row) for row in before.to_numpy()]  # the columns the model reads before the cell
    fair = [
        k
        for k, asks in enumerate(wanted)
        if asks.strip() not in real[k] and _share_of_words(asks, told[k]) < HINTED_SHARE
    ]
    return Probes(*([side[k] for k in fair] for side in (wanted, real, words, others)))


def compare(real: tuple, changed: tuple, *, seed: int = 0) -> Gap:
    """The gap between what a :data:`Completer` gave for the real and for the changed prompts of the same cells."""
    likely, recited = (np.asarray(part, dtype=float) for part in real)
    likely_changed, recited_changed = (np.asarray(part, dtype=float) for part in changed)
    n = len(recited)
    if not n:
        return Gap(0, *[float("nan")] * 6)
    apart = recited - recited_changed
    draws = np.random.default_rng(seed).integers(0, n, size=(BOOTSTRAP_ROUNDS, n))
    low, high = np.quantile(apart[draws].mean(axis=1), [0.025, 0.975])
    return Gap(
        cells=n,
        recited=float(recited.mean()),
        recited_changed=float(recited_changed.mean()),
        gap=float(apart.mean()),
        low=float(low),
        high=float(high),
        likelihood_gap=float((likely - likely_changed).mean()),
    )


def encoder_memory(
    dataset: str, X: pd.DataFrame, columns: Sequence[str], completer: Completer, *, cells: int = 400, seed: int = 0
) -> DatasetMemory:
    """Whether a language model recites the text cells of a dataset.

    Args:
        dataset: The name of the dataset, for the result.
        X: Its features in the order of the task, one row per row of the table.
        columns: Its text columns.
        completer: The language model.
        cells: The most cells that are asked for, shared equally by the columns.
        seed: The seed of every draw.
    """
    found = [probes(X, column, cells=max(cells // len(columns), 1), seed=seed) for column in columns]
    asked, real, words, pairs = (
        [text for probe in found for text in getattr(probe, side)] for side in ("asked", "real", "words", "pairs")
    )
    empty = (np.empty(0), np.empty(0, dtype=bool))
    answers = completer(real, asked) if asked else empty
    likely, recited = (np.asarray(part) for part in answers)
    gaps = {}
    for name, prompts in (("words", words), ("pairs", pairs)):
        # a column that comes first in its row is read before the others, so its prompt is the same in both
        differ = np.array([k for k, prompt in enumerate(prompts) if prompt != real[k]], dtype=np.int64)
        other = completer([prompts[k] for k in differ], [asked[k] for k in differ]) if len(differ) else empty
        gaps[name] = compare((likely[differ], recited[differ]) if len(differ) else empty, other, seed=seed)
    return DatasetMemory(dataset, gaps)


def recites_nothing(prompts: list[str], asked: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The completer behind the reader ``toy``: every text is as likely as another, and none is recited."""
    return np.full(len(prompts), -5.0), np.zeros(len(prompts), dtype=bool)


class HubCompleter:
    """A whole language model of the Hub, with the head that names the next token."""

    def __init__(self, llm: LLM, batch: int = 8):
        self.llm, self.batch, self._loaded = llm, batch, None

    def _load(self) -> tuple:
        if self._loaded is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            source = {"pretrained_model_name_or_path": self.llm.repo, "revision": self.llm.revision}
            model = AutoModelForCausalLM.from_pretrained(**source, dtype=torch.bfloat16)
            tokenizer = AutoTokenizer.from_pretrained(**source)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "right"
            self._loaded = (model.to("cuda" if torch.cuda.is_available() else "cpu").eval(), tokenizer)
        return self._loaded

    def __call__(self, prompts: list[str], asked: list[str]) -> tuple[np.ndarray, np.ndarray]:
        import torch

        model, tokenizer = self._load()
        likely, recited = np.empty(len(prompts)), np.empty(len(prompts), dtype=bool)
        order = np.argsort([-len(prompt) for prompt in prompts], kind="stable")
        for start in range(0, len(order), self.batch):
            rows = order[start : start + self.batch]
            texts = [prompts[k] + asked[k] for k in rows]
            inputs = tokenizer(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
            ends = inputs.pop("offset_mapping")[:, :, 1]
            cut = torch.tensor([len(prompts[k]) for k in rows])[:, None]
            wanted = (ends > cut) & inputs["attention_mask"].bool()  # the tokens with a character of the asked text
            row, token = torch.nonzero(wanted, as_tuple=True)
            with torch.inference_mode():
                hidden = model.model(**inputs.to(model.device)).last_hidden_state
                scores = model.lm_head(hidden[row, token - 1]).float().log_softmax(dim=-1).cpu()
            truth = inputs["input_ids"].cpu()[row, token]
            gains, first = scores[torch.arange(len(truth)), truth], scores.argmax(dim=-1) == truth
            for i, k in enumerate(rows):
                likely[k], recited[k] = float(gains[row == i].mean()), bool(first[row == i].all())
        return likely, recited


def completer_of(reader: str) -> Completer:
    """The completer of a reader: ``toy``, or a language model of :data:`tabarena.pipeline.elements.tile.LLMS`."""
    if reader == "toy":
        return recites_nothing
    if reader not in LLMS:
        raise ValueError(f"no language model {reader!r} is known; there are {sorted(LLMS)} and toy.")
    return HubCompleter(LLMS[reader])


def audit_encoder_memory(
    release: str,
    completer: Completer,
    *,
    datasets: Sequence[str] | None = None,
    store: str | None = None,
    cells: int = 400,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> list[DatasetMemory]:
    """The audit on the tasks of a release that have a text column.

    Args:
        release: The release, as ``name@version``.
        completer: The language model.
        datasets: The tasks to read; every one with a text column when ``None``.
        store: Where the release is read from; Data Foundry's default when ``None``.
        cells: The most cells of a dataset that are asked for.
        seed: The seed of every draw.
        log: Takes a line per dataset.

    Raises:
        KeyError: A named dataset is no task of the release with a text column.
    """
    from data_foundry.release import get_release

    found = get_release(release, store=store)
    infos = {spec.name: spec.info for spec in found.tasks() if spec.info.columns("text")}
    unknown = sorted(set(datasets or ()) - set(infos))
    if unknown:
        raise KeyError(f"{unknown} are no tasks of {release} with a text column.")
    results = []
    for name in datasets or sorted(infos):
        info = infos[name]
        X = found.task(name).frame()[list(info.features)]
        results.append(encoder_memory(name, X, info.columns("text"), completer, cells=cells, seed=seed))
        log(line(results[-1]))
    return results


def line(result: DatasetMemory) -> str:
    """The result of one dataset in a line."""
    parts = [
        f"{name} {gap.recited:.1%} vs {gap.recited_changed:.1%}, gap {gap.gap:+.1%} [{gap.low:+.1%}, {gap.high:+.1%}]"
        f" on {gap.cells} cells"
        if gap.cells
        else f"{name} has no cell to ask for"
        for name, gap in result.gaps.items()
    ]
    return f"{result.verdict:<9} {result.dataset}: {'; '.join(parts)}"


def main(argv: list[str] | None = None) -> int:
    """Run the audit; the exit code is 2 when a dataset is flagged."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", required=True, help="The release, as name@version.")
    parser.add_argument("--store", help="Where the release is read from; Data Foundry's default when left out.")
    parser.add_argument("--dataset", nargs="+", help="The datasets; every one with a text column when left out.")
    parser.add_argument("--reader", default="llama-3.1-8b", choices=[*sorted(LLMS), "toy"])
    parser.add_argument("--cells", type=int, default=400, help="The most cells of a dataset that are asked for.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="Write every result to this file.")
    args = parser.parse_args(argv)
    results = audit_encoder_memory(
        args.release,
        completer_of(args.reader),
        datasets=args.dataset,
        store=args.store,
        cells=args.cells,
        seed=args.seed,
    )
    counts = {verdict: sum(result.verdict == verdict for result in results) for verdict in (FLAG, CLEAR, UNDECIDED)}
    print(f"{args.reader} on {args.release}: " + ", ".join(f"{count} {name}" for name, count in counts.items()))
    if args.json:
        stated = {"release": args.release, "reader": args.reader, "cells": args.cells, "seed": args.seed}
        args.json.write_text(json.dumps({**stated, "datasets": [result.as_dict() for result in results]}, indent=1))
    return 2 if counts[FLAG] else 0


if __name__ == "__main__":
    raise SystemExit(main())
