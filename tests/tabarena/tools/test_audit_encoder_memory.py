"""The memory audit of a text encoder's language model, with completers that know what a test lets them know."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tabarena.pipeline.elements.tile import LLMS
from tabarena.tools.audit_encoder_memory import (
    ASKED_WORDS,
    CLEAR,
    FLAG,
    MIN_CELLS,
    READ_WORDS,
    UNDECIDED,
    HubCompleter,
    completer_of,
    encoder_memory,
    main,
    probes,
    recites_nothing,
)


def table(rows: int = 120, seed: int = 0) -> pd.DataFrame:
    """Rows of a number, a category and a text of 24 words that occur in no other row's text at the same place."""
    rng = np.random.default_rng(seed)
    texts = [" ".join(f"w{word}" for word in rng.integers(0, 5_000, size=24)) for _ in range(rows)]
    return pd.DataFrame({"age": np.arange(rows), "city": [f"town{i % 7}" for i in range(rows)], "review": texts})


class Memorized:
    """A completer that knows a table: it recites a cell whose read words, and with ``row`` whose age, it is shown."""

    def __init__(self, X: pd.DataFrame, *, row: bool = False):
        self.known = {}
        for age, text in zip(X["age"], X["review"], strict=True):
            words = text.split()
            shown = f"The review is {' '.join(words[:READ_WORDS])}"
            self.known[" " + " ".join(words[READ_WORDS : READ_WORDS + ASKED_WORDS])] = (
                shown,
                f"The age is {age}. " if row else "",
            )

    def __call__(self, prompts, asked):
        hit = [
            text in self.known and prompt.endswith(self.known[text][0]) and self.known[text][1] in prompt
            for prompt, text in zip(prompts, asked, strict=True)
        ]
        return np.where(hit, -0.1, -5.0), np.array(hit, dtype=bool)


def test_a_model_that_recites_nothing_is_clear():
    found = encoder_memory("toy", table(), ["review"], recites_nothing)
    assert found.verdict == CLEAR
    assert {name: (gap.cells, gap.gap) for name, gap in found.gaps.items()} == {
        "words": (120, 0.0),
        "pairs": (120, 0.0),
    }


def test_a_model_that_writes_every_text_down_whatever_it_reads_is_clear():
    """What is as easy after the changed prompt is no memory of the cell."""

    def fluent(prompts, asked):
        return np.full(len(prompts), -0.1), np.ones(len(prompts), dtype=bool)

    assert encoder_memory("toy", table(), ["review"], fluent).verdict == CLEAR


def test_a_model_that_knows_the_texts_is_flagged_by_the_changed_words():
    X = table()
    found = encoder_memory("toy", X, ["review"], Memorized(X))
    words, pairs = found.gaps["words"], found.gaps["pairs"]
    assert found.verdict == FLAG == words.verdict and words.gap == 1.0 and words.likelihood_gap > 4
    assert pairs.verdict == CLEAR and pairs.recited == pairs.recited_changed == 1.0, "it knows the text, not the row"


def test_a_model_that_knows_the_rows_is_flagged_by_the_pairs():
    X = table()
    found = encoder_memory("toy", X, ["review"], Memorized(X, row=True))
    assert found.gaps["pairs"].verdict == FLAG and found.gaps["pairs"].recited_changed == 0.0


def test_a_few_known_cells_are_no_flag_and_a_share_of_them_is():
    X = table(400)
    assert encoder_memory("toy", X, ["review"], Memorized(X.iloc[:8])).verdict == CLEAR
    found = encoder_memory("toy", X, ["review"], Memorized(X.iloc[:60]))
    gap = found.gaps["words"]
    assert found.verdict == FLAG and 0 < gap.low < gap.gap < gap.high < 0.25


def test_too_few_cells_have_no_verdict():
    X = table(MIN_CELLS - 1)
    assert encoder_memory("toy", X, ["review"], Memorized(X)).verdict == UNDECIDED
    short = X.assign(review="too short to ask for")
    found = encoder_memory("toy", short, ["review"], Memorized(X))
    assert found.verdict == UNDECIDED and found.gaps["words"].cells == 0


def test_a_text_that_comes_first_in_its_row_has_no_pairs():
    X = table()[["review", "age"]]
    found = encoder_memory("toy", X, ["review"], Memorized(X))
    assert found.gaps["pairs"].cells == 0 and found.verdict == FLAG


def test_the_prompts_are_the_rows_as_the_encoder_reads_them_and_leave_out_what_can_be_copied():
    X = table(60)
    words = X["review"].str.split()
    X.loc[0, "review"] = " ".join(words[0][:READ_WORDS] + words[1][READ_WORDS:])  # the same next words as row 1
    X.loc[2, "review"] = " ".join(["one", "two"] * 12)  # its next words are in its own prompt
    X.loc[3, "review"] = None
    X.index = [7] * len(X)  # a frame may repeat its index
    probe = probes(X, "review", cells=1_000)
    assert len(probe.asked) == 60 - 4
    fifth = probe.asked.index(" " + " ".join(words[5][READ_WORDS : READ_WORDS + ASKED_WORDS]))
    start = "The age is 5. The city is town5. The review is "
    assert probe.real[fifth] == start + " ".join(words[5][:READ_WORDS])
    assert probe.words[fifth].startswith(start) and probe.words[fifth] != probe.real[fifth]
    assert probe.pairs[fifth].endswith(" ".join(words[5][:READ_WORDS])) and not probe.pairs[fifth].startswith(start)
    assert probes(X, "review", cells=10).asked == probes(X, "review", cells=10).asked
    assert len(probes(X, "review", cells=10).asked) <= 10


def test_a_text_that_the_columns_before_it_spell_out_is_not_asked_for():
    """The address of a page often holds its title with hyphens, which a model copies without knowing the page."""
    X = table()
    slugs = ["/" + "-".join(text.split()[READ_WORDS : READ_WORDS + ASKED_WORDS]).upper() for text in X["review"]]
    half = [slug if i % 2 else "/index" for i, slug in enumerate(slugs)]
    assert len(probes(X.assign(url=half)[["url", "review"]], "review", cells=400).asked) == 60
    assert len(probes(X.assign(url=half)[["review", "url"]], "review", cells=400).asked) == 120, "read after the cell"
    assert encoder_memory("toy", X.assign(url=half)[["age", "url", "review"]], ["review"], Memorized(X)).verdict == FLAG


@pytest.fixture
def released(monkeypatch):
    """A release of one task with a text column and one without."""
    X = table()

    def task(name: str, text: list[str]):
        info = SimpleNamespace(features=list(X.columns), columns=lambda kind: text if kind == "text" else [])
        return SimpleNamespace(name=name, info=info, frame=lambda: X.assign(label=1))

    tasks = {"reviews": task("reviews", ["review"]), "numbers": task("numbers", [])}
    found = SimpleNamespace(tasks=lambda: list(tasks.values()), task=tasks.__getitem__)
    monkeypatch.setattr("data_foundry.release.get_release", lambda release, store=None: found)
    return X


def test_the_command_reads_the_tasks_with_a_text_column(released, tmp_path, capsys, monkeypatch):
    assert main(["--release", "Toy@1", "--reader", "toy", "--json", str(tmp_path / "out.json")]) == 0
    assert "toy on Toy@1: 0 flag, 1 clear, 0 undecided" in capsys.readouterr().out
    (entry,) = json.loads((tmp_path / "out.json").read_text())["datasets"]
    assert (entry["dataset"], entry["verdict"]) == ("reviews", "clear")

    monkeypatch.setattr("tabarena.tools.audit_encoder_memory.recites_nothing", Memorized(released))
    assert main(["--release", "Toy@1", "--reader", "toy", "--dataset", "reviews"]) == 2
    with pytest.raises(KeyError, match="numbers"):
        main(["--release", "Toy@1", "--reader", "toy", "--dataset", "numbers"])


def test_a_reader_is_a_language_model_of_tile_and_loads_nothing_before_it_is_asked():
    made = completer_of("llama-3.1-8b")
    assert isinstance(made, HubCompleter) and made.llm == LLMS["llama-3.1-8b"] and made._loaded is None
    with pytest.raises(ValueError, match="no language model"):
        completer_of("unknown")
    code = (
        "import sys, tabarena.tools.audit_encoder_memory\n"
        "assert not {'torch', 'transformers'} & set(sys.modules), 'imported with the tool'"
    )
    subprocess.run([sys.executable, "-P", "-c", code], check=True)  # noqa: S603


def test_the_hub_completer_scores_the_asked_tokens_only():
    """A tiny random model: the scores are those of the plain forward pass, one text at a time and unpadded."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    texts = ["the age is one and more", "it is"]
    asked = [" two three", " four"]
    vocab = {word: i for i, word in enumerate(["pad", *sorted(set(" ".join(texts + asked).split()))])}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="pad"))  # noqa: S106
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, padding_side="right")
    tokenizer.pad_token = "pad"  # noqa: S105
    config = transformers.LlamaConfig(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    completer = HubCompleter(LLMS["llama-3.1-8b"])
    completer._loaded = (model, tokenizer)
    likely, recited = completer(texts, asked)

    for k, (text, more) in enumerate(zip(texts, asked, strict=True)):
        ids = torch.tensor([[vocab[word] for word in (text + more).split()]])
        n = len(more.split())
        with torch.inference_mode():
            scores = model(ids).logits[0, -n - 1 : -1].log_softmax(dim=-1)
        truth = ids[0, -n:]
        assert likely[k] == pytest.approx(float(scores[torch.arange(n), truth].mean()), abs=1e-4)
        assert recited[k] == bool((scores.argmax(dim=-1) == truth).all())
