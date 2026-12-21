"""TILE as a feature step: the serialization, the cells of a row, the reduction of a split, and their cache."""

from __future__ import annotations

import dataclasses
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from tabarena.pipeline import (
    DEFAULT_FEATURES,
    Cells,
    FeatureCache,
    TileCells,
    TileText,
    build_cell_entries,
    build_split_entries,
    from_ref,
    ref_of,
)
from tabarena.pipeline.checks import check_feature_step
from tabarena.pipeline.elements import tile
from tabarena.pipeline.feature_cache import SECONDS_KEY
from tests.tabarena.pipeline.toy import as_test, rows_of, toy_data

from .test_features import _frame

WIDTH = 12
READER = "test-reader"


class _Reader:
    """A reader without weights: a state per character that has seen the characters before it in its text."""

    def __init__(self):
        self.read: list[str] = []

    def __call__(self, texts: list[str], spans: np.ndarray) -> np.ndarray:
        self.read += texts
        out = np.zeros((spans.shape[1], len(texts), WIDTH), dtype=np.float32)
        for i, text in enumerate(texts):
            codes = np.array([ord(c) for c in text], dtype=np.float64)
            own = np.sin(np.outer(codes + 1, np.arange(1, WIDTH + 1)) * 0.37)
            seen = np.cumsum(own, axis=0) / np.arange(1, len(codes) + 1)[:, None]
            states = own + 0.5 * seen
            for j, (first, end) in enumerate(spans[i]):
                out[j, i] = states[first:end].mean(axis=0)
        return out


@pytest.fixture
def reader():
    one = _Reader()
    tile.set_reader(READER, one)
    yield one
    tile.set_reader(READER, None)


STEP = TileText(cells=TileCells(llm=READER), n_components=4, window=None)
KEY = {"dataset": "toy", "data_fp": "d1", "fit_key": "k1", "repeat": 0, "fold": 2}


def test_a_row_is_one_sentence_per_cell_in_the_order_of_its_columns():
    X = pd.DataFrame(
        {
            "first_name": pd.Series(["Ada", None, "  "], dtype="string"),
            "age": [3.5, 2.0, np.nan],
            "note": pd.Series(["two\nlines\tand a tab", "ends in a space ", "plain"], dtype="string"),
            "level": pd.Categorical(["low", None, "high"]),
        }
    )
    texts, spans = tile.serialize(X)
    assert texts == [
        "The first name is Ada. The age is 3.5. The note is two lines and a tab. The level is low.",
        "The first name is NaN. The age is 2.0. The note is ends in a space. The level is NaN.",
        "The first name is NaN. The age is NaN. The note is plain. The level is high.",
    ]
    assert spans.shape == (3, 4, 2)
    assert [texts[0][a:b] for a, b in spans[0]] == texts[0].replace(". The", ".|The").split("|")
    assert texts[1][slice(*spans[1, 2])] == "The note is ends in a space."


def test_the_reduction_equals_a_standard_scaler_and_a_pca_per_column(reader):
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"note": pd.Series(["x"] * 400, dtype="string")})
    info = toy_data(X).info
    for rows, width in ((400, 9), (20, 40)):  # more rows than dimensions, and fewer
        block = (rng.normal(size=(rows, width)) * rng.uniform(0.1, 30, width)).astype(np.float16)
        block[:, 3] = 2.5  # a dimension that does not vary
        cells, frame = Cells({"note": block}), X.iloc[:rows]
        out = STEP.transform(frame, STEP.fit(frame, info, cells=cells), cells=cells)
        reference = make_pipeline(StandardScaler(), PCA(4, svd_solver="full")).fit_transform(block.astype(np.float64))
        assert list(out.columns) == ["note.0", "note.1", "note.2", "note.3"] and out.dtypes.eq("float32").all()
        np.testing.assert_allclose(out.to_numpy(), reference, rtol=1e-4, atol=1e-4)

    # fewer distinct cells than components: the components without variance are zeros, not rounding noise
    few = Cells({"note": np.resize(rng.normal(size=(3, 9)).astype(np.float16), (400, 9))})
    out = STEP.transform(X, STEP.fit(X, info, cells=few), cells=few)
    assert (out[["note.2", "note.3"]] == 0).all().all() and out["note.0"].std() > 0.1


def test_the_window_sets_the_components_per_column_as_tile_does():
    def info(text: int, others: int) -> SimpleNamespace:
        kinds = {"text": [f"t{i}" for i in range(text)]}
        return SimpleNamespace(features=[*kinds["text"], *range(others)], columns=lambda kind: kinds.get(kind, []))

    windowed, flat = TileText(), TileText(window=None)
    assert windowed.window == (200, 800), "the window of a tabular foundation model is the default"
    assert flat.components(info(29, 706)) == 30  # without a window: 30 for every column
    assert windowed.components(info(2, 10)) == 95  # below the window: up to its lower bound, less the other features
    assert windowed.components(info(8, 6)) == 30  # 240 and 6 others are inside
    assert windowed.components(info(19, 21)) == 30  # 570 and 21 others are inside
    assert windowed.components(info(29, 706)) == 3  # the other features leave room for 94
    assert windowed.components(info(27, 900)) == 1  # at least one per column
    assert windowed.width(info(29, 706)) == 87 and flat.width(info(4, 2)) == 120
    assert from_ref(ref_of(windowed)) == windowed
    stored = from_ref(json.loads(json.dumps(dataclasses.asdict(ref_of(windowed)))))  # a record holds a list
    assert stored.components(info(29, 706)) == 3 and ref_of(stored.cells).params == {"llm": "llama-3.1-8b"}


def test_the_tile_step_passes_the_suite(reader):
    check_feature_step(STEP, [toy_data(_frame())])


def test_cells_are_of_a_row_alone_and_the_reduction_is_of_the_train_rows_alone(reader, tmp_path):
    train = toy_data(_frame(300))
    steps = DEFAULT_FEATURES.swap("text", STEP)
    fit_rows, test_rows = rows_of(train, np.arange(200)), as_test(rows_of(train, np.arange(200, 300)))

    # the cells of a row are the same whatever rows it is encoded with, and they read the whole row
    encoder, read = STEP.encoder(), list(train.info.features)
    whole = encoder.encode(train.X[read], ["note"])["note"]
    np.testing.assert_array_equal(encoder.encode(train.X.iloc[150:250][read], ["note"])["note"], whole[150:250])
    other_context = train.X[read].assign(num=train.X["num"] + 1.0)
    assert not np.allclose(encoder.encode(other_context, ["note"])["note"], whole)

    # without stored cells, a fit reads its train rows and nothing else; the test rows are read when transformed
    reader.read.clear()
    fitted, out = steps.fit_transform(fit_rows)
    assert len(reader.read) == 200 and set(reader.read) == set(tile.serialize(fit_rows.X[read])[0])
    plain_test = fitted.transform(test_rows)
    assert len(reader.read) == 300

    # the cells of the dataset are built once, for every row and without a split
    cells = tmp_path / "cells"
    builder = FeatureCache(None, tmp_path / "hub", cells=cells).bound(**KEY)
    written, done = build_cell_entries(steps, builder, train.X, train.info)
    assert written.startswith("text_tile_cells@1-") and written.endswith("/toy/d1/cells-note/0000000000.npy")
    assert done.endswith("/toy/d1/cells.json")
    np.testing.assert_array_equal(np.load(cells / written), whole)
    other_split = FeatureCache(None, tmp_path / "hub", cells=cells).bound(**{**KEY, "repeat": 1, "fold": 0})
    assert build_cell_entries(steps, other_split, train.X, train.info) == []

    # a fit that reads the stored cells gives what the fit on the train rows alone gave: no other row is in it
    reader.read.clear()
    stored_fit, stored_out = steps.fit_transform(fit_rows, cache=builder)
    assert reader.read == [] and stored_fit.cache_use["text"] == "miss"
    pd.testing.assert_frame_equal(stored_out.X, out.X)
    pd.testing.assert_frame_equal(stored_fit.transform(test_rows).X, plain_test.X)
    array = np.lib.format.open_memmap(cells / written, mode="r+")
    array[200:] = 0  # other cells for every row outside the fit
    array.flush()
    moved_fit, moved_out = steps.fit_transform(fit_rows, cache=builder)
    pd.testing.assert_frame_equal(moved_out.X, out.X)
    assert not moved_fit.transform(test_rows).X.equals(plain_test.X)  # the rows outside the fit are read later


def test_split_entries_are_built_from_the_cells_and_read_without_them(reader, tmp_path):
    train = toy_data(_frame(300))
    steps = DEFAULT_FEATURES.swap("text", STEP)
    fit_rows, test_rows = rows_of(train, np.arange(200)), as_test(rows_of(train, np.arange(200, 300)))
    plain_fit, plain = steps.fit_transform(fit_rows)
    plain_test = plain_fit.transform(test_rows)

    hub, cells = tmp_path / "hub", tmp_path / "cells"
    builder = FeatureCache(None, hub, cells=cells).bound(**KEY)
    build_cell_entries(steps, builder, train.X, train.info)
    stated = json.loads(next(cells.glob("*/toy/d1/cells.json")).read_text())
    assert stated["rows"] == 300 and stated["columns"] == ["note"] and stated["seconds_per_row"] > 0
    reader.read.clear()
    (written,) = build_split_entries(steps, builder, fit_rows, test_rows)
    assert written.startswith("text_tile@1-") and "/toy/k1/r0_f2-" in written and reader.read == []
    seconds = json.loads(pq.read_schema(hub / written).metadata[SECONDS_KEY])
    # a run is charged the encoder's seconds for its rows, although the builder read them from the cells
    assert seconds["train"] >= 200 * stated["seconds_per_row"] and seconds["test"] >= 100 * stated["seconds_per_row"]
    assert not list(hub.rglob("*.npy")), "the cells are no entry of the cache: no run reads them"

    # a run reads the entry of its split and needs neither the cells nor the model
    tile.set_reader(READER, None)
    run = FeatureCache(str(hub), tmp_path / "local", mode="require").bound(**KEY)
    fitted, out = steps.fit_transform(fit_rows, cache=run)
    assert fitted.cache_use["text"] == "hit"
    pd.testing.assert_frame_equal(out.X, plain.X)
    pd.testing.assert_frame_equal(fitted.transform(test_rows).X, plain_test.X)

    # another width (the window of another method) is another entry per split, from the same cells
    tile.set_reader(READER, reader)
    wider = DEFAULT_FEATURES.swap("text", dataclasses.replace(STEP, n_components=6))
    (second,) = build_split_entries(wider, builder, fit_rows, test_rows)
    assert second != written and reader.read == [] and len(list(cells.rglob("*.npy"))) == 1
    assert pq.read_table(hub / second).num_columns == pq.read_table(hub / written).num_columns + 2


def test_a_build_of_cells_goes_on_where_it_stopped_on_any_machine(reader, tmp_path, monkeypatch):
    from tabarena.pipeline import feature_cache

    monkeypatch.setattr(feature_cache, "CELL_BLOCK", 100)
    train = toy_data(_frame(300))
    steps = DEFAULT_FEATURES.swap("text", STEP)
    first, second = tmp_path / "first", tmp_path / "second"
    cache = FeatureCache(None, tmp_path / "hub", cells=first).bound(**KEY)

    def stop_at_the_third(line: str) -> None:
        if "rows 200" in line:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        build_cell_entries(steps, cache, train.X, train.info, say=stop_at_the_third)
    whole_files = sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file())
    assert [name.rsplit("/toy/d1/")[-1] for name in whole_files if "/toy/" in name] == [
        "block-0000000000.json",
        "block-0000000100.json",
        "cells-note/0000000000.npy",
        "cells-note/0000000100.npy",
    ]
    assert cache.cells(STEP.encoder(), ["note"]) is None, "a dataset that is not done is not read"

    # another machine that holds the whole files goes on at the third block; a block without its array is redone
    shutil.copytree(first, second)
    next(second.rglob("cells-note/0000000100.npy")).unlink()
    reader.read.clear()
    other = FeatureCache(None, tmp_path / "hub", cells=second).bound(**KEY)
    written = build_cell_entries(steps, other, train.X, train.info)
    assert len(reader.read) == 200 and [name.rsplit("/")[-1] for name in written] == [
        "0000000100.npy",
        "0000000200.npy",
        "cells.json",
    ]
    whole = STEP.encoder().encode(train.X[list(train.info.features)], ["note"])["note"]
    (stored,), seconds = other.cells(STEP.encoder(), ["note"])[0].values(), other.cells(STEP.encoder(), ["note"])[1]
    assert stored.shape == whole.shape and seconds > 0
    np.testing.assert_array_equal(stored[:], whole)
    rows = np.array([250, 3, 199, 100, 3])  # any rows in any order, as a split asks for them
    np.testing.assert_array_equal(stored[rows], whole[rows])
    assert not list(second.rglob("*.part"))

    next(second.rglob("cells-note/0000000200.npy")).unlink()  # a folder that was not copied whole is not read
    with pytest.raises(FileNotFoundError):
        other.cells(STEP.encoder(), ["note"])


@pytest.mark.network
def test_the_hub_reader_pools_the_states_of_the_block_it_is_cut_at():
    """A tiny random Llama on the CPU: batches, padding and the cut give what one row at a time gives."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    repo, revision = "hf-internal-testing/tiny-random-LlamaForCausalLM", "9fb191250dd56d0ba7ec9785a025ed29c03d5998"
    rng = np.random.default_rng(0)
    words = ["red", "Ford F-150", "new york", "naïve café", "a_b", "trailing ", "", "long " * 30]
    X = pd.DataFrame(
        {
            "car_name": pd.Series(rng.choice(words, 24), dtype="string"),
            "price": rng.normal(1000, 300, 24),
            "note": pd.Series(rng.choice(words, 24), dtype="string"),
        }
    )
    texts, spans = tile.serialize(X)
    full = transformers.AutoModel.from_pretrained(repo, revision=revision, dtype=torch.bfloat16).eval()
    full.norm = torch.nn.Identity()  # the state of the last block as that of every other: without the final norm
    tokenizer = transformers.AutoTokenizer.from_pretrained(repo, revision=revision)
    for kept in (1, full.config.num_hidden_layers):
        reader = tile.HubReader(tile.LLM(repo, revision, kept), max_tokens=300)  # several rows to a batch, padded
        pooled = reader(texts, spans[:, [0, 2]])
        assert pooled.shape == (2, 24, full.config.hidden_size) and pooled.dtype == np.float32
        for i, text in enumerate(texts):
            inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
            offsets = inputs.pop("offset_mapping")[0].numpy()
            with torch.inference_mode():
                states = full(**inputs, output_hidden_states=True).hidden_states[kept][0].float().numpy()
            for at, column in enumerate((0, 2)):
                first, end = spans[i, column]
                inside = (offsets[:, 0] < end) & (offsets[:, 1] > first) & (offsets[:, 1] > offsets[:, 0])
                assert inside.any() and not inside[0], "a cell has tokens, and the start token is in none"
                np.testing.assert_allclose(pooled[at, i], states[inside].mean(axis=0), rtol=0.05, atol=0.02)


@pytest.mark.network
def test_a_build_of_cells_reads_the_model_from_the_mirror_with_the_hub_offline(tmp_path, monkeypatch):
    """The files the encoder declares are all the reader loads: a machine without the Hub builds the cells."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    tiny = tile.LLM("hf-internal-testing/tiny-random-LlamaForCausalLM", "9fb191250dd56d0ba7ec9785a025ed29c03d5998", 1)
    monkeypatch.setitem(tile.LLMS, "tiny", tiny)
    step = TileText(cells=TileCells(llm="tiny"), n_components=4, window=None)
    (declared,) = step.encoder().weights()
    assert (declared.repo, declared.commit, declared.refs) == (tiny.repo, tiny.revision, ())
    train, hub = toy_data(_frame(60)), tmp_path / "mirror" / "hub"
    cache = FeatureCache(None, tmp_path / "features", cells=tmp_path / "cells").bound(**KEY)
    try:
        build_cell_entries(DEFAULT_FEATURES.swap("text", step), cache, train.X, train.info, hub=hub)
        assert declared.fetched(hub), "the commit is in the mirror, and the model was loaded from there"
        (stored,) = cache.cells(step.encoder(), ["note"])[0].values()
    finally:
        tile.set_reader("tiny", None)
    online = tile.HubReader(tiny)(*_texts_and_spans(train, "note"))[0]
    np.testing.assert_array_equal(stored[:], online.astype(np.float16))


def _texts_and_spans(train, column):
    X = train.X[list(train.info.features)]
    texts, spans = tile.serialize(X)
    return texts, spans[:, [X.columns.get_loc(column)]]
