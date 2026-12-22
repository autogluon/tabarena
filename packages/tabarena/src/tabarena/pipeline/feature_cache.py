"""The feature cache: stored outputs of feature steps, with the seconds they took to compute.

Every path is derived from fingerprints, so an entry never changes once written. A run only reads; the two
``build_*`` functions write complete entries, which maintainers publish (:meth:`FeatureCache.publish`).

  <step>@<version>-<hash>/step.json                              parameters, steps before it, library versions
  <step>@.../<dataset>/<data_fp>/values-<column>.parquet         scope value: one row per distinct value
  <step>@.../<dataset>/<data_fp>/rows.parquet                    scope row: one row per dataset row
  <step>@.../<dataset>/<fit_key>/r<r>_f<f>-<rows hash>.parquet   scope split: the train and the test rows
  <step>@.../<dataset>/<fit_key>/r<r>_f<f>-<rows hash>-<context>.unused     scope split: a note that the
                                                                 sampler, the steps and the data seed the
                                                                 context names left no column of the step

The output of a row encoder (:class:`~tabarena.pipeline.elements.features.RowEncoder`) is kept in a folder of its
own, since it is what the split entries of a step are built from and no run reads it: per column one row per
dataset row, far larger than the entries, in one array per block of rows (:func:`build_cell_entries`).

  <encoder>@<version>-<hash>/encoder.json                        parameters, library versions
  <encoder>@.../<dataset>/<data_fp>/cells-<column>/<first row>.npy    the rows of one block, half precision
  <encoder>@.../<dataset>/<data_fp>/block-<first row>.json       a block that is done, and its seconds
  <encoder>@.../<dataset>/<data_fp>/cells.json                   the dataset is done: its columns, its blocks,
                                                                 the seconds per row, the machine
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import shutil
import time
from dataclasses import dataclass
from glob import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

import numpy as np
import pandas as pd

from tabarena.pipeline.element import ElementRef, ref_of
from tabarena.pipeline.elements.features import (
    FeatureStep,
    FeatureSteps,
    RowEncoder,
    _apply,
    _fit_one,
    _FittedStep,
    rows_hash,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from data_foundry.task import TaskInfo, TestData, TrainData

SECONDS_KEY = b"tabarena_seconds"
ENV_CELLS = "TABARENA_FEATURE_CELLS"
"""Names the folder with the output of row encoders, for a cache that is given none."""
CELL_BLOCK = 10_000
"""The rows a row encoder is given at once when the cells of a dataset are built."""
ROWS_HASH_CHARS = 16
"""The characters of a rows hash in the name of a split entry (:func:`tabarena.pipeline.elements.features.rows_hash`)."""
PUBLISH_TRIES = 5
"""How often a publish to the Hub starts over because someone else committed to the repository meanwhile."""


@dataclass(frozen=True)
class Hit:
    """The stored output of one step, as far as one lookup needs it."""

    tables: dict[str | None, pd.DataFrame]
    """Scope value: per column, the output by value. Other scopes: under ``None``, the output by row position."""
    seconds: dict
    """Scope split: ``fit``, ``train``, ``test``. Other scopes: ``per_item``, seconds per row or distinct value."""
    sha256: str

    def seconds_for(self, X: pd.DataFrame) -> dict:
        """What the entry says the step costs on the train rows ``X``: ``fit`` and ``train``.

        ``test`` is ``None``: rows given after the fit cost :meth:`test_seconds` once they are given.
        """
        if "per_item" not in self.seconds:
            return {"fit": self.seconds["fit"], "train": self.seconds["train"], "test": None}
        return {"fit": 0.0, "train": self.seconds["per_item"] * self._items(X), "test": None}

    def test_seconds(self, X: pd.DataFrame) -> float:
        """What the entry says the step costs on the rows ``X`` that are given after the fit."""
        if "per_item" not in self.seconds:
            return self.seconds["test"]
        return self.seconds["per_item"] * self._items(X)

    def _items(self, X: pd.DataFrame) -> int:
        return len(X) if None in self.tables else sum(X[col].nunique() for col in self.tables)

    def output(self, step: FeatureStep, X: pd.DataFrame) -> pd.DataFrame:
        """The step's output for the rows of ``X``; a value the entry does not hold is computed."""
        if None in self.tables:
            table = self.tables[None]
            if not X.index.isin(table.index).all():
                raise LookupError(f"The cache entry of {type(step).__name__} does not hold every row asked for.")
            return table.loc[X.index]
        parts = []
        for col, table in self.tables.items():
            keys = X[col].astype(object).where(X[col].notna(), None).map(lambda v: v if v is None else str(v))
            part = table.reindex(keys.to_numpy())
            part.index = X.index
            absent = ~keys.isin(table.index).to_numpy()
            if absent.any():
                part = part.astype(dict.fromkeys(part.columns[part.dtypes == "float32"], "float32"))
                part.loc[absent] = step.transform(X.loc[absent, [col]], None).to_numpy()
            parts.append(part)
        return pd.concat(parts, axis=1)


class FeatureCache:
    """Reads feature-step outputs from a local folder, then from the Hub repository or folder behind it.

    Args:
        hub: A Hugging Face dataset repository (``org/name``, or ``org/name@revision`` for a branch of it) or a
            folder with the same layout; ``None`` for none. A folder that does not exist yet is named by a path
            that starts with ``/``, ``~`` or ``.``; any other name that is no folder is a repository.
        local: The local folder; entries fetched from ``hub`` are kept here.
        mode: ``use`` reads what exists and ``off`` reads nothing. ``require`` makes a miss an error, so that
            no machine computes a cached step itself: every method then reads the same columns, with the seconds
            of the machine that built the entry.
        cells: The folder with the output of row encoders, outside ``local``: a run mirror is shipped whole to
            every worker, and the cells of a dataset are read only where split entries are built. The folder
            ``TABARENA_FEATURE_CELLS`` names when ``None``; without one a row encoder runs where it is asked.
    """

    def __init__(
        self,
        hub: str | None,
        local: str | os.PathLike,
        mode: Literal["use", "require", "off"] = "use",
        cells: str | os.PathLike | None = None,
    ):
        self.hub, self.local, self.mode = hub, Path(local).expanduser(), mode
        cells = cells or os.environ.get(ENV_CELLS)
        self.cells_folder = Path(cells).expanduser() if cells else None
        self.split: dict | None = None

    def bound(self, *, dataset: str, data_fp: str, fit_key: str, repeat: int, fold: int) -> FeatureCache:
        """The same cache for one outer split of one dataset."""
        out = FeatureCache(self.hub, self.local, self.mode, self.cells_folder)
        out.split = {"dataset": dataset, "data_fp": data_fp, "fit_key": fit_key, "repeat": repeat, "fold": fold}
        return out

    def cell_folder(self, encoder: RowEncoder) -> Path | None:
        """The folder of an encoder's output for the bound dataset; ``None`` without a folder or a dataset."""
        if self.cells_folder is None or self.split is None:
            return None
        return self.cells_folder / _root(encoder, []) / self.split["dataset"] / self.split["data_fp"]

    def cells(self, encoder: RowEncoder, columns: list[str]) -> tuple[dict[str, CellBlocks], float] | None:
        """The stored output of an encoder for the bound dataset, and the seconds per row it took.

        Each column reads as one array with one row per dataset row. ``None`` in mode ``off``, and while the
        dataset is not done or lacks a column: the encoder then runs where it is asked.

        Raises:
            LookupError: The files of a column do not hold the rows the dataset states.
        """
        folder = self.cell_folder(encoder)
        if self.mode == "off" or folder is None or not (folder / CELLS_DONE).exists():
            return None
        stated = json.loads((folder / CELLS_DONE).read_text())
        if not set(columns) <= set(stated["columns"]):
            return None
        arrays = {c: CellBlocks([_cell_file(folder, c, start) for start in stated["blocks"]]) for c in columns}
        if any(len(array) != stated["rows"] for array in arrays.values()):
            raise LookupError(f"The cells in {folder} do not hold the {stated['rows']:,} rows they state.")
        return arrays, float(stated["seconds_per_row"])

    def on_test_rows(self, test_rows_hash: str) -> FeatureCache:
        """The bound cache for a run that predicts a sample of the test side, named by the hash of its rows.

        A split entry holds the output of its step on the train rows of a fit and on the test rows of the split.
        The entries of a sampled test side hold the sampled rows only, and are named with their hash next to
        the hash of the train rows. Entries by value or by row are of the dataset, and stay the same.
        """
        out = FeatureCache(self.hub, self.local, self.mode, self.cells_folder)
        out.split = {**self.split, "test_rows": test_rows_hash}
        return out

    def paths(self, step: FeatureStep, columns: list[str], *, upstream: list[ElementRef], rows_hash: str) -> dict:
        """Per column (scope value) or under ``None``: the relative path of the entry, or ``{}`` when it has none."""
        if self.split is None or step.scope == "fold" or (upstream and step.scope != "split"):
            return {}
        s, root = self.split, _root(step, upstream)
        if step.scope == "split":
            rows = f"{rows_hash}-t{s['test_rows']}" if s.get("test_rows") else rows_hash
            return {None: f"{root}/{s['dataset']}/{s['fit_key']}/r{s['repeat']}_f{s['fold']}-{rows}.parquet"}
        if step.scope == "row":
            return {None: f"{root}/{s['dataset']}/{s['data_fp']}/rows.parquet"}
        return {c: f"{root}/{s['dataset']}/{s['data_fp']}/values-{quote(str(c), safe='')}.parquet" for c in columns}

    def patterns(self, step: FeatureStep) -> list[str]:
        """Glob patterns for every entry ``step`` can have for the bound split, and the ``step.json`` next to them.

        A value or row step has one folder. The folder of a split step is named with the steps before it that
        wrote its columns, and which those are shows only when the steps run. Its patterns therefore match the
        step with any parameters, any steps before it and any train rows, and the note that it had no column left
        on the split (:meth:`note_unused`). They match the entries of the test rows the cache is bound to and
        no other: those of the whole test side, or those of the sample :meth:`on_test_rows` names.
        """
        if self.split is None or step.scope == "fold" or not step.cached:
            return []
        s = self.split
        dataset = escape(s["dataset"])
        if step.scope == "split":
            ref = ref_of(step)
            root = f"{escape(f'{ref.id}@{ref.version}')}-*"
            split = f"{root}/{dataset}/{escape(s['fit_key'])}/r{s['repeat']}_f{s['fold']}-"
            rows = "?" * ROWS_HASH_CHARS  # the hash of the train rows, whatever they are
            rows += f"-t{s['test_rows']}" if s.get("test_rows") else ""
            return [f"{root}/step.json", f"{split}{rows}.parquet", f"{split}*{UNUSED}"]
        root = escape(_root(step, []))
        return [f"{root}/step.json", f"{root}/{dataset}/{escape(s['data_fp'])}/*.parquet"]

    def prefetch(self, patterns: Iterable[str]) -> list[str]:
        """Fetch every entry behind the local folder that matches a glob pattern.

        Nothing is fetched without a cache behind the local folder, in mode ``off``, or from a Hub repository
        that does not exist.

        Returns:
            The paths that were fetched. An entry the local folder holds already is not among them.
        """
        patterns = sorted(set(patterns))
        if self.hub is None or self.mode == "off" or not patterns:
            return []
        source = _folder(self.hub)
        if source is not None:
            found = sorted({p.relative_to(source).as_posix() for pattern in patterns for p in source.glob(pattern)})
            return [path for path in found if not (self.local / path).exists() and self._fetch(path) is not None]
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

        held = self._held(patterns)
        repo, revision = _repository(self.hub)
        try:
            snapshot_download(
                repo, repo_type="dataset", revision=revision, local_dir=self.local, allow_patterns=patterns
            )
        except (RepositoryNotFoundError, RevisionNotFoundError):
            return []
        return sorted(self._held(patterns) - held)

    def entries(self) -> list[str]:
        """The relative path of every file of an entry in the local folder, the ``step.json`` files included."""
        return sorted(p.relative_to(self.local).as_posix() for p in self.local.glob("*@*/**/*") if p.is_file())

    def publish(self) -> list[str]:
        """Copy the entries of the local folder to the cache behind it; an entry that cache holds is left as it is.

        A Hub repository has to exist: publishing creates the branch a revision names when nothing has that
        name yet, and no repository. The commit is made on top of the commit whose files were listed, so two
        publishers at once cannot replace each other's entries: the later one lists again and writes what is
        still missing.

        Returns:
            The paths that were written.

        Raises:
            ValueError: No cache is behind the local folder.
            RuntimeError: The repository changed under every one of ``PUBLISH_TRIES`` tries.
        """
        if self.hub is None:
            raise ValueError("No cache is behind the local folder: name the folder or the repository to publish to.")
        entries = self.entries()
        target = _folder(self.hub)
        if target is not None:
            new = [path for path in entries if not (target / path).exists()]
            for path in new:
                (target / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.local / path, f"{target / path}.tmp")
                os.replace(f"{target / path}.tmp", target / path)
            return new
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError, RevisionNotFoundError

        api, (repo, revision) = HfApi(), _repository(self.hub)
        for _ in range(PUBLISH_TRIES):
            try:
                head = api.dataset_info(repo, revision=revision).sha
            except RevisionNotFoundError:
                api.create_branch(repo, branch=revision, repo_type="dataset", exist_ok=True)
                head = api.dataset_info(repo, revision=revision).sha
            there = set(api.list_repo_files(repo, repo_type="dataset", revision=head))
            new = [path for path in entries if path not in there]
            if not new:
                return []
            try:
                api.upload_folder(
                    repo_id=repo,
                    repo_type="dataset",
                    revision=revision,
                    parent_commit=head,
                    folder_path=self.local,
                    allow_patterns=[escape(path) for path in new],
                    commit_message=f"Feature cache: {len(new):,} files",
                )
            except HfHubHTTPError as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status not in (409, 412):  # anything but a commit that is no longer on top of the branch
                    raise
            else:
                return new
        raise RuntimeError(f"{self.hub} changed under {PUBLISH_TRIES} tries to publish to it; nothing was written.")

    def split_built(self, step: FeatureStep, *, context: str, rows_hash: str) -> bool:
        """Whether the local folder holds something of a split step for train rows of the bound split.

        That is an entry of these rows under any parameters and any steps before it, or the note of ``context``
        that the step had no column left on them (:meth:`note_unused`). It reads names only. An entry for
        other test rows than the cache is bound to does not count (the whole side, or the sample of
        :meth:`on_test_rows`).

        Args:
            step: The step.
            context: Names the sampler, the feature steps and the data seed of the fit that asks.
            rows_hash: The hash of the train rows of that fit.
        """
        start = f"r{self.split['repeat']}_f{self.split['fold']}-{rows_hash}"
        found = (p for pattern in self.patterns(step) for p in self.local.glob(pattern) if p.name.startswith(start))
        return any(p.suffix == ".parquet" or p.name.endswith(f"-{context}{UNUSED}") for p in found)

    def note_unused(self, step: FeatureStep, *, rows_hash: str, context: str) -> str | None:
        """Note that a cached split step finds none of its columns on the rows of the bound split.

        The steps before it took them away there, so it does not run and has no entry. A run never reads the
        note. It tells the check of a launch, which reads what a task declares and expects an entry, that the
        split was built and has none.

        Args:
            step: The step.
            rows_hash: The hash of the train rows.
            context: Names the sampler, the feature steps and the data seed that left no column. They fix
                the rows of the split and what is left of them; under other ones the step can have columns
                there, so the note counts for these only.

        Returns:
            The relative path of the note, or ``None`` when it is there already.
        """
        s = self.split
        name = f"r{s['repeat']}_f{s['fold']}-{rows_hash}-{context}{UNUSED}"
        path = f"{_root(step, [])}/{s['dataset']}/{s['fit_key']}/{name}"
        file = self.local / path
        if file.exists():
            return None
        file.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{file}.tmp").write_text("The steps before this one left none of its columns on these rows.\n")
        os.replace(f"{file}.tmp", file)
        self._describe(step, path)
        return path

    def _describe(self, step: FeatureStep, path: str) -> None:
        about = self.local / path.split("/")[0] / "step.json"
        if not about.exists():
            about.write_text(json.dumps(_about(step), indent=2, sort_keys=True))

    def _held(self, patterns: list[str]) -> set[str]:
        return {p.relative_to(self.local).as_posix() for pattern in patterns for p in self.local.glob(pattern)}

    def lookup(
        self, step: FeatureStep, columns: list[str], *, upstream: list[ElementRef], rows_hash: str
    ) -> Hit | None:
        """The entry of a step for the bound split, or ``None`` on a miss.

        Raises:
            LookupError: A miss in mode ``require``.
        """
        if self.mode == "off":
            return None
        if self.mode == "require" and self.split is None:
            raise LookupError("A feature cache that is asked for an entry in mode `require` is bound to a split.")
        paths = self.paths(step, columns, upstream=upstream, rows_hash=rows_hash)
        if not paths:  # the step has no entry where it stands, so it is computed, also in mode ``require``
            return None
        files = {key: self._fetch(path) for key, path in paths.items()}
        if any(f is None for f in files.values()):
            if self.mode == "require":
                missing = sorted(path for key, path in paths.items() if files[key] is None)
                raise LookupError(
                    f"No feature cache entry for {type(step).__name__} at {missing} in {self.local}, and this run "
                    "reads its cached steps from the cache only. Compute the entries of the batch (tabflow "
                    "features) or fetch them into the mirror (tabflow prepare --features), then run the item again."
                )
            return None
        import pyarrow.parquet as pq

        tables, seconds, shas = {}, {}, []
        for key, file in files.items():
            # read through pyarrow: pandas' own reader can abort at interpreter exit (pandas 2.3, pyarrow 24)
            tables[key] = pq.ParquetFile(file).read().to_pandas()
            seconds = json.loads(pq.read_schema(file).metadata[SECONDS_KEY])
            shas.append(_sha256(file.read_bytes()))
        return Hit(tables, seconds, shas[0] if len(shas) == 1 else _sha256("".join(shas).encode()))

    def store(self, step: FeatureStep, tables: dict[str | None, pd.DataFrame], seconds: dict, *, paths: dict) -> None:
        """Write the entry of a step. An entry that exists is left as it is."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        for key, path in paths.items():
            file = self.local / path
            if file.exists():
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            table = pa.Table.from_pandas(tables[key], preserve_index=True)
            table = table.replace_schema_metadata({**(table.schema.metadata or {}), SECONDS_KEY: json.dumps(seconds)})
            pq.write_table(table, f"{file}.tmp")
            os.replace(f"{file}.tmp", file)
            self._describe(step, path)

    def _fetch(self, path: str) -> Path | None:
        """The local file of an entry, fetched from the Hub when it is not here yet; ``None`` when nobody has it."""
        file = self.local / path
        if file.exists() or self.hub is None:
            return file if file.exists() else None
        folder = _folder(self.hub)
        if folder is not None:
            source = folder / path
            if not source.exists():
                return None
            file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, f"{file}.tmp")
            os.replace(f"{file}.tmp", file)
            return file
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

        repo, revision = _repository(self.hub)
        try:
            hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=self.local)
        except (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError):
            return None
        return file


def build_split_entries(
    steps: FeatureSteps, cache: FeatureCache, train: TrainData, test: TestData, *, context: str = ""
) -> list[str]:
    """Compute the split steps of ``steps`` on one outer split and store their entries. Returns the paths written.

    A step whose entry the local folder holds is read and not computed, so building again costs the steps that
    are still missing. A cached split step that finds none of its columns, since the steps before it took them
    away on these rows, gets a note instead of an entry (:meth:`FeatureCache.note_unused`) when ``context``
    names the sampler, the steps and the data seed. A step that names columns the rows never had gets none.
    """
    X, X_test, info, written = train.X, test.X, train.info, []
    rows, made_by, by_dataset = rows_hash(train.X.index), {}, steps.dataset_cached(info)
    for name, step in steps.steps:
        declared = step.consumes(info) if step.scope != "fold" else []
        columns = [c for c in declared if c in X.columns]
        if not columns:
            taken_away = any(c in train.X.columns for c in declared)
            if taken_away and context and step.cached and step.scope == "split" and cache.split is not None:
                note = cache.note_unused(step, rows_hash=rows, context=context)
                written += [note] if note else []
            continue
        upstream = [ref_of(steps[u]) for u in sorted({made_by[c] for c in columns if c in made_by})]
        entry = step.cached and (step.scope == "split" or name in by_dataset)
        paths = cache.paths(step, columns, upstream=upstream, rows_hash=rows) if entry else {}
        held = bool(paths) and all((cache.local / path).exists() for path in paths.values())
        hit = cache.lookup(step, columns, upstream=upstream, rows_hash=rows) if held else None
        before = set(X.columns)
        if hit is not None:
            one = _FittedStep(name, step, columns, hit=hit)
            new, new_test = _apply(one, X, train), _apply(one, X_test, test)
        else:
            t0 = time.perf_counter()
            one = _fit_one(name, step, columns, X, train, cache)
            # cells read from the entry of the dataset cost a run what the entry says their encoder took
            per_row = one.fit_cells[1]["cells"].seconds_per_row if one.fit_cells else 0.0
            t1 = time.perf_counter()
            new = _apply(one, X, train)
            t2 = time.perf_counter()
            new_test = _apply(one, X_test, test)
            t3 = time.perf_counter()
            if step.scope == "split" and paths:
                out = [c for c in new.columns if c not in X.columns or c in columns]
                table = pd.concat([new[out], new_test[out]])
                seconds = {"fit": t1 - t0, "train": t2 - t1 + per_row * len(X), "test": t3 - t2 + per_row * len(X_test)}
                cache.store(step, {None: table}, seconds, paths=paths)
                written.append(paths[None])
        made_by.update(dict.fromkeys(set(new.columns) - before | set(columns) & set(new.columns), name))
        X, X_test = new, new_test
    return written


def build_dataset_entries(steps: FeatureSteps, cache: FeatureCache, X: pd.DataFrame, info: TaskInfo) -> list[str]:
    """Compute the value and row steps of ``steps`` on every row of a dataset and store their entries.

    Only a step that is the first to read every one of its columns has such an entry
    (:meth:`FeatureSteps.dataset_cached`). Returns the paths written.
    """
    written = []
    for name in sorted(steps.dataset_cached(info), key=[n for n, _ in steps.steps].index):
        step = steps[name]
        columns = [c for c in step.consumes(info) if c in X.columns]
        paths = cache.paths(step, columns, upstream=[], rows_hash="")
        for key, path in paths.items():
            if (cache.local / path).exists():
                continue
            part = X[columns] if key is None else X[[key]].dropna().drop_duplicates()
            start = time.perf_counter()
            out = step.transform(part, step.fit(part, info))
            per_item = (time.perf_counter() - start) / max(len(part), 1)
            if key is not None:
                out.index = pd.Index(part[key].astype(str).to_numpy(), dtype="object")
            cache.store(step, {key: out}, {"per_item": per_item}, paths={key: path})
            written.append(path)
    return written


def build_cell_entries(
    steps: FeatureSteps,
    cache: FeatureCache,
    X: pd.DataFrame,
    info: TaskInfo,
    *,
    say: Callable[[str], None] | None = None,
    hub: str | Path | None = None,
) -> list[str]:
    """Run the row encoders of ``steps`` on every row of a dataset and store their output. Returns the files written.

    A dataset that is done is left as it is. The rows go to the encoder :data:`CELL_BLOCK` at a time, and every
    block is a file per column and a note of its own. A build that was stopped therefore goes on at the block it
    stopped in, on any machine whose folder holds the blocks that were done (``tabflow features --keep`` copies
    them into the run store as they finish and fetches them from there). Nothing is built by a cache without a
    folder for cells.

    Args:
        steps: The feature steps.
        cache: A cache bound to the dataset, with a folder for cells.
        X: Every row of the dataset as the task ships it, on a range index: a row is found by its position.
        info: The task.
        say: Told one line per block of rows that is encoded.
        hub: The Hub cache of a run mirror. An encoder with rows left to encode then has the commits it declares
            fetched into it and reads them from there with the Hub offline; ``None`` reads the Hub as the
            encoder's library does.
    """
    from tabarena.method.weights import fetch_weights, pinned

    written = []
    for _, step in steps.steps:
        encoder = step.encoder()
        columns = [c for c in step.consumes(info) if c in X.columns] if encoder is not None else []
        folder = cache.cell_folder(encoder) if columns else None
        if folder is None:
            continue
        done = folder / CELLS_DONE
        if done.exists() and set(columns) <= set(json.loads(done.read_text())["columns"]):
            continue
        if not X.index.equals(pd.RangeIndex(len(X))):
            raise ValueError("The cells of a dataset are found by row position: its frame has to be on a range index.")
        folder.mkdir(parents=True, exist_ok=True)
        about = cache.cells_folder / _root(encoder, []) / "encoder.json"
        if not about.exists():
            _write_whole(about, json.dumps(_about(encoder), indent=2, sort_keys=True))
        read = [c for c in encoder.reads(info) if c in X.columns]
        starts, spent, weights = list(range(0, len(X), CELL_BLOCK)), 0.0, None
        for start in starts:
            rows = X.iloc[start : start + CELL_BLOCK]
            note, files = folder / f"block-{start:010d}.json", {c: _cell_file(folder, c, start) for c in columns}
            if note.exists() and all(file.exists() for file in files.values()):
                noted = json.loads(note.read_text())
                if noted["rows"] == len(rows):
                    spent += noted["seconds"]
                    continue
            if say is not None:
                say(f"{type(encoder).__name__}: rows {start:,} to {start + len(rows):,} of {len(X):,}")
            if weights is None and hub is not None:  # fetched when there is a row to encode, and not before
                weights = encoder.weights()
                fetch_weights(weights, hub)
            t0 = time.perf_counter()
            with pinned(weights or (), hub):
                block = encoder.encode(rows[read], columns)
            for c, file in files.items():
                file.parent.mkdir(parents=True, exist_ok=True)
                with Path(f"{file}.part").open("wb") as out:
                    np.save(out, block[c])
                os.replace(f"{file}.part", file)
                written.append(str(file.relative_to(cache.cells_folder)))
            seconds = time.perf_counter() - t0
            _write_whole(note, json.dumps({"rows": len(rows), "seconds": seconds}))  # the note marks the block as done
            spent += seconds
        stated = {
            "columns": columns,
            "rows": len(X),
            "blocks": starts,
            "seconds_per_row": spent / max(len(X), 1),
            "machine": {"processor": platform.processor() or platform.machine(), "cpus": os.cpu_count()},
        }
        _write_whole(folder / CELLS_DONE, json.dumps(stated, indent=2, sort_keys=True))
        written.append(str((folder / CELLS_DONE).relative_to(cache.cells_folder)))
    return written


CELLS_DONE = "cells.json"
"""The file that marks the cells of a dataset as done; it names their columns and blocks."""


class CellBlocks:
    """One column's cells of a dataset: stored as one array per block of rows, read as one array by row position."""

    def __init__(self, files: list[Path]) -> None:
        self.parts = [np.load(file, mmap_mode="r") for file in files]
        self.starts = np.cumsum([0, *(len(part) for part in self.parts)])
        self.shape = (int(self.starts[-1]), self.parts[0].shape[1] if self.parts else 0)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows: slice | np.ndarray) -> np.ndarray:
        rows = np.arange(len(self))[rows] if isinstance(rows, slice) else np.asarray(rows, dtype=np.int64)
        out = np.empty((len(rows), self.shape[1]), dtype=np.float16)
        block = np.searchsorted(self.starts, rows, side="right") - 1
        for b in np.unique(block):
            at = block == b
            out[at] = self.parts[b][rows[at] - self.starts[b]]
        return out


def _cell_file(folder: Path, column: str, start: int) -> Path:
    return folder / f"cells-{quote(str(column), safe='')}" / f"{start:010d}.npy"


def _write_whole(path: Path, text: str) -> None:
    """Write a file so that it exists only whole: a build that is stopped leaves no half of it."""
    Path(f"{path}.part").write_text(text)
    os.replace(f"{path}.part", path)


def _folder(hub: str) -> Path | None:
    """The folder a cache is named by, or ``None`` for a repository on the Hub.

    A folder that exists is one under any name. One that does not exist yet is named by a path that starts with
    ``/``, ``~`` or ``.``, so a cache nobody has published to holds nothing instead of being asked of the Hub.
    """
    path = Path(hub).expanduser()
    return path if path.is_dir() or hub.startswith(("/", ".", "~")) else None


def _repository(hub: str) -> tuple[str, str | None]:
    """A cache on the Hub as its repository and its revision: ``org/name`` or ``org/name@revision``."""
    repo, _, revision = hub.partition("@")
    return repo, revision or None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


UNUSED = ".unused"
"""The suffix of the note that a split step had no column left on a split."""


def _root(step: FeatureStep | RowEncoder, upstream: list[ElementRef]) -> str:
    """The folder of a step's entries: its id, its version, and a hash of its parameters and the steps before it."""
    ref = ref_of(step)
    digest = _sha256(json.dumps([ref.params, [dataclasses.asdict(u) for u in upstream]], sort_keys=True).encode())
    return f"{ref.id}@{ref.version}-{digest[:12]}"


def _about(step: FeatureStep | RowEncoder) -> dict[str, Any]:
    import numpy
    import scipy
    import sklearn

    ref = ref_of(step)
    versions = {"numpy": numpy.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    return {
        "class": f"{type(step).__module__}.{type(step).__qualname__}",
        "id": ref.id,
        "version": ref.version,
        "params": ref.params,
        "scope": getattr(step, "scope", "row"),
        "packages": {**versions, "scipy": scipy.__version__},
        "python": platform.python_version(),
        "machine": {"processor": platform.processor() or platform.machine(), "cpus": os.cpu_count()},
    }
