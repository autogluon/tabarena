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

import pandas as pd

from tabarena.pipeline.element import ElementRef, ref_of
from tabarena.pipeline.elements.features import FeatureStep, FeatureSteps, _apply, _FittedStep, _view, rows_hash

if TYPE_CHECKING:
    from collections.abc import Iterable

    from data_foundry.task import TaskInfo, TestData, TrainData

SECONDS_KEY = b"tabarena_seconds"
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
    """

    def __init__(self, hub: str | None, local: str | os.PathLike, mode: Literal["use", "require", "off"] = "use"):
        self.hub, self.local, self.mode = hub, Path(local).expanduser(), mode
        self.split: dict | None = None

    def bound(self, *, dataset: str, data_fp: str, fit_key: str, repeat: int, fold: int) -> FeatureCache:
        """The same cache for one outer split of one dataset."""
        out = FeatureCache(self.hub, self.local, self.mode)
        out.split = {"dataset": dataset, "data_fp": data_fp, "fit_key": fit_key, "repeat": repeat, "fold": fold}
        return out

    def on_test_rows(self, test_rows_hash: str) -> FeatureCache:
        """The bound cache for a run that predicts a sample of the test side, named by the hash of its rows.

        A split entry holds the output of its step on the train rows of a fit and on the test rows of the split.
        The entries of a sampled test side hold the sampled rows only, and are named with their hash next to
        the hash of the train rows. Entries by value or by row are of the dataset, and stay the same.
        """
        out = FeatureCache(self.hub, self.local, self.mode)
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
            one = _FittedStep(name, step, columns, state=step.fit(_view(step, X[columns], train), info))
            t1 = time.perf_counter()
            new = _apply(one, X, train)
            t2 = time.perf_counter()
            new_test = _apply(one, X_test, test)
            t3 = time.perf_counter()
            if step.scope == "split" and paths:
                out = [c for c in new.columns if c not in X.columns or c in columns]
                table = pd.concat([new[out], new_test[out]])
                cache.store(step, {None: table}, {"fit": t1 - t0, "train": t2 - t1, "test": t3 - t2}, paths=paths)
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


def _root(step: FeatureStep, upstream: list[ElementRef]) -> str:
    """The folder of a step's entries: its id, its version, and a hash of its parameters and the steps before it."""
    ref = ref_of(step)
    digest = _sha256(json.dumps([ref.params, [dataclasses.asdict(u) for u in upstream]], sort_keys=True).encode())
    return f"{ref.id}@{ref.version}-{digest[:12]}"


def _about(step: FeatureStep) -> dict[str, Any]:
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
        "scope": step.scope,
        "packages": {**versions, "scipy": scipy.__version__},
        "python": platform.python_version(),
        "machine": {"processor": platform.processor() or platform.machine(), "cpus": os.cpu_count()},
    }
