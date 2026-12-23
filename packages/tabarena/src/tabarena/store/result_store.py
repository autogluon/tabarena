"""Read hosted results: the records of an arena, their arrays, and the rows the arrays belong to."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from data_foundry.task import SplitReference, labels_hash

from tabarena.run import arrays as run_arrays
from tabarena.run.record import RunRecord
from tabarena.run.sampled_test import sampled_rows
from tabarena.store import layout
from tabarena.store.pack import KINDS_KEY, ROW, prefix_of

if TYPE_CHECKING:
    from collections.abc import Iterable

    from tabarena.certify.certificate import Certificate
    from tabarena.run.arrays import CoreArrays

KEY_COLUMNS = ("dataset", "repeat", "fold", "config", "seed_replicate", "attempt")


class VerificationError(ValueError):
    """A record, its arrays and the rows of its split do not belong together."""


def read_prefixed(path: Path, prefix: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """The columns of one config in a merged file, under the names its item file had, and their kinds.

    Raises:
        KeyError: The file holds no column of the config.
    """
    file = pq.ParquetFile(path)
    names = [name for name in file.schema_arrow.names if name.startswith(f"{prefix}.")]
    if not names:
        raise KeyError(f"{path.name} holds no column of {prefix}.")
    frame = file.read(columns=[ROW, *names]).to_pandas()
    frame = frame.rename(columns={name: name[len(prefix) + 1 :] for name in names})
    kinds = json.loads((file.schema_arrow.metadata or {}).get(KINDS_KEY, b"{}"))
    return frame, kinds.get(prefix, {})


def mismatches(record: RunRecord, held: CoreArrays, reference: SplitReference) -> list[str]:
    """What a record states about its rows and labels against its arrays and the rows of its split.

    Returns:
        One sentence per statement that does not hold; empty when all hold.
    """
    data, spec, out = record.data, reference.spec, []
    if data is None:
        return ["the record has no data references: its run did not succeed."]

    def held_against(name: str, stated: Any, found: Any) -> None:
        if stated != found:
            out.append(f"{name}: the record states {stated!r}, the stored rows give {found!r}.")

    held_against("fit_key", record.item.fit_key, spec.fit_key)
    held_against("uuid", data.uuid, spec.uuid)
    test_rows, predicted = held.pred_test.index, reference.positions("test")
    if data.test_sample is not None:  # a study's item: the rows its sample draws, with the seed of the record
        if not record.item.study:
            out.append(
                "test_sample: a record of the leaderboard states a sample of the test side; "
                "the leaderboard predicts every row."
            )
        try:
            drawn = sampled_rows(data.test_sample, reference.test_index(), seed=record.seeds.data)
        except (TypeError, ValueError) as error:
            out.append(f"test_sample: the record states {data.test_sample!r}, which names no sample ({error}).")
            drawn = None
        predicted = predicted if drawn is None else predicted[drawn]
    held_against("test rows", run_arrays.rows_hash(predicted), run_arrays.rows_hash(test_rows))
    held_against("n_test_rows", data.n_test_rows, len(test_rows))
    held_against("test_labels_hash", data.test_labels_hash, labels_hash(reference.labels("test").loc[predicted]))
    fit_rows, validation = held.fit_rows, held.validation
    if fit_rows is None:
        return out
    held_against("fit_rows_hash", data.fit_rows_hash, run_arrays.rows_hash(fit_rows))
    held_against("n_fit_rows", data.n_fit_rows, len(fit_rows))
    if not fit_rows.isin(reference.positions("train")).all():
        out.append("fit rows: the arrays name rows that are not on the train side of the split.")
    else:
        train_labels = reference.rows.loc[fit_rows, spec.info.target]
        held_against("train_labels_hash", data.train_labels_hash, labels_hash(train_labels))
    if validation is not None:
        fold_of = np.asarray(validation.fold_of, dtype=np.int32)
        validated = fit_rows[(fold_of >= 0).any(axis=0)]
        held_against("val_rows_hash", data.val_rows_hash, run_arrays.rows_hash(validated))
        held_against("fold_of_hash", data.fold_of_hash, run_arrays.array_hash(fold_of))
        dropped = validation.dropped
        found = None if dropped is None or not len(dropped) else run_arrays.rows_hash(fit_rows[dropped])
        held_against("dropped_rows_hash", data.dropped_rows_hash, found)
    return out


class ResultStore:
    """The hosted results of one arena, read from a bucket, a mirror of it over HTTP, or a folder.

    Nothing is listed: the pointer of a method names its live upload, and the manifest of an upload names its
    files. A file read from a remote store is kept in ``cache`` and held against the sha256 of the manifest.
    """

    def __init__(
        self,
        root: str | Path | Any,
        arena: str,
        *,
        cache: str | Path | None = None,
        study: str = "",
        **options: Any,
    ):
        """A store rooted at ``root``.

        Args:
            root: A folder, a URL that fsspec opens (``https://host/path``, ``s3://bucket``), or a
                :class:`~tabarena.store.r2.Bucket`.
            arena: The arena whose results are read.
            cache: Where files of a remote store are kept. The default is ``store/`` in the TabArena cache.
            study: A study of the arena, by name. The store then reads the results of the study and nothing of
                the leaderboard; without one it reads the leaderboard and nothing of a study.
            **options: Passed to the file system of a URL (an endpoint, credentials).
        """
        self.leaderboard, self.study = arena, study
        self.arena = layout.study_arena(arena, study)
        self._made = (root, options)
        self._bucket = root if hasattr(root, "fetch") else None
        self.fs = self.root = None
        if self._bucket is None:
            import fsspec

            self.fs, self.root = fsspec.core.url_to_fs(str(root), **options)
        protocols = () if self.fs is None else self.fs.protocol
        self.local = "file" in ((protocols,) if isinstance(protocols, str) else protocols)
        default = Path(os.environ.get("TABARENA_CACHE", Path.home() / ".cache" / "tabarena")) / "store"
        self.cache = Path(default if cache is None else cache)
        self._manifests: dict[layout.UploadRef, dict] = {}
        self._known: dict[tuple, tuple[layout.UploadRef, dict]] = {}

    # --- files ---------------------------------------------------------------------------------------------------

    def _fetch(self, key: str, *, sha256: str | None = None) -> Path:
        """The local path of a key: the file itself for a folder, a checked copy in the cache otherwise."""
        if self.local:
            path = Path(self.root) / key
            if not path.is_file():
                raise FileNotFoundError(f"{path} does not exist.")
            return path
        self._fetch_all({key: sha256})
        path = self.cache / key
        if not path.is_file():
            raise FileNotFoundError(f"{self._made[0]} holds no {key}.")
        return path

    def _fetch_all(self, keys: dict[str, str | None]) -> int:
        """Copy the keys the cache lacks into it, each held against its sha256 when one is given; a key the store
        does not hold is skipped. A bucket gets one :meth:`~tabarena.store.r2.Bucket.fetch_many` call.

        Returns:
            The files copied now.

        Raises:
            VerificationError: A copied file is not the one its sha256 states; it is not kept.
        """
        parts = {}
        for key in keys:
            path = self.cache / key
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                parts[key] = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.part")
        if self._bucket is not None:
            self._bucket.fetch_many(list(parts.items()))
        else:
            for key, part in parts.items():
                try:
                    self.fs.get_file(f"{self.root.rstrip('/')}/{key}", str(part))
                except FileNotFoundError:
                    continue
        copied, wrong = 0, []
        for key, part in parts.items():
            if not part.is_file():
                continue
            sha256 = keys[key]
            if sha256 is not None and run_arrays.sha256_file(part) != sha256:
                part.unlink()
                wrong.append(f"{key} is not the file its manifest states (sha256 {sha256[:12]})")
                continue
            part.replace(self.cache / key)
            copied += 1
        if wrong:
            raise VerificationError("; ".join(wrong) + ".")
        return copied

    def _read(self, key: str) -> bytes:
        """The bytes of a key as the store holds them now; nothing is kept. For the one key that changes."""
        if self._bucket is not None:
            return self._bucket.read(key)
        return self.fs.cat_file(f"{self.root.rstrip('/')}/{key}")

    def live(self, method: str) -> layout.UploadRef:
        """The live upload of a method, from its pointer; the pointer is read anew on every call.

        Raises:
            FileNotFoundError: The arena has no upload of the method.
        """
        pointer = json.loads(self._read(layout.current_key(self.arena, method)))
        return layout.UploadRef(self.arena, method, pointer["upload"])

    def data_checked(self, method: str) -> bool:
        """Whether every record of the live upload of a method was held against the rows of its split, as its pointer
        states (:func:`tabarena.store.r2.is_data_checked`). It says nothing about a reproduction of the results.

        Raises:
            FileNotFoundError: The arena has no upload of the method.
        """
        from tabarena.store.r2 import is_data_checked

        return is_data_checked(json.loads(self._read(layout.current_key(self.arena, method))))

    def _ref(self, method: str, upload: str | None) -> layout.UploadRef:
        return self.live(method) if upload is None else layout.UploadRef(self.arena, method, upload)

    def of_study(self, name: str) -> ResultStore:
        """A store of one study of this arena on the same root and cache; an empty name gives the leaderboard."""
        root, options = self._made
        return ResultStore(root, self.leaderboard, cache=self.cache, study=name, **options)

    def manifest(self, ref: layout.UploadRef) -> dict[str, Any]:
        """The manifest of an upload: its files with their sha256 and size.

        Raises:
            VerificationError: The upload holds the results of a study and is kept with those of the leaderboard, or
                the other way round.
        """
        if ref not in self._manifests:
            manifest = json.loads(self._fetch(ref.key(layout.MANIFEST_FILE)).read_text())
            held = manifest.get("study") or ""
            if held != self.study:
                whose = {name: f"the study {name}" if name else "the leaderboard" for name in (held, self.study)}
                raise VerificationError(
                    f"{ref.prefix} holds results of {whose[held]} and is kept with those of {whose[self.study]}."
                )
            self._manifests[ref] = manifest
        return self._manifests[ref]

    def certificate(self, method: str, *, upload: str | None = None) -> Certificate | None:
        """The certificate the method ran under, or ``None`` for an upload that holds none."""
        from tabarena.certify.certificate import Certificate

        ref = self._ref(method, upload)
        if layout.CERTIFICATE_FILE not in self.manifest(ref)["files"]:
            return None
        return Certificate.model_validate_json(self.file(ref, layout.CERTIFICATE_FILE).read_text())

    def triage(self, method: str, *, upload: str | None = None) -> list[dict[str, Any]]:
        """What was decided about the failures of an upload, one entry per signature; empty when it holds none."""
        ref = self._ref(method, upload)
        if layout.TRIAGE_FILE not in self.manifest(ref)["files"]:
            return []
        return json.loads(self.file(ref, layout.TRIAGE_FILE).read_text())

    def file(self, ref: layout.UploadRef, name: str) -> Path:
        """The local path of a file of an upload, held against the manifest when it was fetched."""
        return self._fetch(ref.key(name), sha256=self.manifest(ref)["files"][name]["sha256"])

    def prefetch(self, method: str, *, upload: str | None = None, references: bool = False, **where: Any) -> int:
        """Copy into the cache, in few calls, the files that reading the arrays of a method's records goes through.

        A read fetches a file when it first needs it, one call each, which on a remote store takes long for the
        thousands of files of one method. This copies them first: the records files, then the test and fit files of
        the records ``where`` selects, and with ``references`` the reference files of their splits. Every file of
        the upload is held against the sha256 of the manifest. A folder needs no copy.

        Args:
            method: The method.
            upload: An upload id; the live upload when ``None``.
            references: Also copy the reference file of each record's split.
            **where: Column values that select the records, as in :meth:`records`.

        Returns:
            The files copied now.
        """
        if self.local:
            return 0
        ref = self._ref(method, upload)
        files = self.manifest(ref)["files"]
        stated = {name: file["sha256"] for name, file in files.items()}
        copied = self._fetch_all(
            {ref.key(name): sha for name, sha in stated.items() if name.startswith(f"{layout.RECORDS}/")}
        )
        rows = self.records(method, upload=ref.upload, **where)
        names = {name for column in ("test_file", "fit_file") for name in rows[column].dropna() if name}
        keys: dict[str, str | None] = {ref.key(name): stated[name] for name in sorted(names)}
        if references:
            for row in rows[rows.release.notna() & (rows.release != "")].itertuples():
                keys[layout.reference_key(row.release, row.dataset, row.fit_key, int(row.repeat), int(row.fold))] = None
        return copied + self._fetch_all(keys)

    # --- records -------------------------------------------------------------------------------------------------

    def _tables(self, ref: layout.UploadRef, dataset: str | None) -> pd.DataFrame:
        head = f"{layout.RECORDS}/" if dataset is None else f"{layout.RECORDS}/{dataset}/"
        names = [name for name in self.manifest(ref)["files"] if name.startswith(head)]
        if not names:
            raise KeyError(
                f"upload {ref.upload} of {ref.method} holds no record" + (f" of {dataset}." if dataset else ".")
            )
        frames = [pq.ParquetFile(self.file(ref, name)).read().to_pandas() for name in names]
        return pd.concat(frames, ignore_index=True)

    def records(self, method: str, *, upload: str | None = None, **where: Any) -> pd.DataFrame:
        """One row per record of a method; no array is fetched.

        Args:
            method: The method.
            upload: An upload id; the live upload when ``None``.
            **where: Column values to keep, such as ``dataset="credit_g"``, ``status="ok"`` or ``governs=True``.

        Returns:
            The columns of a records file without the record itself, and the upload id. An upload packed before
            the file had the column ``test_labels_hash`` or ``fallback`` gets it from its records.
        """
        ref = self._ref(method, upload)
        frame = self._tables(ref, where.get("dataset"))
        if "test_labels_hash" not in frame:
            stated = [(json.loads(text).get("data") or {}).get("test_labels_hash") for text in frame["json"]]
            frame = frame.assign(test_labels_hash=stated)
        if "fallback" not in frame:
            steps = [int((json.loads(text).get("item") or {}).get("fallback", 0)) for text in frame["json"]]
            frame = frame.assign(fallback=steps)
        for column, value in where.items():
            frame = frame[frame[column] == value]
        return frame.drop(columns="json").assign(upload=ref.upload).reset_index(drop=True)

    def record(
        self,
        *,
        method: str,
        config: int,
        dataset: str,
        repeat: int,
        fold: int,
        seed_replicate: int = 0,
        attempt: int | None = None,
        upload: str | None = None,
        fit_key: str | None = None,
    ) -> RunRecord:
        """One record.

        Args:
            method: The method.
            config: The position in the method's config list.
            dataset: The dataset's name.
            repeat: The repeat of the outer split.
            fold: The fold of the outer split.
            seed_replicate: 0 on the leaderboard.
            attempt: An attempt; the one that governs (the last) when ``None``.
            upload: An upload id; the live upload when ``None``.
            fit_key: The dataset build of the record. An upload that holds two builds of the dataset has a
                governing record in each, and the first one is read when ``None``.

        Raises:
            KeyError: The upload holds no such record.
        """
        ref = self._ref(method, upload)
        frame = self._tables(ref, dataset)
        picked = (
            (frame.repeat == repeat)
            & (frame.fold == fold)
            & (frame.config == config)
            & (frame.seed_replicate == seed_replicate)
            & (frame.governs if attempt is None else frame.attempt == attempt)
            & (True if fit_key is None else frame.fit_key == fit_key)
        )
        if not picked.any():
            raise KeyError(f"upload {ref.upload} of {method} has no record of {dataset} r{repeat}_f{fold} c{config}.")
        row = frame[picked].iloc[0].to_dict()
        record = RunRecord.model_validate_json(row.pop("json"))
        self._known[self._key(record)] = (ref, row)
        return record

    @staticmethod
    def _key(record: RunRecord) -> tuple:
        item = record.item
        return (item.method, *(getattr(item, column) for column in KEY_COLUMNS))

    def _where(self, record: RunRecord) -> tuple[layout.UploadRef, dict]:
        key = self._key(record)
        if key not in self._known:
            item = record.item
            self.record(
                method=item.method,
                config=item.config,
                dataset=item.dataset,
                repeat=item.repeat,
                fold=item.fold,
                seed_replicate=item.seed_replicate,
                attempt=item.attempt,
                fit_key=item.fit_key or None,
            )
        return self._known[key]

    # --- arrays and rows -----------------------------------------------------------------------------------------

    def arrays(self, record: RunRecord, *, children: bool = False) -> CoreArrays:
        """The arrays of a record.

        Args:
            record: A record of this store.
            children: Also read each child's test prediction, from the per-child tier.

        Raises:
            KeyError: The record has no arrays: its run failed, or a later attempt governs.
        """
        ref, row = self._where(record)
        if not row.get("test_file"):
            raise KeyError(f"the record of {record.item.dataset} c{record.item.config} has no arrays in {ref.upload}.")
        prefix = prefix_of(record.item.config, record.item.seed_replicate)
        test, test_kinds = read_prefixed(self.file(ref, row["test_file"]), prefix)
        fit = fit_kinds = child = child_kinds = None
        if row.get("fit_file"):
            fit, fit_kinds = read_prefixed(self.file(ref, row["fit_file"]), prefix)
        if children and row.get("children_file"):
            child, child_kinds = read_prefixed(self.file(ref, row["children_file"]), prefix)
        return run_arrays.arrays_of(test, test_kinds, fit, fit_kinds, child, child_kinds)

    def reference(self, record: RunRecord, *, release: str | None = None) -> SplitReference:
        """The labels and role columns of the split a record ran on, from the reference file of a release.

        Args:
            record: A record of this store.
            release: The release whose reference file is read; the one the record ran on when ``None``. Another
                release has a reference file for the record when it holds the same dataset build.

        Raises:
            KeyError: The record names no release and none is given.
            FileNotFoundError: The store holds no reference file of the release for the record's split.
        """
        item, data = record.item, record.data
        release = release or (None if data is None else data.release)
        if release is None:
            raise KeyError(f"the record of {item.dataset} names no release, so it has no reference file.")
        key = layout.reference_key(release, item.dataset, item.fit_key, item.repeat, item.fold)
        return SplitReference.read(self._fetch(key))

    def missing_references(self, splits: Iterable[tuple[str, str, str, int, int]]) -> list[str]:
        """The keys of the reference files this store does not hold; no file is fetched.

        Args:
            splits: Splits as ``(release, dataset, fit_key, repeat, fold)``.
        """
        missing = []
        for split in sorted(set(splits)):
            key = layout.reference_key(*split)
            if self.local:
                held = (Path(self.root) / key).is_file()
            elif (self.cache / key).is_file():
                held = True
            elif self._bucket is not None:
                held = self._bucket.head(key) is not None
            else:
                held = self.fs.exists(f"{self.root.rstrip('/')}/{key}")
            if not held:
                missing.append(key)
        return missing

    def rescored(
        self, method: str, dataset: str, fit_key: str, score_fp: str, *, upload: str | None = None
    ) -> pd.DataFrame | None:
        """The scores a rescore wrote for one dataset build of an upload, under a score fingerprint.

        Args:
            method: The method.
            dataset: The dataset's name.
            fit_key: The dataset build of the records.
            score_fp: The score fingerprint the records were scored again under.
            upload: An upload id; the live upload when ``None``.

        Returns:
            One row per record with its key and its new scores (:func:`tabarena.store.rescore.write_rescored`),
            or ``None`` when the store holds no such file. The file is in no manifest, so it is not held
            against a hash.
        """
        key = layout.rescored_key(score_fp, self._ref(method, upload), dataset, fit_key)
        try:
            path = self._fetch(key)
        except FileNotFoundError:
            return None
        return pq.ParquetFile(path).read().to_pandas()

    def post_hoc(
        self, method: str, dataset: str, fit_key: str, key: str, *, upload: str | None = None
    ) -> pd.DataFrame | None:
        """The post-hoc file of one dataset build of an upload under the key of some elements.

        The copy :meth:`keep_post_hoc` made from a read comes first, then the file the upload holds from its pack.

        Args:
            method: The method.
            dataset: The dataset's name.
            fit_key: The dataset build of the records.
            key: The key of the elements (:func:`tabarena.store.post_hoc.post_key`).
            upload: An upload id; the live upload when ``None``.

        Returns:
            The rows of the file (:data:`tabarena.store.post_hoc.COLUMNS`), or ``None`` when neither is there.
        """
        ref = self._ref(method, upload)
        name = layout.post_hoc_file(key, dataset, fit_key)
        kept = self.cache / ref.key(name)
        if kept.is_file():
            return pq.ParquetFile(kept).read().to_pandas()
        if name in self.manifest(ref)["files"]:
            return pq.ParquetFile(self.file(ref, name)).read().to_pandas()
        return None

    def keep_post_hoc(
        self,
        method: str,
        dataset: str,
        fit_key: str,
        key: str,
        rows: list[dict[str, Any]],
        *,
        upload: str | None = None,
    ) -> Path:
        """Keep the post-hoc file a read computed in the store's cache, where :meth:`post_hoc` finds it.

        The store itself is not written: its uploads are written once. The next pack of the method writes the file
        into its upload.
        """
        from tabarena.store.post_hoc import write_post_hoc

        ref = self._ref(method, upload)
        path = self.cache / ref.key(layout.post_hoc_file(key, dataset, fit_key))
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.part")
        write_post_hoc(part, rows)
        part.replace(path)
        return path

    def rows(self, record: RunRecord, side: Literal["fit", "test"]) -> pd.DataFrame:
        """The rows of one side of a record with what is known about each.

        Returns:
            Indexed by ``row``, the position in ``data.parquet``. The label and the role columns come first.
            The test side adds the raw prediction and the final one (``pred_test``, ``pred_final``, with one
            column per class for probabilities). The fit side adds the pooled validation prediction (``pooled``),
            the model that validated the row in each repeat (``fold0``, ...) and whether the row was dropped.
        """
        from tabarena.store.rescore import final_prediction

        held, reference = self.arrays(record), self.reference(record)
        if side == "test":
            frame = reference.rows.loc[held.pred_test.index].copy()
            final = final_prediction(record, held, reference.spec.info)
            for name, pred in (("pred_test", held.pred_test), ("pred_final", final)):
                frame = _with(frame, name, pred.values)
            return frame.rename_axis(ROW)
        if side != "fit":
            raise ValueError(f"side is fit or test, not {side!r}.")
        if held.fit_rows is None:
            raise KeyError("the record has no arrays of the fit side: the method reported no validation.")
        from tabarena.pipeline.post import pooled_oof

        frame = reference.rows.loc[held.fit_rows].copy()
        validation = held.validation
        pooled = run_arrays.on_axis(pooled_oof(validation), held.fit_rows)
        frame = _with(frame, "pooled", pooled)
        for r, fold in enumerate(np.asarray(validation.fold_of)):
            frame[f"fold{r}"] = fold
        dropped = np.zeros(len(frame), dtype=bool)
        if validation.dropped is not None:
            dropped[np.asarray(validation.dropped, dtype=np.int64)] = True
        frame["dropped"] = dropped
        return frame.rename_axis(ROW)

    def verify(self, record: RunRecord, *, against: Literal["reference", "container"] = "reference") -> None:
        """Hold every hash of a record against the rows of its split.

        Args:
            record: A record of this store.
            against: ``reference``: the reference file of the split. ``container``: the pinned container of the
                release the record names, which is fetched.

        Raises:
            VerificationError: A statement of the record does not hold; the message lists all that do not.
        """
        if against == "reference":
            reference = self.reference(record)
        elif against == "container":
            from data_foundry.release import get_release

            task = get_release(record.data.release).task(record.item.dataset)
            reference = task.split(record.item.repeat, record.item.fold).reference()
        else:
            raise ValueError(f"against is reference or container, not {against!r}.")
        found = mismatches(record, self.arrays(record), reference)
        if found:
            item = record.item
            head = f"{item.method} c{item.config} on {item.dataset} r{item.repeat}_f{item.fold}"
            raise VerificationError(f"{head} against the {against}:\n  " + "\n  ".join(found))


def _with(frame: pd.DataFrame, name: str, values: np.ndarray) -> pd.DataFrame:
    values = np.asarray(values)
    if values.ndim == 1:
        return frame.assign(**{name: values})
    return frame.assign(**{f"{name}.{c}": values[:, c] for c in range(values.shape[1])})
