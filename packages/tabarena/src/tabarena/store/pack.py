"""From the item folders of a run to the files of one upload.

A run leaves one folder per item and attempt, with a record and up to four array files. An upload holds the same
numbers in fewer files: per dataset one table of records, and per outer split one file per tier with the arrays of
every config, each under its own column prefix. No value is changed on the way: a column is copied as the run
wrote it, and the sha256 a record states for its item files is checked before they are read.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa

from tabarena.run import arrays
from tabarena.run.record import RunRecord
from tabarena.run.recorder import INFO_FILE, RECORD_FILE
from tabarena.store import layout

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

MANIFEST_SCHEMA = 1
KINDS_KEY = b"tabarena_kinds"
"""Schema metadata of a merged file: per column prefix, the kinds its item file stated."""
LOG_FILE = "log.txt"
ROW = "row"

RECORD_COLUMNS = (
    "method",
    "method_version",
    "config",
    "dataset",
    "fit_key",
    "release",
    "repeat",
    "fold",
    "seed_replicate",
    "attempt",
    "fallback",
    "status",
    "governs",
    "exit_cause",
    "signature",
    "metric",
    "score_fp",
    "test_error",
    "test_error_raw",
    "val_error",
    "fit_s",
    "predict_s",
    "fit_no_val_s",
    "val_rows_hash",
    "test_labels_hash",
    "prefix",
    "test_file",
    "fit_file",
    "children_file",
    "info_file",
    "json",
)
"""The columns of a records file. ``json`` is the whole record; the others are copies of its fields for filtering."""


class PackError(ValueError):
    """The item folders do not make one upload."""


def prefix_of(config: int, seed_replicate: int = 0) -> str:
    """The column prefix of one config in a merged file."""
    return f"c{config}" if seed_replicate == 0 else f"c{config}_s{seed_replicate}"


UNKNOWN_FIT_KEY = "unknown"
"""The build a failure is filed under when no record of its dataset names one."""


@dataclass(frozen=True)
class _Item:
    record: RunRecord
    folder: Path
    fit_key: str
    """The record's fit key; for a failure the launcher recorded without opening the task, that of its dataset."""

    @property
    def split(self) -> tuple[str, str, int, int]:
        key = self.record.item
        return key.dataset, self.fit_key, key.repeat, key.fold

    @property
    def slot(self) -> tuple[str, str, int, int, int, int]:
        key = self.record.item
        return (*self.split, key.config, key.seed_replicate)

    @property
    def prefix(self) -> str:
        return prefix_of(self.record.item.config, self.record.item.seed_replicate)


def _checked(item: _Item, name: str) -> Path | None:
    """The array file ``name`` of an item, after its sha256 was held against the record; ``None`` when it has none."""
    stated = item.record.predictions.files.get(name)
    if stated is None:
        return None
    path = item.folder / name
    if not path.is_file() or arrays.sha256_file(path) != stated:
        raise PackError(f"{path} is not the file its record states (sha256 {stated[:12]}).")
    return path


def _prefixed(table: pa.Table, prefix: str) -> dict[str, pa.ChunkedArray]:
    return {f"{prefix}.{name}": table.column(name) for name in table.column_names if name != ROW}


def _merge(
    items: list[_Item], name: str, out: Path, file_of: Callable[..., str], at: tuple, *, several: bool = False
) -> dict[str, str]:
    """Merge the file ``name`` of ``items`` into one file per row axis.

    Args:
        items: The items of one outer split.
        name: The item file to merge.
        out: The upload's folder.
        file_of: The layout function of the tier.
        at: The split: dataset, fit key, repeat, fold.
        several: Whether the items may name other rows, each row axis then gets a file of its own.

    Returns:
        Per column prefix, the file (relative to ``out``) that holds its columns.

    Raises:
        PackError: The items name other rows and ``several`` is not set.
    """
    groups: dict[bytes, tuple[pa.ChunkedArray, dict[str, pa.ChunkedArray], dict[str, dict]]] = {}
    where: dict[str, bytes] = {}
    for item in items:
        path = _checked(item, name)
        if path is None:
            continue
        table = arrays.read_table(path)
        axis = table.column(ROW).to_numpy().tobytes()
        _rows, columns, kinds = groups.setdefault(axis, (table.column(ROW), {}, {}))
        columns.update(_prefixed(table, item.prefix))
        kinds[item.prefix] = arrays.kinds_of(path)
        where[item.prefix] = axis
    if len(groups) > 1 and not several:
        raise PackError(f"the configs of {at[0]} r{at[2]}_f{at[3]} name other rows in {name}.")
    files = {}
    for number, (axis, (rows, columns, kinds)) in enumerate(groups.items()):
        file = file_of(*at, number) if number else file_of(*at)
        table = pa.table({ROW: rows, **columns})
        arrays.write_table(out / file, table, {KINDS_KEY: json.dumps(kinds, sort_keys=True).encode()})
        files.update({prefix: file for prefix, held in where.items() if held == axis})
    return files


def _write_info(items: list[_Item], path: Path) -> list[str]:
    infos = {}
    for item in items:
        file = _checked(item, INFO_FILE)
        if file is not None:
            infos[item.prefix] = json.loads(file.read_text())
    if not infos:
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.CompressedOutputStream(str(path), "zstd") as stream:
        stream.write(json.dumps(infos, sort_keys=True).encode())
    return list(infos)


def read_info(path: Path) -> dict[str, Any]:
    """The raw info of every config in an info file, by column prefix."""
    with pa.CompressedInputStream(str(path), "zstd") as stream:
        return json.loads(stream.read())


def _row(item: _Item, *, governs: bool, files: dict[str, str]) -> dict[str, Any]:
    record = item.record
    key, scores, timing, failure = record.item, record.scores, record.timing, record.failure
    return {
        **key.model_dump(),
        "fit_key": item.fit_key,
        "release": None if record.data is None else record.data.release,
        "status": record.status,
        "governs": governs,
        "exit_cause": None if failure is None else failure.exit_cause,
        "signature": None if failure is None else failure.signature,
        "metric": None if scores is None else scores.metric,
        "score_fp": None if scores is None else scores.score_fp,
        "test_error": None if scores is None else scores.test_error,
        "test_error_raw": None if scores is None else scores.test_error_raw,
        "val_error": None if scores is None else scores.val_error,
        "fit_s": None if timing is None else timing.fit_s,
        "predict_s": None if timing is None else timing.predict_s,
        "fit_no_val_s": None if timing is None else timing.fit_no_val_s,
        "val_rows_hash": None if record.data is None else record.data.val_rows_hash,
        "test_labels_hash": None if record.data is None else record.data.test_labels_hash,
        "prefix": item.prefix,
        "test_file": files.get("test"),
        "fit_file": files.get("fit"),
        "children_file": files.get("children"),
        "info_file": files.get("info"),
        "json": record.model_dump_json(),
    }


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(RECORD_COLUMNS))
    for column in ("test_error", "test_error_raw", "val_error", "fit_s", "predict_s", "fit_no_val_s"):
        frame[column] = frame[column].astype("float64")
    order = ["repeat", "fold", "config", "seed_replicate", "attempt"]
    return frame.sort_values(order, kind="stable").reset_index(drop=True)


def find_items(
    items: str | Path | Sequence[str | Path], method: str | None = None, study: str | None = None
) -> list[_Item]:
    """Every item folder below ``items`` that holds a record, for one method on the leaderboard or in one study.

    ``items`` is one folder or several: the items of a run and those of its reruns.

    Raises:
        PackError: The folders hold several methods and ``method`` names none, hold the leaderboard results and a
            study or several studies and ``study`` names none, hold no record, or hold a failure without a
            build for a dataset that has several.
    """
    folders = [Path(items)] if isinstance(items, (str, Path)) else [Path(folder) for folder in items]
    items = ", ".join(str(folder) for folder in folders)
    read = []
    for path in sorted(path for folder in folders for path in folder.rglob(RECORD_FILE)):
        record = RunRecord.model_validate_json(path.read_text())
        if (method is None or record.item.method == method) and (study is None or record.item.study == study):
            read.append((record, path.parent))
    methods = sorted({record.item.method for record, _ in read})
    if len(methods) != 1:
        raise PackError(f"{items} holds records of {methods or 'no method'}; an upload holds one method.")
    studies = sorted({record.item.study for record, _ in read})
    if len(studies) != 1:
        named = ", ".join(f"the study {name}" if name else "the leaderboard" for name in studies)
        raise PackError(
            f"{items} holds records of {named}; an upload holds the leaderboard results of a method or one study of it."
        )
    builds: dict[str, set[str]] = defaultdict(set)
    for record, _ in read:
        if record.item.fit_key:
            builds[record.item.dataset].add(record.item.fit_key)
    found = []
    for record, folder in read:
        fit_key, known = record.item.fit_key, builds[record.item.dataset]
        if not fit_key:
            if len(known) > 1:
                raise PackError(f"a failure of {record.item.dataset} names no build, and its dataset has {len(known)}.")
            fit_key = next(iter(known), UNKNOWN_FIT_KEY)
        found.append(_Item(record, folder, fit_key))
    return found


def _certificate(path: str | Path, method: str, out: Path) -> str:
    """Copy the certificate of ``method`` into an upload and return its key."""
    from tabarena.certify.certificate import Certificate

    held = Certificate.model_validate_json(Path(path).read_text())
    if held.method != method:
        raise PackError(f"{path} is the certificate of {held.method}, and the results are of {method}.")
    (out / layout.CERTIFICATE_FILE).write_text(held.model_dump_json(indent=1))
    return held.key


def _triage(path: str | Path, out: Path) -> int:
    """Copy the entries of a triage worklist into an upload and return their number."""
    import yaml

    entries = yaml.safe_load(Path(path).read_text()) or []
    if not isinstance(entries, list) or not all(isinstance(entry, dict) and "signature" in entry for entry in entries):
        raise PackError(f"{path} is no triage worklist: a list of entries with a signature each.")
    (out / layout.TRIAGE_FILE).write_text(json.dumps(entries, indent=1, sort_keys=True, default=str) + "\n")
    return len(entries)


def pack(
    items: str | Path | Sequence[str | Path],
    out: str | Path,
    *,
    method: str | None = None,
    study: str | None = None,
    certificate: str | Path | None = None,
    triage: str | Path | None = None,
    post: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge the item folders of a run into the files of one upload.

    The last attempt of an item governs: its arrays are merged when it succeeded, and nothing is merged for an
    item whose last attempt failed. The records of all attempts are kept. A rerun after a fix plans its items as
    the attempts after those of the run (``tabflow triage --rerun-store``), so the folders of both pack into
    one upload.

    Args:
        items: The folder that holds the item folders: the ``items/`` of a run store, or a copy of it. Several
            folders are the run and its reruns.
        out: An empty folder for the upload's files.
        method: The method to pack, when the folder holds several.
        study: The study to pack, when the folder holds the leaderboard results and a study, or several studies; an
            empty string is the leaderboard. The manifest states it, and the upload goes where it says.
        certificate: The certificate the method ran under; it is stored with the results.
        triage: The triage worklist of the run for this method version (``tabflow triage`` writes it); what
            was decided about each failure is stored with the results, where evaluation reads it.
        post: Calibration and the decision rule, by place, that a leaderboard applies to the results when it
            reads them. They are fitted here, once, on every finished governing record and kept per dataset build
            in a post-hoc file of the upload (:mod:`tabarena.store.post_hoc`), which a read with the same
            elements takes in place of fitting them. This reads the labels of the splits from the release.

    Returns:
        The manifest that was written to ``manifest.json``.

    Raises:
        PackError: A file is not the one its record states, two records name one attempt, the configs of a split
            name other test rows, a record of the leaderboard states a sample of the test side, the certificate is of
            another method, the worklist is none, ``out`` is not empty, or the folder holds records of the leaderboard
            and of a study and ``study`` names none.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise PackError(f"{out} is not empty.")
    found = find_items(items, method, study)
    sampled = [i for i in found if not i.record.item.study and i.record.data and i.record.data.test_sample]
    if sampled:
        raise PackError(
            f"{len(sampled):,} records of the leaderboard state a sample of the test side, the first in "
            f"{sampled[0].folder}: the leaderboard predicts every test row, and a sample belongs to a study."
        )
    last: dict[tuple, _Item] = {}
    seen: set[tuple] = set()
    for item in found:
        attempt = (*item.slot, item.record.item.attempt)
        if attempt in seen:
            raise PackError(f"two records name the attempt {attempt}.")
        seen.add(attempt)
        if item.slot not in last or item.record.item.attempt > last[item.slot].record.item.attempt:
            last[item.slot] = item
    by_split: dict[tuple, list[_Item]] = defaultdict(list)
    for item in last.values():
        if item.record.status == "ok":
            by_split[item.split].append(item)

    files_of: dict[tuple, dict[str, str]] = defaultdict(dict)
    for (dataset, fit_key, repeat, fold), ok in sorted(by_split.items()):
        ok.sort(key=lambda item: item.slot)
        at = (dataset, fit_key, repeat, fold)
        test = _merge(ok, arrays.TEST_FILE, out, layout.test_file, at)
        fit = _merge(ok, arrays.FIT_FILE, out, layout.fit_file, at, several=True)
        children = _merge(ok, arrays.CHILDREN_FILE, out, layout.children_file, at)
        info = layout.info_file(dataset, fit_key, repeat, fold)
        with_info = _write_info(ok, out / info)
        for item in ok:
            held = {"test": test.get(item.prefix), "fit": fit.get(item.prefix), "children": children.get(item.prefix)}
            held["info"] = info if item.prefix in with_info else None
            files_of[item.slot] = {tier: file for tier, file in held.items() if file is not None}

    by_build: dict[tuple[str, str], list[_Item]] = defaultdict(list)
    for item in found:
        by_build[item.split[:2]].append(item)
    for (dataset, fit_key), held in sorted(by_build.items()):
        rows = [_row(i, governs=last[i.slot] is i, files=files_of[i.slot] if last[i.slot] is i else {}) for i in held]
        arrays.write_frame(out / layout.records_file(dataset, fit_key), _frame(rows))
        failed = [i for i in held if i.record.status == "failed"]
        if failed:
            logs = _frame([_row(i, governs=last[i.slot] is i, files={}) for i in failed]).drop(columns="json")
            by_attempt = {(*i.slot[2:], i.record.item.attempt): i for i in failed}
            order = zip(logs.repeat, logs.fold, logs.config, logs.seed_replicate, logs.attempt, strict=True)
            logs["log"] = [_log(by_attempt[key].folder) for key in order]
            arrays.write_frame(out / layout.failures_file(dataset, fit_key), logs)
        if post and any(element is not None for element in post.values()):
            _write_post_hoc([i for i in held if last[i.slot] is i and i.record.status == "ok"], post, out)

    packed = found[0].record.item.method
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "method": packed,
        "study": found[0].record.item.study,
        "certificate": None if certificate is None else _certificate(certificate, packed, out),
        "triage": None if triage is None else _triage(triage, out),
        "records": len(found),
        "items": len(last),
        "ok": sum(item.record.status == "ok" for item in last.values()),
        "files": manifest_files(out),
    }
    (out / layout.MANIFEST_FILE).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def _write_post_hoc(items: list[_Item], post: Mapping[str, Any], out: Path) -> None:
    """Write the post-hoc file of one dataset build: every finished governing record with ``post`` added."""
    from data_foundry.release import get_release

    from tabarena.store.post_hoc import post_key, post_row, write_post_hoc

    if not items:
        return
    rows, tasks = [], {}
    for item in sorted(items, key=lambda held: held.slot):
        record = item.record
        if record.data.release not in tasks:
            tasks[record.data.release] = get_release(record.data.release).task(record.item.dataset)
        task = tasks[record.data.release]

        def load(item: _Item = item, task: Any = task) -> tuple[Any, Any]:
            return arrays.read_arrays(item.folder), task.split(
                item.record.item.repeat, item.record.item.fold
            ).reference()

        rows.append(post_row(record, post, task.spec.info, load))
    dataset, fit_key = items[0].split[:2]
    write_post_hoc(out / layout.post_hoc_file(post_key(post), dataset, fit_key), rows)


def write_references(release: str, out: str | Path, *, datasets: Sequence[str] | None = None) -> int:
    """Write the reference file of every outer split of a release, under the keys a result store reads.

    A reference file holds the labels and role columns of a split and no feature. It is a function of the
    release, so it is written once per release and shared by every method. The tuned and ensembled entries of an
    evaluation score against them; :func:`tabarena.store.r2.upload` writes those of the splits it uploads.

    Args:
        release: The release, as ``"<line>@<version>"``.
        out: The folder that stands for the bucket: the files go below ``reference/`` in it.
        datasets: The datasets to write; every dataset of the release when ``None``.

    Returns:
        The files written.
    """
    from data_foundry.release import get_release

    released = get_release(release)
    splits = [
        (release, dataset, task.fit_key, facts.repeat, facts.fold)
        for dataset in (released.manifest.names if datasets is None else datasets)
        for task in [released.task(dataset)]
        for facts in task.spec.split_facts
    ]
    return write_split_references(splits, out)


def write_split_references(splits: Iterable[tuple[str, str, str, int, int]], out: str | Path) -> int:
    """Write the reference files of some splits, each a ``(release, dataset, fit_key, repeat, fold)``.

    Raises:
        ValueError: A split names a fit key that is not the one of its dataset in its release.
    """
    from data_foundry.release import get_release

    released: dict[str, Any] = {}
    written = 0
    for release, dataset, fit_key, repeat, fold in sorted(set(splits)):
        if release not in released:
            released[release] = get_release(release)
        task = released[release].task(dataset)
        if task.fit_key != fit_key:
            raise ValueError(f"{dataset} of {release} has the build {task.fit_key}, not {fit_key}.")
        key = layout.reference_key(release, dataset, fit_key, int(repeat), int(fold))
        task.split(repeat, fold).reference().write(Path(out) / key)
        written += 1
    return written


def split_references(run_dir: str | Path) -> list[tuple[str, str, str, int, int]]:
    """The splits whose labels score the results :func:`pack` wrote to ``run_dir``.

    One ``(release, dataset, fit_key, repeat, fold)`` per split with a successful record that names its release.
    """
    run_dir = Path(run_dir)
    found: set[tuple[str, str, str, int, int]] = set()
    for file in read_manifest(run_dir)["files"]:
        if not file.startswith(f"{layout.RECORDS}/"):
            continue
        frame = pd.read_parquet(run_dir / file, columns=["release", "dataset", "fit_key", "repeat", "fold", "status"])
        frame = frame[(frame.status == "ok") & frame.release.notna()]
        found |= {
            (str(r.release), str(r.dataset), str(r.fit_key), int(r.repeat), int(r.fold))
            for r in frame.itertuples(index=False)
        }
    return sorted(found)


def _log(folder: Path) -> str | None:
    path = folder / LOG_FILE
    return path.read_text(errors="replace") if path.is_file() else None


def manifest_files(folder: Path) -> dict[str, dict[str, Any]]:
    """Every file below ``folder`` but the manifest, with its sha256 and size, by path relative to the folder."""
    files = {}
    for path in sorted(Path(folder).rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.is_file() and name != layout.MANIFEST_FILE:
            files[name] = {"sha256": arrays.sha256_file(path), "bytes": path.stat().st_size}
    return files


def read_manifest(folder: str | Path) -> dict[str, Any]:
    """The manifest of a packed upload.

    Raises:
        PackError: The folder has no manifest of this schema.
    """
    path = Path(folder) / layout.MANIFEST_FILE
    manifest = json.loads(path.read_text()) if path.is_file() else {}
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise PackError(f"{folder} holds no manifest of schema {MANIFEST_SCHEMA}.")
    return manifest
