"""Results of TabArena-v0.1 and BeyondArena in the layout of v0.2 results.

A raw result of the old run path is one dict per config and split, with its labels and row ids inside. The
conversion writes the same numbers as the item folders a v0.2 run leaves, and one labels-only task per dataset
that gives the splits their reference files. :func:`tabarena.store.pack` then makes an upload of them, and the
golden tests read that upload and the raw results through one reader.

A result is first brought into the one layout the old processing reads (``BaselineResult.from_dict``): the
validation and test predictions of a bag are then the per-row means of its children, as the old repository
holds them. What an old result does not hold stays empty in its record: the seeds, the pipeline elements, and
the train rows that no child validated.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from data_foundry.task import Predictions, Scores, Task, labels_hash

from tabarena.legacy.benchmark.result.baseline_result import BaselineResult
from tabarena.method.report import Validation
from tabarena.run import arrays
from tabarena.run.record import DataRefs, ItemKey, MethodRef, PredictionRefs, RunRecord, Timing
from tabarena.run.recorder import RECORD_FILE, write_json
from tabarena.run.seeds import Seeds
from tabarena.store import layout

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

LEGACY_ROW = "legacy_row"
"""The one column a converted task holds besides its target: the row id of the old result."""
UNKNOWN_SEED = -1
RANDOM_OFFSET, OTHER_OFFSET = 0, 100_000
_CONFIG = re.compile(r"_([cr])(\d+)(?:_|$)")


def config_of(framework: str) -> int:
    """The config position of an old config name: ``c1`` is 0, ``r<k>`` is ``k``, another ``c<k>`` is 100,000 + k.

    Raises:
        ValueError: The name holds no ``_c<k>`` or ``_r<k>`` part.
    """
    found = _CONFIG.search(framework)
    if found is None:
        raise ValueError(f"{framework!r} names no config (c<k> or r<k>).")
    kind, number = found.group(1), int(found.group(2))
    if kind == "r":
        return RANDOM_OFFSET + number
    return 0 if number == 1 else OTHER_OFFSET + number


def aligned(result: dict | BaselineResult) -> dict:
    """An old result in the one layout the old processing reads; the input is not changed."""
    return BaselineResult.from_dict(result).result


def _dataset(result: dict) -> str:
    return str(result["task_metadata"]["name"])


def _split(result: dict) -> tuple[int, int]:
    meta = result["task_metadata"]
    return int(meta["repeat"]), int(meta["fold"])


def legacy_task(
    name: str, results: Iterable[dict], path: str | Path, *, metrics: Mapping[str, Any] | None = None
) -> Task:
    """A task that holds the labels and the outer splits of one dataset, as its old results state them.

    Its frame has one row per row id that any split names, in ascending id, with the label and the id itself.
    The train side of a split is every row that a result of the split validated.

    Args:
        name: The dataset's name.
        results: Old results of the dataset: at least one per outer split.
        path: The folder the task is written to.
        metrics: Per metric name of the old results, the Data Foundry metric (a name or a spec) that scores
            the task. A name Data Foundry knows needs no entry.

    Raises:
        ValueError: Two results state other labels for a row or other test rows for a split, the class
            labels are not in sorted order, or the metric is unknown to Data Foundry and has no entry.
    """
    labels: dict[int, Any] = {}
    train: dict[tuple[int, int], np.ndarray] = {}
    test: dict[tuple[int, int], np.ndarray] = {}
    first = None
    for result in results:
        sim = result["simulation_artifacts"]
        first = first or result
        classes = sim.get("ordered_class_labels")
        if classes is not None and list(classes) != sorted(classes):
            raise ValueError(f"the class labels of {name} are not in sorted order: {classes}.")
        for ids, values in ((sim["y_val_idx"], sim["y_val"]), (sim["y_test_idx"], sim["y_test"])):
            values = np.asarray(values) if classes is None else np.asarray(classes)[np.asarray(values)]
            for row, label in zip(np.asarray(ids).tolist(), values.tolist(), strict=True):
                if labels.setdefault(row, label) != label:
                    raise ValueError(f"two results of {name} state other labels for row {row}.")
        split = _split(result)
        test_ids = np.sort(np.asarray(sim["y_test_idx"]))
        if not np.array_equal(test.setdefault(split, test_ids), test_ids):
            raise ValueError(f"two results of {name} state other test rows for r{split[0]}_f{split[1]}.")
        train[split] = np.union1d(train.get(split, np.array([], dtype=np.int64)), np.asarray(sim["y_val_idx"]))
    if first is None:
        raise ValueError(f"no result of {name}.")
    ids = np.array(sorted(labels), dtype=np.int64)
    target = str(first["simulation_artifacts"]["label"])
    frame = pd.DataFrame({LEGACY_ROW: ids, target: [labels[i] for i in ids.tolist()]})
    position = pd.Index(ids)
    by_position: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    for (repeat, fold), rows in train.items():
        by_position[repeat][fold] = (position.get_indexer(rows), position.get_indexer(test[(repeat, fold)]))
    old_metric = str(first["metric"])
    return Task.from_frame(
        frame,
        target=target,
        metric=(metrics or {}).get(old_metric, old_metric),
        splits=dict(by_position),
        name=name,
        path=path,
        problem_type=str(first["problem_type"]),
    )


def _values(values: np.ndarray, problem_type: str) -> np.ndarray:
    """Old prediction values with one column per class: a binary result holds the positive class alone."""
    values = np.asarray(values)
    if problem_type == "binary" and values.ndim == 1:
        return np.stack([1 - values, values], axis=1).astype(values.dtype)
    return values


def _prediction(values: np.ndarray, at: np.ndarray, problem_type: str) -> Predictions:
    """Old prediction values of the rows ``at`` (positions in the converted task), in ascending position."""
    order = np.argsort(at, kind="stable")
    kind = "value" if problem_type == "regression" else "proba"
    return Predictions(_values(values, problem_type)[order], kind=kind, index=pd.Index(at[order].astype(np.int64)))


def _validation(sim: dict, at: np.ndarray, axis: pd.Index, problem_type: str) -> tuple[Validation, pd.Index]:
    """The validation of an old result on the row axis ``axis``, and the rows it validated.

    The children of a bag become layers in their order: a child starts the next repeat when a row it
    validated is already in the current one.
    """
    pooled_values = np.asarray(sim["pred_val"])
    bag = sim.get("bag_info") or {}
    per_child = [np.asarray(ids) for ids in bag.get("val_idx_per_child") or []]
    child_values = bag.get("pred_val_per_child") or []
    if not per_child:
        per_child, child_values = [np.arange(len(at))], [pooled_values]
    repeats: list[list[int]] = [[]]
    seen = np.zeros(len(at), dtype=bool)
    for k, ids in enumerate(per_child):
        if seen[ids].any():
            repeats.append([])
            seen[:] = False
        seen[ids] = True
        repeats[-1].append(k)
    fold_of = np.full((len(repeats), len(axis)), -1, dtype=np.int32)
    layers = []
    for r, children in enumerate(repeats):
        ids = np.concatenate([per_child[k] for k in children])
        values = np.concatenate([np.asarray(child_values[k]) for k in children])
        for k in children:
            fold_of[r, axis.get_indexer(at[per_child[k]])] = k
        layers.append(_prediction(values, at[ids], problem_type))
    validated = np.zeros(len(at), dtype=bool)
    validated[np.concatenate(per_child)] = True
    pooled = _prediction(pooled_values[validated], at[validated], problem_type)
    every_row = bool((fold_of >= 0).all())
    kind = "kfold" if every_row and len(per_child) > len(repeats) else "own"
    return Validation(oof=tuple(layers), fold_of=fold_of, kind=kind, pooled=pooled), pooled.index


def convert_result(
    result: dict | BaselineResult, task: Task, folder: Path, *, method: str | None = None, release: str | None = None
) -> RunRecord:
    """Write one old result as the item folder of a v0.2 run.

    Args:
        result: The raw result of one config on one split.
        task: The converted task of its dataset (:func:`legacy_task`).
        folder: The item's folder.
        method: The method's name; the name prefix of the result when ``None``.
        release: What the record names as its release, so a reader finds the reference file of its split.

    Returns:
        The record that was written.
    """
    result = aligned(result)
    sim, meta = result["simulation_artifacts"], result.get("method_metadata") or {}
    problem_type = str(result["problem_type"])
    repeat, fold = _split(result)
    position = pd.Index(task.frame()[LEGACY_ROW].to_numpy())
    test_at = position.get_indexer(np.asarray(sim["y_test_idx"]))
    val_at = position.get_indexer(np.asarray(sim["y_val_idx"]))
    raw = _prediction(sim["pred_test"], test_at, problem_type)
    axis = pd.Index(np.sort(val_at).astype(np.int64))
    validation, val_rows = _validation(sim, val_at, axis, problem_type)
    bag = sim.get("bag_info") or {}
    children = tuple(_prediction(child, test_at, problem_type) for child in bag.get("pred_test_per_child") or [])

    files = arrays.write_test(folder, raw, None)
    fit_files, derived = arrays.write_fit(folder, axis, validation)
    files.update(fit_files)
    files.update(arrays.write_children(folder, children))
    train_labels = task.frame(axis.to_numpy())[task.info.target]
    test_labels = task.frame(raw.index.to_numpy())[task.info.target]
    name = method or str(meta.get("name_prefix") or result["framework"])
    record = RunRecord(
        status="ok",
        item=ItemKey(
            method=name,
            method_version="legacy",
            config=config_of(str(result["framework"])),
            dataset=task.name,
            fit_key=task.fit_key,
            repeat=repeat,
            fold=fold,
        ),
        method=MethodRef(
            model_type=str(meta.get("model_type") or ""),
            ag_key=meta.get("ag_key"),
            hyperparameters=_plain(meta.get("model_hyperparameters") or {}),
            n_children=len(children),
        ),
        pipeline={},
        seeds=Seeds(data=UNKNOWN_SEED, model=UNKNOWN_SEED, refit=UNKNOWN_SEED),
        data=DataRefs(
            release=release,
            uuid=task.spec.uuid,
            problem_type=problem_type,
            n_fit_rows=len(axis),
            n_test_rows=len(raw.index),
            n_features_in=0,
            n_features_model=0,
            fit_rows_hash=arrays.rows_hash(axis),
            val_rows_hash=arrays.rows_hash(val_rows),
            fold_of_hash=arrays.array_hash(validation.fold_of),
            val_kind=validation.kind,
            oof_coverage=len(val_rows) / max(len(axis), 1),
            train_labels_hash=labels_hash(train_labels),
            test_labels_hash=labels_hash(test_labels),
        ),
        scores=Scores(
            metric=str(result["metric"]),
            score_fp=task.spec.fingerprints.score,
            test_error=float(result["metric_error"]),
            test_error_raw=float(result["metric_error"]),
            val_error=None if result.get("metric_error_val") is None else float(result["metric_error_val"]),
            n_test_units=len(raw.index),
            test_labels_hash=labels_hash(test_labels),
        ),
        timing=Timing(fit_s=float(result["time_train_s"]), predict_s=float(result["time_infer_s"])),
        predictions=PredictionRefs(files=files, derived=derived),
        method_reported={
            "legacy_framework": str(result["framework"]),
            "legacy_split_idx": int(result["task_metadata"]["split_idx"]),
        },
    )
    write_json(folder / RECORD_FILE, record.model_dump_json(indent=1))
    return record


def _plain(value: Any) -> Any:
    """Hyperparameters as JSON data: numpy scalars as Python values, anything else unknown as its text."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


def convert_legacy(
    results: Iterable[dict | BaselineResult],
    out: str | Path,
    *,
    release: str,
    method: str | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> list[RunRecord]:
    """Convert the raw results of one method on some datasets.

    Args:
        results: The raw results, one per config and split.
        out: The folder to fill: ``items/`` gets one item folder per result (what :func:`tabarena.store.pack`
            reads), ``tasks/`` one labels-only task per dataset, and ``reference/`` the reference file of every
            split, under the keys a result store reads them at.
        release: The name the records give their release: a name for the old arena, such as ``TabArena-v0.1``.
        method: The method's name; the name prefix of each result when ``None``.
        metrics: Per metric name of the old results, the Data Foundry metric that scores the converted task
            (:func:`legacy_task`). A record keeps the old name and the old errors.

    Returns:
        The records that were written.

    Raises:
        ValueError: A result holds no predictions (a baseline of the old path), so it names no rows; or
            its metric is unknown to Data Foundry and ``metrics`` has no entry for it.
    """
    out = Path(out)
    by_dataset: dict[str, list[BaselineResult]] = defaultdict(list)
    for raw in results:
        result = BaselineResult.from_dict(raw)
        if "simulation_artifacts" not in result.result:
            raise ValueError(f"{result.result['framework']} is a result without predictions: it names no rows.")
        by_dataset[_dataset(result.result)].append(result)
    records = []
    for dataset, held in sorted(by_dataset.items()):
        task = legacy_task(dataset, [result.result for result in held], out / "tasks" / dataset, metrics=metrics)
        for repeat, fold in sorted({_split(result.result) for result in held}):
            key = layout.reference_key(release, dataset, task.fit_key, repeat, fold)
            task.split(repeat, fold).reference().write(out / key)
        for result in held:
            repeat, fold = _split(result.result)
            config = config_of(str(result.result["framework"]))
            folder = out / "items" / dataset / layout.split_name(repeat, fold) / f"c{config}" / "a0"
            records.append(convert_result(result, task, folder, method=method, release=release))
    return records
