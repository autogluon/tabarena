"""One reader for old and new results: both fill the evaluation repository with the same numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.legacy.benchmark.result.source import LegacySource
from tabarena.pipeline import pooled_oof
from tabarena.run import read_arrays
from tabarena.store import (
    RecordSource,
    ResultStore,
    charged_seconds,
    layout,
    pack,
    record_times,
    repository_of,
    sides_of,
)
from tabarena.store.convert import LEGACY_ROW, config_of, convert_legacy
from tabarena.store.source import RECORD_TIMES, RESULT_COLUMNS, config_name

from .helpers import ARENA

OLD_ARENA = "TabArena-v0.1"


def old_result(problem: str, *, config: str, fold: int, n: int = 90, seed: int = 0) -> dict:
    """A raw result of the old run path, with the keys and array shapes it writes."""
    rng = np.random.default_rng([seed, fold, *config.encode()])
    ids = np.arange(100, 100 + n)
    test = ids[ids % 3 == fold]
    # the old path keeps the order of the train frame, not of the ids; every config of a split has the same
    train = np.random.default_rng([seed, fold]).permutation(ids[ids % 3 != fold])
    labels = np.random.default_rng(seed).integers(0, {"binary": 2, "multiclass": 3}.get(problem, 2), size=n)
    values = np.random.default_rng(seed).normal(size=n)
    by_id = pd.Series(values if problem == "regression" else labels, index=ids)

    def predict(rows: np.ndarray) -> np.ndarray:
        if problem == "regression":
            return rng.normal(size=len(rows)).astype(np.float32)
        proba = rng.dirichlet(np.ones(3 if problem == "multiclass" else 2), size=len(rows)).astype(np.float32)
        return proba[:, 1] if problem == "binary" else proba

    # the children name the rows they validated by position in y_val_idx, and the bag's own predictions are
    # the per-row means of its children
    children = np.array_split(rng.permutation(len(train)), 4)
    pred_val = predict(train)
    per_child_test = [predict(test) for _ in children]
    classes = {"binary": [0, 1], "multiclass": [0, 1, 2]}.get(problem)
    return {
        "framework": f"OldModel_{config}_BAG_L1",
        "problem_type": problem,
        "metric": {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}[problem],
        "metric_error": float(rng.uniform(0.1, 0.9)),
        "metric_error_val": float(rng.uniform(0.1, 0.9)),
        "time_train_s": float(rng.uniform(1, 9)),
        "time_infer_s": float(rng.uniform(0.1, 0.9)),
        "task_metadata": {
            "tid": {"binary": 7, "multiclass": 8, "regression": 9}[problem],
            "name": f"old_{problem}",
            "fold": fold,
            "repeat": 0,
            "sample": 0,
            "split_idx": fold,
        },
        "method_metadata": {
            "model_type": "OLD",
            "name_prefix": "OldModel",
            "model_hyperparameters": {"depth": np.int64(3)},
        },
        "simulation_artifacts": {
            "y_val": by_id[train].to_numpy(),
            "y_val_idx": train,
            "y_test": by_id[test].to_numpy(),
            "y_test_idx": test,
            "pred_val": pred_val,
            "pred_test": np.mean(per_child_test, axis=0, dtype=np.float64).astype(np.float32),
            "label": "target",
            "ordered_class_labels": classes,
            "ordered_class_labels_transformed": classes,
            "num_classes": None if classes is None else len(classes),
            "bag_info": {
                "val_idx_per_child": children,
                "pred_test_per_child": per_child_test,
                "pred_val_per_child": [pred_val[child] for child in children],
            },
        },
    }


def test_old_config_names_map_to_config_positions():
    assert [config_of(f"M_{c}_BAG_L1") for c in ("c1", "r1", "r37", "c2")] == [0, 1, 37, 100_002]
    with pytest.raises(ValueError, match="names no config"):
        config_of("AutoGluon_best")
    assert config_name("LightGBM", 3) == "LightGBM_c3" and config_name("LightGBM", 3, 2) == "LightGBM_c3_s2"


def test_old_results_read_the_same_through_both_backends(tmp_path):
    results = [
        old_result(problem, config=config, fold=fold)
        for problem in ("binary", "multiclass", "regression")
        for config in ("c1", "r4")
        for fold in (0, 1, 2)
    ]
    old = repository_of([LegacySource(results)])

    records = convert_legacy(results, tmp_path, release=OLD_ARENA)
    assert len(records) == 18 and {r.item.config for r in records} == {0, 4}
    assert {r.data.val_kind for r in records} == {"kfold"} and all(r.seeds.model == -1 for r in records)
    pack(tmp_path / "items", tmp_path / "packed")
    # the converted items are named by dataset alone, so they are one method's
    hosted = host_converted(tmp_path)
    source = RecordSource(hosted, "OldModel")
    new = repository_of([source])

    assert sorted(new.datasets()) == sorted(old.datasets()) == ["old_binary", "old_multiclass", "old_regression"]
    assert sorted(new.configs()) == ["OldModel_c0", "OldModel_c4"]
    renamed = {"OldModel_c0": "OldModel_c1_BAG_L1", "OldModel_c4": "OldModel_r4_BAG_L1"}
    for record in records:
        legacy = record.method_reported["legacy_framework"]
        assert renamed[config_name("OldModel", record.item.config)] == legacy
    frame = source.results()
    assert set(RESULT_COLUMNS) <= set(frame.columns) and frame.has_arrays.all()
    by_key = {(r["task_metadata"]["name"], r["task_metadata"]["split_idx"], r["framework"]): r for r in results}
    for row in frame.itertuples():
        result = by_key[(row.dataset, row.fold, renamed[row.framework])]
        assert (row.metric_error, row.metric_error_val, row.time_train_s, row.time_infer_s, row.metric) == (
            result["metric_error"], result["metric_error_val"], result["time_train_s"], result["time_infer_s"], result["metric"]
        )  # fmt: skip
    for dataset in old.datasets():
        for fold in (0, 1, 2):
            sim = by_key[(dataset, fold, "OldModel_c1_BAG_L1")]["simulation_artifacts"]
            for name, legacy in renamed.items():
                for side, ids in (("val", sim["y_val_idx"]), ("test", sim["y_test_idx"])):
                    predict = getattr(old, f"predict_{side}"), getattr(new, f"predict_{side}")
                    was = pd.DataFrame(np.asarray(predict[0](dataset=dataset, fold=fold, config=legacy)), index=ids)
                    now = np.asarray(predict[1](dataset=dataset, fold=fold, config=name))
                    assert was.sort_index().to_numpy().tobytes() == now.tobytes(), (dataset, fold, name, side)
                    labels = getattr(old, f"labels_{side}"), getattr(new, f"labels_{side}")
                    was = pd.Series(np.asarray(labels[0](dataset=dataset, fold=fold)), index=ids).sort_index()
                    assert np.array_equal(was.to_numpy(), np.asarray(labels[1](dataset=dataset, fold=fold)))


def host_converted(tmp_path) -> ResultStore:
    import json
    import shutil

    root = tmp_path / "bucket"
    ref = layout.UploadRef.new(OLD_ARENA, "OldModel")
    shutil.copytree(tmp_path / "packed", root / ref.prefix)
    shutil.copytree(tmp_path / "reference", root / "reference")
    pointer = root / layout.current_key(OLD_ARENA, "OldModel")
    pointer.parent.mkdir(parents=True)
    pointer.write_text(json.dumps({"upload": ref.upload}))
    return ResultStore(root, OLD_ARENA)


def test_a_converted_upload_is_verified_like_any_other(tmp_path):
    results = [old_result("binary", config="c1", fold=fold) for fold in (0, 1, 2)]
    convert_legacy(results, tmp_path, release=OLD_ARENA)
    pack(tmp_path / "items", tmp_path / "packed")
    store = host_converted(tmp_path)
    record = store.record(method="OldModel", config=0, dataset="old_binary", repeat=0, fold=2)
    store.verify(record)
    held = store.arrays(record, children=True)
    assert len(held.children) == 4 and held.validation.kind == "kfold"
    rows = store.rows(record, "test")
    assert list(rows.columns)[:2] == ["target", "pred_test.0"]
    task_rows = pd.read_parquet(tmp_path / "tasks" / "old_binary" / "data.parquet")[LEGACY_ROW]
    assert task_rows.iloc[rows.index].tolist() == sorted(results[2]["simulation_artifacts"]["y_test_idx"].tolist())


def test_new_records_fill_the_repository_and_a_config_without_arrays_is_a_baseline(hosted):
    source = RecordSource(hosted.store(), "ToySystem")
    frame = source.results()
    assert len(frame) == 6 and sorted(frame.framework.unique()) == ["ToySystem_c0", "ToySystem_c1", "ToySystem_c3"]
    assert sorted(frame[frame.dataset == "toy_binary"].fold.unique()) == [0, 1]
    repo = repository_of([source])
    assert sorted(repo.configs()) == ["ToySystem_c0", "ToySystem_c1", "ToySystem_c3"]
    store = hosted.store()
    record = store.record(method="ToySystem", config=1, dataset="toy_binary", repeat=0, fold=1)
    held = store.arrays(record)
    val = np.asarray(repo.predict_val(dataset="toy_binary", fold=1, config="ToySystem_c1"))
    assert val.tobytes() == pooled_oof(held.validation).values[:, 1].tobytes(), "binary: the positive class"
    test = np.asarray(repo.predict_test(dataset="toy_reg", fold=0, config="ToySystem_c0"))
    assert test.shape == (60,)
    assert source.hyperparameters()["ToySystem_c1"]["name_prefix"] == "ToySystem"

    with pytest.raises(ValueError, match="two sources give ToySystem_c0"):
        repository_of([source, RecordSource(hosted.store(), "ToySystem")])


def test_one_child_of_a_bag_is_a_holdout_model_from_stored_arrays_alone(hosted):
    """D39: the holdout view of a bagged run stays possible: the child's own validation rows and test prediction."""
    store = hosted.store()
    record = store.record(method="ToySystem", config=0, dataset="toy_binary", repeat=0, fold=0)
    held, reference = store.arrays(record, children=True), store.reference(record)
    child = 2
    validated = held.validation.fold_of[0] == child
    layer = held.validation.oof[0]
    rows = held.fit_rows[validated]
    val = type(layer)(layer.values[layer.index.get_indexer(rows)], kind=layer.kind, index=rows)
    val_error = reference.train_rows(rows.to_numpy()).scorer(val)
    test_error = reference.score(held.children[child]).test_error
    assert 0.0 <= val_error <= 1.0 and 0.0 <= test_error <= 1.0
    n_folds = held.validation.fold_of[0].max() + 1
    assert validated.sum() == len(held.fit_rows) // n_folds and len(held.children) % n_folds == 0
    folder = hosted.items / "ToySystem" / "toy_binary" / "r0_f0" / "c0" / "a0"
    assert read_arrays(folder).children[child].values.tobytes() == held.children[child].values.tobytes()
    assert ARENA


def test_configs_that_validated_other_rows_are_array_groups_of_their_own(tuned):
    source = RecordSource(tuned.store(), "ToyTuned")
    assert source.n_groups() == 2
    groups = source.rows.assign(group=source.groups())
    assert set(groups[groups.group == 1].config) == {6}, "the config that validated a part of the rows"
    with pytest.raises(ValueError, match="validated other rows; read each array group"):
        list(source.artifacts())

    main, partly = source.in_group(0), source.in_group(1)
    assert sorted(main.rows.config.unique()) == [0, 1, 3, 4, 5] and sorted(partly.rows.config.unique()) == [6]
    assert sorted(repository_of([main]).configs()) == [f"ToyTuned_c{c}" for c in (0, 1, 3, 4, 5)]
    with pytest.raises(ValueError, match="validated other rows; a repository holds one array group"):
        repository_of([main, partly])
    with pytest.raises(ValueError, match="two sources hold other rows for split 0"):
        sides_of([main, partly])


def test_a_split_side_names_the_rows_of_the_stored_arrays_and_how_each_config_validated_them(tuned):
    store = tuned.store()
    main = RecordSource(store, "ToyTuned").in_group(0)
    side = sides_of([main])["toy_multi", 0]
    record = store.record(method="ToyTuned", config=5, dataset="toy_multi", repeat=0, fold=0)
    held = store.arrays(record)
    assert np.array_equal(side.val_rows, pooled_oof(held.validation).index)
    assert np.array_equal(side.test_rows, held.pred_test.index)
    assert side.seed == record.seeds.data
    assert sorted(side.post) == [f"ToyTuned_c{c}" for c in (0, 1, 3, 4, 5)]
    assert side.post["ToyTuned_c5"]["calibration"].id == record.pipeline["calibration"].id
    assert side.parts["ToyTuned_c0"] is side.parts["ToyTuned_c3"], "the same inner folds are held once"
    assert not np.array_equal(side.parts["ToyTuned_c5"], side.parts["ToyTuned_c0"]), "other inner folds"
    assert np.array_equal(side.parts["ToyTuned_c5"], held.validation.fold_of[0])


def test_attempts_list_failed_configs_with_the_seconds_they_were_charged(tuned):
    attempts = RecordSource(tuned.store(), "ToyTuned", dataset="toy_reg").attempts()
    assert attempts.config.tolist() == list(range(7)) and attempts.framework[2] == "ToyTuned_c2"
    assert attempts.status.tolist() == ["ok", "ok", "failed", "ok", "ok", "ok", "ok"]
    failed = attempts.iloc[2]
    assert (failed.exit_cause, failed.charged_s > 0, np.isnan(failed.val_error)) == ("exception", True, True)
    done = attempts.iloc[0]
    record = tuned.store().record(method="ToyTuned", config=0, dataset="toy_reg", repeat=0, fold=0)
    assert done.charged_s == pytest.approx(record.timing.fit_s + record.timing.predict_s)
    assert (done.test_error, done.predict_s) == (record.scores.test_error, record.timing.predict_s)


def test_a_run_that_ended_at_a_time_limit_is_charged_the_whole_budget_of_its_clock(tuned):
    store = tuned.store()
    failed = store.record(method="ToyTuned", config=2, dataset="toy_reg", repeat=0, fold=0)
    use = {"budget": {"fit_s": 60.0, "predict_s": 30.0}, "charged": {"fit": 12.0, "predict": 0.0}}

    def charged(cause: str, stage: str = "fit", budget_use: dict | None = use) -> float:
        failure = failed.failure.model_copy(update={"exit_cause": cause, "stage": stage, "budget_use": budget_use})
        return charged_seconds(failed.model_copy(update={"failure": failure, "timing": None}))

    assert charged("exception") == 12.0
    assert charged("hard_kill_timeout") == 60.0
    assert charged("graceful_time_limit") == 60.0
    assert charged("predict_timeout", "predict") == 12.0 + 30.0
    assert charged("hard_kill_timeout", "predict") == 12.0 + 30.0
    assert charged("preempted", "setup", {}) == 0.0, "a failure a launcher wrote states no clocks"


def test_the_final_fit_of_a_record_is_its_refit_or_its_whole_model_phase(tuned):
    record = tuned.store().record(method="ToyTuned", config=0, dataset="toy_reg", repeat=0, fold=0)

    def times(refit: bool, **timing) -> dict[str, float]:
        changed = record.timing.model_copy(update={"parts": {"model": 6.0, "post": 1.0}, **timing})
        method = record.method.model_copy(update={"refit": refit})
        return record_times(record.model_copy(update={"timing": changed, "method": method}))

    refit = times(True, refit_s=2.0, child_fit_s=[3.0, 3.0])
    assert (refit["time_final_fit_s"], refit["time_model_fit_s"]) == (2.0, 6.0), "the refit is the final model"
    bagged = times(False, refit_s=None, child_fit_s=[4.0, 4.0, 4.0])
    assert bagged["time_final_fit_s"] == 6.0, "the fold models of a CV ensemble are the final model, fit in parallel"
    assert bagged["time_model_fit_sequential_s"] == 12.0
    single = times(False, refit_s=None, child_fit_s=[])
    assert single["time_final_fit_s"] == single["time_model_fit_sequential_s"] == 6.0, "a fit without validation"
    assert single["time_post_s"] == 1.0


def test_the_features_of_a_record_count_their_stored_seconds_in_place_of_the_cache_read(tuned):
    record = tuned.store().record(method="ToyTuned", config=0, dataset="toy_reg", repeat=0, fold=0)
    parts = {"features": 5.0, "feature_cache_read": 1.0, "features_test": 2.0, "feature_cache_read_test": 0.5}
    timing = record.timing.model_copy(
        update={"parts": {**parts, "model": 3.0}, "cached_fit_s": 40.0, "cached_predict_s": 4.0, "predict_s": 7.5}
    )
    times = record_times(record.model_copy(update={"timing": timing}))
    assert times["time_features_fit_s"] == 44.0 and times["time_features_predict_s"] == 5.5
    assert times["time_model_predict_s"] == 7.5 + 4.0 - 5.5, "the charged predict clock without the features"
    assert set(record_times(record.model_copy(update={"timing": None}))) == set(RECORD_TIMES)

    attempts = RecordSource(tuned.store(), "ToyTuned", dataset="toy_reg").attempts()
    assert {*RECORD_TIMES, "fit_charged_s", "cpus", "gpus"} <= set(attempts.columns)
    done = attempts.iloc[0]
    assert done.fit_charged_s + done.predict_s == pytest.approx(done.charged_s)
    assert done.cpus == record.resources.cpus and done.gpus == record.resources.gpus
