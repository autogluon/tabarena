"""Tests for the AutoGluon exec models beyond the persist bracket.

Fakes stand in for AutoGluon (shared ones in ``conftest.py``): metadata bookkeeping (the best
model's ``get_info()`` is collected once and read consistently, custom-split index arrays stripped,
the new inference-side keys), the fit / init kwargs that would bypass the validation protocol and
the validation record it reports, the single-child bag-artifact reuse of the timed prediction and
its fallbacks, the children pass of the timed predict (cleared in ``pre_predict``, its arrays taken by
``bag_artifact``, dropped in ``cleanup``, skipped on an older AutoGluon or under bag-level chunking),
the lazy internal-data load of ``get_per_child_val_idx``, the per-fold validation predictions a bag
kept (``get_per_child_val``), the artifact-root environment override, ``uses_ray`` and the feature
metadata the direct-fit wrapper hands to its model. The
``models``-marked classes at the end fit a tiny real RandomForest bag to prove that the children pass
equals the predictor's own path and the per-child forward pass bit for bit, and that the kept per-fold
validation predictions average to the predictor's pooled ones.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.common.features.types import S_BOOL
from autogluon.core.data.label_cleaner import (
    LabelCleanerBinary,
    LabelCleanerDummy,
    LabelCleanerMulticlass,
    LabelCleanerMulticlassToBinary,
)
from autogluon.core.metrics import get_metric
from autogluon.core.models import AbstractModel

from tabarena.legacy.benchmark.exec_models.autogluon import (
    MODEL_ARTIFACTS_BASE_PATH_ENV,
    AGModelWrapper,
    AGSingleBagWrapper,
    AGSingleWrapper,
    AGWrapper,
    _hyperparameters_user_from_info,
    _strip_custom_splits_from_info,
)
from tabarena.legacy.benchmark.exec_models.base import AbstractExecModel
from tests.tabarena.legacy.benchmark.exec_models.conftest import _FakeFittedModel


class _DummyModel(AbstractModel):
    ag_key = "DUMMYMETADATAMODEL"
    ag_name = "DummyMetadataModel"


class _FakePredictor:
    def __init__(self, model: _FakeFittedModel):
        self.model_best = "Dummy_BAG_L1"
        self._trainer = SimpleNamespace(load_model=lambda name: model, models={})
        self.load_model_calls = 0
        trainer_load = self._trainer.load_model

        def counted(name):
            assert name == self.model_best
            self.load_model_calls += 1
            return trainer_load(name)

        self._trainer.load_model = counted

    def model_names(self, can_infer: bool = False) -> list[str]:
        return [self.model_best]

    def model_hyperparameters(self, *args, **kwargs):
        raise AssertionError("get_metadata must read hyperparameters from the collected info")


BAGGED_INFO = {
    "hyperparameters_user": {"model_random_seed": 3},
    "bagged_info": {"child_hyperparameters_user": {"n_estimators": 8}},
}
BAGGED_INFO_NO_ENSEMBLE_ARGS = {
    "hyperparameters_user": {},
    "bagged_info": {"child_hyperparameters_user": {"n_estimators": 8}},
}
SINGLE_INFO = {"hyperparameters_user": {"n_estimators": 8}}


def _make_wrapper(model: _FakeFittedModel) -> AGSingleWrapper:
    wrapper = AGSingleWrapper(
        model_cls=_DummyModel,
        model_hyperparameters={"n_estimators": 8},
        problem_type="regression",
        eval_metric=get_metric("rmse", problem_type="regression"),
    )
    wrapper.predictor = _FakePredictor(model)
    return wrapper


class TestHyperparametersUserFromInfo:
    def test_bagged_appends_ensemble_args(self):
        assert _hyperparameters_user_from_info(BAGGED_INFO) == {
            "n_estimators": 8,
            "ag_args_ensemble": {"model_random_seed": 3},
        }

    def test_bagged_without_ensemble_args(self):
        assert _hyperparameters_user_from_info(BAGGED_INFO_NO_ENSEMBLE_ARGS) == {"n_estimators": 8}

    def test_bagged_does_not_mutate_info(self):
        info = {
            "hyperparameters_user": {"model_random_seed": 3},
            "bagged_info": {"child_hyperparameters_user": {"n_estimators": 8}},
        }
        _hyperparameters_user_from_info(info)
        assert info["bagged_info"]["child_hyperparameters_user"] == {"n_estimators": 8}

    def test_single_model(self):
        assert _hyperparameters_user_from_info(SINGLE_INFO) == {"n_estimators": 8}


class TestGetMetadata:
    def test_collects_info_once_and_shares_it(self):
        model = _FakeFittedModel(BAGGED_INFO)
        wrapper = _make_wrapper(model)

        metadata = wrapper.get_metadata()

        assert model.get_info_calls == 1
        assert wrapper.predictor.load_model_calls == 1
        assert metadata["info"] is BAGGED_INFO
        assert metadata["hyperparameters"] == {"n_estimators": 8, "ag_args_ensemble": {"model_random_seed": 3}}
        assert metadata["model_cls"] == "_DummyModel"
        assert metadata["model_type"] == "DUMMYMETADATAMODEL"
        assert metadata["disk_usage"] == 42
        assert metadata["num_cpus_child"] == 2
        assert metadata["fit_metadata"] == {"fit": "metadata"}
        assert metadata["memory_usage_estimate"] == 12345

    def test_parts_collect_info_themselves_when_not_given(self):
        model = _FakeFittedModel(SINGLE_INFO)
        wrapper = _make_wrapper(model)

        assert wrapper.get_hyperparameters() == {"n_estimators": 8}
        assert wrapper.get_metadata_init()["hyperparameters"] == {"n_estimators": 8}
        assert wrapper.get_metadata_fit()["info"] is SINGLE_INFO
        assert model.get_info_calls == 3

    def test_records_inference_side_keys(self):
        info = {
            **BAGGED_INFO,
            "children_info": {"S1F1": {"shared_weights": {"library": "lib"}}, "S1F2": {}},
        }
        model = _FakeFittedModel(info)
        wrapper = _make_wrapper(model)
        wrapper._persisted_models = ["Dummy_BAG_L1"]
        wrapper._prepared_models = ["Dummy_BAG_L1", "S1F1"]

        metadata = wrapper.get_metadata()

        assert metadata["persist"] is True
        assert metadata["persisted_models"] == ["Dummy_BAG_L1"]
        assert metadata["prepared_for_inference"] == ["Dummy_BAG_L1", "S1F1"]
        assert metadata["shared_weights"]["children"] == {"S1F1": {"library": "lib"}, "S1F2": None}
        assert set(metadata["shared_weights"]["registry"]) >= {"capacity", "stats", "entries"}
        assert metadata["per_child_test_source"] is None  # no bag artifact collected yet

    def test_single_model_has_no_shared_weights_children(self):
        metadata = _make_wrapper(_FakeFittedModel(SINGLE_INFO)).get_metadata()
        assert metadata["shared_weights"]["children"] == {}


class TestStripCustomSplits:
    def test_strips_every_known_location_and_counts(self):
        splits = [(np.arange(3), np.arange(3, 6))]
        info = {
            "hyperparameters_user": {"ag_args_ensemble": {"custom_splits": splits, "num_folds": 8}},
            "hyperparameters": {"custom_splits": splits, "use_child_oof": False},
            "bagged_info": {
                "child_hyperparameters_user": {"ag_args_ensemble": {"custom_splits": splits}},
                "child_hyperparameters": {"custom_splits": splits, "n_estimators": 8},
                "num_child_models": 8,
            },
        }
        stripped, count = _strip_custom_splits_from_info(info)
        assert count == 4
        assert stripped["hyperparameters_user"]["ag_args_ensemble"] == {"num_folds": 8}
        assert stripped["hyperparameters"] == {"use_child_oof": False}
        assert stripped["bagged_info"]["child_hyperparameters_user"]["ag_args_ensemble"] == {}
        assert stripped["bagged_info"]["child_hyperparameters"] == {"n_estimators": 8}
        assert stripped["bagged_info"]["num_child_models"] == 8
        # The input is left untouched.
        assert info["hyperparameters"]["custom_splits"] is splits

    def test_returns_the_same_object_when_nothing_to_strip(self):
        info = {"hyperparameters_user": {"n_estimators": 8}, "bagged_info": {"num_child_models": 8}}
        stripped, count = _strip_custom_splits_from_info(info)
        assert stripped is info
        assert count == 0

    def test_get_metadata_strips_the_collected_info(self):
        # A bag's ``hyperparameters_user`` are its bag-level params, where AutoGluon puts the predictor-level
        # ``custom_splits`` next to the seed.
        splits = [(np.arange(2), np.arange(2, 4))]
        info = {
            "hyperparameters_user": {"custom_splits": splits, "model_random_seed": 3},
            "bagged_info": {"child_hyperparameters_user": {"n_estimators": 8}},
        }
        wrapper = _make_wrapper(_FakeFittedModel(info))
        metadata = wrapper.get_metadata()
        assert metadata["hyperparameters"] == {"n_estimators": 8, "ag_args_ensemble": {"model_random_seed": 3}}
        assert metadata["info"]["hyperparameters_user"] == {"model_random_seed": 3}
        assert info["hyperparameters_user"]["custom_splits"] is splits  # the model's own info is untouched


class TestValidationBypassBans:
    @pytest.mark.parametrize(
        "key",
        ["validation_structure", "use_bag_holdout", "holdout_frac", "tuning_data", "dynamic_stacking", "refit_full"],
    )
    def test_predictor_level_validation_knobs_are_rejected_in_fit_kwargs(self, key):
        with pytest.raises(AssertionError, match="validation protocol"):
            AGSingleWrapper(
                model_cls=_DummyModel,
                model_hyperparameters={},
                fit_kwargs={key: 1},
                problem_type="regression",
                eval_metric=get_metric("rmse", problem_type="regression"),
            )

    @pytest.mark.parametrize("key", ["groups", "learner_kwargs"])
    def test_predictor_init_validation_knobs_are_rejected(self, key):
        with pytest.raises(AssertionError, match="validation protocol"):
            AGSingleWrapper(
                model_cls=_DummyModel,
                model_hyperparameters={},
                init_kwargs={key: 1},
                problem_type="regression",
                eval_metric=get_metric("rmse", problem_type="regression"),
            )

    def test_use_task_specific_validation_is_not_a_wrapper_argument(self):
        with pytest.raises(TypeError, match="task_specific_validation"):
            AGWrapper(problem_type="regression", eval_metric=None, use_task_specific_validation=True)


class TestValidationRecord:
    def test_bag_record_reads_the_collected_info(self):
        info = {
            "hyperparameters_user": {},
            "hyperparameters": {
                "use_child_oof": True,
                "refit_folds": False,
                "fold_fitting_strategy": "sequential_local",
                "n_neighbors": 20,
            },
            "bagged_info": {
                "num_child_models": 1,
                "_n_repeats": 1,
                "_k_per_n_repeat": [8],
                "bagged_mode": True,
                "child_hyperparameters_user": {},
            },
        }
        model = _FakeFittedModel(info)
        model._child_oof = True
        wrapper = _make_wrapper(model)
        wrapper.get_metadata()

        record = wrapper.get_validation_record()
        assert record["num_child_models"] == 1
        assert record["child_oof"] is True
        assert record["k_per_n_repeat"] == [8]
        assert record["bag_params"] == {
            "use_child_oof": True,
            "refit_folds": False,
            "fold_fitting_strategy": "sequential_local",
        }
        # Nothing was resolved in this fake fit and the fake trainer reports no fold counts.
        assert "regime" not in record
        assert record["num_bag_folds_fitted"] is None

    def test_record_before_metadata_is_collected_has_only_the_trainer_part(self):
        wrapper = _make_wrapper(_FakeFittedModel(SINGLE_INFO))
        assert wrapper.get_validation_record() == {"num_bag_folds_fitted": None, "num_bag_sets_fitted": None}


# --- artifact root override -------------------------------------------------------------


class TestModelArtifactsBasePathOverride:
    @staticmethod
    def _frames():
        return pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}), pd.Series([1.0, 2.0, 3.0, 4.0])

    def test_env_replaces_default_base_path_on_the_fit_copy_only(self, monkeypatch, tmp_path):
        X, y = self._frames()
        wrapper = AGWrapper(
            init_kwargs={"default_base_path": "/configured/root"},
            problem_type="regression",
            eval_metric=get_metric("rmse", problem_type="regression"),
        )
        monkeypatch.setenv(MODEL_ARTIFACTS_BASE_PATH_ENV, str(tmp_path))
        _, init_kwargs, _ = wrapper._build_predictor_args(X=X, y=y, X_val=None, y_val=None)
        assert init_kwargs["default_base_path"] == str(tmp_path)
        assert wrapper.init_kwargs["default_base_path"] == "/configured/root"  # the configured kwargs are untouched

        monkeypatch.delenv(MODEL_ARTIFACTS_BASE_PATH_ENV)
        _, init_kwargs, _ = wrapper._build_predictor_args(X=X, y=y, X_val=None, y_val=None)
        assert init_kwargs["default_base_path"] == "/configured/root"

    def test_env_without_a_configured_base_path_adds_nothing(self, monkeypatch, tmp_path):
        X, y = self._frames()
        wrapper = AGWrapper(problem_type="regression", eval_metric=get_metric("rmse", problem_type="regression"))
        monkeypatch.setenv(MODEL_ARTIFACTS_BASE_PATH_ENV, str(tmp_path))
        _, init_kwargs, _ = wrapper._build_predictor_args(X=X, y=y, X_val=None, y_val=None)
        assert "default_base_path" not in init_kwargs

    def test_single_wrapper_metadata_keeps_the_configured_path(self, monkeypatch, tmp_path):
        X, y = self._frames()
        wrapper = AGSingleWrapper(
            model_cls=_DummyModel,
            model_hyperparameters={},
            init_kwargs={"default_base_path": "/configured/root"},
            problem_type="regression",
            eval_metric=get_metric("rmse", problem_type="regression"),
        )
        monkeypatch.setenv(MODEL_ARTIFACTS_BASE_PATH_ENV, str(tmp_path))
        _, init_kwargs, _ = wrapper._build_predictor_args(X=X, y=y, X_val=None, y_val=None)
        assert init_kwargs["default_base_path"] == str(tmp_path)
        assert wrapper.get_metadata_init(info=SINGLE_INFO)["init_kwargs_extra"] == {
            "default_base_path": "/configured/root"
        }


# --- uses_ray ---------------------------------------------------------------------------


class TestUsesRay:
    @staticmethod
    def _kwargs(*, fit_kwargs: dict | None = None, ag_args_ensemble: dict | None = None, model_cls=_DummyModel):
        hyperparameters = {"ag_args_ensemble": ag_args_ensemble} if ag_args_ensemble is not None else {}
        return {"model_cls": model_cls, "model_hyperparameters": hyperparameters, "fit_kwargs": fit_kwargs or {}}

    def test_defaults(self):
        assert AbstractExecModel.uses_ray is False
        assert AGWrapper.uses_ray_for({}) is True  # a full predictor may bag in parallel

    def test_no_bag_is_false(self):
        assert AGSingleWrapper.uses_ray_for(self._kwargs(fit_kwargs={"num_cpus": 4})) is False
        assert AGSingleWrapper.uses_ray_for(self._kwargs(fit_kwargs={"num_bag_folds": 1})) is False
        assert AGSingleWrapper.uses_ray_for(self._kwargs(fit_kwargs={"num_bag_folds": None})) is False

    @pytest.mark.parametrize(
        "fit_kwargs",
        [{"fit_strategy": "parallel"}, {"dynamic_stacking": True}, {"dynamic_stacking": "auto"}, {"auto_stack": True}],
    )
    def test_predictor_level_options_are_true(self, fit_kwargs):
        assert AGSingleWrapper.uses_ray_for(self._kwargs(fit_kwargs=fit_kwargs)) is True

    def test_bag_follows_the_fold_fitting_strategy(self):
        sequential = self._kwargs(
            fit_kwargs={"num_bag_folds": 8, "num_gpus": 0},
            ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
        )
        parallel = self._kwargs(
            fit_kwargs={"num_bag_folds": 8, "num_gpus": 0}, ag_args_ensemble={"fold_fitting_strategy": "parallel_local"}
        )
        assert AGSingleWrapper.uses_ray_for(sequential, problem_type="binary") is False
        assert AGSingleWrapper.uses_ray_for(parallel, problem_type="binary") is True
        assert AGSingleBagWrapper.uses_ray_for(parallel) is True  # inherited

    def test_unknown_gpu_count_considers_both_variants(self):
        ensemble = {"fold_fitting_strategy": "sequential_local", "fold_fitting_strategy_gpu": "parallel_local"}
        unknown = self._kwargs(fit_kwargs={"num_bag_folds": 8}, ag_args_ensemble=ensemble)
        cpu = self._kwargs(fit_kwargs={"num_bag_folds": 8, "num_gpus": 0}, ag_args_ensemble=ensemble)
        assert AGSingleWrapper.uses_ray_for(unknown) is True
        assert AGSingleWrapper.uses_ray_for(cpu) is False

    def test_registry_key_is_resolved(self):
        kwargs = self._kwargs(
            fit_kwargs={"num_bag_folds": 8, "num_gpus": 0},
            ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
            model_cls="GBM",
        )
        assert AGSingleWrapper.uses_ray_for(kwargs) is False

    def test_model_wrapper_is_false(self):
        assert AGModelWrapper.uses_ray_for({"model_cls": _DummyModel, "fit_kwargs": {"num_gpus": 1}}) is False


# --- per-child test artifact: reuse of the timed prediction -----------------------------


class _FakeSingleChildBag:
    """A served bag: one child by default, no post-hoc transform, no chunking; counts forward passes."""

    name = "Dummy_BAG_L1"

    def __init__(self, *, n_children: int = 1, temperature_scalar=None, conformalize=None, max_batch_size=None):
        self.n_children = n_children
        self.temperature_scalar = temperature_scalar
        self.conformalize = conformalize
        self._max_batch_size = max_batch_size
        self.forward_calls = 0
        self._refit_oof = True
        self._oof_fold_val_idx = [np.array([0, 2]), np.array([1, 3])]

    def _get_max_batch_size(self):
        return self._max_batch_size

    def can_predict_proba(self) -> bool:
        return True

    def predict_proba_children(self, X):
        self.forward_calls += 1
        return [np.full(len(X), 0.5, dtype=np.float32) for _ in range(self.n_children)]

    def get_oof_fold_val_idx(self, X, y):
        assert self._refit_oof
        return self._oof_fold_val_idx


class _FakeBagPredictor:
    def __init__(self, learner, model):
        self._learner = learner
        self.model_best = model.name
        self._trainer = SimpleNamespace(load_model=lambda name: model, models={})

    def model_names(self, can_infer: bool = False) -> list[str]:
        return [self.model_best]

    def transform_features(self, data, model):
        return data

    def load_data_internal(self):
        raise AssertionError("the refit branch must not load the internal training data")


def _fake_learner(problem_type: str, label_cleaner):
    """A learner stand-in bound to the real pre- and post-processing of predictions, with an identity feature transform."""
    from autogluon.tabular.learner.abstract_learner import AbstractTabularLearner

    learner = SimpleNamespace(
        problem_type=problem_type,
        label_cleaner=label_cleaner,
        class_labels=getattr(label_cleaner, "ordered_class_labels", None),
        class_labels_transformed=getattr(label_cleaner, "ordered_class_labels_transformed", None),
    )
    learner.label = "label"
    learner.transform_features = lambda X: X
    for name in ("_pre_process_predict_proba", "_post_process_predict_proba", "_post_process_predict"):
        setattr(learner, name, types.MethodType(getattr(AbstractTabularLearner, name), learner))
    return learner


def _bag_wrapper(problem_type: str, label_cleaner, model) -> AGSingleBagWrapper:
    metric = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}[problem_type]
    wrapper = AGSingleBagWrapper(
        model_cls=_DummyModel,
        model_hyperparameters={},
        problem_type=problem_type,
        eval_metric=get_metric(metric, problem_type=problem_type),
    )
    wrapper.predictor = _FakeBagPredictor(_fake_learner(problem_type, label_cleaner), model)
    return wrapper


_X_TEST = pd.DataFrame({"f0": [0.1, 0.2, 0.3, 0.4]})


class TestPerChildTestFromTimedOutput:
    def test_binary_yields_the_positive_class_column(self):
        cleaner = LabelCleanerBinary(y=pd.Series(["no", "yes", "yes", "no"]), verbose=False)
        negative, positive = cleaner.ordered_class_labels
        p = np.array([0.1, 0.9, 0.6, 0.3])
        proba = pd.DataFrame({negative: 1 - p, positive: p})  # float64 two columns, as the predictor returns
        bag = _FakeSingleChildBag()
        wrapper = _bag_wrapper("binary", cleaner, bag)

        artifact = wrapper.bag_artifact(_X_TEST, y_pred=None, y_pred_proba=proba)

        (child,) = artifact["pred_proba_test_per_child"]
        assert child.dtype == np.float32
        assert np.array_equal(child, p.astype(np.float32))
        assert bag.forward_calls == 0
        assert wrapper.per_child_test_source == "timed_prediction"
        assert [list(v) for v in artifact["val_idx_per_child"]] == [[0, 2], [1, 3]]

    def test_multiclass_drops_the_unseen_class_column(self):
        cleaner = LabelCleanerMulticlass(y=pd.Series(["a", "b", "c", "a"]), y_uncleaned=pd.Series(["a", "b", "c", "d"]))
        assert cleaner.ordered_class_labels == ["a", "b", "c", "d"]
        internal = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.25, 0.25]], dtype=np.float32)
        proba = pd.DataFrame(internal, columns=["a", "b", "c"])
        proba["d"] = np.float32(0.0)
        bag = _FakeSingleChildBag()
        wrapper = _bag_wrapper("multiclass", cleaner, bag)

        (child,) = wrapper.get_per_child_test(_X_TEST, model=bag, y_pred_proba=proba)

        assert child.dtype == np.float32
        assert np.array_equal(child, internal)
        assert bag.forward_calls == 0

    def test_regression_yields_the_series_values(self):
        cleaner = LabelCleanerDummy(problem_type="regression")
        values = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
        bag = _FakeSingleChildBag()
        wrapper = _bag_wrapper("regression", cleaner, bag)

        (child,) = wrapper.get_per_child_test(_X_TEST, model=bag, y_pred=pd.Series(values))

        assert child.dtype == np.float32
        assert np.array_equal(child, values)
        assert bag.forward_calls == 0

    @pytest.mark.parametrize(
        "bag_kwargs",
        [{"n_children": 2}, {"temperature_scalar": 1.3}, {"conformalize": 0.1}, {"max_batch_size": 2}],
    )
    def test_fallbacks_take_the_forward_pass(self, bag_kwargs):
        cleaner = LabelCleanerBinary(y=pd.Series(["no", "yes", "yes", "no"]), verbose=False)
        negative, positive = cleaner.ordered_class_labels
        proba = pd.DataFrame({negative: [0.9, 0.1, 0.4, 0.7], positive: [0.1, 0.9, 0.6, 0.3]})
        bag = _FakeSingleChildBag(**bag_kwargs)
        wrapper = _bag_wrapper("binary", cleaner, bag)

        children = wrapper.get_per_child_test(_X_TEST, model=bag, y_pred_proba=proba)

        assert bag.forward_calls == 1
        assert len(children) == bag.n_children
        assert wrapper.per_child_test_source == "child_forward_pass"

    def test_label_cleaner_mismatch_takes_the_forward_pass(self):
        # A multiclass task whose learner collapsed to binary internally: the inverse is not exact.
        y = pd.Series(["a", "b", "a", "b"])
        cleaner = LabelCleanerMulticlassToBinary(y=y, y_uncleaned=y)
        assert cleaner.problem_type_transform == "binary"
        proba = pd.DataFrame({"a": [0.9, 0.1, 0.4, 0.7], "b": [0.1, 0.9, 0.6, 0.3]})
        bag = _FakeSingleChildBag()
        wrapper = _bag_wrapper("multiclass", cleaner, bag)

        wrapper.get_per_child_test(_X_TEST, model=bag, y_pred_proba=proba)

        assert bag.forward_calls == 1
        assert wrapper.per_child_test_source == "child_forward_pass"

    def test_missing_or_misaligned_timed_output_takes_the_forward_pass(self):
        cleaner = LabelCleanerBinary(y=pd.Series(["no", "yes", "yes", "no"]), verbose=False)
        bag = _FakeSingleChildBag()
        wrapper = _bag_wrapper("binary", cleaner, bag)

        wrapper.get_per_child_test(_X_TEST, model=bag)
        assert bag.forward_calls == 1
        assert wrapper._per_child_test_from_timed_output(model=bag, n_rows=4, y_pred=None, y_pred_proba=None) is None

        negative, positive = cleaner.ordered_class_labels
        short = pd.DataFrame({negative: [0.9, 0.1], positive: [0.1, 0.9]})
        assert wrapper._per_child_test_from_timed_output(model=bag, n_rows=4, y_pred=None, y_pred_proba=short) is None


class _FakeChildrenBag(_FakeSingleChildBag):
    """A bag with AutoGluon's per-child pass API; child ``i`` predicts ``(i + 1) * f0`` for every row.

    ``predict_proba_children`` returns the arrays in the row order it was called with, so the
    artifact's shuffle inversion is checkable, and counts its calls (``forward_calls``, shared with the
    forward-pass path, which calls the same method). ``predict_proba_from_children`` is the mean.
    ``predict_proba`` stands in for the predictor's own path and counts separately.
    """

    def __init__(self, *, n_children: int = 2, **kwargs):
        super().__init__(n_children=n_children, **kwargs)
        self.predict_calls = 0

    def child_outputs(self, X: pd.DataFrame) -> list[np.ndarray]:
        f0 = X["f0"].to_numpy(dtype=np.float32)
        return [f0 * np.float32(i + 1) for i in range(self.n_children)]

    def predict_proba_children(self, X: pd.DataFrame) -> list[np.ndarray]:
        self.forward_calls += 1
        return self.child_outputs(X)

    def predict_proba_from_children(self, pred_proba_children: list[np.ndarray]) -> np.ndarray:
        assert len(pred_proba_children) == self.n_children
        return sum(pred_proba_children) / self.n_children

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.predict_calls += 1
        return self.predict_proba_from_children(self.child_outputs(X))


def _children_wrapper(bag, problem_type: str = "binary") -> AGSingleBagWrapper:
    cleaner = (
        LabelCleanerDummy(problem_type="regression")
        if problem_type == "regression"
        else LabelCleanerBinary(y=pd.Series(["no", "yes", "yes", "no"]), verbose=False)
    )
    wrapper = _bag_wrapper(problem_type, cleaner, bag)
    # AGWrapper.pre_predict's persist step needs a real predictor; the children pass does not.
    wrapper.persist = False
    return wrapper


def _expected_frame(wrapper, bag, X: pd.DataFrame) -> pd.DataFrame:
    """What the predictor's own path returns for ``X``: the bag's mean through the learner's post-processing."""
    mean = sum(bag.child_outputs(X)) / bag.n_children
    return wrapper.predictor._learner._post_process_predict_proba(
        y_pred_proba=mean, as_pandas=True, index=X.index, as_multiclass=True, inverse_transform=True
    )


class TestTimedChildrenPass:
    def _shuffled(self, wrapper) -> pd.DataFrame:
        X_shuffled, _inv_perm, _index = wrapper._shuffle_test_rows(_X_TEST)
        assert not np.array_equal(X_shuffled["f0"].to_numpy(), _X_TEST["f0"].to_numpy()), "the shuffle moved rows"
        return X_shuffled

    def test_pass_runs_in_the_timed_predict_and_its_arrays_become_the_artifact(self):
        bag = _FakeChildrenBag()
        wrapper = _children_wrapper(bag)

        wrapper.pre_predict()
        assert wrapper._timed_children_bag is bag
        X_shuffled = self._shuffled(wrapper)
        proba = wrapper._predict_proba(X_shuffled)

        pd.testing.assert_frame_equal(proba, _expected_frame(wrapper, bag, X_shuffled))
        assert bag.forward_calls == 1 and bag.predict_calls == 0, "one pass over the children, no predictor path"
        assert len(wrapper._timed_children) == 2

        artifact = wrapper.bag_artifact(_X_TEST, y_pred_proba=None)

        assert wrapper.per_child_test_source == "timed_children_pass"
        assert bag.forward_calls == 1, "the artifact cost no second pass"
        expected = bag.child_outputs(_X_TEST)  # the original row order
        assert len(artifact["pred_proba_test_per_child"]) == 2
        for child, exp in zip(artifact["pred_proba_test_per_child"], expected, strict=True):
            assert child.dtype == np.float32
            assert np.array_equal(child, exp)
        assert wrapper._timed_children is None, "taken, so a later artifact keeps no arrays alive"
        assert [list(v) for v in artifact["val_idx_per_child"]] == [[0, 2], [1, 3]]

    def test_regression_pass_goes_through_predict(self):
        bag = _FakeChildrenBag()
        wrapper = _children_wrapper(bag, problem_type="regression")
        wrapper.pre_predict()
        X_shuffled = self._shuffled(wrapper)

        y_pred = wrapper._predict(X_shuffled)

        mean = sum(bag.child_outputs(X_shuffled)) / bag.n_children
        expected = wrapper.predictor._learner._post_process_predict(
            y_pred=mean, as_pandas=True, index=X_shuffled.index, inverse_transform=True
        )
        pd.testing.assert_series_equal(y_pred, expected)
        assert bag.forward_calls == 1 and bag.predict_calls == 0

        children = wrapper.get_per_child_test(_X_TEST, model=bag, y_pred=None)

        assert wrapper.per_child_test_source == "timed_children_pass"
        assert bag.forward_calls == 1
        for child, exp in zip(children, bag.child_outputs(_X_TEST), strict=True):
            assert np.array_equal(child, exp)

    def test_single_child_bag_artifact_comes_from_the_pass(self):
        bag = _FakeChildrenBag(n_children=1)
        wrapper = _children_wrapper(bag)
        wrapper.pre_predict()
        proba = wrapper._predict_proba(self._shuffled(wrapper))

        (child,) = wrapper.get_per_child_test(_X_TEST, model=bag, y_pred_proba=proba)

        assert wrapper.per_child_test_source == "timed_children_pass"
        assert np.array_equal(child, bag.child_outputs(_X_TEST)[0])
        assert bag.forward_calls == 1

    def test_cleanup_drops_the_pass_arrays(self, tmp_path):
        bag = _FakeChildrenBag()
        wrapper = _children_wrapper(bag)
        wrapper.predictor.path = str(tmp_path / "ag")
        wrapper.pre_predict()
        wrapper._predict_proba(self._shuffled(wrapper))
        assert wrapper._timed_children is not None

        wrapper.cleanup()

        assert wrapper._timed_children is None and wrapper._timed_children_bag is None

    def test_bag_without_the_pass_api_keeps_the_predictor_path(self):
        bag = _FakeSingleChildBag(n_children=2)  # an AutoGluon bag that predates predict_proba_from_children
        wrapper = _children_wrapper(bag)
        sentinel = pd.DataFrame({"no": [0.5] * 4, "yes": [0.5] * 4})
        wrapper.predictor.predict_proba = lambda X: sentinel

        wrapper.pre_predict()
        assert wrapper._timed_children_bag is None
        assert wrapper._predict_proba(_X_TEST) is sentinel
        assert wrapper._timed_children is None
        children = wrapper.get_per_child_test(_X_TEST, model=bag)

        assert bag.forward_calls == 1
        assert len(children) == 2
        assert wrapper.per_child_test_source == "child_forward_pass"

    def test_bag_level_chunking_keeps_the_predictor_path(self):
        bag = _FakeChildrenBag(max_batch_size=2)  # the bag would predict 4 rows in two chunks
        wrapper = _children_wrapper(bag)
        sentinel = pd.DataFrame({"no": [0.5] * 4, "yes": [0.5] * 4})
        wrapper.predictor.predict_proba = lambda X: sentinel

        wrapper.pre_predict()
        assert wrapper._timed_children_bag is bag, "the pass is available in general"
        assert wrapper._predict_proba(_X_TEST) is sentinel
        assert wrapper._timed_children is None
        children = wrapper.get_per_child_test(_X_TEST, model=bag)

        assert bag.forward_calls == 1 and len(children) == 2
        assert wrapper.per_child_test_source == "child_forward_pass"

    def test_learner_that_changes_the_problem_type_keeps_the_predictor_path(self):
        y = pd.Series(["a", "b", "b", "a"])
        cleaner = LabelCleanerMulticlassToBinary(y=y, y_uncleaned=y)  # a multiclass task the cleaner turns binary
        bag = _FakeChildrenBag()
        wrapper = _bag_wrapper("multiclass", cleaner, bag)
        wrapper.persist = False

        wrapper.pre_predict()

        assert wrapper._timed_children_bag is None
        assert "changes the problem type" in wrapper._children_pass_unavailable_reason(bag)

    def test_pass_arrays_from_other_rows_take_the_forward_pass(self):
        bag = _FakeChildrenBag()
        wrapper = _children_wrapper(bag)
        wrapper.pre_predict()
        wrapper._predict_proba(_X_TEST.iloc[:2])  # the pass ran on two rows

        children = wrapper.get_per_child_test(_X_TEST, model=bag)

        assert bag.forward_calls == 2, "the stale arrays were dropped and every child predicted again"
        assert len(children) == 2 and all(len(child) == 4 for child in children)
        assert wrapper.per_child_test_source == "child_forward_pass"
        assert wrapper._timed_children is None

    def test_pass_arrays_of_another_bag_take_the_forward_pass(self):
        bag = _FakeChildrenBag()
        wrapper = _children_wrapper(bag)
        wrapper.pre_predict()
        wrapper._predict_proba(self._shuffled(wrapper))
        other = _FakeChildrenBag()
        other.name = "Other_BAG_L1"

        wrapper.get_per_child_test(_X_TEST, model=other)

        assert other.forward_calls == 1
        assert wrapper.per_child_test_source == "child_forward_pass"


class TestGetPerChildValIdx:
    def test_refit_oof_skips_load_data_internal(self):
        bag = _FakeSingleChildBag()
        wrapper = _bag_wrapper("regression", LabelCleanerDummy(problem_type="regression"), bag)
        val_idx = wrapper.get_per_child_val_idx(model=bag)
        assert [list(v) for v in val_idx] == [[0, 2], [1, 3]]

    def test_bagged_loads_internal_data(self):
        class _SplitterBag(_FakeSingleChildBag):
            def __init__(self):
                super().__init__(n_children=2)
                self._refit_oof = False
                self._oof_fold_val_idx = None

            def get_oof_fold_val_idx(self, X, y):
                assert X is not None and y is not None
                return [np.arange(0, 2), np.arange(2, len(X))]

        class _Predictor(_FakeBagPredictor):
            load_calls = 0

            def load_data_internal(self):
                self.load_calls += 1
                return pd.DataFrame({"f0": [1.0, 2.0, 3.0, 4.0]}), pd.Series([1.0, 2.0, 3.0, 4.0])

        bag = _SplitterBag()
        wrapper = _bag_wrapper("regression", LabelCleanerDummy(problem_type="regression"), bag)
        wrapper.predictor = _Predictor(wrapper.predictor._learner, bag)

        val_idx = wrapper.get_per_child_val_idx(model=bag)

        assert wrapper.predictor.load_calls == 1
        assert [list(v) for v in val_idx] == [[0, 1], [2, 3]]


class _FakePerFoldBag(_FakeSingleChildBag):
    """A bag fit with AutoGluon's ``oof_per_fold``: it kept each fold model's validation predictions."""

    def __init__(self, *, folds, oof_per_fold: bool = True):
        super().__init__()
        self.params = {"oof_per_fold": oof_per_fold}
        self._folds = folds

    def predict_proba_oof_per_fold(self):
        return self._folds


class TestGetPerChildVal:
    _FOLDS = [(np.array([0, 2]), np.array([0.1, 0.3])), (np.array([1, 3]), np.array([0.2, 0.4]))]

    def test_bag_artifact_carries_the_kept_predictions_in_child_order(self):
        bag = _FakePerFoldBag(folds=self._FOLDS)
        wrapper = _bag_wrapper("regression", LabelCleanerDummy(problem_type="regression"), bag)

        artifact = wrapper.bag_artifact(_X_TEST, y_pred=pd.Series([1.0, 2.0, 3.0, 4.0]))

        assert [list(v) for v in artifact["val_idx_per_child"]] == [[0, 2], [1, 3]]
        per_child = artifact["pred_proba_val_per_child"]
        assert [p.dtype for p in per_child] == [np.float32, np.float32]
        assert np.array_equal(per_child[0], np.array([0.1, 0.3], dtype=np.float32))
        assert np.array_equal(per_child[1], np.array([0.2, 0.4], dtype=np.float32))

    def test_a_bag_without_the_option_adds_nothing(self):
        bag = _FakePerFoldBag(folds=self._FOLDS, oof_per_fold=False)
        wrapper = _bag_wrapper("regression", LabelCleanerDummy(problem_type="regression"), bag)
        artifact = wrapper.bag_artifact(_X_TEST, y_pred=pd.Series([1.0, 2.0, 3.0, 4.0]))
        assert "pred_proba_val_per_child" not in artifact

    def test_an_autogluon_without_the_option_adds_nothing(self):
        bag = _FakeSingleChildBag()  # no `predict_proba_oof_per_fold`, no `params`
        assert AGSingleBagWrapper.get_per_child_val(model=bag, val_idx_per_child=bag._oof_fold_val_idx) is None

    @pytest.mark.parametrize(
        "folds",
        [
            [(np.array([0, 1]), np.array([0.1, 0.3])), (np.array([2, 3]), np.array([0.2, 0.4]))],  # other rows
            [(np.array([0, 2]), np.array([0.1, 0.3]))],  # fewer folds
        ],
    )
    def test_folds_other_than_the_validation_indices_are_left_out(self, folds):
        bag = _FakePerFoldBag(folds=folds)
        assert AGSingleBagWrapper.get_per_child_val(model=bag, val_idx_per_child=bag._oof_fold_val_idx) is None


@pytest.mark.models
class TestPerChildValNumerics:
    """A real (tiny, CPU-only) RandomForest bag of 2 folds x 2 sets fit with ``oof_per_fold``: the artifact's per-fold
    validation predictions average, per row, to the predictor's pooled out-of-fold predictions.
    """

    @pytest.mark.parametrize("problem_type", ["binary", "multiclass", "regression"])
    @pytest.mark.parametrize("refit_folds", [True, False])
    def test_per_fold_predictions_average_to_the_pooled_ones(self, tmp_path, problem_type, refit_folds):
        pytest.importorskip("sklearn")
        from autogluon.core.models import BaggedEnsembleModel

        from tabarena.legacy.benchmark.experiment.experiment_runner import OOFExperimentRunner
        from tabarena.legacy.benchmark.result.ag_bag_result import pool_per_child_val
        from tabarena.legacy.benchmark.validation_protocol import ValidationProtocol
        from tabarena.utils.synthetic_data import make_synthetic_frames

        if not hasattr(BaggedEnsembleModel, "predict_proba_oof_per_fold"):
            pytest.skip("the installed AutoGluon has no `oof_per_fold`")

        X, y, X_test = make_synthetic_frames(problem_type, n_rows=80, n_features=4, n_categorical=1, seed=0)
        metric = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}[problem_type]
        wrapper = AGSingleBagWrapper(
            model_cls="RF",
            model_hyperparameters={
                "n_estimators": 5,
                "ag_args_ensemble": {
                    "use_child_oof": False,  # a real k-fold bag, see TestBagArtifactReuseNumerics
                    "refit_folds": refit_folds,
                    "fold_fitting_strategy": "sequential_local",
                    "oof_per_fold": True,
                },
            },
            fit_kwargs={"num_cpus": 1, "num_gpus": 0},
            init_kwargs={"path": str(tmp_path / "ag"), "verbosity": 0},
            problem_type=problem_type,
            eval_metric=get_metric(metric, problem_type=problem_type),
            validation_protocol=ValidationProtocol.custom(num_bag_folds=2, num_bag_sets=2),
        )
        try:
            out = wrapper.fit_custom(X, y, X_test)
            simulation_artifact = wrapper.get_oof()
            artifact = wrapper.bag_artifact(X_test, y_pred=out["predictions"], y_pred_proba=out["probabilities"])
        finally:
            wrapper.cleanup()

        pooled = np.asarray(simulation_artifact["pred_proba_dict_val"])
        per_child = artifact["pred_proba_val_per_child"]
        assert len(per_child) == len(artifact["val_idx_per_child"]) == 4
        for pred, val_idx in zip(per_child, artifact["val_idx_per_child"], strict=True):
            assert pred.dtype == np.float32
            assert len(pred) == len(val_idx)
        assert np.array_equal(np.bincount(np.concatenate(artifact["val_idx_per_child"])), np.full(len(X), 2))
        from_children = pool_per_child_val(artifact["val_idx_per_child"], per_child, num_rows=len(X))
        assert from_children.shape == pooled.shape
        np.testing.assert_allclose(from_children, pooled, rtol=1e-6, atol=1e-7)
        # The two repeats differ, so no slice of the pooled array is a fold model's own prediction.
        first_fold = per_child[0]
        assert not np.allclose(first_fold, pooled[artifact["val_idx_per_child"][0]])
        # So the runner stores the per-fold predictions without the pooled array.
        assert OOFExperimentRunner._per_child_val_reproduces_pooled({**simulation_artifact, "bag_info": artifact})


@pytest.mark.models
class TestBagArtifactReuseNumerics:
    """A real (tiny, CPU-only) RandomForest bag: the timed predict's children pass equals the predictor's own path and the
    per-child forward pass bit for bit.

    With the installed AutoGluon's ``predict_proba_from_children`` the timed predict runs the children
    pass for both ``refit_folds`` settings; without it (an older AutoGluon), ``refit_folds=True`` leaves
    a single child whose artifact reuses the timed prediction and ``refit_folds=False`` predicts per
    child again.
    """

    @pytest.mark.parametrize("problem_type", ["binary", "multiclass", "regression"])
    @pytest.mark.parametrize("refit_folds", [True, False])
    def test_pass_matches_predictor_path_and_forward_pass(self, tmp_path, problem_type, refit_folds):
        pytest.importorskip("sklearn")
        from autogluon.core.models import BaggedEnsembleModel

        from tabarena.legacy.benchmark.validation_protocol import ValidationProtocol
        from tabarena.utils.synthetic_data import make_synthetic_frames

        pass_available = hasattr(BaggedEnsembleModel, "predict_proba_from_children")

        X, y, X_test = make_synthetic_frames(problem_type, n_rows=80, n_features=4, n_categorical=1, seed=0)
        metric = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}[problem_type]
        wrapper = AGSingleBagWrapper(
            model_cls="RF",
            model_hyperparameters={
                "n_estimators": 5,
                # use_child_oof=False keeps the bag a real k-fold bag (RF defaults it to True, which would
                # make the single child produce the OOF and skip the refit path).
                "ag_args_ensemble": {
                    "use_child_oof": False,
                    "refit_folds": refit_folds,
                    "fold_fitting_strategy": "sequential_local",
                },
            },
            fit_kwargs={"num_cpus": 1, "num_gpus": 0},
            init_kwargs={"path": str(tmp_path / "ag"), "verbosity": 0},
            problem_type=problem_type,
            eval_metric=get_metric(metric, problem_type=problem_type),
            validation_protocol=ValidationProtocol.custom(num_bag_folds=2),
        )
        try:
            out = wrapper.fit_custom(X, y, X_test)
            assert (wrapper._timed_children is not None) is pass_available
            # The timed output (restored to the caller's row order) is what the predictor's own path returns.
            if problem_type == "regression":
                expected = wrapper.predictor.predict(X_test)
                pd.testing.assert_series_equal(out["predictions"], expected, check_exact=True, check_names=False)
            else:
                expected = wrapper.predictor.predict_proba(X_test)
                pd.testing.assert_frame_equal(out["probabilities"], expected, check_exact=True)
            reused = wrapper.bag_artifact(X_test, y_pred=out["predictions"], y_pred_proba=out["probabilities"])
            reused_source = wrapper.per_child_test_source
            assert wrapper._timed_children is None, "taken by the artifact, so the second one below predicts per child"
            forward = wrapper.bag_artifact(X_test)
        finally:
            wrapper.cleanup()

        assert wrapper.per_child_test_source == "child_forward_pass"
        if pass_available:
            expected_source = "timed_children_pass"
        elif refit_folds:
            expected_source = "timed_prediction"
        else:
            expected_source = "child_forward_pass"
        assert reused_source == expected_source
        n_children = 1 if refit_folds else 2
        assert len(reused["pred_proba_test_per_child"]) == len(forward["pred_proba_test_per_child"]) == n_children
        for a, b in zip(reused["pred_proba_test_per_child"], forward["pred_proba_test_per_child"], strict=True):
            assert a.dtype == b.dtype == np.float32
            assert a.shape == b.shape
            assert np.array_equal(a, b)
        for a, b in zip(reused["val_idx_per_child"], forward["val_idx_per_child"], strict=True):
            assert np.array_equal(a, b)


class TestNoValidation:
    def test_wrapper_flag_sets_autogluon_validation_mode_none(self):
        wrapper = AGSingleWrapper(
            model_cls=_DummyModel,
            model_hyperparameters={},
            problem_type="binary",
            eval_metric=get_metric("log_loss", problem_type="binary"),
            no_validation=True,
        )
        assert wrapper.no_validation is True
        assert wrapper.fit_kwargs["validation_mode"] == "none"
        assert wrapper.fit_kwargs["fit_weighted_ensemble"] is False
        assert "validation_mode" not in wrapper.fit_kwargs_extra  # set by the wrapper, not recorded as a user extra

    def test_default_wrapper_keeps_validation(self):
        wrapper = AGSingleWrapper(
            model_cls=_DummyModel,
            model_hyperparameters={},
            problem_type="binary",
            eval_metric=get_metric("log_loss", problem_type="binary"),
        )
        assert wrapper.no_validation is False
        assert "validation_mode" not in wrapper.fit_kwargs

    def test_bagged_wrapper_rejects_the_flag(self):
        from tabarena.legacy.benchmark.exec_models.autogluon import AGSingleBagWrapper

        with pytest.raises(ValueError, match="bagged"):
            AGSingleBagWrapper(
                model_cls=_DummyModel,
                model_hyperparameters={},
                problem_type="binary",
                eval_metric=get_metric("log_loss", problem_type="binary"),
                no_validation=True,
            )

    def test_experiment_is_flavour_none_and_forces_the_flag(self):
        from tabarena.legacy.benchmark.experiment import AGModelNoValidationExperiment

        experiment = AGModelNoValidationExperiment(name="dummy_noval", model_cls=_DummyModel, model_hyperparameters={})
        assert experiment.VALIDATION_FLAVOUR == "none"
        assert experiment.method_kwargs["no_validation"] is True
        with pytest.raises(ValueError, match="always fits without validation"):
            AGModelNoValidationExperiment(
                name="dummy_noval",
                model_cls=_DummyModel,
                model_hyperparameters={},
                method_kwargs={"no_validation": False},
            )


class _MetadataOnlyModel(AbstractModel):
    """Fits nothing: after ``fit`` it only holds the feature metadata ``fit`` resolved."""

    ag_key = "METADATAONLYTESTMODEL"
    ag_name = "MetadataOnlyTestModel"

    def _fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        self.model = "fitted"


class TestAGModelWrapperFeatureMetadata:
    """The direct fit hands the fitted feature generator's metadata to the model.

    ``flag`` is a two-valued column: the generator encodes it as int8 and tags it ``bool``. The
    encoded frame's dtypes do not say so, so a model that infers its metadata loses the tag.
    """

    @staticmethod
    def _fit(**wrapper_kwargs) -> AGModelWrapper:
        X = pd.DataFrame({"num": np.linspace(0.0, 1.0, 40), "flag": ["yes", "no"] * 20})
        y = pd.Series([0, 1, 1, 0] * 10)
        wrapper = AGModelWrapper(
            model_cls=_MetadataOnlyModel,
            problem_type="binary",
            eval_metric=get_metric("log_loss", problem_type="binary"),
            verbosity=0,
            **wrapper_kwargs,
        )
        wrapper.fit(X, y)
        return wrapper

    @pytest.mark.parametrize("pipeline", [None, "tabarena_default"])
    def test_model_gets_the_generators_special_types(self, pipeline):
        wrapper = self._fit(preprocessing_pipeline=pipeline)
        generator_metadata = wrapper._feature_generator.feature_metadata
        assert generator_metadata.get_features(required_special_types=[S_BOOL]) == ["flag"]
        assert wrapper.model.feature_metadata.get_features(required_special_types=[S_BOOL]) == ["flag"]
        assert wrapper.model.feature_metadata.type_group_map_special == generator_metadata.type_group_map_special

    def test_ignored_special_type_is_dropped_by_the_model(self):
        # The AutoGluon way for a model to skip a kind of feature only works when the tag arrives.
        wrapper = self._fit(hyperparameters={"ag_args_fit": {"ignored_type_group_special": [S_BOOL]}})
        assert wrapper.model.features == ["num"]

    def test_callers_feature_metadata_is_kept(self):
        own = FeatureMetadata(type_map_raw={"num": "float", "flag": "int"})
        wrapper = self._fit(fit_kwargs={"feature_metadata": own})
        assert wrapper.model.feature_metadata.get_features(required_special_types=[S_BOOL]) == []

    def test_without_preprocessing_the_model_infers_its_own(self):
        wrapper = self._fit(preprocess_data=False)
        assert wrapper._feature_generator is None
        assert wrapper.model.feature_metadata.get_features() == ["num", "flag"]
