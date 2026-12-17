"""AutoGluon's RandomForest with two fixes that TabArena-v0.2 runs until AutoGluon has them.

- The fit keeps to its time limit on every problem type. A forest cannot be stopped inside a fit, so its first
  round of trees (one tree per thread) is timed and the forest gets the trees there is time for. The fit of
  AutoGluon's class timed its first trees only on multiclass problems or under memory pressure, and counted the
  trees as if one thread fit them.
- Out-of-bag predictions come from the forest's threads, and on wide data a tree predicts every row in place
  instead of copying its out-of-bag rows. scikit-learn predicts tree after tree in one thread with a copy per
  tree, which took longer than the fit on wide data and was counted by no time limit. The result is that of
  scikit-learn: the predictions are summed in the order of the trees. Under scikit-learn 1.9 the bootstrap of a
  tree is drawn with the sample weights of the fit, and the rows a small regression forest never left out are
  found with the same weights.

The hyperparameter ``classification_criterion`` sets scikit-learn's ``criterion`` on binary and multiclass tasks
and is ignored on every other task, since scikit-learn's regressors have no ``gini`` or ``entropy``. TabArena-v0.2
fits classification with ``entropy`` by default and searches both (issue #203).

The same code is on the AutoGluon branch ``tabarena-v0pt2-group-forest`` (commits "RF/XT: keep to the time limit on
every problem type" and "RF/XT: out-of-bag predictions from the forest's threads"), for AutoGluon to take or
change. Once an AutoGluon release has it, this module goes and the registry names AutoGluon's class again.
"""

from __future__ import annotations

import logging
import math
import pickle
import sys
import time
import warnings
from typing import ClassVar

import numpy as np
from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.utils.exceptions import NotEnoughMemoryError, TimeLimitExceeded
from autogluon.tabular.models import RFModel as _AutoGluonRFModel
from joblib import effective_n_jobs
from packaging.version import parse as parse_version

from tabarena.models._fallbacks import CAPS, SEQUENTIAL_FOLDS, CapsMixin, row_cap

logger = logging.getLogger(__name__)

OOB_COPY_MAX_BYTES = 2**30
"""The out-of-bag rows of the trees that predict at one time are copied out of the data up to this size together.
Above it a tree predicts every row of the data in place and its out-of-bag rows are taken from the result."""
OOB_PREDICTIONS_MAX_BYTES = 2**30
"""The predictions of the trees that predict at one time take at most this much memory, or one tree predicts."""


def forest_oob_predictions(forest, X: np.ndarray, *, copy_max_bytes: int = OOB_COPY_MAX_BYTES) -> np.ndarray | None:
    """The out-of-bag predictions of a fitted sklearn forest: what its ``_compute_oob_predictions`` returns.

    sklearn predicts tree after tree in one thread and copies the out-of-bag rows of ``X`` for each tree, about a
    third of the data. On wide data these copies take far longer than the trees took to fit, and no time limit
    counts them. Here the trees predict in the threads of the forest, and a tree predicts every row of ``X`` in
    place when the copies would be large. The predictions are summed in the order of the trees, so the result is
    the one of sklearn and does not depend on the threads.

    Returns ``None`` for a forest or data this function does not cover (sparse data, a forest without the sklearn
    internals read here): the caller then asks sklearn.
    """
    import sklearn
    from joblib import Parallel, delayed
    from scipy.sparse import issparse

    try:
        from sklearn.ensemble._forest import _generate_unsampled_indices, _get_n_samples_bootstrap
    except ImportError:
        return None
    predict_tree = getattr(type(forest), "_get_oob_predictions", None)
    if predict_tree is None or issparse(X) or not hasattr(forest, "estimators_"):
        return None
    n_samples, n_outputs = X.shape[0], forest.n_outputs_
    # sklearn>=1.9 draws the bootstrap of a tree with the sample weights of the fit
    weighted = parse_version(sklearn.__version__).release >= (1, 9)
    if weighted and not hasattr(forest, "_sample_weight"):
        return None
    weight_args = (forest._sample_weight,) if weighted else ()
    n_samples_bootstrap = getattr(forest, "_n_samples_bootstrap", None)
    if n_samples_bootstrap is None:
        n_samples_bootstrap = _get_n_samples_bootstrap(n_samples, forest.max_samples, *weight_args)
    # one count per output, the same for every output; a fitted forest with one output holds a plain number
    n_classes = int(np.atleast_1d(forest.n_classes_)[0]) if hasattr(forest, "n_classes_") else 1
    oob_pred = np.zeros(shape=(n_samples, n_classes, n_outputs), dtype=np.float64)
    n_oob_pred = np.zeros((n_samples, n_outputs), dtype=np.int64)

    threads = max(1, min(effective_n_jobs(forest.n_jobs), len(forest.estimators_)))
    threads = min(threads, max(1, OOB_PREDICTIONS_MAX_BYTES // max(1, oob_pred.nbytes)))
    # about e**-1 of the rows are out of the bag of a tree
    in_place = threads * 0.37 * n_samples * X.shape[1] * X.itemsize > copy_max_bytes

    def predict(estimator):
        unsampled = _generate_unsampled_indices(estimator.random_state, n_samples, n_samples_bootstrap, *weight_args)
        if in_place:
            return unsampled, predict_tree(estimator, X)[unsampled]
        return unsampled, predict_tree(estimator, X[unsampled, :])

    estimators = forest.estimators_
    with Parallel(n_jobs=threads, require="sharedmem") as parallel:  # threads, whatever backend is configured
        for start in range(0, len(estimators), threads):
            for unsampled, y_pred in parallel(delayed(predict)(e) for e in estimators[start : start + threads]):
                oob_pred[unsampled, ...] += y_pred
                n_oob_pred[unsampled, :] += 1
    for k in range(n_outputs):
        if (n_oob_pred == 0).any():
            warnings.warn(
                "Some inputs do not have OOB scores. This probably means too few trees were used to compute any "
                "reliable OOB estimates.",
                UserWarning,
                stacklevel=2,
            )
            n_oob_pred[n_oob_pred == 0] = 1
        oob_pred[..., k] /= n_oob_pred[..., [k]]
    return oob_pred


class ForestFixes(CapsMixin):
    """The fit and the out-of-bag predictions of a forest, for a subclass of AutoGluon's ``RFModel``, and the
    hyperparameter ``classification_criterion``.
    """

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset, all rows first. The trees are capped at 15,000 leaves already (AutoGluon's default), so the
    #: memory goes to the copies of the data: step 1 fits the folds one after the other. Step 2 caps
    #: ``max_features`` at 0.5: the split search, and with it the time, grows with the features a split looks at,
    #: and the configs that ran past the 4 h limit on fugaku_hpc_job_failure_1m (1M rows) and papyrus_bioactivity
    #: look at 0.88 to 0.95 of them, so the cap about halves their time. Steps 3 and 4 add a stratified sample of
    #: at most 500,000 rows and 1B cells, then 250,000 rows and 250M cells (numerai_v5_2_1m, 2.4B cells).
    fallbacks: ClassVar[tuple[dict, ...]] = (
        SEQUENTIAL_FOLDS,
        {**SEQUENTIAL_FOLDS, CAPS: {"max_features": 0.5}},
        {**SEQUENTIAL_FOLDS, CAPS: {"max_features": 0.5}, **row_cap(500_000, 1_000_000_000)},
        {**SEQUENTIAL_FOLDS, CAPS: {"max_features": 0.5}, **row_cap(250_000, 250_000_000)},
    )

    def _cap_default(self, name: str):
        """scikit-learn's default of ``max_features``: all features on regression, the square root on classification."""
        if name == "max_features":
            return 1.0 if self.problem_type == REGRESSION else "sqrt"
        return super()._cap_default(name)

    def _get_model_params(self, *args, **kwargs) -> dict:
        """The params of scikit-learn's forest: ``classification_criterion`` becomes ``criterion`` on classification."""
        params = dict(super()._get_model_params(*args, **kwargs))
        criterion = params.pop("classification_criterion", None)
        if criterion is not None and self.problem_type in (BINARY, MULTICLASS):
            params["criterion"] = criterion
        return params

    def _fit(self, X, y, num_cpus=-1, time_limit=None, sample_weight=None, **kwargs):
        time_start = time.time()

        model_cls = self._get_model_type()

        max_memory_usage_ratio = self.params_aux["max_memory_usage_ratio"]
        params = self._get_model_params()
        if "n_jobs" not in params:
            params["n_jobs"] = num_cpus
        n_estimators_final = params["n_estimators"]

        n_estimators_minimum = min(40, n_estimators_final)
        n_estimators_test = min(4, max(1, math.floor(n_estimators_minimum / 5)))

        X = self.preprocess(X, y=y)

        num_trees_per_estimator = self._get_num_trees_per_estimator()
        bytes_per_estimator = num_trees_per_estimator * len(X) / 60000 * 1e6  # Underestimates by 3x on ExtraTrees
        expected_memory_usage = self._expected_mem_usage(n_estimators_final, bytes_per_estimator)

        # A forest cannot be stopped inside a fit, so its first trees tell how many fit into the memory and the
        # time. `test_memory` and `test_time` are the trees after which the fit stops to look.
        test_memory = None
        if n_estimators_final > n_estimators_test * 2:
            if self.problem_type == MULTICLASS:
                test_memory = n_estimators_test
            elif expected_memory_usage > (
                0.05 * max_memory_usage_ratio
            ):  # Somewhat arbitrary, consider finding a better value, should it scale by cores?
                # Causes ~10% training slowdown, so try to avoid if memory is not an issue
                test_memory = n_estimators_test
        test_time = None
        threads = 1
        threads_shared = False
        if time_limit is not None:
            # The trees are fit one per thread, and at most the CPUs of this fit are threads of its own. Fewer
            # trees than that take about as long as one tree each, so the time is tested on one such round of
            # new trees, up to the fewest trees a forest may have.
            threads = effective_n_jobs(params["n_jobs"])
            if isinstance(num_cpus, int) and 0 < num_cpus < threads:
                # More threads than CPUs, as in a fold that is fit next to others: the trees advance together.
                threads, threads_shared = num_cpus, True
            test_time = n_estimators_test
            if threads > n_estimators_test:
                test_time = min((test_memory or 0) + threads, n_estimators_minimum)
            if test_time >= n_estimators_final:
                test_time = test_memory  # the forest is one round: its time is read where its memory is, if at all
        n_estimator_increments = sorted({n for n in (test_memory, test_time) if n is not None})
        n_estimator_increments.append(n_estimators_final)
        index_memory = None if test_memory is None else 0
        index_time = None if test_time is None else len(n_estimator_increments) - 2
        if len(n_estimator_increments) > 1:
            params["warm_start"] = True

        params["n_estimators"] = n_estimator_increments[0]
        if self._daal:
            if params.get("warm_start", False):
                params["warm_start"] = False
            # FIXME: This is inefficient but sklearnex doesn't support computing oob_score after training
            params["oob_score"] = True

        model = model_cls(**params)

        n_estimators_ideal = n_estimators_final
        n_estimators_kept = 0  # the trees a fit starts from
        for i, n_estimators in enumerate(n_estimator_increments):
            if i != 0:
                if n_estimators <= model.n_estimators:
                    break  # the trees of the tests are all there is memory or time for
                if params.get("warm_start", False):
                    n_estimators_kept = model.n_estimators
                    model.n_estimators = n_estimators
                else:
                    params["n_estimators"] = n_estimators
                    model = model_cls(**params)
            time_fit_start = time.time()
            model = model.fit(X, y, sample_weight=sample_weight)
            time_fit = max(time.time() - time_fit_start, 0.001)  # avoid it being too small and being truncated to 0
            if i == index_memory:
                model_size_bytes = 0
                for estimator in model.estimators_:  # Uses far less memory than pickling the entire forest at once
                    model_size_bytes += sys.getsizeof(pickle.dumps(estimator))
                expected_final_model_size_bytes = model_size_bytes * (n_estimators_final / model.n_estimators)
                available_mem = ResourceManager.get_available_virtual_mem()
                model_memory_ratio = expected_final_model_size_bytes / available_mem

                ideal_memory_ratio = 0.15 * max_memory_usage_ratio
                n_estimators_ideal = min(
                    n_estimators_final, math.floor(ideal_memory_ratio / model_memory_ratio * n_estimators_final)
                )

                if n_estimators_final > n_estimators_ideal:
                    if n_estimators_ideal < n_estimators_minimum:
                        logger.warning(
                            f"\tWarning: Model is expected to require {round(model_memory_ratio * 100, 2)}% of available memory..."
                        )
                        raise NotEnoughMemoryError  # don't train full model to avoid OOM error
                    logger.warning(
                        f"\tWarning: Reducing model 'n_estimators' from {n_estimators_final} -> {n_estimators_ideal} due to low memory. Expected memory usage reduced from {round(model_memory_ratio * 100, 2)}% -> {round(ideal_memory_ratio * 100, 2)}% of available memory..."
                    )

            if i == index_time:
                # The trees to come and the time left are counted in rounds of one tree per thread: in whole
                # rounds, unless the threads are shared.
                trees_tested = n_estimators - n_estimators_kept
                n_estimators_kept = n_estimators if params.get("warm_start", False) else 0
                trees_to_come = n_estimators_ideal - n_estimators_kept
                if trees_tested >= threads:
                    rounds_tested = trees_tested / threads
                    time_per_round = time_fit / (rounds_tested if threads_shared else math.ceil(rounds_tested))
                else:
                    # Fewer trees than threads were fit together. A round to come that has more trees counts
                    # as that much slower, as if the idle threads added nothing, which is on the safe side.
                    time_per_round = time_fit * max(1.0, min(threads, trees_to_come) / trees_tested)
                rounds_needed = (
                    max(trees_to_come / threads, 1.0) if threads_shared else math.ceil(trees_to_come / threads)
                )
                time_used = time.time() - time_start
                time_expected = time_used + time_per_round * rounds_needed
                rounds_left = max((time_limit - time_used) / time_per_round, 0)
                if not threads_shared or rounds_left < 1:  # trees that are fit together take the time of one
                    rounds_left = math.floor(rounds_left)
                # Without a warm start the trees of the test are a forest too, when no larger one fits.
                n_estimators_time = max(n_estimators, n_estimators_kept + math.floor(rounds_left * threads))
                if n_estimators_time < n_estimators_minimum or time_used > time_limit:
                    logger.warning(
                        f"\tWarning: Model is expected to require {round(time_expected, 1)}s to train, which exceeds the maximum time limit of {round(time_limit, 1)}s, skipping model..."
                    )
                    raise TimeLimitExceeded
                if n_estimators_time < n_estimators_ideal:
                    logger.warning(
                        f"\tWarning: Reducing model 'n_estimators' from {n_estimators_ideal} -> {n_estimators_time} due to low time. Expected time usage reduced from {round(time_expected, 1)}s -> {round(time_limit, 1)}s..."
                    )
                    n_estimators_ideal = n_estimators_time

            for j in range(len(n_estimator_increments)):
                n_estimator_increments[j] = min(n_estimator_increments[j], n_estimators_ideal)
        self.model = model
        self.params_trained["n_estimators"] = self.model.n_estimators

    # FIXME: Unknown if this works with quantile regression
    def _predict_proba_oof(self, X, y, **kwargs):
        if not self.model.bootstrap:
            raise ValueError(
                "Forest models must set `bootstrap=True` to compute out-of-fold predictions via out-of-bag predictions."
            )

        oob_is_not_set = (
            getattr(self.model, "oob_decision_function_", None) is None
            and getattr(self.model, "oob_prediction_", None) is None
        )

        if oob_is_not_set and self._daal:
            raise AssertionError("DAAL forest backend does not support out-of-bag predictions.")

        # TODO: This can also be done via setting `oob_score=True` in model params,
        #  but getting the correct `pred_time_val` that way is not easy, since we can't time the internal call.
        if oob_is_not_set and self._model_supports_oob_pred_proba():
            X = self.preprocess(X)

            if getattr(self.model, "n_classes_", None) is not None:
                if self.model.n_outputs_ == 1:
                    self.model.n_classes_ = [self.model.n_classes_]
            from sklearn.utils.validation import check_X_y

            # np.float32/np.float64 are what sklearn's trees expect internally
            # (`sklearn.tree._tree.DTYPE`/`DOUBLE`, removed in sklearn>=1.9).
            X, y = check_X_y(X, y, multi_output=True, accept_sparse="csc", dtype=np.float32)
            if y.ndim == 1:
                # reshape is necessary to preserve the data contiguity against vs
                # [:, np.newaxis] that does not.
                y = np.reshape(y, (-1, 1))
            if getattr(y, "dtype", None) != np.float64 or not y.flags.contiguous:
                y = np.ascontiguousarray(y, dtype=np.float64)
            if self._is_sklearn_1():
                # sklearn >= 1.0
                self._set_oob_predictions(X, y)
            else:
                # sklearn < 1.0
                # TODO: Remove once sklearn < 1.0 support is dropped
                self.model._set_oob_score(X, y)
            if getattr(self.model, "n_classes_", None) is not None:
                if self.model.n_outputs_ == 1:
                    self.model.n_classes_ = self.model.n_classes_[0]

        if getattr(self.model, "oob_decision_function_", None) is not None:
            y_oof_pred_proba = self.model.oob_decision_function_
            self.model.oob_decision_function_ = None  # save memory
        elif getattr(self.model, "oob_prediction_", None) is not None:
            y_oof_pred_proba = self.model.oob_prediction_
            self.model.oob_prediction_ = None  # save memory
        else:
            raise AssertionError(f"Model class {type(self.model)} does not support out-of-fold prediction generation.")

        # TODO: Regression does not return NaN for missing rows, instead it sets them to 0. This makes life hard.
        #  The below code corrects the missing rows to NaN instead of 0.
        # Don't bother if >60 trees, near impossible to have missing
        # If using 68% of data for training, chance of missing for each row is 1 in 11 billion.
        if self.problem_type == REGRESSION and self.model.n_estimators <= 60:
            import sklearn
            from sklearn.ensemble._forest import _generate_unsampled_indices, _get_n_samples_bootstrap

            n_samples = len(y)

            # sklearn>=1.9 draws the bootstrap of a tree with the sample weights of the fit, which the forest keeps
            weighted = parse_version(sklearn.__version__).release >= (1, 9)
            weight_args = (getattr(self.model, "_sample_weight", None),) if weighted else ()

            n_predictions = np.zeros(n_samples)
            n_samples_bootstrap = getattr(self.model, "_n_samples_bootstrap", None)
            if n_samples_bootstrap is None:
                n_samples_bootstrap = _get_n_samples_bootstrap(n_samples, self.model.max_samples, *weight_args)
            for estimator in self.model.estimators_:
                unsampled_indices = _generate_unsampled_indices(
                    estimator.random_state, n_samples, n_samples_bootstrap, *weight_args
                )
                n_predictions[unsampled_indices] += 1
            missing_row_mask = n_predictions == 0
            y_oof_pred_proba[missing_row_mask] = np.nan

        # fill missing prediction rows with average of non-missing rows
        if np.isnan(np.sum(y_oof_pred_proba)):
            if len(y_oof_pred_proba.shape) == 1:
                col_mean = np.nanmean(y_oof_pred_proba)
                y_oof_pred_proba[np.isnan(y_oof_pred_proba)] = col_mean
            else:
                col_mean = np.nanmean(y_oof_pred_proba, axis=0)
                inds = np.where(np.isnan(y_oof_pred_proba))
                y_oof_pred_proba[inds] = np.take(col_mean, inds[1])

        return self._convert_proba_to_unified_form(y_oof_pred_proba)

    def _set_oob_predictions(self, X: np.ndarray, y: np.ndarray) -> None:
        """Set the out-of-bag predictions on the forest, as its ``_set_oob_score_and_attributes`` does, without
        the out-of-bag score, which is not read.
        """
        oob_pred = forest_oob_predictions(self.model, X)
        if oob_pred is None:
            self.model._set_oob_score_and_attributes(X, y)
            return
        if hasattr(self.model, "n_classes_"):  # a classifier: (n_samples, n_classes) for one output
            if oob_pred.shape[-1] == 1:
                oob_pred = oob_pred.squeeze(axis=-1)
            self.model.oob_decision_function_ = oob_pred
        else:  # a regressor: (n_samples,) for one output
            oob_pred = oob_pred.squeeze(axis=1)
            if oob_pred.shape[-1] == 1:
                oob_pred = oob_pred.squeeze(axis=-1)
            self.model.oob_prediction_ = oob_pred


class RFModel(ForestFixes, _AutoGluonRFModel):
    """AutoGluon's ``RFModel`` with the fit and the out-of-bag predictions of :class:`ForestFixes`."""
