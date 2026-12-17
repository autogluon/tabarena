"""AutoGluon's LinearModel with a fit that keeps to its time limit, which TabArena-v0.2 runs until AutoGluon has it.

AutoGluon's class fit a classifier in two calls of 100 and ``max_iter - 100`` iterations and checked the time only
between them, so one call could run far past the limit; a regression model had no check at all. Here a solver
that continues from its coefficients (logistic regression other than liblinear, Lasso) is fitted in stages that
each fit into the time left at the cost measured so far, and Ridge on sparse data, whose iterations are products
with the data, gets the iterations that fit into half the time left. Dense Ridge is solved directly and is left
as it is.

The same code is on the AutoGluon branch ``tabarena-v0pt2-ag07-linear-time-limit`` ("LinearModel: fit within the
time limit"), for AutoGluon to take or change. Once an AutoGluon release has it, this module goes and the registry
names AutoGluon's class again.
"""

from __future__ import annotations

import logging
import time
import warnings
from typing import ClassVar

import numpy as np
import scipy.sparse
import sklearn
from autogluon.core.constants import BINARY, REGRESSION
from autogluon.core.utils.exceptions import TimeLimitExceeded
from autogluon.tabular.models import LinearModel as _AutoGluonLinearModel
from autogluon.tabular.models.lr.hyperparameters.parameters import get_penalty, preprocess_params_set
from packaging.version import parse as parse_version

from tabarena.models._fallbacks import SEQUENTIAL_FOLDS, row_cap

logger = logging.getLogger(__name__)


class LinearModel(_AutoGluonLinearModel):
    """AutoGluon's ``LinearModel`` with a fit that keeps to its time limit."""

    #: The steps of the attempts after a failure on memory or time (``MethodSettings.fallbacks``), the same for
    #: every dataset, all rows first: the folds one after the other (one copy of the data in memory), then also a
    #: stratified sample of at most 500,000 rows and 1B cells, then 250,000 rows and 250M cells. numerai_v5_2_1m
    #: (1M x 2,377, 2.4B cells) failed AutoGluon's memory check on the 128 GB host with every config, five folds
    #: at a time.
    fallbacks: ClassVar[tuple[dict, ...]] = (
        SEQUENTIAL_FOLDS,
        {**SEQUENTIAL_FOLDS, **row_cap(500_000, 1_000_000_000)},
        {**SEQUENTIAL_FOLDS, **row_cap(250_000, 250_000_000)},
    )

    def _fit(self, X, y, time_limit=None, num_cpus=-1, sample_weight=None, **kwargs):
        time_fit_start = time.time()
        X = self.preprocess(X, y=y, is_train=True)
        if self.problem_type == BINARY:
            y = y.astype(int).values

        params = {k: v for k, v in self.params.items() if k not in preprocess_params_set}
        if self.problem_type != REGRESSION:
            penalty = get_penalty(self.params)
            if parse_version(sklearn.__version__).release >= (1, 8):
                # sklearn 1.8 replaced penalty with l1_ratio for logistic regression.
                params["l1_ratio"] = 1.0 if penalty == "L1" else 0.0
            else:
                params["penalty"] = penalty.lower()
        if "n_jobs" not in params:
            if self.problem_type != REGRESSION:
                params["n_jobs"] = num_cpus

        # Ridge/Lasso are using alpha instead of C, which is C^-1
        # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html#sklearn.linear_model.Ridge
        if self.problem_type == REGRESSION:
            if "alpha" not in params:
                # For numerical reasons, using alpha = 0 with the Lasso object is not advised, so we add epsilon
                params["alpha"] = 1 / (params["C"] if params["C"] != 0 else 1e-8)
            params.pop("C", None)

        logger.log(15, "Training Model with the following hyperparameter settings:")
        logger.log(15, params)

        max_iter = params.pop("max_iter", 10000)

        # TODO: copy_X=True currently set during regression problem type, could potentially set to False to avoid unnecessary data copy.
        model_cls = self._get_model_type()

        time_fit_model_start = time.time()
        if time_limit is not None:
            time_left = time_limit - (time_fit_model_start - time_fit_start)
            time_left = time_left - 0.2  # Account for 0.2s of overhead
            if time_left <= 0:
                raise TimeLimitExceeded
        else:
            time_left = None

        fit_args = dict(X=X, y=y)
        if sample_weight is not None:
            fit_args["sample_weight"] = sample_weight

        if time_left is not None and self._continues_from_coefficients(model_cls, params):
            model, total_iter = self._fit_in_stages(model_cls, params, fit_args, max_iter, time_left)
        else:
            if time_left is not None and self._solves_by_iterating_on_sparse(model_cls, params, X):
                max_iter = self._max_iter_for_time(X, max_iter, time_left)
            model = self._fit_stage(model_cls(max_iter=max_iter, **params), fit_args)
            total_iter = max_iter

        self.model = model
        self.params_trained["max_iter"] = total_iter

    @staticmethod
    def _fit_stage(model, fit_args: dict):
        with warnings.catch_warnings():
            # Filter the not-converged warning since we are purposefully training in increments.
            # FIXME: Annoyingly, this doesn't filter the warning on Mac due to how multiprocessing works when n_cpus>1. Unsure how to fix.
            warnings.simplefilter(action="ignore", category=UserWarning)
            return model.fit(**fit_args)

    @staticmethod
    def _continues_from_coefficients(model_cls, params: dict) -> bool:
        """Whether a second call to `fit` continues from the coefficients of the first (`warm_start`)."""
        if model_cls.__name__ == "LogisticRegression":
            return params.get("solver") != "liblinear"
        return model_cls.__name__ == "Lasso"

    def _fit_in_stages(self, model_cls, params: dict, fit_args: dict, max_iter: int, time_left: float):
        """Fit a model that continues from its coefficients, in stages that fit into `time_left` seconds.

        The solver cannot be stopped from outside, so a stage is what has to fit into the time left.
        A first stage of one iteration measures what an iteration costs, with the overhead of a call to `fit`.
        If 100 iterations fit into the time left at that cost, the fit starts over with a first stage of 100
        iterations, which is the whole fit of a model that converges within them. Otherwise it continues from
        the one iteration. Every later stage has as many iterations as all stages before it together, capped
        to 80% of the time left at the cost measured so far. The fit ends when the solver converges, when
        `max_iter` is reached, or when no iteration fits into the time left.

        Returns the model and the number of iterations its stages allowed.

        Raises:
        ------
        TimeLimitExceeded
            If the first iteration alone takes longer than `time_left`.
        """
        time_start = time.time()
        params = {**params, "warm_start": True}

        def converged(model, num_iter: int) -> bool:
            try:
                return int(np.max(model.n_iter_)) < num_iter
            except (AttributeError, TypeError, ValueError):
                return False

        model = self._fit_stage(model_cls(max_iter=1, **params), fit_args)
        done = 1
        spent = time.time() - time_start
        if spent >= time_left:
            logger.warning(f"\tOne solver iteration took {spent:.1f}s and the time left was {time_left:.1f}s.")
            raise TimeLimitExceeded
        first_stage = min(100, max_iter)
        if first_stage > 1 and spent * first_stage <= time_left - spent:
            model = self._fit_stage(model_cls(max_iter=first_stage, **params), fit_args)
            done = first_stage
            if converged(model, first_stage):
                return model, done
        while done < max_iter:
            spent = max(time.time() - time_start, 1e-9)
            stage = min(done, max_iter - done, int(0.8 * (time_left - spent) * done / spent))
            if stage < 1:
                logger.warning(f"\tEarly stopping due to lack of time remaining. Fit {done}/{max_iter} iters...")
                break
            model.max_iter = stage
            model = self._fit_stage(model, fit_args)
            done += stage
            if converged(model, stage):
                break
        return model, done

    @staticmethod
    def _solves_by_iterating_on_sparse(model_cls, params: dict, X) -> bool:
        """Whether Ridge solves this fit with a solver that does one product with `X` and one with `X.T` per iteration.

        Ridge solves sparse data by conjugate gradient unless a solver is named. It cannot continue from its
        coefficients, so `max_iter` is its only handle on the fit time. Dense data is solved directly, in a
        time that no parameter changes.
        """
        return (
            model_cls.__name__ == "Ridge"
            and scipy.sparse.issparse(X)
            and params.get("solver", "auto") in ("auto", "sparse_cg", "lsqr")
            and not params.get("positive", False)
        )

    @staticmethod
    def _seconds_per_product_pair(X) -> float:
        """Seconds for one product with sparse `X` and one with its transpose, the fastest of three."""
        vector = np.ones(X.shape[1])
        X_transposed = X.T
        seconds = []
        for _ in range(3):
            start = time.perf_counter()
            X_transposed @ (X @ vector)
            seconds.append(time.perf_counter() - start)
        return min(seconds)

    def _max_iter_for_time(self, X, max_iter: int, time_left: float) -> int:
        """`max_iter` lowered to the iterations of an iterative Ridge solver that fit into half of `time_left`.

        Half, because an iteration also updates its vectors and the solver sets up before the first one.

        Raises:
        ------
        TimeLimitExceeded
            If not even one iteration fits.
        """
        seconds_per_iter = max(self._seconds_per_product_pair(X), 1e-9)
        max_iter_time = int(0.5 * time_left / seconds_per_iter)
        if max_iter_time < 1:
            raise TimeLimitExceeded
        if max_iter_time < max_iter:
            logger.warning(
                f"\tLimiting the solver to {max_iter_time}/{max_iter} iters to fit into the time remaining "
                f"({seconds_per_iter:.3f}s per iter)..."
            )
        return min(max_iter, max_iter_time)
