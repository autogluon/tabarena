"""AutoPrognosis on tabular classification tasks."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    import pandas as pd
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


def _train(X, y, metric, seed, threads):
    """Fit one fixed search preset with the prior distributed in the wheel."""
    from importlib.resources import as_file, files

    from autoprognosis import AutoPrognosisClassifier, MetaPrior

    with as_file(files("autoprognosis").joinpath("priors", "scaled.json")) as prior_file:
        prior = MetaPrior.load(prior_file)
    return AutoPrognosisClassifier(
        prior=prior,
        metric=metric,
        random_state=seed,
        n_jobs=threads,
        cv=3,
        n_initial=4,
        n_iter=4,
        batch_size=3,
        ensemble=True,
        ensemble_size=5,
        imputers=("median", "mean", "most_frequent"),
        preprocessors=("none", "pca", "feature_agglomeration", "linear_svm", "select_rates"),
        predictors=(
            "random_forest",
            "logistic",
            "extra_trees",
            "lightgbm",
            "xgboost",
            "knn",
            "lda",
            "gaussian_nb",
            "ridge",
            "linear_svm",
            "decision_tree",
        ),
        calibrators=("none", "sigmoid", "isotonic"),
    ).fit(X, y)


class AutoPrognosisSystemModel(ExternalSystemModel):
    """Run a CPU-only search using the split seed and training data.

    AutoPrognosis 0.5.0 has an iteration budget but no native time or memory limit.
    We reserve teardown time and cancel the isolated worker if its fit takes too long.
    The memory check samples worker RSS and can miss transient peaks. An interrupted
    fit fails the split because this version cannot return a partial ensemble.
    """

    def _fit_system(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        target_name: str,
        problem_type: str,
        eval_metric: Scorer,
        validation_metadata: ValidationMetadata,
        num_cpus: int | None,
        num_gpus: int | None,
        memory_limit: float | None,
        time_limit: float | None,
        random_state: int | None,
    ):
        started = time.monotonic()

        from concurrent.futures import wait

        from autogluon.core.utils.exceptions import TimeLimitExceeded
        from joblib.externals.loky import ProcessPoolExecutor
        from psutil import Process

        del target_name, validation_metadata, num_gpus  # This is a CPU-only system.
        self._estimator = None
        if problem_type not in ("binary", "multiclass"):
            raise ValueError("AutoPrognosis only supports classification on TabArena.")
        metrics = {"roc_auc": "aucroc", "log_loss": "neg_log_loss"}
        if eval_metric.name not in metrics:
            raise ValueError(f"Unsupported task metric {eval_metric.name}")
        if num_cpus is not None and num_cpus < 1:
            raise ValueError("One CPU or more is required.")
        # The search has at most three candidates per round. Workers use one native thread each.
        threads = min(num_cpus or 1, 3)
        seed = 18 if random_state is None else random_state
        deadline = None
        if time_limit is not None:
            reserve = min(5.0, max(0.25, 0.05 * time_limit))
            deadline = started + time_limit - reserve
            if time.monotonic() >= deadline:
                raise TimeLimitExceeded("No fit time remaining.")

        # Apply thread limits only in the child. Native fits can be cancelled there.
        env = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
        pool = ProcessPoolExecutor(max_workers=1, env=env)
        job = None
        try:
            job = pool.submit(os.getpid)
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                worker = Process(job.result(timeout=timeout))
            except TimeoutError as error:
                raise TimeLimitExceeded("Time expired during worker startup.") from error

            def check_budget():
                if memory_limit is not None and worker.memory_info().rss > memory_limit * 1e9:
                    raise MemoryError("AutoPrognosis fit worker exceeded the memory budget.")
                remaining = 0.1 if deadline is None else deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeLimitExceeded("AutoPrognosis exhausted its fit budget.")
                return min(0.1, remaining)

            timeout = check_budget()
            job = pool.submit(_train, X, y, metrics[eval_metric.name], seed, threads)
            while not job.done():
                wait([job], timeout=timeout)
                timeout = check_budget()
            fitted = job.result()
        finally:
            # Cancel queued work before shutting down. Kill only a fit already in progress.
            running = job is not None and not job.cancel() and not job.done()
            pool.shutdown(wait=True, kill_workers=running)
        if time_limit is not None and time.monotonic() - started > time_limit:
            raise TimeLimitExceeded("The full AutoPrognosis fit exceeded its budget.")
        self._estimator = fitted
        return self

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        import pandas as pd

        return pd.Series(self._estimator.predict(X), index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame(self._estimator.predict_proba(X), index=X.index, columns=self._estimator.classes_)

    def cleanup(self):
        self._estimator = None
