"""AutoPrognosis on tabular classification tasks."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    import pandas as pd
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


def _classifier(metric, seed, threads):
    """Build the fixed search preset with the prior distributed in the wheel."""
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
    )


class AutoPrognosisSystemModel(ExternalSystemModel):
    """CPU classification with AutoPrognosis managing its search and fit budgets."""

    warmup_modules = ("autoprognosis",)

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

        from autogluon.core.utils.exceptions import TimeLimitExceeded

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
        if time_limit is not None and time_limit <= 0:
            raise TimeLimitExceeded("No time left for AutoPrognosis.")
        model = _classifier(metrics[eval_metric.name], seed, threads)
        if time_limit is not None:
            # Count setup and leave room for returning the fitted estimator.
            remaining = time_limit - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeLimitExceeded("No time left for AutoPrognosis.")
            time_limit = remaining - min(1.0, 0.05 * remaining)
        try:
            self._estimator = model.fit(X, y, time_limit=time_limit, memory_limit=memory_limit)
        except TimeoutError as exc:
            raise TimeLimitExceeded(str(exc)) from exc
        return self

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        import pandas as pd

        return pd.Series(self._estimator.predict(X), index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame(self._estimator.predict_proba(X), index=X.index, columns=self._estimator.classes_)

    def cleanup(self):
        self._estimator = None
