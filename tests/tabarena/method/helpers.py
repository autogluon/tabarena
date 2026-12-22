"""A model class that writes down what each of its fits was given, and the calls the adapter tests share."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from autogluon.core.models import AbstractModel
from autogluon.core.utils.exceptions import TimeLimitExceeded
from sklearn.linear_model import LogisticRegression, Ridge

from tabarena.method import FitContext, settings_of
from tabarena.method.autogluon import AutoGluonMethod, predict_limit_s
from tabarena.pipeline import GROUP_KEY, FeatureStep, element
from tabarena.run import Seeds


class SpyModel(AbstractModel):
    """A linear model. Each fit writes one JSON file into the folder of the ``log`` hyperparameter.

    Hyperparameters: ``log`` (folder), ``sleep`` (seconds per fit), ``needs_s`` (a fit given less time raises
    AutoGluon's time-limit error), ``mark`` (logged as it is).
    """

    ag_key = "SPY"
    ag_name = "Spy"
    seed_name = "seed"

    def _fit(self, X, y, X_val=None, y_val=None, sample_weight=None, time_limit=None, **kwargs):
        params = self._get_model_params()
        if time_limit is not None and time_limit < params.get("needs_s", 0.0):
            raise TimeLimitExceeded
        time.sleep(params.get("sleep", 0.0))
        features = self.preprocess(X, y=y, is_train=True)
        model = Ridge() if self.problem_type == "regression" else LogisticRegression(max_iter=300)
        model.fit(features, y, sample_weight=sample_weight)
        self.model = model
        val_score = None
        if X_val is not None:  # as a training loop calls the metric: labels as a bare array
            proba = self.predict_proba(X_val)
            val_score = float(self.score_with_y_pred_proba(y=y_val.to_numpy(), y_pred_proba=proba))
        log = {
            "rows": X.index.tolist(),
            "val_rows": None if X_val is None else X_val.index.tolist(),
            "weights": None if sample_weight is None else np.asarray(sample_weight, dtype=float).tolist(),
            "seed": params.get("seed"),
            "mark": params.get("mark"),
            "predict_limit_s": predict_limit_s(self),
            "time_limit": time_limit,
            "val_score": val_score,
            "columns": list(features.columns),
            "first_row": {name: float(value) for name, value in features.iloc[0].items()},
            "at": time.time(),
            "gpu_ratio": self.params_aux.get("max_gpu_memory_usage_ratio", "unset"),
        }
        folder = Path(params["log"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{uuid.uuid4().hex}.json").write_text(json.dumps(log))

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


class RefitsInItsBag(SpyModel):
    """A class that asks AutoGluon to fit it again on all rows inside its bag, as the pretrained models do."""

    @classmethod
    def _get_default_ag_args_ensemble(cls, **kwargs) -> dict:
        return {**super()._get_default_ag_args_ensemble(**kwargs), "refit_folds": True}


class LimitedSpyModel(SpyModel):
    """The spy with a row limit of its own, as a foundation model states one."""

    ag_key = "SPY_LIMITED"
    ag_name = "SpyLimited"

    def _get_default_auxiliary_params(self) -> dict:
        return {**super()._get_default_auxiliary_params(), "max_rows": 550}


class GroupKeySpy(SpyModel):
    """The spy as a model that reads the group of a row.

    It writes the group keys of every frame it is given into the folder ``keys`` of its log, one JSON file per
    fit and per prediction, and fits its linear model without them.
    """

    ag_key = "SPY_GROUP_KEY"
    ag_name = "SpyGroupKey"
    uses_group_key = True

    def _preprocess(self, X: pd.DataFrame, is_train: bool = False, **kwargs) -> pd.DataFrame:
        X = super()._preprocess(X, is_train=is_train, **kwargs)
        if GROUP_KEY in X.columns:
            folder = Path(self._get_model_params()["log"]) / "keys"
            folder.mkdir(parents=True, exist_ok=True)
            seen = {"fit": bool(is_train), "rows": X.index.tolist(), "keys": X[GROUP_KEY].tolist(), "at": time.time()}
            (folder / f"{uuid.uuid4().hex}.json").write_text(json.dumps(seen))
        return X.drop(columns=[GROUP_KEY], errors="ignore")


def logs(folder: Path) -> list[dict]:
    """The fits a spy wrote down, oldest first."""
    found = [json.loads(path.read_text()) for path in Path(folder).glob("*.json")]
    return sorted(found, key=lambda log: log["at"])


@element("test_fold_target_mean", version=1)
@dataclass(frozen=True)
class TargetMean(FeatureStep):
    """A fold step for the tests: column ``c`` as the mean target of its value, fitted on the rows it is given."""

    scope: ClassVar = "fold"

    def consumes(self, info) -> list[str]:
        return ["c"]

    def fit(self, X: pd.DataFrame, info, y: pd.Series | None = None) -> dict:
        if y is None:
            raise ValueError("The target mean needs the target of the fit side.")
        means = pd.to_numeric(y).groupby(X["c"].to_numpy()).mean()
        return {"means": means.to_dict(), "n": len(X), "default": float(pd.to_numeric(y).mean())}

    def transform(self, X: pd.DataFrame, state: dict) -> pd.DataFrame:
        encoded = X["c"].map(state["means"]).fillna(state["default"]).astype(float)
        return pd.DataFrame({"c_mean": encoded, "c_fit_rows": float(state["n"])}, index=X.index)


def fit_method(
    model_cls, task, hyperparameters=None, *, study=None, time_limit=600.0, left=None, predict_s=None, **changes
):
    """Fit one config of ``model_cls`` on split (0, 0) of ``task``; folds are fitted in this process by default.

    Returns:
        The split, its train side, the seeds, the method and what it fitted.
    """
    hyperparameters = dict(hyperparameters or {})
    split = task.split(0, 0)
    train = split.train()
    seeds = Seeds.derive(task.seed, 0, 0, 0)
    settings = settings_of(model_cls, hyperparameters, study)
    settings = settings.replace(**{"parallel_folds": False, **changes})
    method = AutoGluonMethod(model_cls, hyperparameters, settings=settings)
    ctx = FitContext.local(seeds, time_limit=time_limit)
    if left is not None or predict_s is not None:
        given = {"left": left, "predict_s": predict_s}
        ctx = FitContext(**{f: getattr(ctx, f) if given.get(f) is None else given[f] for f in ctx.__dataclass_fields__})
    return split, train, seeds, method, method.fit(train, ctx=ctx)
