"""A registered method as an estimator: the pipeline of a benchmark run on a frame of your own.

``fit`` runs what :func:`tabarena.run.run_item` runs between reading the train rows and scoring them: the row
sampler, the feature steps, the method's fit on its inner splits, calibration and the decision rule. There is no
task, no clock and no record. ``tests/tabarena/method/test_estimator.py`` fits one method both ways on the same
rows and compares the predictions.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from data_foundry.task import TrainFrame

from tabarena.method.context import FitContext
from tabarena.method.registry import build

if TYPE_CHECKING:
    from collections.abc import Sequence

    from data_foundry.schema import MetricSpec
    from data_foundry.task import OuterSplit, Predictions

    from tabarena.method.autogluon import AutoGluonArguments
    from tabarena.run.seeds import Seeds

DEFAULT_METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
"""The metric of an estimator that names none, by problem type."""
RESERVED = {"y": "__target__", "groups": "__groups__", "time": "__time__", "sample_weight": "__sample_weight__"}
"""The column a role is stored under when its Series has no name of its own that is free."""
_PARAMS = ("method", "config", "metric", "problem_type", "seed", "time_limit", "study")


def _problem_type(y: pd.Series) -> str:
    """Data Foundry's rule for a target that states no type: numbers are a regression, two values are binary."""
    if pd.api.types.is_numeric_dtype(y.dtype) and not pd.api.types.is_bool_dtype(y.dtype):
        return "regression"
    return "binary" if y.nunique(dropna=True) == 2 else "multiclass"


def _add_role(frame: pd.DataFrame, role: str, values: Any) -> str:
    """Store the values of a role as a column of ``frame`` and return the column's name.

    A named Series whose name is a column of ``frame`` with the same values is that column: the time of a row is a
    feature too, and group keys may arrive inside ``X``.
    """
    series = values.reset_index(drop=True) if isinstance(values, pd.Series) else pd.Series(np.asarray(values))
    if len(series) != len(frame):
        raise ValueError(f"{role} has {len(series):,} values for {len(frame):,} rows.")
    name = series.name if isinstance(series.name, str) else None
    if name is not None and name in frame.columns:
        if frame[name].equals(series.rename(name)):
            return name
        name = None
    name = name or RESERVED[role]
    if name in frame.columns:
        raise ValueError(f"X has a column named {name!r}, which is reserved for the {role}.")
    frame[name] = series.to_numpy()
    return name


class TabArenaEstimator:
    """One config of a registered method with its pipeline, as an estimator.

    Args:
        method: The name of a registered method.
        config: The position in the method's config list; 0 is its default.
        metric: The metric the pipeline validates, calibrates and decides on: a name of Data Foundry's registry or
            a full spec. ``None`` takes ROC AUC for a binary target, log loss for several classes and RMSE for
            numbers.
        problem_type: ``binary``, ``multiclass`` or ``regression``. ``None`` reads it from the target: a numeric
            target is a regression, so integer class labels need it stated.
        seed: The root seed that the seeds of the inner folds and the model are derived from, or the seeds
            themselves.
        time_limit: Seconds for the fit; ``None`` for no limit.
        study: Changes to the method's settings, as a work item carries them.

    Attributes:
        classes_: The classes, for a classification target.
        frame_: The train rows with their roles.
        steps_: The fitted feature steps.
        fitted_: The fitted method.
        post_: Calibration and the decision rule, as kept.
    """

    def __init__(
        self,
        method: str,
        *,
        config: int = 0,
        metric: str | MetricSpec | None = None,
        problem_type: str | None = None,
        seed: int | Seeds = 0,
        time_limit: float | None = None,
        study: dict | None = None,
    ):
        self.method, self.config, self.metric, self.problem_type = method, config, metric, problem_type
        self.seed, self.time_limit, self.study = seed, time_limit, study

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The arguments of the constructor, as scikit-learn's ``clone`` reads them."""
        return {name: getattr(self, name) for name in _PARAMS}

    def set_params(self, **params: Any) -> TabArenaEstimator:
        """Change arguments of the constructor."""
        unknown = sorted(set(params) - set(_PARAMS))
        if unknown:
            raise ValueError(f"{unknown} are no parameters of TabArenaEstimator; it has {list(_PARAMS)}.")
        for name, value in params.items():
            setattr(self, name, value)
        return self

    # ------------------------------------------------------------------------------------------------ fit
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        groups: pd.Series | None = None,
        time: pd.Series | None = None,
        sample_weight: pd.Series | None = None,
        classes: Sequence[Any] | None = None,
        outer: OuterSplit | None = None,
        **column_roles: Any,
    ) -> TabArenaEstimator:
        """Fit the method with its pipeline on these rows.

        Args:
            X: The features, one row per sample.
            y: The target.
            groups: Each row's group. Inner folds keep a group whole, and group-context features read it.
            time: Each row's time. Inner folds are blocks in time, and the time is a feature too.
            sample_weight: The training weight of each row.
            classes: The classes in order, when the rows may miss one.
            outer: How predictions will be tested (``TaskInfo.outer`` of a task), which the default inner folds
                repeat. ``None``: the kind the roles give, stratified on a class target.
            **column_roles: More fields of Data Foundry's ``ColumnRoles`` by column name of ``X`` or by value, such
                as ``gap=1, gap_unit="years"`` or ``entity="customer_id"``.
        """
        prepared = self._prepare(X, y, groups, time, sample_weight, classes, outer, column_roles)
        frame, method, seeds, ctx, steps, train = prepared
        from tabarena.pipeline import check_validation, hold_to_range
        from tabarena.run.row_ids import fit_on_opaque_rows

        # as a run hands them: in a random order under ids, so the estimator predicts what a run predicts
        fitted, _ = fit_on_opaque_rows(lambda handed: method.fit(handed, ctx=ctx), train, seeds.data)
        fitted = hold_to_range(fitted, train)
        check_validation(fitted.validation, train)
        post = method.settings.pipeline.fit_post(fitted.validation, train, seed=seeds.data)
        fitted.prepare_predict()
        self.frame_, self.steps_, self.fitted_, self.post_ = frame, steps, fitted, post
        self.classes_ = None if frame.info.classes is None else np.asarray(frame.info.classes)
        return self

    def _prepare(self, X, y, groups, time, sample_weight, classes, outer, column_roles) -> tuple:
        """The steps before the method's fit: the rows with their roles, the sampler, the feature steps."""
        from tabarena.run.seeds import Seeds

        df = X.reset_index(drop=True).copy()
        roles = dict(column_roles)
        target = _add_role(df, "y", y)
        self._role_columns = {}
        for role, values, field in (("groups", groups, "group"), ("time", time, "time")):
            if values is not None:
                roles[field] = self._role_columns[role] = _add_role(df, role, values)
        if sample_weight is not None:
            roles["sample_weight"] = _add_role(df, "sample_weight", sample_weight)
        problem_type = self.problem_type or _problem_type(df[target])
        frame = TrainFrame.of(
            df,
            target=target,
            metric=self.metric or DEFAULT_METRICS[problem_type],
            problem_type=problem_type,
            classes=classes,
            outer=outer,
            **roles,
        )
        method = build(self.method, self.config, self.study)
        pipe = method.settings.pipeline
        seeds = self.seed if isinstance(self.seed, Seeds) else Seeds.derive(int(self.seed), 0, 0, self.config)
        method.warmup(frame.info.problem_type)
        ctx = FitContext.local(seeds, time_limit=self.time_limit, metric=frame.info.metric)
        from tabarena.pipeline import feature_rows

        index = frame.train_index()
        rows = pipe.sampler(index, budget=frame.info.row_budget, seed=seeds.data, ctx=ctx)
        fit_rows, model_rows = feature_rows(pipe.sampler, rows, index.default_rows)
        steps, train = pipe.features.fit_transform(frame.train(fit_rows))
        if model_rows is not None:
            train = train.take(model_rows)
        return frame, method, seeds, ctx, steps, train

    # -------------------------------------------------------------------------------------------- predict
    def _rows(self, X: pd.DataFrame, groups: pd.Series | None, time: pd.Series | None) -> pd.DataFrame:
        """New rows with the role columns a prediction reads, under the names the fit stored them."""
        df = X.reset_index(drop=True).copy()
        for role, values in (("groups", groups), ("time", time)):
            column = self._role_columns.get(role)
            if column is None:
                if values is not None:
                    raise ValueError(f"fit was given no {role}, so predict takes none.")
                continue
            if values is not None:
                if len(values) != len(df):
                    raise ValueError(f"{role} has {len(values):,} values for {len(df):,} rows.")
                df[column] = np.asarray(values)
            elif column not in df.columns and column in self.frame_.test_columns():
                raise ValueError(f"fit was given {role}, and a prediction reads them: pass {role}= to predict.")
        return df

    def _predict(self, X: pd.DataFrame, groups: pd.Series | None, time: pd.Series | None) -> Predictions:
        """The method's raw output for new rows."""
        if not hasattr(self, "fitted_"):
            raise RuntimeError("This TabArenaEstimator is not fitted yet; call fit first.")
        test = self.frame_.test(self._rows(X, groups, time))
        return self.fitted_.predict(self.steps_.transform(test))

    def predict(self, X: pd.DataFrame, *, groups: pd.Series | None = None, time: pd.Series | None = None) -> np.ndarray:
        """The prediction of each row: a value, or a class by the kept decision rule or else the most probable one."""
        from tabarena.pipeline.elements.decision import default_decision

        raw = self._predict(X, groups, time)
        final = self.post_.transform(raw)
        if final.kind == "proba":
            final = default_decision(final, self.frame_.info)
        return final.values

    def predict_proba(
        self, X: pd.DataFrame, *, groups: pd.Series | None = None, time: pd.Series | None = None
    ) -> np.ndarray:
        """The probability of each class per row, in the order of ``classes_``, after the kept calibration.

        Raises:
            AttributeError: The target is no class.
        """
        pred = self._predict(X, groups, time)
        if pred.kind != "proba":
            raise AttributeError("predict_proba is for a classification target; this estimator fits a regression.")
        for step, state in self.post_.steps:
            calibrated = step.transform(pred, state)
            if calibrated.kind != "proba":
                break
            pred = calibrated
        return pred.values

    # ------------------------------------------------------------------------------------------ AutoGluon
    def to_autogluon(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        groups: pd.Series | None = None,
        time: pd.Series | None = None,
        sample_weight: pd.Series | None = None,
        classes: Sequence[Any] | None = None,
        outer: OuterSplit | None = None,
        **column_roles: Any,
    ) -> AutoGluonArguments:
        """The same method as arguments of AutoGluon: ``TabularPredictor(**args.init).fit(**args.fit)``.

        The arguments hold the model class with its hyperparameters, the explicit inner folds, the seed, the task
        metric and the feature steps that are fitted inside each fold. The feature steps that run before the
        folds are already applied to the train frame in ``args.fit``; ``args.prepare`` applies them to new rows.
        Calibration and the decision rule have no AutoGluon argument per model, so they are not part of it.

        Raises:
            TypeError: The method is a system, which AutoGluon does not fit.
        """
        from tabarena.method.autogluon import AutoGluonMethod

        prepared = self._prepare(X, y, groups, time, sample_weight, classes, outer, column_roles)
        frame, method, seeds, ctx, steps, train = prepared
        if not isinstance(method, AutoGluonMethod):
            raise TypeError(f"{self.method} is a system: it is no AutoGluon model, so it has no AutoGluon arguments.")
        role_columns = dict(self._role_columns)

        def prepare(X: pd.DataFrame, *, groups: Any = None, time: Any = None) -> pd.DataFrame:
            rows = X.reset_index(drop=True).copy()
            for role, values in (("groups", groups), ("time", time)):
                if values is not None and role in role_columns:
                    rows[role_columns[role]] = np.asarray(values)
            return steps.transform(frame.test(rows)).X

        from tabarena.run.row_ids import RowIds

        handed = RowIds.draw(train.X.index, seeds.data).hand(train)  # the rows in the order the fit gets them
        return dataclasses.replace(method.arguments(handed, ctx=ctx), prepare=prepare)
