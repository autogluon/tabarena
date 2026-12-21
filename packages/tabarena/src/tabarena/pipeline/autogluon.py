"""Pipeline elements as AutoGluon takes them: a learner that keeps every row, feature steps as generators.

The elements themselves depend on pandas and numpy only. This module is the one place of the pipeline that
imports AutoGluon, and nothing else in the package imports it.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import autogluon.tabular.learner.default_learner as _default_learner
from autogluon.features.generators import AbstractFeatureGenerator
from autogluon.tabular.learner.default_learner import DefaultLearner

from tabarena.pipeline.element import ElementRef, from_ref, ref_of
from tabarena.pipeline.elements.features import FeatureStep, FeatureSteps

if TYPE_CHECKING:
    import pandas as pd


def _no_augment(X: pd.DataFrame, label: str, threshold: int) -> pd.DataFrame:
    return X


class KeepRowsLearner(DefaultLearner):
    """AutoGluon's default learner without its two rare-class steps.

    The default learner copies the row of a class with one row, and drops every row of a class with fewer
    rows than a threshold (2 under bagging, 10 otherwise). Either changes the rows behind explicit inner
    splits. The validation splitter decides about rare classes in TabArena, so both are switched off here.
    """

    def _adjust_threshold_if_necessary(self, y, threshold, holdout_frac, num_bag_folds):
        _, holdout_frac, num_bag_folds = super()._adjust_threshold_if_necessary(
            y, threshold, holdout_frac, num_bag_folds
        )
        return 1, holdout_frac, num_bag_folds

    def general_data_processing(self, *args: Any, **kwargs: Any):
        original = _default_learner.augment_rare_classes
        _default_learner.augment_rare_classes = _no_augment
        try:
            return super().general_data_processing(*args, **kwargs)
        finally:
            _default_learner.augment_rare_classes = original


class StepGenerator(AbstractFeatureGenerator):
    """One feature step as an AutoGluon feature generator.

    Args:
        step: The step's reference as a dict (``id``, ``version``, ``params``), so the generator's arguments
            are plain data.
        info: The task's info as a dict, for a step that reads it; ``None`` for a step that does not.
        **kwargs: AutoGluon's generator arguments.
    """

    def __init__(self, step: dict, info: dict | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.step_ref, self.info_dict = dict(step), info
        self._state: Any = None
        self._columns: list[str] = []

    def _step(self) -> FeatureStep:
        return from_ref(ElementRef(**self.step_ref))

    def _info(self) -> Any:
        if self.info_dict is None:
            return None
        from data_foundry.task import TaskInfo

        return TaskInfo.from_dict(self.info_dict)

    def _fit_transform(self, X: pd.DataFrame, y: pd.Series | None = None, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        step, info = self._step(), self._info()
        self._columns = list(X.columns) if info is None else [c for c in step.consumes(info) if c in X.columns]
        self._state = step.fit(X[self._columns], info, y)
        # a column the step does not read keeps its special type, as the group key of a model that reads it does
        special = {
            kind: [c for c in columns if c not in self._columns]
            for kind, columns in self.feature_metadata_in.type_group_map_special.items()
        }
        return self._transform(X), {kind: columns for kind, columns in special.items() if columns}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        import pandas as pd

        out = self._step().transform(X[self._columns], self._state)
        return pd.concat([X.drop(columns=self._columns), out], axis=1)

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        """Every column passes through: the step picks the ones it consumes."""
        return {}


def as_generator(steps: FeatureSteps | FeatureStep, info: Any = None) -> list[tuple[type, dict]]:
    """Feature steps as AutoGluon feature generators: one ``(class, arguments)`` pair per step, in order.

    The pairs are what ``ag.model_specific_feature_generator_kwargs`` takes under ``feature_generators``; a
    model then fits each step on the fit side of every fold.

    Args:
        steps: The steps, or one step.
        info: The task's info, for steps that read it.
    """
    listed = [step for _, step in steps.steps] if isinstance(steps, FeatureSteps) else [steps]
    info_dict = None if info is None else info.to_dict()
    return [(StepGenerator, {"step": dataclasses.asdict(ref_of(step)), "info": info_dict}) for step in listed]
