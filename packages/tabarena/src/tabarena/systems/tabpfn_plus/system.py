from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from tabarena.systems._backends.prior_labs import PriorLabsAPISystemModel

if TYPE_CHECKING:
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata

# Data outside the size ranges of the model's pre-training is predicted instead of refused, as for the local
# TabPFN models (`models/tabpfn_3_5/model.py`); the client's default (False) has the server reject it.
_IGNORE_PRETRAINING_LIMITS = True


class TabPFNPlusSystemModel(PriorLabsAPISystemModel):
    """TabPFN end to end through Prior Labs' API, without thinking, benchmarked as a system.

    TabPFN is called with the official client, ``tabpfn-client``, the way Prior Labs selects a version:
    ``TabPFNClassifier.create_default_for_version(model_version)`` (``TabPFNRegressor`` for regression), which sets
    ``model_path="<version>_default"`` and leaves every inference setting (ensemble size, softmax temperature,
    averaging, preprocessing, text handling, precision, fit mode) at the server's default for the checkpoint. The
    model version is a hyperparameter, so each version is one registry entry over this class (``TabPFN-4-Plus`` is
    ``model_version="v4"``). Fit and prediction are separate calls, but the fit only uploads and preprocesses the
    training table (the default fit mode keeps no KV cache): the in-context forward pass runs inside the prediction
    call. The system therefore declares ``fits_at_predict=True`` in its ``info.py``, so the leaderboard charges the
    prediction call to the train time as well. How the API is called, retried and recorded is
    ``PriorLabsAPISystemModel``'s.

    On top of the version the fit sends:

    * ``random_state``: the split's seed (0 without one).
    * ``ignore_pretraining_limits=True`` (see ``_IGNORE_PRETRAINING_LIMITS``).
    * ``group_col``: the task's group column(s), ``validation_metadata.group_on``, when it has them (BeyondArena's
      grouped tasks, and TabArena-v0.2's under the grouping contexts ``all_rows`` and ``past_rows``). The model
      replaces them with one categorical feature; the columns stay in ``X``.
    * ``categorical_features_indices``: the positions of the ``category`` columns of ``X`` other than the
      group columns (``None``, so the model finds them itself, when there are none).

    Without thinking the client refuses ``time_col`` / ``group_time_col`` and does not send the metric or a time
    budget; the regressor returns the mean, the point prediction for RMSE, the regression metric of every
    TabArena and BeyondArena task. Thinking is the ``tabpfn_thinking`` system.

    Not sent by design: ``description`` (free text about the dataset, which would name it), the ``grouped``
    preset (it pools the predictions of a group's test rows, so a row's prediction would depend on the
    other rows predicted with it), ``sample_weight`` / ``label_reliability`` (TabArena tasks carry no
    weights), and the split fields no v4 parameter takes (``stratify_on``, ``group_labels``,
    ``split_time_horizon``).
    """

    def __init__(self, *, model_version: str, **kwargs):
        super().__init__(**kwargs)
        self.model_version = model_version

    @property
    def api_name(self) -> str:
        return f"TabPFN-{self.model_version.removeprefix('v')}-Plus"

    def _make_estimator(
        self,
        estimator_cls: type,
        X: pd.DataFrame,
        *,
        eval_metric: Scorer,
        validation_metadata: ValidationMetadata,
        time_limit: float | None,
        random_state: int,
    ):
        from tabpfn_client.constants import ModelVersion

        # Under the grouping context none a row may read no other row, and the prediction frame has no group column.
        group_col = None if validation_metadata.grouping_context == "none" else validation_metadata.group_on
        group_cols = [group_col] if isinstance(group_col, str) else list(group_col or [])
        categorical = [
            i
            for i, (col, dtype) in enumerate(X.dtypes.items())
            if isinstance(dtype, pd.CategoricalDtype) and col not in group_cols
        ]
        self._task_inputs = {
            "random_state": random_state,
            "ignore_pretraining_limits": _IGNORE_PRETRAINING_LIMITS,
            "group_col": group_col,
            "categorical_features_indices": categorical or None,
        }
        return estimator_cls.create_default_for_version(ModelVersion(self.model_version), **self._task_inputs)
