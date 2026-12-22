from __future__ import annotations

from typing import TYPE_CHECKING

from tabarena.systems._backends.prior_labs import PriorLabsAPISystemModel

if TYPE_CHECKING:
    import pandas as pd
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


def _timeout_cap(effort: str, model_path: str) -> float | None:
    """The longest ``thinking_timeout_s`` the API takes at ``effort`` for ``model_path`` (``None`` if it does not say).

    The maximum the server's settings give for the model version and ``effort`` when they give one, else the longest
    any thinking fit takes, as the client checks it before the upload.
    """
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.estimator import _thinking_level_timeout_cap

    settings = ServiceClient.get_settings()
    if settings is None:
        return None
    cap = _thinking_level_timeout_cap(settings, effort=effort, model_path=model_path)
    return settings.thinking_max_timeout_secs if cap is None else cap


class TabPFNThinkingSystemModel(PriorLabsAPISystemModel):
    """TabPFN in thinking mode, Prior Labs' hosted tabular prediction system, benchmarked as a system.

    Thinking mode searches, tunes and ensembles on the server within a time budget. The model version is a
    hyperparameter, so each TabPFN version with thinking is one registry entry over this class (``TabPFN-3.5-Thinking``
    is ``model_version="v3.5"``, ``TabPFN-4-Thinking`` is ``model_version="v4"``). The estimator is ``create_default_for_version(model_version)``, which sends
    ``model_path="<version>_default"``: the server's own default for thinking can change with a deploy, the version a
    result belongs to does not. How the API is called, retried and recorded is ``PriorLabsAPISystemModel``'s.

    Init hyperparameters (per-config knobs for the system generator):

    * ``model_version``: the TabPFN version, as the client's ``ModelVersion`` names it (``"v3.5"``, ``"v4"``).
    * ``effort``: the thinking effort, ``"xhigh"`` by default. The API's levels are ``"micro"``, ``"mini"``,
      ``"low"``, ``"medium"``, ``"high"``, ``"xhigh"`` and ``"max"``.

    The fit sends, on top of the version and the effort:

    * ``thinking_metric``: the task's metric by its scorer name, which the API accepts as is.
    * ``thinking_timeout_s``: ``time_limit``, capped at the longest the API takes for the version at the chosen effort
      (the server reports it in its settings, and the client refuses a longer value).
    * ``random_state``: the split's seed (0 without one).
    * ``group_col`` / ``time_col`` / ``group_time_col``: the task's group and time columns, when it has them
      (``validation_metadata.group_on`` / ``time_on`` / ``group_time_on``, as on BeyondArena's grouped and temporal
      tasks). The columns themselves are part of ``X``.

    API documentation: https://docs.priorlabs.ai/capabilities/thinking-mode
    """

    def __init__(self, *, model_version: str, effort: str = "xhigh", **kwargs):
        super().__init__(**kwargs)
        self.model_version = model_version
        self.effort = effort

    @property
    def api_name(self) -> str:
        return f"TabPFN-{self.model_version.removeprefix('v')}-Thinking"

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

        version = ModelVersion(self.model_version)
        timeout_s = None if time_limit is None else float(time_limit)
        cap = None if timeout_s is None else _timeout_cap(self.effort, f"{version.value}_default")
        if cap is not None:
            timeout_s = min(timeout_s, cap)
        # Under the grouping context none a row may read no other row, and the prediction frame has no group column.
        grouped = validation_metadata.grouping_context != "none"
        split_columns = {
            "group_col": validation_metadata.group_on if grouped else None,
            "time_col": validation_metadata.time_on,
            "group_time_col": validation_metadata.group_time_on if grouped else None,
        }
        self._task_inputs = {
            "thinking_effort": self.effort,
            "thinking_timeout_s": timeout_s,
            "thinking_metric": eval_metric.name,
            "random_state": random_state,
            **{k: v for k, v in split_columns.items() if v is not None},
        }
        return estimator_cls.create_default_for_version(version, **self._task_inputs)
