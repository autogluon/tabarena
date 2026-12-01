from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from tabarena.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from autogluon.core.metrics import Scorer

    from tabarena.benchmark.task.metadata import ValidationMetadata

# The key is the client's own variable, read at call time, so a run never carries a credential in its config.
_KEY_ENV = "TABPFN_TOKEN"
_MAX_ATTEMPTS = 3


#: HTTP statuses a call is repeated after (timeouts, rate limits, server errors); any other error fails at once.
_TRANSIENT_STATUS = (408, 429, 500, 502, 503, 504)


def _is_transient(exc: BaseException) -> bool:
    """Whether a failed client call is worth repeating.

    The client raises its retryable errors for 408 / 502 / 503 / 504, a ``StreamedServerError`` with the status for a
    failure after the response started, and a plain ``RuntimeError`` naming ``[HTTP <status>]`` for any other status
    on its synchronous paths (429 and 500 among them).
    """
    import httpx
    from tabpfn_client.errors import (
        CappedRetryableServerError,
        EmptyResponseError,
        RetryableServerError,
        StreamedServerError,
    )

    if isinstance(exc, (RetryableServerError, CappedRetryableServerError, EmptyResponseError, httpx.TransportError)):
        return True
    if isinstance(exc, StreamedServerError):
        return exc.status_code in _TRANSIENT_STATUS
    return type(exc) is RuntimeError and any(f"[HTTP {status}]" in str(exc) for status in _TRANSIENT_STATUS)


# Data outside the size ranges of the model's pre-training is predicted instead of refused, as for the local
# TabPFN models (`models/tabpfn_3_5/model.py`); the client's default (False) has the server reject it.
_IGNORE_PRETRAINING_LIMITS = True


def _model_limit(model_path: str):
    """The API's per-call caps for ``model_path`` as the client checks them (``None`` when the server sends none)."""
    from tabpfn_client.estimator import _limit_for_model_path

    return _limit_for_model_path(model_path)


class TabPFN4APISystemModel(ExternalSystemModel):
    """TabPFN v4 served through Prior Labs' API, benchmarked as a system.

    TabPFN v4 is called with the official client, ``tabpfn-client``, the way Prior Labs selects it:
    ``TabPFNClassifier.create_default_for_version(ModelVersion.V4)`` (``TabPFNRegressor`` for regression),
    which sets ``model_path="v4_default"`` and leaves every inference setting (ensemble size, softmax
    temperature, averaging, preprocessing, text handling, precision, fit mode) at the server's default for
    the checkpoint. The fit uploads the training features and the target; ``predict`` / ``predict_proba``
    upload the test features alone and return the server's predictions. Fit and prediction are separate
    calls, but the fit only uploads and preprocesses the training table (the default fit mode keeps no KV cache): the in-context
    forward pass runs inside the prediction call. The system therefore declares ``fits_at_predict=True`` in
    its ``info.py``, so the leaderboard charges the prediction call to the train time as well.

    What the task tells the API. The problem type picks the estimator (``TabPFNClassifier`` or
    ``TabPFNRegressor``) and the target goes up under its real name (``target_name``, the column name of the
    uploaded target table). On top of ``create_default_for_version`` the fit sends:

    * ``random_state``: the split's seed (0 without one).
    * ``ignore_pretraining_limits=True`` (see ``_IGNORE_PRETRAINING_LIMITS``).
    * ``group_col``: the task's group column(s), ``validation_metadata.group_on``, when it has them (BeyondArena's
      grouped tasks). The model replaces them with one categorical feature; the columns stay in ``X``.
    * ``categorical_features_indices``: the positions of the ``category`` columns of ``X`` other than the
      group columns (``None``, so the model finds them itself, when there are none).

    What tabpfn-client 0.11.1 refuses or drops for v4 without thinking, to switch on when v4 gets thinking:

    * ``time_col`` (``validation_metadata.time_on``) and ``group_time_col`` (``group_time_on``):
      ``_validate_group_columns`` in ``tabpfn_client/estimator.py`` raises "only supported in thinking mode" on
      every fit. With thinking, ``group_col`` and ``time_col`` still cannot be combined.
    * The metric (``thinking_metric``) and the time budget (``thinking_timeout_s``): the client sends them only
      in the thinking config, which ``_build_thinking_config`` leaves out without thinking, and
      ``_validate_model_options`` refuses thinking for v4. The regressor returns the
      mean, the point prediction for RMSE, the regression metric of every TabArena and BeyondArena task.

    Not sent by design: ``description`` (free text about the dataset, which would name it), the ``grouped``
    preset (it pools the predictions of a group's test rows, so a row's prediction would depend on the
    other rows predicted with it), ``sample_weight`` / ``label_reliability`` (TabArena tasks carry no
    weights), and the split fields no v4 parameter takes (``stratify_on``, ``group_labels``,
    ``split_time_horizon``). The hardware is the provider's, so ``num_cpus`` / ``num_gpus`` /
    ``memory_limit`` are not forwarded either.

    Classification labels held as Python objects of one non-string type (integers in an ``object``
    column) are converted to that type before the fit, as the client accepts no other ``object`` labels
    than strings. A prediction larger than one API call allows (the v4 caps on test rows, on test rows
    times training rows and on test cells) is sent as several calls over row blocks against the same
    fitted model: whole groups per block when the task has a group column, since the server computes the
    group aggregates per call, else consecutive rows.

    The key is read from ``TABPFN_TOKEN`` at fit time and handed to the client with ``set_access_token``,
    so a token cached by an earlier ``interactive_login`` is never used. The endpoint is the client's
    default (the public API); ``TABPFN_CLIENT_API_URL`` overrides it. The client skips the upload of a
    table the server already holds unless ``TABPFN_CLIENT_DEDUP_DATASETS=false``, which a benchmark run
    sets in its environment, as the TabPFN-3.5-Thinking runs did. The client bounds each request
    (``TABPFN_CLIENT_TIMEOUT``, 900 s) and each wait for a background job (the server's poll timeout,
    2 h by default), and retries its own requests. On top, a call that ends in a transport error or a
    5xx / 429 the client gave up on is repeated, up to ``_MAX_ATTEMPTS`` calls in all, with a growing
    pause; any other error fails at once. ``get_metadata`` returns the client version, the model sent,
    the server's fit and prediction timings, what the server reported with the last prediction (the
    package version, the ensemble size and the settings it used) and each call's attempts and wall time,
    which the runner stores with the result.
    """

    warmup_modules: ClassVar[tuple[str, ...]] = ("tabpfn_client",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._estimator = None
        self._task_inputs: dict = {}
        self._n_train = 0
        self._api_calls: list[dict] = []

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
        key = os.environ.get(_KEY_ENV, "").strip()
        if not key:
            raise RuntimeError(f"TabPFN-4-E2E needs its API key in the {_KEY_ENV} environment variable.")
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor, set_access_token
        from tabpfn_client.constants import ModelVersion

        set_access_token(key)
        estimator_cls = TabPFNRegressor if problem_type == "regression" else TabPFNClassifier
        y = y.rename(target_name)
        if problem_type != "regression" and y.dtype == object:
            y = y.infer_objects()
        group_col = validation_metadata.group_on
        group_cols = [group_col] if isinstance(group_col, str) else list(group_col or [])
        categorical = [
            i
            for i, (col, dtype) in enumerate(X.dtypes.items())
            if isinstance(dtype, pd.CategoricalDtype) and col not in group_cols
        ]
        self._task_inputs = {
            "random_state": 0 if random_state is None else int(random_state),
            "ignore_pretraining_limits": _IGNORE_PRETRAINING_LIMITS,
            "group_col": group_col,
            "categorical_features_indices": categorical or None,
        }
        self._estimator = estimator_cls.create_default_for_version(ModelVersion.V4, **self._task_inputs)
        self._n_train = len(X)
        self._call("fit", len(X), lambda: self._estimator.fit(X, y))
        return self

    def _row_blocks(self, X: pd.DataFrame) -> list[np.ndarray]:
        """Row positions of ``X`` in blocks that each fit one prediction call (one block when it fits already).

        With a ``group_col``, a block holds whole groups: the server computes the group aggregates per call, so a
        group cut in two would get aggregates from part of its rows. A single group larger than one call stays one
        block. Without one, the blocks are consecutive rows.
        """
        positions = np.arange(len(X))
        limit = _model_limit(self._estimator.model_path)
        if limit is None:
            return [positions]
        rows = min(
            limit.test_set_max_rows,
            limit.predict_row_pairs_budget // max(self._n_train, 1),
            limit.test_set_max_cells // max(X.shape[1], 1),
        )
        rows = max(rows, 1)
        if len(X) <= rows:
            return [positions]
        group_col = self._task_inputs.get("group_col")
        if group_col is None:
            return [positions[i : i + rows] for i in range(0, len(X), rows)]
        blocks, current, size = [], [], 0
        for group in X.groupby(group_col, sort=False, dropna=False).indices.values():
            if current and size + len(group) > rows:
                blocks.append(np.concatenate(current))
                current, size = [], 0
            current.append(group)
            size += len(group)
        blocks.append(np.concatenate(current))
        return blocks

    def _predict_blocks(self, what: str, X: pd.DataFrame, predict: Callable[[pd.DataFrame], object]) -> np.ndarray:
        blocks = self._row_blocks(X)
        if len(blocks) == 1:
            return np.asarray(self._call(what, len(X), lambda: predict(X)))
        parts = [np.asarray(self._call(what, len(b), lambda b=b: predict(X.iloc[b]))) for b in blocks]
        out = np.empty((len(X), *parts[0].shape[1:]), dtype=parts[0].dtype)
        for block, part in zip(blocks, parts, strict=True):
            out[block] = part
        return out

    def _call(self, what: str, rows: int, call: Callable[[], object]) -> object:
        """Run one client call, repeating it after a transient failure (see the class docstring)."""
        failure, start, attempt = None, time.monotonic(), 1
        while True:
            try:
                out = call()
            except Exception as exc:
                if not _is_transient(exc):
                    raise
                failure = f"{type(exc).__name__}: {str(exc)[:300]}"
                if attempt < _MAX_ATTEMPTS:
                    time.sleep(30 * attempt)
                    attempt += 1
                    continue
                self._record(what, rows, attempt, start, failure)
                raise RuntimeError(f"TabPFN-4-E2E {what} failed after {attempt} attempts: {failure}") from exc
            self._record(what, rows, attempt, start, failure)
            return out

    def _record(self, what: str, rows: int, attempts: int, start: float, failure: str | None) -> None:
        self._api_calls.append(
            {"call": what, "rows": rows, "attempts": attempts, "wall_s": time.monotonic() - start, "failure": failure},
        )

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        # The regressor's default output, the mean of the predictive distribution, is the RMSE-optimal point.
        pred = self._predict_blocks("predict", X, self._estimator.predict)
        return pd.Series(pred, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        proba = self._predict_blocks("predict_proba", X, self._estimator.predict_proba)
        return pd.DataFrame(np.asarray(proba, dtype=float), index=X.index, columns=list(self._estimator.classes_))

    def get_metadata(self) -> dict:
        """What the API reported about the fit and the last prediction, and each call, for ``results.pkl``.

        ``model_path`` is the model sent (``"v4_default"``) and ``api_task_inputs`` the arguments the fit
        sent on top of it (seed, pre-training limits, group column, categorical positions);
        ``api_fit_s`` / ``api_predict_s`` lift the server-side fit and prediction times out of the
        client's ``get_timings()`` (the last prediction
        call's, when a prediction took several); ``api_server_info`` is what the server returned with the
        last prediction (package version, ensemble size, settings used), which pins the version of the
        service that produced a result.
        """
        from tabpfn_client import __version__ as client_version

        est = self._estimator
        timings = est.get_timings() if est is not None else {}
        return {
            "client": f"tabpfn-client {client_version}",
            "model_path": None if est is None else est.model_path,
            "api_task_inputs": self._task_inputs,
            "api_model_id": None if est is None else str(getattr(est, "model_id_", None)),
            "api_timings": timings,
            "api_fit_s": (timings.get("fit") or {}).get("fit_s"),
            "api_predict_s": (timings.get("predict") or {}).get("predict_s"),
            "api_server_info": None if est is None else est._last_meta,
            "api_calls": self._api_calls,
        }

    def cleanup(self):
        self._estimator = None
