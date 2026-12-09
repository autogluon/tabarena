from __future__ import annotations

import contextlib
import dataclasses
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabarena.utils.wrapper_utils import stratified_row_subsample

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

#: The Hugging Face repository of the TabSil 1.5 weights (one multitask checkpoint for both tasks).
HF_REPO = "aiden-jeon/tabsil-1-5"
#: The commit the Hub tag ``v1.5`` points to (the revision tabsil 0.2.2 downloads by default), pinned so
#: the checkpoint never changes with the repository's branches or tags. ``model.safetensors`` has the LFS
#: sha256 6331968e6d5f...; ``config.json`` carries the inference settings the estimators default to.
#: Bump deliberately, with a note on what changed.
HF_REVISION = "dc1cdfafecbb6e0483309c3e7cf05f4b39777778"
#: Training rows above which ``fit`` draws a random subset (the ``max_train_rows`` hyperparameter). No
#: TabArena-v0.1 split reaches it; it applies to BeyondArena's largest tables, where the authors' own run
#: used the same cap.
MAX_TRAIN_ROWS = 200_000


class TabSilModel(AbstractTorchModel):
    """TabSil 1.5: a tabular foundation model for classification and regression, trained only on synthetic tables.

    One column-row transformer serves both tasks: a Fourier + ECDF cell encoder, six interleaved
    column (ISAB over the training rows) and row stages, and 24 row in-context-learning layers in
    which the test rows attend to the training rows only. Classification reads out through a
    retrieval decoder (up to 160 classes), regression through 999 quantiles. Prediction averages an
    ensemble of 8 preprocessing members (shuffled column and class order, a sample identifier
    column, outlier clipping, one-hot encoding of low-cardinality categoricals and a log count
    column for those with more than 20 categories); the members cycle through four numeric
    transforms (as is, Yeo-Johnson, robust scaling, rank-Gauss), and each sees at most 768 original
    columns, spread evenly over the members. These settings ship with the weights (``config.json``).

    ``fit`` trains no weights: every member fits its preprocessing on the training rows. With
    ``train_context`` (tabsil's default), ``fit`` also runs each member's training rows through the
    network once and keeps what the test rows read from them, so ``predict`` runs only the test
    rows; without it, ``predict`` runs the training and test rows through the network together.
    Both give the same predictions up to floating-point rounding. The default config turns the
    context off for the bagged fold models, which predict once, and on for the refit model. There
    is no training loop, so ``X_val`` / ``y_val`` and ``time_limit`` are unused, as in the other
    in-context wrappers. Tables with more than ``max_train_rows`` training rows (default 200,000)
    use a random, class-stratified subset of that size as the context.

    Codebase: https://github.com/Aiden-Jeon/tabsil
    Weights: https://huggingface.co/aiden-jeon/tabsil-1-5
    License: Apache-2.0 (code and weights)
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = ({"repo": HF_REPO, "commit": HF_REVISION, "files": ("model.safetensors", "config.json")},)
    ag_key = "TA-TABSIL-1.5"
    ag_name = "TA-TabSil-1.5"
    ag_priority = 65
    seed_name = "random_state"

    _supported_problem_types: ClassVar[list[str]] = [BINARY, MULTICLASS, REGRESSION]
    #: The retrieval decoder's class cap (``tabsil.models.column_row_transformer.MAX_CLASSES``).
    _default_auxiliary_params_extra: ClassVar[dict] = {"max_classes": 160}
    #: One fold at a time, and a refit on the full data instead of the bag: same quality for an
    #: in-context model, one network at inference.
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
    }
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    gpu_strongly_recommended = True

    warmup_modules: ClassVar[tuple[str, ...]] = (
        "tabsil",
        "tabsil.hub",
        "tabsil.recipe",
        "tabsil.tasks.classification",
        "tabsil.tasks.regression",
        "tabsil.inference.ensemble",
        "tabsil.models.column_row_transformer",
        # Imported by the first CUDA forward (the attention kernel choice of tabsil's forward mode).
        "torch.nn.attention",
    )
    #: ``tabsil.hub.from_pretrained`` builds the network (on the CPU) and returns it with the
    #: regression borders; the estimators take the built network. One build per checkpoint and
    #: device per process. The loader names no device, so ``_fit`` records it on ``self.device``.
    #: The train context is a separate object the estimator keeps; it does not write into the network.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="tabsil.hub:from_pretrained",
        key=("repo_id_or_path", "revision"),
    )
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}

    _categorical_indices: list[int] | None = None
    _num_cpus: int = 1

    def _preprocess(self, X: pd.DataFrame, *, is_train: bool = False, **kwargs) -> pd.DataFrame:
        """AutoGluon's preprocessing with infinite values as missing; on the training rows, also record the categorical column indices.

        The network treats a non-finite cell as missing, but the members' outlier bounds are the
        mean and standard deviation of the training rows, which one infinite value turns into NaN,
        so the whole column would become missing. Mapping infinities to NaN first follows the
        network's rule on the training and the test rows alike.
        """
        X = super()._preprocess(X, **kwargs)
        numeric = X.select_dtypes(include="number").columns
        if len(numeric) and np.isinf(X[numeric].to_numpy(dtype=np.float64)).any():
            X = X.copy()
            X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
        if is_train:
            categorical = X.select_dtypes(include=["category"]).columns
            self._categorical_indices = [X.columns.get_loc(col) for col in categorical] or None
        return X

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs):
        import tabsil.hub
        from tabsil import TabSilClassifier, TabSilRegressor

        device = self._resolve_fit_device(num_gpus=num_gpus)
        self.device = device  # keys the shared network; the loader names no device
        self._num_cpus = num_cpus
        X = self.preprocess(X, y=y, is_train=True)

        params = {k: v for k, v in self._get_model_params().items() if v is not None}
        max_train_rows = params.pop("max_train_rows", None)
        X, y = self._subsample_training_rows(X, y, max_train_rows, seed=params.get("random_state", 0))

        with self._torch_threads():  # a registry miss builds the network inside the timed fit
            network, borders = tabsil.hub.from_pretrained(HF_REPO, revision=HF_REVISION)
        params.update(device=device, categorical_features_indices=self._categorical_indices)
        if self.problem_type == REGRESSION:
            self.model = TabSilRegressor(network, borders, **params)
        else:
            self.model = TabSilClassifier(network, **params)
        with self._torch_threads():  # with a train context, fit runs the training rows through the network
            self.model.fit(X, y.to_numpy())
        self._compact_training_rows()

    def _subsample_training_rows(
        self, X: pd.DataFrame, y: pd.Series, max_train_rows: int | None, *, seed: int
    ) -> tuple[pd.DataFrame, pd.Series]:
        """At most ``max_train_rows`` training rows, drawn once per fit; every class keeps rows in proportion.

        One subset for all members, as in the authors' BeyondArena run (``eval.py --subsample-train-rows``).
        """
        if max_train_rows is None or len(X) <= max_train_rows:
            return X, y
        keep = stratified_row_subsample(
            y.to_numpy(), int(max_train_rows), classification=self.problem_type != REGRESSION, seed=int(seed)
        )
        return X.iloc[keep], y.iloc[keep]

    def _compact_training_rows(self) -> None:
        """Developer fix (tabsil 0.2.2): keep the members' encoded training rows in float32.

        Without a train context (``train_context=False``, or a context above tabsil's device budget),
        ``EnsembleClassifier`` / ``EnsembleRegressor.fit`` keep one float64 copy of the encoded
        training rows per member (``X_trains_``, NumPy, so ``model.pkl`` holds all of them: 8x the
        frame on float64 tables, 64x on int8 tables, about 157x on categorical tables after one-hot),
        and AutoGluon pickles the model inside the timed fit. ``_iter_inputs`` concatenates them with
        the test rows and casts the result to float32, so storing them in float32 halves the pickle and
        leaves every prediction bit-identical. With a train context tabsil drops ``X_trains_`` itself.
        The library could keep them in float32 itself, or store the encoded matrix once and build each
        member's rows in ``_iter_inputs`` (8x smaller).
        """
        if self.model.X_trains_ is not None:
            self.model.X_trains_ = [x.astype(np.float32, copy=False) for x in self.model.X_trains_]

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        X = self.preprocess(X, **kwargs)
        with self._torch_threads():
            if self.problem_type == REGRESSION:
                return self.model.predict(X)
            proba = self.model.predict_proba(X)
        # A fold can miss a class; put each column at its label's position.
        out = np.zeros((len(X), self.num_classes), dtype=np.float32)
        out[:, np.asarray(self.model.classes_, dtype=int)] = proba
        return self._convert_proba_to_unified_form(out)

    @contextlib.contextmanager
    def _torch_threads(self):
        """Run torch work (the network build, the train context, the forward passes) on the fit's CPU budget.

        Restores torch's thread count afterwards.
        """
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(max(1, int(self._num_cpus)))
        try:
            yield
        finally:
            torch.set_num_threads(previous)

    def _set_default_params(self):
        # ``None`` keeps the defaults saved with the weights (``tabsil.recipe.default_inference``):
        # 8 members cycling through 4 numeric transforms, at most 768 original columns per member
        # spread ``balanced``, category count columns, softmax temperature 1.0.
        for param in ("n_estimators", "softmax_temperature", "max_features_per_member", "feature_subsampling"):
            self._set_default_param_value(param, None)
        # tabsil's default; ``hpo.py`` turns it off for the bagged fold models.
        self._set_default_param_value("train_context", True)
        self._set_default_param_value("max_train_rows", MAX_TRAIN_ROWS)

    def get_device(self) -> str:
        return self.model.device.type

    def _set_device(self, device: str):
        import torch

        self.model.device = torch.device(device)
        self.model.model.to(device)
        self._move_train_contexts(device)

    def set_device(self, device: str):
        """AutoGluon's move, then the train contexts in the new device's attention dtype.

        A fit that shares its network is moved by AutoGluon's weights registry, which moves the estimator's own
        tensors as they are and does not call ``_set_device``; ``_move_train_contexts`` then casts what the new
        device needs.
        """
        super().set_device(device)
        if self.model is not None:
            self._move_train_contexts(self.device)

    def _move_train_contexts(self, device: str) -> None:
        """Developer fix (tabsil 0.2.2): move the fitted train contexts with the network.

        ``fit`` keeps them on the fit's device (``contexts_``: ``(start, stop, TrainContext)`` per run of
        members), and ``predict`` reads them there; ``TrainContext`` has no ``to(device)``, so this maps
        its documented fields. A context built on CUDA holds its attention keys and values in bfloat16
        (the autocast dtype), while the CPU computes without autocast in float32, so on the CPU they
        become float32 (exact). On CUDA, autocast casts the attention inputs itself. The library could
        offer ``TrainContext.to`` (or move them in its own device setter).
        """
        import torch

        contexts = getattr(self.model, "contexts_", None)
        if not contexts:
            return
        to_cpu = torch.device(device).type == "cpu"

        def move(t):
            if t is None:
                return None
            if to_cpu and t.dtype in (torch.bfloat16, torch.float16):
                return t.to(device, dtype=torch.float32)
            return t.to(device)

        self.model.contexts_ = [
            (
                start,
                stop,
                dataclasses.replace(
                    context,
                    stats=context.stats.map(move),
                    summaries=[move(s) for s in context.summaries],
                    icl_kv=[(move(k), move(v)) for k, v in context.icl_kv],
                    decoder_keys=move(context.decoder_keys),
                    labels=move(context.labels),
                ),
            )
            for start, stop, context in contexts
        ]

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def _estimate_memory_usage_static(cls, *, X: pd.DataFrame, hyperparameters: dict | None = None, **kwargs) -> int:
        """The network (about 0.9 GB in float32) and its buffers, plus the members' copies of the training rows.

        Each of the 8 members keeps its preprocessed training rows (float32, see
        ``_compact_training_rows``), and prediction stacks them with the test rows in float64; 20x
        the frame covers both. Above ``max_train_rows`` only that many rows are kept. A train context
        lives on the GPU (tabsil caps it at an eighth of the device's memory).
        """
        baseline = 4e9
        max_train_rows = (hyperparameters or {}).get("max_train_rows", MAX_TRAIN_ROWS)
        kept = 1.0 if not max_train_rows or len(X) <= max_train_rows else max_train_rows / len(X)
        return int(baseline + 20 * kept * get_approximate_df_mem_usage(X).sum())

    @classmethod
    def prefetch_weights(cls) -> list[Path]:
        """Download the pinned weights and config into the Hugging Face cache and return their paths."""
        from pathlib import Path

        from huggingface_hub import hf_hub_download

        return [
            Path(hf_hub_download(HF_REPO, filename, revision=HF_REVISION))
            for filename in ("model.safetensors", "config.json")
        ]
