"""Fit and predict one agentic TabM with the modules of ``bin.tabm``.

Follows ``_build_dataset``, ``train_and_eval`` and ``predict`` in ``bin/tabm/pipeline.py`` (agentic-tabular
3d7349b) on arrays in memory, with ``n_classes`` from AutoGluon (a fold missing a rare class keeps the output
width) and the global RNGs seeded before the network is built and before each prediction. The preprocessing
fits inside the call that transforms every part, so a prediction rebuilds the dataset with the new rows as the
``test`` part; it is seeded, so the training part comes out identical. The out-of-fold prediction of the fit's own
validation rows reuses the predictions the fit made on them.

The engine builds the package's optimizers with fewer kernels (:data:`OPTIMIZERS`), the same updates, and a fit on
the GPU from 5M training cells (on at most 2,500 columns) trains with the network compiled (:func:`compiled_forward`). Shared training
batches for the ``k`` heads (:func:`shared_training_batches`) are a hyperparameter, off by default.

Three of the package's inference modules compute a prediction from the rows predicted with it, which TabArena does
not allow. ``INDUCTIVE`` names them, and ``variance_weighted`` and ``noise_averaged`` run in their place.

Numerical preprocessing 6 runs in a form that keeps the columns with missing values (:func:`clipped_quantile`). A
config whose numerical preprocessing still leaves the network no input feature fits with the reference preprocessing
(:data:`REFERENCE_NUMERICAL`) instead of failing; the fit records it in ``numerical_fallback_``.
"""

from __future__ import annotations

import contextlib
import copy
import io
import time
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from bin.tabm import pipeline as tabm_pipeline
from bin.tabm._util import adjust_gpu_memory_usage
from bin.tabm.core import Dataset, compute_metrics_for_parts, logits_to_probs, seed_everything, to_torch
from bin.tabm.hparams import resolve
from bin.tabm.modules._shared import filter_constant_columns, fit_quantile_normal_transformer
from bin.tabm.modules.inference_clf import (
    inference as clf_inference,
    tta_noise as clf_noise,
)
from bin.tabm.modules.inference_reg import inference as reg_inference

#: Training rows the head variance of ``variance_weighted`` is scaled by.
SCALE_ROWS = 8_192
#: The inference modules that run in an inductive form, as (task is a regression, index): ``variance_weighted``
#: for regression index 6, ``noise_averaged`` for regression index 4 and classification index 2.
INDUCTIVE = {(True, 6): "variance_weighted", (True, 4): "noise_averaged", (False, 2): "noise_averaged"}
#: The numerical preprocessing a fit uses when the config's own leaves the network no input feature: index 0, the
#: reference TabM's quantile transform. The package's model raises "Model has no input features after
#: preprocessing" without one.
REFERENCE_NUMERICAL = 0


def clipped_quantile(x_num: dict[str, np.ndarray] | None, config: dict) -> tuple[dict | None, dict]:
    """The package's numerical preprocessing 6 (``preprocess_numerical/clipped_quantile.py``) with its clipping
    bounds taken over the values a training column has.

    The module clips each column to its 1st and 99th training percentiles, then applies the quantile transform of
    the reference TabM. It takes the percentiles with ``np.percentile``, which is NaN for a column with a missing
    training value, so the clip turned every value of such a column into NaN and the column was dropped as
    constant. Here the bounds come from ``np.nanpercentile``: the finite values are clipped and a missing value
    stays missing, as the reference preprocessing treats it. A column without missing values is clipped as before.
    """
    if x_num is None:
        return None, {"transformer": None, "keep_mask": None, "lo": None, "hi": None}
    train = x_num["train"]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a column without any value keeps NaN bounds
        lo = np.nanpercentile(train, float(config.get("clip_low_pct", 1.0)), axis=0)
        hi = np.nanpercentile(train, float(config.get("clip_high_pct", 99.0)), axis=0)
        same = hi <= lo
        if np.any(same):
            lo = np.where(same, np.nanmin(train, axis=0), lo)
            hi = np.where(same, np.nanmax(train, axis=0), hi)
    clipped = {part: np.clip(values, lo, hi).astype(values.dtype) for part, values in x_num.items()}
    transformer = fit_quantile_normal_transformer(clipped["train"], int(config["seed"]))
    transformed = {
        part: np.nan_to_num(transformer.transform(values)).astype(np.float32) for part, values in clipped.items()
    }
    transformed, keep_mask = filter_constant_columns(transformed)
    artifacts = {"transformer": transformer, "keep_mask": keep_mask, "lo": lo, "hi": hi}
    if transformed["train"].shape[1] == 0:
        return None, artifacts
    return transformed, artifacts


#: The numerical preprocessing the engine runs in place of the package's, by index.
NUMERICAL = {6: clipped_quantile}


@contextmanager
def torch_state(device: torch.device, n_threads: int):
    """Use ``n_threads`` torch threads, and TF32 on CUDA, inside the block; restore both afterwards."""
    old = torch.get_num_threads(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.set_num_threads(n_threads)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        yield
    finally:
        torch.set_num_threads(old[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old[1:]


@contextmanager
def bf16_forward(model: torch.nn.Module, device: torch.device):
    """The package runs TabM under bf16 autocast (``pipeline._enable_bf16_autocast``). AutoGluon pickles fitted
    models, so the autocast is installed only while the model runs.
    """
    model.__dict__.pop("forward", None)
    tabm_pipeline._enable_bf16_autocast(model, device)
    try:
        yield
    finally:
        model.__dict__.pop("forward", None)


@contextmanager
def compiled_forward(model: torch.nn.Module, enabled: bool):
    """The train loop with the network's forward compiled (``torch.compile``), the bf16 autocast included.

    The fitted model predicts with the eager forward: the fit removes the compiled one after the train loop, as it
    removes the autocast. An operation the compiler cannot handle runs eagerly (``suppress_errors``), so a config
    trains as it does without the block.
    """
    if not enabled:
        yield
        return
    import torch._dynamo

    own = torch._dynamo.config.suppress_errors
    torch._dynamo.config.suppress_errors = True
    model.__dict__["forward"] = torch.compile(model.__dict__.get("forward", model.forward))
    try:
        yield
    finally:
        torch._dynamo.config.suppress_errors = own


@adjust_gpu_memory_usage("eval_batch_size")
def _forward(model, x_num, x_cat, rows: torch.Tensor, shift: torch.Tensor | None = None, *, eval_batch_size: int):
    """The model's output for ``rows`` of a part, with ``shift`` added to the numerical columns of every row."""
    outputs = []
    for batch in rows.split(eval_batch_size):
        x = None if x_num is None else x_num[batch]
        if x is not None and shift is not None:
            x = x + shift
        outputs.append(model(x, None if x_cat is None else x_cat[batch]).detach().cpu())
    return torch.cat(outputs).numpy()


def _part_outputs(model, tensors, trial_params: dict, part: str, rows=None, shift=None) -> np.ndarray:
    """``_forward`` on a part of the dataset, with the package's halving of the batch size on a full card."""
    device = tensors.y[part].device
    rows = torch.arange(tensors.y[part].shape[0], device=device) if rows is None else rows.to(device)
    outputs, trial_params["eval_batch_size"] = _forward(
        model,
        None if tensors.x_num is None else tensors.x_num[part],
        None if tensors.x_cat is None else tensors.x_cat[part],
        rows,
        shift,
        eval_batch_size=int(trial_params["eval_batch_size"]),
    )
    return outputs


def _noise(tensors, part: str, draws: int, sigma: float, seed: int) -> list[torch.Tensor]:
    """``draws`` noise vectors over the numerical columns, the same for every row and every call."""
    if tensors.x_num is None or sigma <= 0.0:
        return []
    x_num = tensors.x_num[part]
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((draws, x_num.shape[1]), generator=generator) * sigma
    return list(noise.to(device=x_num.device, dtype=x_num.dtype))


def variance_weighted(scale_rows: np.ndarray):
    """The package's regression inference 6 (``inference_reg/weighted_variance.py``) with its scale from training rows.

    The module mixes the mean and the median of the heads of a row by the variance of the heads, relative to the
    median variance over the rows predicted together, so a row's prediction changes with the other rows. Here the
    median is taken over ``scale_rows`` of the training part, with the weights the model has at the call.
    """
    rows = torch.as_tensor(scale_rows, dtype=torch.long)

    def inference(model, tensors, dataset, trial_params, _device, parts):
        fitted = reg_inference._squeeze_output(_part_outputs(model, tensors, trial_params, "train", rows=rows))
        scale = 0.0
        if fitted.ndim == 2:
            var = fitted.var(axis=1)
            scale = float(np.median(var))
            if not np.isfinite(scale) or scale <= 0:
                scale = float(np.mean(var)) + 1e-8
        predictions = {}
        for part in parts:
            heads = reg_inference._squeeze_output(_part_outputs(model, tensors, trial_params, part))
            if heads.ndim == 2:
                alpha = np.exp(-heads.var(axis=1) / (scale + 1e-12))
                heads = alpha * heads.mean(axis=1) + (1.0 - alpha) * np.median(heads, axis=1)
            predictions[part] = reg_inference._to_raw_target_scale(dataset, heads)
        return predictions

    return inference


def noise_averaged(model, tensors, dataset, trial_params, _device, parts):
    """The package's test-time noise (regression inference 4, classification inference 2) with one noise vector per
    draw for all rows.

    The modules average the model over copies of a row with Gaussian noise on its numerical columns, drawn per
    batch from the global generator, so a row's noise depends on its place among the rows predicted together.
    Here every row gets the same noise vectors, drawn from a generator of their own.
    """
    regression = dataset.task_type == "regression"
    seed = int(trial_params.get("seed", 0)) + 7919
    if regression:
        draws = max(1, int(trial_params.get("tta_samples", 5))) - 1
    else:
        draws = int(trial_params.get("tta_n_aug", 4))
    sigma = float(trial_params.get("tta_sigma", 0.05))
    predictions = {}
    for part in parts:
        shifts = [None, *_noise(tensors, part, draws, sigma, seed)]  # the row as it is, then its noisy copies
        outputs = [_part_outputs(model, tensors, trial_params, part, shift=shift) for shift in shifts]
        if regression:
            heads = reg_inference._mean_heads(np.mean(outputs, axis=0))
            predictions[part] = reg_inference._to_raw_target_scale(dataset, heads)
        else:
            probs = [
                clf_noise._logits_to_probs(clf_inference._aggregate_logits(output, dataset), dataset)
                for output in outputs
            ]
            predictions[part] = clf_noise._probs_to_logits(np.mean(probs, axis=0), dataset)
    return predictions


class ForeachLion(torch.optim.Optimizer):
    """The package's Lion (``modules/optimizer/lion.py``) with each update as one ``torch._foreach_*`` call over all
    parameters instead of a Python loop of small kernels per parameter. The arithmetic per element is the same.
    """

    def __init__(self, params, lr: float = 1e-4, betas=(0.9, 0.99), weight_decay: float = 0.0):
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            for p in params:
                if "exp_avg" not in self.state[p]:
                    self.state[p]["exp_avg"] = torch.zeros_like(p)
            exp_avgs = [self.state[p]["exp_avg"] for p in params]
            updates = torch._foreach_mul(exp_avgs, beta1)
            torch._foreach_add_(updates, grads, alpha=1.0 - beta1)
            torch._foreach_sign_(updates)
            if group["weight_decay"] != 0.0:
                torch._foreach_add_(updates, params, alpha=group["weight_decay"])
            torch._foreach_add_(params, updates, alpha=-group["lr"])
            torch._foreach_mul_(exp_avgs, beta2)
            torch._foreach_add_(exp_avgs, grads, alpha=1.0 - beta2)
        return loss


def fused_adamw(model: torch.nn.Module, trial_params: dict) -> torch.optim.Optimizer:
    """The package's AdamW (optimizer index 0), with one fused kernel for the update on a GPU."""
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(
        model.parameters(), lr=float(trial_params["lr"]), weight_decay=float(trial_params["weight_decay"]), fused=fused
    )


def foreach_lion(model: torch.nn.Module, trial_params: dict) -> torch.optim.Optimizer:
    """The package's Lion (optimizer index 1, ``build_lion_v1``) as :class:`ForeachLion`."""
    return ForeachLion(
        model.parameters(), lr=float(trial_params["lr"]) / 3.0, weight_decay=float(trial_params["weight_decay"]) * 3.0
    )


#: The optimizers the engine builds in place of the package's, by optimizer index: the same updates in fewer kernels.
OPTIMIZERS = {0: fused_adamw, 1: foreach_lion}


@contextmanager
def shared_training_batches(k: int):
    """One batch of rows for all ``k`` heads in the package's train modules, as in the ``tabm`` package's default.

    The modules draw a batch per head (an index of shape ``(batch, k)``), so every head embeds its own rows. Inside
    the block they draw one index of shape ``(batch,)``: the model embeds each row once and broadcasts it to the
    heads, and the targets are broadcast to ``(batch, k)``, the shape the losses take. The negative-correlation
    module already trains on shared batches and is left as it is.
    """
    from bin.tabm.modules import train as train_modules
    from bin.tabm.modules.train.train import _batch_tensors as rows_of

    def iter_batches(train_size, ensemble_size, batch_size, device):
        return torch.randperm(train_size, device=device).split(batch_size)

    def batch_tensors(dataset_tensors, batch_idx):
        x_num, x_cat, y = rows_of(dataset_tensors, batch_idx)
        return x_num, x_cat, y.unsqueeze(1).expand(-1, k, *y.shape[1:])

    names = ("train", "cosine_lr", "cutmix", "ema", "mixup", "sam", "swa", "weight_decorrelation")
    modules = [getattr(train_modules, name) for name in names]
    saved = [(module, dict(module.__dict__)) for module in modules]
    try:
        for module in modules:
            if hasattr(module, "_iter_batches"):
                module._iter_batches = iter_batches
            if hasattr(module, "_batch_tensors"):
                module._batch_tensors = batch_tensors
        yield
    finally:
        for module, namespace in saved:
            for name in ("_iter_batches", "_batch_tensors"):
                if name in namespace:
                    setattr(module, name, namespace[name])


class TrainingGuard:
    """Keeps every configuration's fit inside TabArena's requirements without changing the package's train modules.

    - Time limit: the package's train modules run to their epoch budget, as in its standalone experiments. After each
      epoch's validation call, ``patience`` is set to 0 once the next epoch would end past the deadline.
    - Finite results: the guard keeps the weights of the epoch with the best validation score. A configuration whose
      loss or predictions leave the finite range ends training there (an early stop) instead of with the error the
      train modules raise; ``restore`` puts those weights back.
    """

    def __init__(self, model, inference_fn, deadline: float | None, epoch_parts):
        self.inference_fn = inference_fn
        self.deadline = deadline
        self.epoch_parts = epoch_parts
        self.start = time.monotonic()
        self.n_epochs = 0
        self.best_score = float("inf")
        self.best_state = copy.deepcopy(model.state_dict())

    def __call__(self, model, tensors, dataset, trial_params, device, parts):
        predictions = self.inference_fn(model, tensors, dataset, trial_params, device, parts)
        if tuple(parts) != self.epoch_parts:
            return predictions
        if all(np.isfinite(np.asarray(predictions[part])).all() for part in predictions):
            score = float(compute_metrics_for_parts(dataset, predictions, ("val",))["val"]["score"])
            if score < self.best_score:
                self.best_score = score
                self.best_state = copy.deepcopy(model.state_dict())
        self.n_epochs += 1
        now = time.monotonic()
        if self.deadline is not None and now + (now - self.start) / self.n_epochs >= self.deadline:
            trial_params["patience"] = 0
        return predictions

    def restore(self, model, err: Exception) -> None:
        """Load the best finite epoch's weights after a train module stopped on a non-finite loss or prediction.

        Known pattern: ``best_state`` starts as the initial weights, so a configuration that diverges before its
        first finite validation epoch ends with the untrained network and reports a successful fit whose
        predictions are no better than a constant. In the TabArena-Full submission this happened for all 8 bag
        children in about 0.5% of TabM-A results (mostly ``model_idx=1``). Tuning and ensembling select on the
        validation error, so such a configuration is not picked, but it is a failed fit and not a crash.
        """
        if not any(s in str(err) for s in ("non-finite", "NaN", "infinity", "valid checkpoint")):
            raise err
        model.load_state_dict(self.best_state)


def bounded_inverse(artifacts: dict, y_train: np.ndarray) -> dict:
    """Clip regression outputs to the training targets' range, widened by half its width on each side, before the
    package's inverse target transform (an exp or expm1 of an extreme output would overflow).
    """
    if "inverse_transform" not in artifacts:
        return artifacts
    lo, hi = float(np.min(y_train)), float(np.max(y_train))
    pad = 0.5 * max(hi - lo, 1.0)
    inverse = artifacts["inverse_transform"]
    return {**artifacts, "inverse_transform": lambda values: inverse(np.clip(values, lo - pad, hi + pad))}


def finite_fallback(y_train: np.ndarray, problem_type: str, n_classes: int) -> np.ndarray:
    """What a prediction that is not finite is replaced with: the training mean (regression) or the training class
    frequencies (classification).
    """
    if problem_type == "regression":
        return np.array(float(np.mean(y_train)))
    counts = np.bincount(np.asarray(y_train).astype(np.int64), minlength=n_classes)[:n_classes].astype(np.float64)
    return (counts + 1.0) / (counts.sum() + n_classes)


def replace_non_finite(predictions: np.ndarray, fallback: np.ndarray, problem_type: str) -> np.ndarray:
    """Replace each row with a non-finite value by ``fallback`` (see ``finite_fallback``)."""
    predictions = np.array(predictions, dtype=np.float64)
    if problem_type == "regression":
        return np.where(np.isfinite(predictions), predictions, fallback)
    bad = ~np.isfinite(predictions).reshape(len(predictions), -1).all(axis=1)
    predictions[bad] = fallback[1] if predictions.ndim == 1 else fallback
    return predictions


class AgenticTabMImplementation:
    """One fitted agentic TabM (a single bag child)."""

    #: Build the package's optimizers as :data:`OPTIMIZERS` (fused AdamW, foreach Lion): the same updates.
    fast_optimizers: bool = True
    #: The training cells (rows times columns) from which a fit on the GPU compiles the network for its train loop
    #: (:func:`compiled_forward`). Compiling took about 9 s, more than the whole fit on 23,000 rows of 57 columns
    #: (1.3M cells); an epoch took 1.6 times less on 192,000 x 42 (8M cells), 2.6 on 169,000 x 164 and 3 on
    #: 38,000 x 2,377.
    compile_min_cells: int = 5_000_000
    #: The cells (rows times input columns) of one batch of a prediction: the batch has at most
    #: ``eval_cells // columns`` rows, and at most the config's ``eval_batch_size``. A prediction took about 4 KB of
    #: GPU memory per cell of its batch (default config, piecewise-linear embeddings): the package's batch of 32,768
    #: rows held 22 GB on 164 columns and the whole card on 700 to 1,000 columns, where the package halved the
    #: batch after each out-of-memory error. At 262,144 cells a default fit peaked at 1 to 9 GB on 14 tables of up
    #: to 512,000 rows and 4,312 columns (maps_router_eta_1m: 7.5 GB where it held 101 GB), with the same errors, and
    #: fitted as fast or faster (home_credit_default_stability_1m, 709 columns: 1.5 times). A row's prediction does
    #: not depend on the batch.
    eval_cells: int = 1 << 18
    #: The most columns a compiled train loop takes: the compiler's time grows with the columns, 10 s on 2,377 and
    #: more than 20 minutes on 11,000 (a fit keeps 1,000 unless its config names more).
    compile_max_cols: int = 2_500

    def __init__(
        self,
        *,
        problem_type: str,
        n_classes: int,
        device: str,
        n_threads: int,
        verbosity: int,
        eval_metric,
        indices,
        **params,
    ):
        self.problem_type = problem_type
        self.task_type = "binclass" if problem_type == "binary" else problem_type
        self.n_classes = {"regression": 0, "binary": 2}.get(problem_type, n_classes)
        self.device_ = torch.device(device)
        self.n_threads = n_threads
        self.verbosity = verbosity
        if problem_type == "regression":
            self.score_name = "rmse"
        elif eval_metric.name == "accuracy":
            self.score_name = "accuracy"
        elif problem_type == "binary" and eval_metric.name == "roc_auc":
            self.score_name = "roc-auc"
        else:
            self.score_name = "cross-entropy"
        self.indices = dict(indices)
        self.share_training_batches = bool(params.pop("share_training_batches", False))
        self.seed = int(params.pop("random_state") or 0)
        self.trial_params_ = {**params, "seed": self.seed}
        self.model_ = None
        self.numerical_fallback_ = None

    def _split(self, X: pd.DataFrame) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Float32 numerical columns with NaN kept, and the categorical columns as codes over the training
        categories, with missing values on ``len(categories)`` (a category of its own, as in
        ``bin.tabm.core.convert_bin_to_cat``) and unseen ones on ``len(categories) + 1``, the unknown bucket.
        """
        x_num = X[self.num_cols_].to_numpy(dtype=np.float32) if self.num_cols_ else None
        x_cat = None
        if self.categories_:
            columns = []
            for col, cats in self.categories_.items():
                codes = cats.get_indexer(X[col])
                codes = np.where(X[col].isna().to_numpy(), len(cats), np.where(codes < 0, len(cats) + 1, codes))
                columns.append(codes.astype(np.int64))
            x_cat = np.column_stack(columns)
        return x_num, x_cat

    def _labels(self, y: pd.Series) -> np.ndarray:
        return np.asarray(y).reshape(-1).astype(np.float32 if self.problem_type == "regression" else np.int64)

    def _dataset(self, x_num_test, x_cat_test, y_test) -> tuple[Dataset, object]:
        """The dataset and its device tensors, with the fit's training and validation parts and the given test part."""
        x_num = None if self.x_num_fit_ is None else {**self.x_num_fit_, "test": x_num_test}
        x_cat = None if self.x_cat_fit_ is None else {**self.x_cat_fit_, "test": x_cat_test}
        y = {**self.y_fit_, "test": y_test}
        config = {"seed": self.seed, "y_train": y["train"], "n_classes": self.n_classes, "task_type": self.task_type}
        x_num, num_artifacts = self._stage("numerical_preprocess_idx")(x_num, config)
        x_cat, cat_artifacts = self._stage("categorical_preprocess_idx")(x_cat, config)
        y_prepared, target_artifacts = self._stage("target_preprocess_idx")(y, config)
        if self.task_type == "regression":
            target_artifacts = bounded_inverse(target_artifacts, y_prepared["train"])
        dataset = Dataset(
            x_num=x_num,
            x_cat=x_cat,
            y=y_prepared,
            y_raw=y,
            task_type=self.task_type,
            score_name=self.score_name,
            n_classes=self.n_classes,
            preprocess_artifacts={"numerical": num_artifacts, "categorical": cat_artifacts, "target": target_artifacts},
        )
        return dataset, to_torch(dataset, self.device_)

    def _stage(self, key: str):
        if key == "numerical_preprocess_idx" and self.indices[key] in NUMERICAL:
            return NUMERICAL[self.indices[key]]
        return resolve(key, self.indices[key], self.task_type)

    def _inference(self):
        """The inference function of the config: the package's, or its inductive form."""
        form = INDUCTIVE.get((self.task_type == "regression", self.indices["inference_idx"]))
        if form == "variance_weighted":
            return variance_weighted(self.scale_rows_)
        return noise_averaged if form == "noise_averaged" else self._stage("inference_idx")

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, time_limit: float | None):
        cat_cols = [col for col in X.columns if isinstance(X[col].dtype, pd.CategoricalDtype)]
        self.num_cols_ = [col for col in X.columns if col not in cat_cols]
        # A sliced Categorical can keep levels seen only outside this fold; drop them so they map to unknown.
        self.categories_ = {col: X[col].cat.remove_unused_categories().cat.categories for col in cat_cols}
        x_num, x_cat = self._split(X)
        x_num_val, x_cat_val = self._split(X_val)
        self.x_num_fit_ = None if x_num is None else {"train": x_num, "val": x_num_val}
        self.x_cat_fit_ = None if x_cat is None else {"train": x_cat, "val": x_cat_val}
        self.y_fit_ = {"train": self._labels(y), "val": self._labels(y_val)}
        n_scale = min(len(X), SCALE_ROWS)
        self.scale_rows_ = np.sort(np.random.default_rng(self.seed).choice(len(X), size=n_scale, replace=False))

        # The train modules score a test part once after training; the validation rows stand in for it.
        epoch_log = contextlib.nullcontext() if self.verbosity >= 3 else contextlib.redirect_stdout(io.StringIO())
        with torch_state(self.device_, self.n_threads), epoch_log:
            deadline = None if time_limit is None else time.monotonic() + max(0.0, time_limit)
            dataset, tensors = self._dataset(x_num_val, x_cat_val, self.y_fit_["val"])
            if self._lost_all_inputs(dataset):
                self.numerical_fallback_ = self.indices["numerical_preprocess_idx"]
                self.indices["numerical_preprocess_idx"] = REFERENCE_NUMERICAL
                dataset, tensors = self._dataset(x_num_val, x_cat_val, self.y_fit_["val"])
            self.trial_params_["eval_batch_size"] = self._eval_rows(dataset)
            seed_everything(self.seed)
            self.model_ = tabm_pipeline._build_model(dataset, tensors, self.trial_params_, self.indices, self.device_)
            loss_fn = self._stage("loss_idx")
            optimizer_builder = self._stage("optimizer_idx")
            if self.fast_optimizers:
                optimizer_builder = OPTIMIZERS.get(self.indices["optimizer_idx"], optimizer_builder)
            train_fn = self._stage("train_idx")
            guard = TrainingGuard(self.model_, self._inference(), deadline, ("val",))
            patience = self.trial_params_["patience"]
            k = int(getattr(self.model_, "k", 1))
            shared = shared_training_batches(k) if self.share_training_batches and k > 1 else contextlib.nullcontext()
            compiled = compiled_forward(self.model_, self._compiles(n_rows=X.shape[0], n_cols=X.shape[1]))
            try:
                with shared, compiled:
                    train_fn(
                        self.model_,
                        tensors,
                        dataset,
                        self.trial_params_,
                        guard,
                        loss_fn,
                        optimizer_builder,
                        self.device_,
                        self.seed,
                    )
            except (RuntimeError, ValueError) as err:
                guard.restore(self.model_, err)
            finally:
                # the bf16 closure (see ``bf16_forward``) and its compiled form
                self.model_.__dict__.pop("forward", None)
            self.trial_params_["patience"] = patience
            # A model that predicts non-finite values on the validation rows goes back to the guard's best epoch.
            # The rows are the validation part of the fit's own dataset, so its preprocessing is not fitted again.
            self.fallback_ = finite_fallback(self.y_fit_["train"], self.problem_type, self.n_classes)
            val_predictions = self._predict_part(dataset, tensors, "val")
            if not np.isfinite(val_predictions).all():
                self.model_.load_state_dict(guard.best_state)
                val_predictions = self._predict_part(dataset, tensors, "val")
            self.val_predictions_ = val_predictions

    def _eval_rows(self, dataset: Dataset) -> int:
        """The rows of one prediction batch: :attr:`eval_cells` over the input columns, within 256 and the config's
        ``eval_batch_size``.
        """
        columns = max(1, dataset.n_num_features + len(dataset.cat_cardinalities))
        return int(min(int(self.trial_params_["eval_batch_size"]), max(256, self.eval_cells // columns)))

    def _lost_all_inputs(self, dataset: Dataset) -> bool:
        """Whether the config's numerical preprocessing, not the reference one, left the network no input feature
        from numerical columns that the fit has.
        """
        return (
            self.x_num_fit_ is not None
            and self.indices["numerical_preprocess_idx"] != REFERENCE_NUMERICAL
            and dataset.n_num_features == 0
            and not dataset.cat_cardinalities
        )

    def _compiles(self, n_rows: int, n_cols: int) -> bool:
        """Whether the train loop runs compiled: on the GPU, from :attr:`compile_min_cells` training cells and on
        at most :attr:`compile_max_cols` columns.
        """
        return (
            self.device_.type == "cuda"
            and n_rows * n_cols >= self.compile_min_cells
            and n_cols <= self.compile_max_cols
        )

    def _predict_part(self, dataset: Dataset, tensors, part: str) -> np.ndarray:
        """The model's predictions on one part of a dataset: the target scale for regression, logits otherwise."""
        seed_everything(self.seed)
        self.model_.eval()
        with bf16_forward(self.model_, self.device_), torch.no_grad():
            predictions = self._inference()(self.model_, tensors, dataset, self.trial_params_, self.device_, (part,))
        return np.asarray(predictions[part])

    def _predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Predictions on the target scale for regression, logits for classification.

        The first prediction of the fit's own validation rows, the out-of-fold prediction of a bag, returns the
        predictions the fit made on them: a prediction of other rows builds the dataset again, which fits the
        preprocessing on the training rows again (a quarter of the time of a fit on 1,700 columns). Each row's
        prediction depends on the row alone, so the two are the same.
        """
        x_num, x_cat = self._split(X)
        cached, self.val_predictions_ = getattr(self, "val_predictions_", None), None
        if cached is not None and self._is_val(x_num, x_cat):
            return cached
        # Placeholder targets: no prediction path reads the test labels.
        y_test = np.zeros(len(X), dtype=self.y_fit_["train"].dtype)
        with torch_state(self.device_, self.n_threads):
            dataset, tensors = self._dataset(x_num, x_cat, y_test)
            return self._predict_part(dataset, tensors, "test")

    def _is_val(self, x_num, x_cat) -> bool:
        """Whether the arrays are those of the fit's validation rows."""
        for fit, new in ((self.x_num_fit_, x_num), (self.x_cat_fit_, x_cat)):
            if (fit is None) != (new is None):
                return False
            if fit is not None and not np.array_equal(fit["val"], new, equal_nan=new.dtype.kind == "f"):
                return False
        return True

    def __getstate__(self) -> dict:
        # The cached validation predictions grow with the rows and are not part of the fitted model.
        return {**self.__dict__, "val_predictions_": None}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return replace_non_finite(self._predict_raw(X).reshape(-1), self.fallback_, self.problem_type)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = replace_non_finite(
            logits_to_probs(self._predict_raw(X), self.task_type), self.fallback_, self.problem_type
        )
        if self.problem_type == "binary":
            return np.column_stack([1.0 - proba, proba])
        return proba
