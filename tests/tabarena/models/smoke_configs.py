from __future__ import annotations

from dataclasses import dataclass, field, replace

import pytest

from tabarena.models import ModelInfo, get_model_registry


@dataclass(frozen=True)
class ModelSmokeTest:
    """Per-model overrides for the generic model smoke test (``test_all_models.py``).

    The default reproduces the behaviour of the old per-model ``test_<model>.py``
    files: an empty hyperparameters dict (the model's own defaults) and all
    problem types. Only models that need *fast* toy hyperparameters or a
    restricted set of problem types appear in ``SMOKE_OVERRIDES`` below.

    Attributes:
        hyperparameters: passed to ``FitHelper.verify_model(model_hyperparameters=...)``.
        problem_types: restricts the tested problem types; ``None`` tests all
            of binary + multiclass + regression (AutoGluon's default).
        use_larger_toy_datasets: whether to use AutoGluon's larger toy fixtures.
        verify_single_prediction_equivalent_to_multi: whether predicting one row must match
            that row's value from a batched predict (AutoGluon's default is True, at
            ``atol=1e-5``). Set False only for a model shown to satisfy it on CPU and to
            miss it on GPU, and say so in a comment.
        allowed_lazy_imports: top-level packages the timed fit or predict may import cold
            (``test_warmup_coverage.py``). Empty for every model by default; an entry needs a
            comment saying why the import cannot move to the warm-up (``warmup_modules`` covers
            the ordinary case). Only whole packages can be listed: the audit diffs top-level
            packages, so submodules of already-imported packages never count.
    """

    hyperparameters: dict = field(default_factory=dict)
    problem_types: tuple[str, ...] | None = None
    use_larger_toy_datasets: bool = False
    verify_single_prediction_equivalent_to_multi: bool = True
    allowed_lazy_imports: tuple[str, ...] = ()


# Keyed by the registry method name (``MethodMetadata.method`` -- the same key
# used by ``get_model_registry()``). These exist only to keep the smoke test
# fast (tiny epochs / single estimator), not to exercise real configs. cpu/gpu
# variants of the same model share params; the gpu variant only runs when a
# CUDA device is available (see ``test_all_models.py``).
#
# Adding a model: only add an entry here if its smoke fit needs non-default
# (faster) hyperparameters or a restricted problem-type set. Otherwise the
# default (empty params, all problem types) is used automatically.
SMOKE_OVERRIDES: dict[str, ModelSmokeTest] = {
    "Causilo": ModelSmokeTest({"n_estimators": 1, "device": "cpu"}),
    "Causilo-1.5": ModelSmokeTest({"n_estimators": 1, "device": "cpu"}),
    "PerpetualBooster": ModelSmokeTest({"iteration_limit": 10, "budget": 0.1}),
    "ChimeraBoost": ModelSmokeTest({"n_estimators": 100}),
    "CTBoost": ModelSmokeTest({"iterations": 10, "early_stopping_rounds": 3}),
    "ModernNCA": ModelSmokeTest({"n_epochs": 10}),
    "ModernNCA_GPU": ModelSmokeTest({"n_epochs": 10}),
    "RealMLP": ModelSmokeTest({"n_epochs": 10}),
    "RealMLP_GPU": ModelSmokeTest({"n_epochs": 10}),
    "TabM": ModelSmokeTest({"n_epochs": 10, "tabm_k": 2, "n_bins": 8, "num_emb_type": "none"}),
    "TabPFN-v2.6": ModelSmokeTest({"n_estimators": 1}),
    "RealTabPFN-v2.5": ModelSmokeTest({"n_estimators": 1}),
    "TabPFN-3": ModelSmokeTest({"n_estimators": 1, "device": "cpu"}),
    # tabpfn 9.0.0 runs `inference_precision="auto"` under bf16 autocast, on CPUs with AVX512-BF16/AMX
    # as well as on CUDA, so a row predicted alone vs. inside a batch drifts ~1e-3 for both 3.5
    # checkpoints (the tolerance is 1e-5). The drift is numerical, not batch-dependent preprocessing:
    # `inference_precision=torch.float32` brings it to ~1e-7 and float64 to 0 on the same fit.
    "TabPFN-3.5": ModelSmokeTest(
        {"n_estimators": 1, "device": "cpu"}, verify_single_prediction_equivalent_to_multi=False
    ),
    "TabPFN-3.5-Fast": ModelSmokeTest(
        {"n_estimators": 1, "device": "cpu"}, verify_single_prediction_equivalent_to_multi=False
    ),
    "TabPFN-Wide": ModelSmokeTest({"device": "cpu"}),
    "TabICL_GPU": ModelSmokeTest({"n_estimators": 1}),
    "TabICLv2": ModelSmokeTest({"n_estimators": 1}),
    # Single-row vs batched predictions agree exactly on CPU but drift ~2.4e-4 on GPU (the
    # tolerance is 1e-5), so the mismatch is float non-determinism in the CUDA kernels rather
    # than batch-dependent preprocessing. Verified by running `FitHelper.verify_model` with
    # CUDA_VISIBLE_DEVICES="" — it passes with the check on.
    "TabSwift": ModelSmokeTest({"n_estimators": 1}, verify_single_prediction_equivalent_to_multi=False),
    # Since LimiX a917fa0 a row gets the same prediction alone and inside a batch on the CPU, which the model's own
    # tests check with the transduction audit (models/limix_2/tests). The check stays off here because this test
    # also runs on CUDA, where bfloat16 autocast lets a row's prediction drift between batch sizes by up to ~8e-4 on
    # an RTX PRO 6000 (the tolerance is 1e-5); with `mix_precision=False` the same audit stays below 1e-5 on CUDA.
    # 17 members reach the first `power` member of the classification config and the members of the regression
    # config that project with SVD before the fingerprint hash.
    "LimiX-2-1016": ModelSmokeTest({"n_estimators": 17}, verify_single_prediction_equivalent_to_multi=False),
    # Kumo Tabular predicts under float16 autocast on CUDA, so a row predicted alone vs. inside a batch
    # drifts up to ~4e-4 on toy classification data (the tolerance is 1e-5). The drift is numerical: with
    # the autocast off it is ~1e-6, and `FitHelper.verify_model` passes with the check on under
    # CUDA_VISIBLE_DEVICES="" for all three sizes.
    "Kumo-Tabular": ModelSmokeTest({"num_estimators": 1}, verify_single_prediction_equivalent_to_multi=False),
    "Kumo-Tabular-Medium": ModelSmokeTest({"num_estimators": 1}, verify_single_prediction_equivalent_to_multi=False),
    "Kumo-Tabular-Small": ModelSmokeTest({"num_estimators": 1}, verify_single_prediction_equivalent_to_multi=False),
    # CUDA FP16 on the toy classification fits can change probabilities by about 1e-4 between batch sizes.
    # Exercise the strict 1e-5 single-row equivalence check in FP32. Benchmark runs use the wrapper defaults.
    "Lattice": ModelSmokeTest({"use_amp": False}),
    "Lattice-tiny": ModelSmokeTest({"use_amp": False}),
    # At fixed batch size the content, twin and order probes agree exactly.
    # Changing batch size on A100 under BF16 shifts probabilities by up to
    # 6.84e-4 (Small) and 6.80e-3 (Tiny). The CPU tests keep the strict check.
    "Lattice-1.1": ModelSmokeTest(verify_single_prediction_equivalent_to_multi=False),
    "Lattice-1.1-tiny": ModelSmokeTest(verify_single_prediction_equivalent_to_multi=False),
    # FirePFN predicts under bf16 autocast, where a row predicted alone or in a batch of another size drifts up to
    # ~7.5e-3 on the toy data (audit_transduction on an H100: alone/batch/size fail, content/twin/order exact).
    # In fp32 every probe stays below 5e-7, so the smoke fit runs fp32 with the strict check on; the benchmark
    # keeps the authors' bf16 default.
    "FirePFN": ModelSmokeTest({"n_estimators": 1, "precision": "fp32"}),
    # Inpriora predicts under float16 autocast on CUDA, so a row predicted alone vs. inside a batch
    # drifts ~1e-4 (the tolerance is 1e-5). The drift is numerical: with `amp=False` it is ~6e-8,
    # and `FitHelper.verify_model` passes with the check on under CUDA_VISIBLE_DEVICES="".
    "Inpriora": ModelSmokeTest({"n_estimators": 1}, verify_single_prediction_equivalent_to_multi=False),
    # Seldon predicts under float16 autocast on CUDA, so a row predicted alone vs. inside a batch drifts
    # ~2e-4 (1.9e-4 for Seldon, 2.7e-4 for Seldon-Mini; the tolerance is 1e-5), as Kumo Tabular does. The
    # drift is numerical: with the autocast off it is ~4e-7, and `FitHelper.verify_model` passes with the
    # check on under CUDA_VISIBLE_DEVICES="" for both models.
    "Seldon": ModelSmokeTest(verify_single_prediction_equivalent_to_multi=False),
    "Seldon-Mini": ModelSmokeTest(verify_single_prediction_equivalent_to_multi=False),
    "TabSTAR-v1.1": ModelSmokeTest({"max_epochs": 1}),
    "TabFM": ModelSmokeTest({"n_estimators": 1}),
    # EpICL-Kumo is regression only; the small checkpoint with one estimator keeps the fit fast.
    "EpICL-Kumo": ModelSmokeTest({"size": "small", "n_estimators": 1}, problem_types=("regression",)),
    "Nori": ModelSmokeTest(problem_types=("regression",)),
    "Nori-30M": ModelSmokeTest(problem_types=("regression",)),
    # iLTM runs CUDA float32 matmuls in TF32 (`allow_tf32=True`, the authors' recipe), so a row predicted alone
    # vs. inside a batch drifts ~2e-4 on an RTX PRO 6000 (1.8e-4 binary, 3.1e-4 multiclass; the tolerance is
    # 1e-5). The drift is numerical: with `allow_tf32=False` the transduction audit stays below 5e-7 on the same
    # GPU, and on the CPU every probe stays below 3e-7.
    "iLTM": ModelSmokeTest(
        {"finetuning_max_steps": 1, "n_ensemble": 1, "tree_n_estimators": 1},
        verify_single_prediction_equivalent_to_multi=False,
    ),
    "OrionMSP": ModelSmokeTest({"n_estimators": 1}),
    # These CUDA-only models use FP16. Batch-size changes exceed FitHelper's 1e-5
    # tolerance. The same probes pass in FP32. The model tests check both paths.
    "EXAONE-Tabular-1.5": ModelSmokeTest(verify_single_prediction_equivalent_to_multi=False),
    "EXAONE-Tabular": ModelSmokeTest({"ensemble_count": 1}),
    # Default n_estimators=8 forward passes through the foundation model per fold (the wrapper
    # turns candidate enhancement off); drop to 1 for a fast smoke fit.
    "Xiaomi-TabLDM": ModelSmokeTest({"n_estimators": 1}),
    "Mitra-v2": ModelSmokeTest({"fine_tune_steps": 2}),
    "aplr": ModelSmokeTest({"cv_folds": 2}, use_larger_toy_datasets=True),
    # Classification only. The BoostICL head runs CUDA float32 matmuls in TF32 (part of its timed recipe), so a row
    # predicted alone vs. inside a batch drifts up to 1.9e-4 on an RTX 6000 Ada (the tolerance is 1e-5). The drift is
    # numerical: with `allow_tf32=False` it stays below 2e-7 on the same GPU, as on the CPU and without the head.
    "BoostICL": ModelSmokeTest(
        problem_types=("binary", "multiclass"), verify_single_prediction_equivalent_to_multi=False
    ),
}


def smoke_for(method: str) -> ModelSmokeTest:
    """The smoke-test config for a registry ``method``: the override, else the model's ``cheap_hyperparameters``.

    A wrapper declares its cheapness knobs once, on the class (``cheap_hyperparameters``, also used
    by the warm-up dummy fit); an override here adds to or replaces them.
    """
    override = SMOKE_OVERRIDES.get(method)
    info = get_model_registry().get(method)
    cheap = dict(getattr(info.model_cls, "cheap_hyperparameters", None) or {}) if info is not None else {}
    if override is None:
        return ModelSmokeTest(hyperparameters=cheap)
    return replace(override, hyperparameters={**cheap, **override.hyperparameters})


def registry_or_fail() -> dict[str, ModelInfo]:
    """Return the model registry, failing collection instead of parametrizing over nothing.

    ``get_model_registry()`` already raises when ``autogluon.tabular`` is shadowed or every
    package was skipped; this covers any other way of ending up empty so a registry-driven test
    module can never pass with zero cases.
    """
    registry = get_model_registry()
    if not registry:
        pytest.fail(
            "get_model_registry() returned no models, so this module would collect zero cases and "
            "pass vacuously. See the RuntimeError or the 'Skipping tabarena.models.<key>' warnings "
            "from get_model_registry().",
            pytrace=False,
        )
    return registry
