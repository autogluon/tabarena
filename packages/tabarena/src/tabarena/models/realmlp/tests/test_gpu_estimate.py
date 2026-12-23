"""The GPU estimate of RealMLP stays at least 10% above the peaks measured on an RTX PRO 6000.

Each row is one bag (8 folds, 2 epochs, folds one after the other) of the default config (0) or a config of the
search space (its number from 1): the table, the train rows of the bag, its numerical and categorical columns
after AutoGluon's feature generation, the width of its categorical inputs, and the peak GPU memory of the fit
process in GB (NVML, CUDA context included). The tuned configs are five of the seven among the first 20 with four
hidden layers of 512 (every config ensembles 8 networks), with second PLR layers of 64, 16 and 4.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pytabkit")

#: table, config, rows, numerical, categorical, categorical width, peak (GB)
PEAKS = [
    ("credit_g", 0, 533, 6, 14, 57, 0.77),
    ("blood_transfusion", 0, 399, 3, 0, 0, 0.77),
    ("jm1", 0, 4660, 21, 0, 0, 0.79),
    ("superconductivity", 0, 11396, 81, 0, 0, 0.82),
    ("mobile_churn", 0, 28911, 57, 0, 0, 1.36),
    ("rain_in_australia", 0, 211152, 160, 4, 32, 2.73),
    ("maps_router_eta_1m", 0, 160000, 986, 0, 0, 5.19),
    ("aeolus_rebuilt_1m", 0, 512000, 36, 6, 43, 3.21),
    ("home_credit_default_stability_1m", 0, 120000, 593, 94, 571, 3.57),
    ("bioresponse", 0, 2000, 1774, 0, 0, 1.03),
    ("genomic_prediction_soy_yield", 0, 2771, 4312, 0, 0, 1.65),
    ("open_soil_spectral_library", 0, 40164, 1700, 0, 0, 2.5),
    ("numerai_v5_2_1m", 0, 120000, 2377, 0, 0, 5.82),
    ("kdd_cup_09_appetency", 0, 26667, 10956, 128, 695, 5.67),
    ("superconductivity", 1, 11396, 81, 0, 0, 3.34),
    ("superconductivity", 4, 11396, 81, 0, 0, 3.08),
    ("superconductivity", 11, 11396, 81, 0, 0, 1.52),
    ("superconductivity", 12, 11396, 81, 0, 0, 1.32),
    ("superconductivity", 18, 11396, 81, 0, 0, 1.47),
    ("rain_in_australia", 1, 211152, 160, 4, 32, 22.04),
    ("rain_in_australia", 4, 211152, 160, 4, 32, 21.54),
    ("rain_in_australia", 11, 211152, 160, 4, 32, 6.36),
    ("rain_in_australia", 12, 211152, 160, 4, 32, 4.35),
    ("rain_in_australia", 18, 211152, 160, 4, 32, 5.8),
    ("maps_router_eta_1m", 1, 160000, 986, 0, 0, 37.62),
    ("maps_router_eta_1m", 4, 160000, 986, 0, 0, 33.47),
    ("maps_router_eta_1m", 11, 160000, 986, 0, 0, 12.07),
    ("maps_router_eta_1m", 12, 160000, 986, 0, 0, 7.12),
    ("maps_router_eta_1m", 18, 160000, 986, 0, 0, 12.07),
    ("aeolus_rebuilt_1m", 1, 512000, 36, 6, 43, 6.46),
    ("aeolus_rebuilt_1m", 4, 512000, 36, 6, 43, 5.78),
    ("aeolus_rebuilt_1m", 11, 512000, 36, 6, 43, 3.67),
    ("aeolus_rebuilt_1m", 12, 512000, 36, 6, 43, 3.74),
    ("aeolus_rebuilt_1m", 18, 512000, 36, 6, 43, 3.67),
    ("home_credit_default_stability_1m", 1, 120000, 593, 94, 571, 27.3),
    ("home_credit_default_stability_1m", 4, 120000, 593, 94, 571, 25.92),
    ("home_credit_default_stability_1m", 11, 120000, 593, 94, 571, 8.34),
    ("home_credit_default_stability_1m", 12, 120000, 593, 94, 571, 5.22),
    ("home_credit_default_stability_1m", 18, 120000, 593, 94, 571, 8.28),
    ("open_soil_spectral_library", 1, 40164, 1700, 0, 0, 32.52),
    ("open_soil_spectral_library", 4, 40164, 1700, 0, 0, 37.41),
    ("open_soil_spectral_library", 11, 40164, 1700, 0, 0, 13.21),
    ("open_soil_spectral_library", 12, 40164, 1700, 0, 0, 5.91),
    ("open_soil_spectral_library", 18, 40164, 1700, 0, 0, 12.99),
    ("numerai_v5_2_1m", 1, 120000, 2377, 0, 0, 71.32),
    ("numerai_v5_2_1m", 4, 120000, 2377, 0, 0, 57.53),
    ("numerai_v5_2_1m", 11, 120000, 2377, 0, 0, 18.84),
    ("numerai_v5_2_1m", 12, 120000, 2377, 0, 0, 12.19),
    ("numerai_v5_2_1m", 18, 120000, 2377, 0, 0, 25.78),
    ("kdd_cup_09_appetency", 1, 26667, 10956, 128, 695, 27.77),
    ("kdd_cup_09_appetency", 4, 26667, 10956, 128, 695, 21.08),
    ("kdd_cup_09_appetency", 11, 26667, 10956, 128, 695, 27.24),
    ("kdd_cup_09_appetency", 12, 26667, 10956, 128, 695, 12.47),
    ("kdd_cup_09_appetency", 18, 26667, 10956, 128, 695, 28.16),
]


@pytest.mark.parametrize(("table", "config", "rows", "numerical", "categorical", "width", "peak"), PEAKS)
def test_the_estimate_stays_above_the_measured_peak(table, config, rows, numerical, categorical, width, peak):
    from tabarena.models.realmlp.hpo import generate_configs_realmlp
    from tabarena.models.realmlp.model import RealMLPModel

    hyperparameters = {} if config == 0 else generate_configs_realmlp(200)[config - 1]
    estimate = RealMLPModel.gpu_estimate(
        rows=rows,
        numerical=numerical,
        categorical=categorical,
        categorical_width=width,
        hyperparameters=hyperparameters,
    )
    assert estimate >= 1.1 * peak * 1e9, f"{table} config {config}: {estimate / 1e9:.1f} GB for a peak of {peak} GB"


def test_the_estimate_reads_the_shape_of_the_frame():
    import numpy as np
    import pandas as pd

    from tabarena.models.realmlp.model import RealMLPModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1000, 5)), columns=list("abcde"))
    X["f"] = pd.Categorical(rng.choice(list("xyz"), size=1000))
    X["g"] = pd.Categorical(rng.integers(0, 40, size=1000))
    hyperparameters = {"n_ens": 8, "plr_hidden_2": 64}
    expected = RealMLPModel.gpu_estimate(
        rows=1000, numerical=5, categorical=2, categorical_width=3 + 8, hyperparameters=hyperparameters
    )
    assert RealMLPModel._estimate_gpu_memory_usage_static(X=X, hyperparameters=hyperparameters) == expected
