"""Method metadata for the Beyond-IID benchmark (``beyond_iid_benchmark_2026``).

The Beyond runs reuse tabarena's model wrappers and search spaces; only the
result-artifact metadata differs (artifact name, ``TA-*`` method names and
``ag_key`` re-keying for the re-run models, per-run ``config_default`` and
``can_hpo``). The *intrinsic* model facts (display name, paper URL, compute
class, whether it bags) are not re-typed here: each entry is built from the
model's shared :class:`~tabarena.models._method_metadata.ModelDescriptor`,
declared once in that model's ``models/<key>/info.py`` and reused for both the
tabarena run and this Beyond re-run.

``beyond_method_metadata_collection`` is the aggregate consumed by
:class:`~tabarena.contexts.beyondarena.context.BeyondArenaContext`.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from tabarena.legacy.benchmark.validation_protocol import BEYONDARENA_VALIDATION_PROTOCOL
from tabarena.models._method_metadata_collection import MethodMetadataCollection
from tabarena.models.catboost.info import catboost_descriptor
from tabarena.models.causilo.info import causilo15_descriptor, causilo_descriptor
from tabarena.models.epicl.info import epicl_descriptor
from tabarena.models.exaone_tabular.info import exaone_tabular_descriptor, exaone_tabular_v15_descriptor
from tabarena.models.extra_trees.info import extra_trees_descriptor
from tabarena.models.firepfn.info import firepfn_descriptor
from tabarena.models.iltm.info import iltm_descriptor
from tabarena.models.kumo_tabular.info import (
    kumo_tabular_descriptor,
    kumo_tabular_medium_descriptor,
    kumo_tabular_small_descriptor,
)
from tabarena.models.lgbm_prep_fte.info import lgbm_prep_fte25_method_metadata
from tabarena.models.lightgbm.info import lightgbm_descriptor
from tabarena.models.lightpfn_2.info import lightpfn_2_descriptor
from tabarena.models.limix_2.info import limix_2_1016_descriptor, limix_2_descriptor
from tabarena.models.lr.info import lr_descriptor
from tabarena.models.random_forest.info import random_forest_descriptor
from tabarena.models.realmlp.info import realmlp_descriptor
from tabarena.models.seldon.info import seldon_descriptor, seldon_mini_descriptor
from tabarena.models.tababax.info import tababax_descriptor
from tabarena.models.tabdpt.info import tabdpt_descriptor, tabdpt_v13_descriptor
from tabarena.models.tabfm.info import tabfm_descriptor
from tabarena.models.tabicl.info import tabiclv2_descriptor
from tabarena.models.tabm.info import tabm_descriptor
from tabarena.models.tabpack.info import tabpack_descriptor
from tabarena.models.tabpfn_3.info import tabpfn_3_descriptor
from tabarena.models.tabpfn_3_5.info import tabpfn_3_5_descriptor, tabpfn_3_5_fast_descriptor
from tabarena.models.tabpfnv2_5.info import realtabpfnv25_descriptor, tabpfnv26_descriptor
from tabarena.models.tabpoint.info import tabpoint_descriptor
from tabarena.models.tabswift.info import tabswift_descriptor
from tabarena.models.xgboost.info import xgboost_descriptor
from tabarena.systems.tabpfn_plus.info import tabpfn_4_plus_beyondarena_metadata

# Systems (whole pipelines rather than single models) have their own per-system `info.py`, whose metadata carries the
# system's own `validation_protocol="system"` instead of the arena protocol of `_common_kwargs` below.
from tabarena.systems.tabpfn_thinking.info import tabpfn_3_5_thinking_max_metadata, tabpfn_4_thinking_max_metadata

if TYPE_CHECKING:
    from tabarena.models._method_metadata import MethodMetadata

_common_kwargs = dict(
    method_type="config",
    suite="beyond_iid_benchmark_2026",
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
    # The hosted BeyondArena results ran the arena's official protocol: 8x1 with the 5x5 tiny regime,
    # task-specific inner splits and class-adaptive folds.
    validation_protocol=BEYONDARENA_VALIDATION_PROTOCOL.key(),
)

# Bagged (HPO-able) and foundation-model presets. ``compute`` / ``is_bag`` are *not* set here:
# they are intrinsic to the model and come from each entry's ModelDescriptor.
_common_bag_kwargs = dict(
    **_common_kwargs,
)

_common_fm_kwargs = dict(
    can_hpo=False,
    **_common_kwargs,
)

# -- Classic (CPU, bagged, HPO-able) methods ----------------------------------------
beyond_linear_metadata = lr_descriptor.method_metadata(
    method="LinearModel",
    ag_key="LR",
    config_default="LinearModel_c1_BAG_L1",
    **_common_bag_kwargs,
)
# Rerun of the 2026-09-24 run (`beyondarena_linear_24092026` in BENCHMARK_LOG.md): L1 honored for classification
# (AutoGluon #5933, issue #598), per-worker BLAS threads (#614), the default config plus 200 random configs on the
# core and core2k splits (the hosted suite above ran 26 configs on every split).
beyond_linear_2026_09_metadata = lr_descriptor.method_metadata(
    method="LinearModel",
    ag_key="LR",
    config_default="LinearModel_c1_BAG_L1",
    **{**_common_bag_kwargs, "suite": "beyondarena-2026-09-24", "date": "2026-09-24", "verified": True},
)
beyond_random_forest_metadata = random_forest_descriptor.method_metadata(
    method="RandomForest",
    ag_key="RF",
    config_default="RandomForest_c1_BAG_L1",
    **_common_bag_kwargs,
)
beyond_extra_trees_metadata = extra_trees_descriptor.method_metadata(
    method="ExtraTrees",
    ag_key="XT",
    config_default="ExtraTrees_c1_BAG_L1",
    **_common_bag_kwargs,
)
beyond_catboost_metadata = catboost_descriptor.method_metadata(
    method="CatBoost",
    ag_key="CAT",
    config_default="CatBoost_c1_BAG_L1",
    **_common_bag_kwargs,
)
beyond_lightgbm_metadata = lightgbm_descriptor.method_metadata(
    method="LightGBM",
    ag_key="GBM",
    config_default="LightGBM_c1_BAG_L1",
    **_common_bag_kwargs,
)
beyond_xgboost_metadata = xgboost_descriptor.method_metadata(
    method="XGBoost",
    ag_key="XGB",
    config_default="XGBoost_c1_BAG_L1",
    **_common_bag_kwargs,
)

# -- GPU neural / deep methods (bagged, HPO-able) ------------------------------------
beyond_realmlp_metadata = realmlp_descriptor.method_metadata(
    method="TA-RealMLP",
    ag_key="TA-REALMLP",
    config_default="TA-RealMLP_c1_BAG_L1",
    **_common_bag_kwargs,
)
beyond_tabm_metadata = tabm_descriptor.method_metadata(
    method="TA-TabM",
    ag_key="TA-TABM",
    config_default="TA-TabM_c1_BAG_L1",
    **_common_bag_kwargs,
)

# TabM fix rerun of 2026-10-28 (`beyondarena_tabmfix_28102026` in BENCHMARK_LOG.md): every split of the 14 datasets
# whose hosted TA-TabM results showed a failure, with the constant-column fix (38b66ba9) and the input clipping
# (6dd0319f), default + the hosted suite's 25 random configs. It runs the re-implemented TabM (#438); the hosted suite
# above ran the earlier vendored one.
beyond_tabm_2026_10_rerun_metadata = tabm_descriptor.method_metadata(
    method="TA-TabM",
    ag_key="TA-TABM",
    config_default="TA-TabM_c1_BAG_L1",
    **{**_common_bag_kwargs, "suite": "beyondarena-2026-10-28-tabmfix", "date": "2026-10-28"},
)
# The hosted suite with those 14 datasets replaced by the rerun: its processed tier merged, every results table
# regenerated from it (identical to the hosted ones on the other 128 datasets). No raw tier: the hosted suite's raw
# results were never uploaded; the rerun's are in the suite above.
beyond_tabm_2026_10_metadata = tabm_descriptor.method_metadata(
    method="TA-TabM",
    ag_key="TA-TABM",
    config_default="TA-TabM_c1_BAG_L1",
    **{**_common_bag_kwargs, "suite": "beyondarena-2026-10-28", "date": "2026-10-28", "has_raw": False},
)

# -- Foundation models (GPU, no HPO, unbagged) ---------------------------------------
beyond_tabdpt_metadata = tabdpt_descriptor.method_metadata(
    method="TA-TabDPT",
    ag_key="TA-TABDPT",
    config_default="TA-TabDPT_c1_BAG_L1",
    **_common_fm_kwargs,
)
beyond_tabpfnv26_metadata = tabpfnv26_descriptor.method_metadata(
    method="TA-TabPFN-2.6",
    ag_key="TA-TABPFN-2.6",
    config_default="TA-TabPFN-2.6_c1_BAG_L1",
    **_common_fm_kwargs,
)
beyond_tabiclv2_metadata = tabiclv2_descriptor.method_metadata(
    method="TA-TabICLv2",
    ag_key="TA-TABICLv2",
    config_default="TA-TabICLv2_c1_BAG_L1",
    **_common_fm_kwargs,
)
beyond_tabpfn3_metadata = tabpfn_3_descriptor.method_metadata(
    method="TA-TabPFN-3",
    ag_key="TA-TABPFN-3",
    config_default="TA-TabPFN-3_c1_BAG_L1",
    **_common_fm_kwargs,
)
# -- Foundation models of the 2026-09-22 run (`beyondarena_tfms_22092026` in BENCHMARK_LOG.md) -------------
# The same official protocol, with fit time limits of 16 h on the tables above 10k training rows (a recorded
# deviation from the 4 h default). TabPFN-3.5, TabPFN-3.5-Fast and Causilo ran every core dataset; the other
# six ran the tables up to 100k training rows and are imputed on the larger ones.
_tfm_run_kwargs = {**_common_fm_kwargs, "suite": "beyondarena-2026-09-22", "date": "2026-09-22", "verified": False}
# TabPFN-3.5 and TabPFN-3.5-Fast are verified (maintainer sign-off, 2026-11-09); the other seven are not yet.
_tfm_verified_run_kwargs = {**_tfm_run_kwargs, "verified": True}

beyond_tabpfn35_metadata = tabpfn_3_5_descriptor.method_metadata(
    method="TA-TabPFN-3.5",
    ag_key="TA-TABPFN-3.5",
    config_default="TA-TabPFN-3.5_c1_BAG_L1",
    **_tfm_verified_run_kwargs,
)
beyond_tabpfn35_fast_metadata = tabpfn_3_5_fast_descriptor.method_metadata(
    method="TA-TabPFN-3.5-Fast",
    ag_key="TA-TABPFN-3.5-FAST",
    config_default="TA-TabPFN-3.5-Fast_c1_BAG_L1",
    **_tfm_verified_run_kwargs,
)
beyond_causilo_metadata = causilo_descriptor.method_metadata(
    method="Causilo",
    ag_key="TA-CAUSILO",
    config_default="Causilo_c1_BAG_L1",
    **_tfm_run_kwargs,
)
beyond_limix2_metadata = limix_2_descriptor.method_metadata(
    method="TA-LimiX-2",
    ag_key="TA-LIMIX-2",
    config_default="TA-LimiX-2_c1_BAG_L1",
    **_tfm_run_kwargs,
)
beyond_tabfm_metadata = tabfm_descriptor.method_metadata(
    method="TA-TabFM",
    ag_key="TA-TABFM",
    config_default="TA-TabFM_c1_BAG_L1",
    **_tfm_run_kwargs,
)
beyond_exaone_tabular_metadata = exaone_tabular_descriptor.method_metadata(
    method="TA-EXAONE-Tabular",
    ag_key="TA-EXAONE-TABULAR",
    config_default="TA-EXAONE-Tabular_c1_BAG_L1",
    **_tfm_run_kwargs,
)
beyond_realtabpfnv25_metadata = realtabpfnv25_descriptor.method_metadata(
    method="TA-RealTabPFN-v2.5",
    ag_key="TA-REALTABPFN-V2.5",
    config_default="TA-RealTabPFN-v2.5_c1_BAG_L1",
    **_tfm_run_kwargs,
)
beyond_tabdpt13_metadata = tabdpt_v13_descriptor.method_metadata(
    method="TA-TabDPT-1.3",
    ag_key="TA-TABDPT-1.3",
    config_default="TA-TabDPT-1.3_c1_BAG_L1",
    **_tfm_run_kwargs,
)
beyond_tabswift_metadata = tabswift_descriptor.method_metadata(
    method="TA-TabSwift",
    ag_key="TA-TABSWIFT",
    config_default="TA-TabSwift_c1_BAG_L1",
    **_tfm_run_kwargs,
)

# -- Kumo Tabular, run 2026-10-06 (`beyondarena_kumotabular_core2k_06102026` in BENCHMARK_LOG.md) ---------------
# The same official protocol on every core2k split, up to the 1M-row tables, with fit time limits of 16 h on the
# tables above 10k training rows (a recorded deviation from the 4 h default).
_kumo_run_kwargs = {**_common_fm_kwargs, "suite": "beyondarena-2026-10-06", "date": "2026-10-06", "verified": True}

beyond_kumo_tabular_metadata = kumo_tabular_descriptor.method_metadata(
    method="TA-Kumo-Tabular",
    ag_key="TA-KUMO-TABULAR",
    config_default="TA-Kumo-Tabular_c1_BAG_L1",
    **_kumo_run_kwargs,
)
beyond_kumo_tabular_medium_metadata = kumo_tabular_medium_descriptor.method_metadata(
    method="TA-Kumo-Tabular-Medium",
    ag_key="TA-KUMO-TABULAR-MEDIUM",
    config_default="TA-Kumo-Tabular-Medium_c1_BAG_L1",
    **_kumo_run_kwargs,
)
beyond_kumo_tabular_small_metadata = kumo_tabular_small_descriptor.method_metadata(
    method="TA-Kumo-Tabular-Small",
    ag_key="TA-KUMO-TABULAR-SMALL",
    config_default="TA-Kumo-Tabular-Small_c1_BAG_L1",
    **_kumo_run_kwargs,
)

# -- TabPack, run 2026-11-08 (`beyondarena_tabpack_core2k_08112026` in BENCHMARK_LOG.md) ---------------------------
# The same official protocol on every core2k split, with the 4 h default fit time limit. A hyperparameter ensemble of
# MLPs trained from scratch, so bagged like TabM and RealMLP but without a search space (default config only).
beyond_tabpack_metadata = tabpack_descriptor.method_metadata(
    method="TA-TabPack",
    ag_key="TA-TABPACK",
    config_default="TA-TabPack_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-11-08", "date": "2026-11-08", "verified": True},
)

# -- Seldon and Seldon-Mini, run 2026-11-09 (`beyondarena_seldon_09112026` in BENCHMARK_LOG.md) -----------------
# The official protocol on every core2k split, up to the 1M-row tables, with neuralk-oss 0.3.0 and the fit time
# limits of the Kumo-Tabular run: 16 h on the tables above 10k training rows, the 4 h default on the others.
_seldon_run_kwargs = {**_common_fm_kwargs, "suite": "beyondarena-2026-11-09", "date": "2026-11-09", "verified": True}

beyond_seldon_metadata = seldon_descriptor.method_metadata(
    method="TA-Seldon",
    ag_key="TA-SELDON",
    config_default="TA-Seldon_c1_BAG_L1",
    **_seldon_run_kwargs,
)
beyond_seldon_mini_metadata = seldon_mini_descriptor.method_metadata(
    method="TA-Seldon-Mini",
    ag_key="TA-SELDON-MINI",
    config_default="TA-Seldon-Mini_c1_BAG_L1",
    **_seldon_run_kwargs,
)

# -- LimiX-2-1016, run 2026-11-12 (`beyondarena_limix21016_12112026` in BENCHMARK_LOG.md) -----------------------
# The official protocol on the core2k splits up to 100k training rows, the scope of the LimiX-2 run, with fit time
# limits of 16 h on the tables above 10k training rows and the 4 h default on the others.
beyond_limix2_1016_metadata = limix_2_1016_descriptor.method_metadata(
    method="TA-LimiX-2-1016",
    ag_key="TA-LIMIX-2",
    config_default="TA-LimiX-2-1016_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-11-12", "date": "2026-11-12", "verified": True},
)

# -- iLTM, run 2026-11-30 (`beyondarena_iltm_full_30112026` in BENCHMARK_LOG.md) -------------------------------
# The official protocol on every core2k split, up to the 1M-row tables, with the 4 h default fit time limit: the
# default config plus the 25 random configs of the search space (iltm 0.1.8, rf_size 8192 and the patience cap agreed
# with the authors in autogluon/tabarena#687, CatBoost tree embeddings on the CPU).
beyond_iltm_metadata = iltm_descriptor.method_metadata(
    method="TA-iLTM",
    ag_key="TA-ILTM",
    config_default="TA-iLTM_c1_BAG_L1",
    **{**_common_bag_kwargs, "suite": "beyondarena-2026-11-30", "date": "2026-11-30", "verified": True},
)

# -- TabAbax, run 2026-11-24 (`beyondarena_tababax_23112026` in BENCHMARK_LOG.md) -------------------------------
# The official protocol on every core2k split, up to the 1M-row tables, with tababax 1de24dd9 (PR #744): fit time
# limits of 16 h on the tables above 10k training rows and the 4 h default on the others. The datasets the new pin
# cannot change were carried over from the earlier run at 125d2685; the log entry lists which and why.
beyond_tababax_metadata = tababax_descriptor.method_metadata(
    method="TA-TabAbax",
    ag_key="TA-TABABAX",
    config_default="TA-TabAbax_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-11-24", "date": "2026-11-24", "verified": True},
)

# -- Causilo 1.5, run 2026-11-25/26 (`beyondarena_causilo15cat_25112026` in BENCHMARK_LOG.md) ---------------------
# The official protocol on every core2k split, up to the 1M-row tables, with fit time limits of 16 h on the medium and
# large tables and the 4 h default on the others. Classification with causilo 1.5.1 (4 members, 2026-11-26), regression
# with 1.5.0 (8 members, 2026-11-25), which predicts bit-identically to 1.5.1 at 8 members.
beyond_causilo15_metadata = causilo15_descriptor.method_metadata(
    method="TA-Causilo-1.5",
    ag_key="TA-CAUSILO-1.5",
    config_default="TA-Causilo-1.5_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-11-26", "date": "2026-11-26", "verified": True},
)

# -- FirePFN, run 2026-12-07 (`beyondarena_firepfn003_07122026` in BENCHMARK_LOG.md) --------------------------------
# The official protocol on every core2k classification split (FirePFN is classification only), up to the 1M-row
# tables, with FirePFN 0.0.3 (autogluon/tabarena#771): fit time limits of 16 h on the medium and large tables and the
# 4 h default on the others. The context is capped at the package default of 100,000 rows (a stratified subset of a
# larger training fold), as the authors asked: the checkpoint was trained on tables of at most 32,000 rows, and its
# accuracy can drop with larger contexts.
beyond_firepfn_metadata = firepfn_descriptor.method_metadata(
    method="TA-FirePFN",
    ag_key="TA-FIREPFN",
    config_default="TA-FirePFN_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-12-07", "date": "2026-12-07", "verified": True},
)

# -- LightPFN-2, run 2026-12-08 (`beyondarena_lightpfn201_08122026` in BENCHMARK_LOG.md) ----------------------------
# The official protocol on every core2k split (binary, multiclass, regression), up to the 1M-row tables, with lightpfn
# 2.0.1 (autogluon/tabarena#781): fit time limits of 16 h on the medium and large tables and the 4 h default on the
# others. The context follows the package default `max_context="auto"`: whole up to 200,000 training rows, above that
# a stratified subsample of 200,000 to 500,000 rows per member by table width (15 of the 142 datasets).
beyond_lightpfn_2_metadata = lightpfn_2_descriptor.method_metadata(
    method="TA-LightPFN-2",
    ag_key="TA-LIGHTPFN-2",
    config_default="TA-LightPFN-2_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-12-08", "date": "2026-12-08", "verified": True},
)

# -- EXAONE-Tabular-1.5, run 2026-12-18 (`beyondarena_exaone15_17122026` in BENCHMARK_LOG.md) -------------------------
# The official protocol on every core2k split, up to the 1M-row tables, with the runtime at 4e9b5fba
# (autogluon/tabarena#798): 32 members in two groups in the fold models and the refit, fit time limits of 16 h on the
# medium and large tables and the 4 h default on the others. The run includes the group-feature fix (#801).
beyond_exaone_tabular_15_metadata = exaone_tabular_v15_descriptor.method_metadata(
    method="TA-EXAONE-Tabular-1.5",
    ag_key="TA-EXAONE-TABULAR-1.5",
    config_default="TA-EXAONE-Tabular-1.5_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-12-18", "date": "2026-12-18", "verified": True},
)

# -- EpICL-Kumo, run 2026-12-22 (`beyondarena_epicl_22122026` in BENCHMARK_LOG.md, autogluon/tabarena#782) ----------
# A subset submission: the official protocol on the core2k regression splits with at most 10,000 training rows (25
# datasets), the 4 h default fit time limit. Exact conditioning limits the model to about 10k training rows; the
# other tasks are imputed. The run includes the group-feature fix (#801).
beyond_epicl_kumo_metadata = epicl_descriptor.method_metadata(
    method="TA-EpICL-Kumo",
    ag_key="TA-EPICL-KUMO",
    config_default="TA-EpICL-Kumo_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-12-22", "date": "2026-12-22", "verified": True},
)

# -- TabPOINT, run 2026-12-22 (`beyondarena_tabpoint_22122026` in BENCHMARK_LOG.md) ---------------------------------
# The official protocol on every core2k split with tabpoint 0.2.1 (autogluon/tabarena#829): fit time limits of 16 h on
# the medium and large tables and the 4 h default on the others, so every split runs the full 8 x 12 protocol. The run
# includes the group-feature fix (#801).
beyond_tabpoint_metadata = tabpoint_descriptor.method_metadata(
    method="TA-TabPOINT",
    ag_key="TA-TABPOINT",
    config_default="TA-TabPOINT_c1_BAG_L1",
    **{**_common_fm_kwargs, "suite": "beyondarena-2026-12-22", "date": "2026-12-22", "verified": True},
)

# The roster as hosted before the group-feature fix below.
_beyond_method_metadata_before_grouplast_lst: list[MethodMetadata] = [
    # Systems: TabPFN-3.5-Thinking at effort max, run 2026-11-19 with the 8 h time limit for systems
    # (`beyondarena_tabpfn35thinking_core2k_19112026` in BENCHMARK_LOG.md)
    tabpfn_3_5_thinking_max_metadata,
    # TabPFN-4-Plus, run 2026-11-30 (`beyondarena_tabpfn4api_system_30112026` in BENCHMARK_LOG.md)
    tabpfn_4_plus_beyondarena_metadata,
    # TabPFN-4-Thinking at effort max, run 2026-12-01 with the 8 h time limit for systems
    # (`beyondarena_tabpfn4thinking_core2k_01122026` in BENCHMARK_LOG.md)
    tabpfn_4_thinking_max_metadata,
    # LightGBM-Prep-FTE25, a config-system run 2026-12-05 (`beyondarena_lgbmprepfte25_05122026` in BENCHMARK_LOG.md):
    # the official protocol on every core2k split with the 4 h default fit time limit. A recorded divergence: the 105
    # items that do not fit on the standard 64 GB node ran on 32 vCPU / 256 GB nodes, the fit still capped at 16 CPUs.
    lgbm_prep_fte25_method_metadata,
    # Models
    beyond_linear_2026_09_metadata,
    beyond_random_forest_metadata,
    beyond_extra_trees_metadata,
    beyond_catboost_metadata,
    beyond_lightgbm_metadata,
    beyond_xgboost_metadata,
    beyond_realmlp_metadata,
    beyond_tabm_2026_10_metadata,
    beyond_iltm_metadata,
    beyond_tabpack_metadata,
    beyond_tabdpt_metadata,
    beyond_tabpfnv26_metadata,
    beyond_tabiclv2_metadata,
    beyond_tabpfn3_metadata,
    beyond_tabpfn35_metadata,
    beyond_tabpfn35_fast_metadata,
    beyond_causilo_metadata,
    beyond_limix2_1016_metadata,
    beyond_tabfm_metadata,
    beyond_exaone_tabular_metadata,
    beyond_realtabpfnv25_metadata,
    beyond_tabdpt13_metadata,
    beyond_tabswift_metadata,
    beyond_kumo_tabular_metadata,
    beyond_kumo_tabular_medium_metadata,
    beyond_kumo_tabular_small_metadata,
    beyond_seldon_metadata,
    beyond_seldon_mini_metadata,
    beyond_tababax_metadata,
    beyond_causilo15_metadata,
    beyond_firepfn_metadata,
    beyond_lightpfn_2_metadata,
]

# -- Group-feature fix rerun, 2026-12-17 (`beyondarena_grouplast_17122026` in BENCHMARK_LOG.md, issue #800) -------
# The default group features computed `last` without a time column to order a group's rows, so its value depended on
# the order of the shuffled test rows. Four core2k tasks group their rows without a time column
# (mice_protein_trisomy_discriminant, musk, micro_mass, pancreatic_cancer_mouse_detection, 49 splits); every roster
# method ran their core2k splits again with the fix, with the configs of its hosted suite. Per method:
# `BEYONDARENA_GROUPLAST_RERUN_SUITE` holds the rerun alone (with raw results), `BEYONDARENA_GROUPLAST_SUITE` the
# hosted suite with every split of the four tasks replaced by the rerun (processed and results tiers, no raw tier).
BEYONDARENA_GROUPLAST_SUITE = "beyondarena-2026-12-17"
BEYONDARENA_GROUPLAST_RERUN_SUITE = "beyondarena-2026-12-17-grouplast"


def with_grouplast_fix(method_metadata: MethodMetadata, *, rerun_only: bool = False) -> MethodMetadata:
    """``method_metadata`` with the four tasks of the group-feature fix rerun replaced (or the rerun alone)."""
    suite = BEYONDARENA_GROUPLAST_RERUN_SUITE if rerun_only else BEYONDARENA_GROUPLAST_SUITE
    return dataclasses.replace(method_metadata, suite=suite, date="2026-12-17", has_raw=rerun_only)


beyond_method_metadata_lst: list[MethodMetadata] = [
    *(with_grouplast_fix(m) for m in _beyond_method_metadata_before_grouplast_lst),
    # Runs that already include the group-feature fix
    beyond_exaone_tabular_15_metadata,
    beyond_epicl_kumo_metadata,
    beyond_tabpoint_metadata,
]

beyond_method_metadata_collection = MethodMetadataCollection(
    method_metadata_lst=beyond_method_metadata_lst,
)

# Metadata that a rerun has replaced in the roster above. Kept so that their hosted artifacts stay reachable
# by (method, suite) through the complete collection. Append a method here whenever a rerun takes over its slot.
beyond_methods_superseded: list[MethodMetadata] = [
    beyond_linear_metadata,  # rerun beyondarena-2026-09-24 replaced it
    beyond_tabm_metadata,  # the merged suite beyondarena-2026-10-28 replaced it
    beyond_tabm_2026_10_rerun_metadata,  # the rerun alone (14 datasets, with raw), merged into beyondarena-2026-10-28
    beyond_limix2_metadata,  # the #648 checkpoint, with its leakage warning; LimiX-2-1016 replaced it
    # The group-feature fix rerun replaced every roster entry: the suites as hosted before it, and the rerun alone.
    *_beyond_method_metadata_before_grouplast_lst,
    *(with_grouplast_fix(m, rerun_only=True) for m in _beyond_method_metadata_before_grouplast_lst),
]

# The roster plus every superseded variant: all hosted BeyondArena results.
beyond_method_metadata_complete_collection = beyond_method_metadata_collection.with_additional_methods(
    beyond_methods_superseded,
)

# The 11 methods of the BeyondArena paper (arXiv 2606.30410), with the results it published: all from suite
# ``beyond_iid_benchmark_2026``, including the Linear entry that a rerun later superseded. Evaluated on all
# splits, it reproduces the paper's leaderboard; see ``examples/reproducibility/``.
beyond_method_metadata_2026_06_paper_collection = MethodMetadataCollection(
    method_metadata_lst=[
        beyond_linear_metadata,
        beyond_random_forest_metadata,
        beyond_extra_trees_metadata,
        beyond_catboost_metadata,
        beyond_lightgbm_metadata,
        beyond_xgboost_metadata,
        beyond_realmlp_metadata,
        beyond_tabm_metadata,
        beyond_tabdpt_metadata,
        beyond_tabpfnv26_metadata,
        beyond_tabiclv2_metadata,
    ],
)

# The paper's 11 methods for its camera-ready version: as ``beyond_method_metadata_2026_06_paper_collection``, with
# TabM's fixed results (``beyondarena-2026-10-28``). Linear stays the published one, since its rerun covers only the
# core and core2k splits.
beyond_method_metadata_2026_camera_ready_collection = MethodMetadataCollection(
    method_metadata_lst=[
        beyond_tabm_2026_10_metadata if m is beyond_tabm_metadata else m
        for m in beyond_method_metadata_2026_06_paper_collection.method_metadata_lst
    ],
)
