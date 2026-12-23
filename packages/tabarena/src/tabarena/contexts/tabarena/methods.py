from __future__ import annotations

from typing import TYPE_CHECKING

from tabarena.contexts.tabarena._tabarena_method_metadata_2025_06_12 import (
    methods_2025_06_12,
    methods_gpu_ablation,
    methods_main_paper,
)
from tabarena.contexts.tabarena._tabarena_method_metadata_2025_09_03 import (
    ag_140_metadata,
    betatabpfn_metadata,
    tabflex_metadata,
)
from tabarena.contexts.tabarena._tabarena_method_metadata_2025_10_20 import (
    portfolio_metadata_paper_cr,
)
from tabarena.contexts.tabarena._tabarena_method_metadata_2025_11_01 import (
    ag_140_bq_4h8c_metadata,
    methods_2025_11_01_ag,
)
from tabarena.contexts.tabarena._tabarena_method_metadata_2025_12_18 import ag_150_eq_4h8c_metadata
from tabarena.contexts.tabarena._tabarena_method_metadata_2026_01_23_tabprep import (
    tabprep_gbm_metadata,
    tabprep_lr_metadata,
    tabprep_realtabpfnv250_metadata,
    tabprep_tabm_metadata,
)
from tabarena.contexts.tabarena._tabarena_method_metadata_2026_03_18 import tabstar_metadata
from tabarena.contexts.tabarena._tabarena_method_metadata_2026_08_05 import (
    ag_160_eq_4h_metadata,
    ag_160_noncomm_4h_metadata,
    methods_2026_08_05_ag,
)
from tabarena.contexts.tabarena._tabarena_method_metadata_misc import (
    gbm_aio_0808_metadata,
    # prep_gbm_v6_metadata,
)
from tabarena.legacy.benchmark.validation_protocol import TABARENA_V0PT1_VALIDATION_PROTOCOL
from tabarena.models._method_metadata_collection import MethodMetadataCollection, declare_validation_protocol

# Per-model `info.py` is the canonical source for each method's `MethodMetadata`; the collection
# below references these directly. (Some keep their historical alias, used by the per-suite full
# lists / downstream collections.)
from tabarena.models.agentic_mlp.info import agentic_mlp_method_metadata
from tabarena.models.agentic_tabm.info import agentic_tabm_method_metadata
from tabarena.models.aplr.info import aplr_method_metadata
from tabarena.models.boosticl.info import boosticl_method_metadata
from tabarena.models.catboost.info import catboost_new_method_metadata
from tabarena.models.causilo.info import (
    causilo15_method_metadata,
    causilo_method_metadata,
    causilo_new_method_metadata,
)
from tabarena.models.chimeraboost.info import (
    chimeraboost_method_metadata,
    chimeraboost_new_method_metadata,
    chimeraboost_v030_method_metadata,
)
from tabarena.models.ctboost.info import ctboost_method_metadata
from tabarena.models.ebm.info import (
    ebm_method_metadata as ebm_metadata,
    ebm_new_method_metadata,
)
from tabarena.models.epicl.info import epicl_method_metadata
from tabarena.models.exaone_tabular.info import (
    exaone_tabular_method_metadata,
    exaone_tabular_new_method_metadata,
    exaone_tabular_v15_method_metadata,
)
from tabarena.models.extra_trees.info import extra_trees_new_method_metadata
from tabarena.models.fastai.info import fastai_method_metadata
from tabarena.models.firepfn.info import firepfn_method_metadata
from tabarena.models.ftfm.info import ftfm_method_metadata
from tabarena.models.iltm.info import iltm_method_metadata
from tabarena.models.inpriora.info import inpriora_method_metadata
from tabarena.models.knn.info import knn_method_metadata as knn_metadata
from tabarena.models.kumo_tabular.info import (
    kumo_tabular_medium_method_metadata,
    kumo_tabular_method_metadata,
    kumo_tabular_small_method_metadata,
)
from tabarena.models.lattice.info import (
    lattice_1911_method_metadata,
    lattice_method_metadata,
    lattice_tiny_1911_method_metadata,
    lattice_tiny_method_metadata,
)
from tabarena.models.lgbm_prep_fte.info import lgbm_prep_fte200_method_metadata
from tabarena.models.lightgbm.info import lightgbm_method_metadata
from tabarena.models.lightpfn.info import lightpfn_1p0_method_metadata, lightpfn_method_metadata
from tabarena.models.lightpfn_2.info import lightpfn_2_method_metadata
from tabarena.models.limix.info import limix_method_metadata as limix_metadata
from tabarena.models.limix_2.info import limix_2_1016_method_metadata, limix_2_method_metadata
from tabarena.models.lr.info import (
    lr_2026_09_method_metadata,
    lr_method_metadata as lr_metadata,
)
from tabarena.models.mitra.info import mitra_method_metadata as mitra_metadata
from tabarena.models.mitra_v2.info import mitra_v2_method_metadata, mitra_v2_new_method_metadata
from tabarena.models.modernnca.info import modernnca_gpu_method_metadata
from tabarena.models.nn_torch.info import nn_torch_method_metadata
from tabarena.models.nori.info import (
    nori30m_method_metadata,
    nori30m_new_method_metadata,
    nori_method_metadata,
    nori_new_method_metadata,
)
from tabarena.models.orionmsp.info import orionmsp_method_metadata as orionmsp_metadata
from tabarena.models.perpetual_booster.info import (
    perpetual_booster_method_metadata as perpetualbooster_metadata,
)
from tabarena.models.prismboost.info import prismboost_method_metadata
from tabarena.models.random_forest.info import random_forest_method_metadata
from tabarena.models.realmlp.info import realmlp_method_metadata as realmlp_gpu_metadata
from tabarena.models.refineicl2.info import refineicl2_method_metadata
from tabarena.models.sap_rpt_oss.info import (
    sap_rpt_oss_method_metadata as contexttab_metadata,
)
from tabarena.models.seldon.info import (
    seldon_classification_method_metadata,
    seldon_method_metadata,
    seldon_mini_classification_method_metadata,
    seldon_mini_method_metadata,
)
from tabarena.models.tababax.info import tababax_method_metadata
from tabarena.models.tabdpt.info import (
    tabdpt_method_metadata as tabdpt_metadata,
    tabdpt_turbo_method_metadata,
    tabdpt_v13_method_metadata,
)
from tabarena.models.tabfm.info import (
    tabfm_2026_09_method_metadata,
    tabfm_method_metadata,
    tabfm_new_method_metadata,
)
from tabarena.models.tabh2o.info import tabh2o_method_metadata
from tabarena.models.tabicl.info import (
    tabicl_method_metadata,
    tabiclv2_2026_09_method_metadata,
    tabiclv2_method_metadata as tabiclv2_metadata,
    tabiclv2_new_method_metadata,
)
from tabarena.models.tabldm.info import tabldm_method_metadata, tabldm_new_method_metadata
from tabarena.models.tabm.info import tabm_new_method_metadata
from tabarena.models.tabpack.info import tabpack_method_metadata
from tabarena.models.tabpfn_3.info import (
    tabpfn_3_2026_09_method_metadata,
    tabpfn_3_method_metadata as tabpfnv3_method_metadata,
    tabpfn_3_new_method_metadata,
)
from tabarena.models.tabpfn_3_5.info import tabpfn_3_5_fast_method_metadata, tabpfn_3_5_method_metadata
from tabarena.models.tabpfnv2_5.info import (
    realtabpfnv25_method_metadata as realtabpfn25_metadata,
    tabpfnv26_method_metadata as tabpfn26_metadata,
)
from tabarena.models.tabpoint.info import tabpoint_method_metadata
from tabarena.models.tabsil.info import tabsil_1_5_method_metadata, tabsil_method_metadata
from tabarena.models.tabstar_v1p1.info import tabstar_v1p1_method_metadata
from tabarena.models.tabswift.info import (
    tabswift_2026_09_method_metadata,
    tabswift_method_metadata,
    tabswift_new_method_metadata,
)
from tabarena.models.xgboost.info import xgboost_method_metadata
from tabarena.models.xrfm.info import xrfm_method_metadata as xrfm_metadata

# Systems (whole pipelines rather than single models) have their own per-system `info.py`.
from tabarena.systems.autoprognosis.info import autoprognosis_method_metadata
from tabarena.systems.chakra_tab.info import chakra_tab_full_metadata, chakra_tab_medium_metadata
from tabarena.systems.hyperbox.info import hyperbox_best_metadata, hyperbox_fast_metadata, hyperbox_standard_metadata
from tabarena.systems.tabfm_plus.info import tabfm_plus_method_metadata
from tabarena.systems.tabldm_plus.info import tabldm_plus_method_metadata
from tabarena.systems.tabpfn_plus.info import tabpfn_4_plus_method_metadata
from tabarena.systems.tabpfn_thinking.info import tabpfn_3_5_thinking_xhigh_metadata, tabpfn_4_thinking_xhigh_metadata

if TYPE_CHECKING:
    from tabarena.models._method_metadata import MethodMetadata

# TabPFNv2_GPU has no per-model info.py (it is built by the 2025-06-12 factory); pull it out by name.
tabpfnv2_gpu_metadata = next(m for m in methods_2025_06_12 if m.method == "TabPFNv2_GPU")

# Per-suite full lists — feed the complete (historical) collection below.
methods_2025_09_03: list[MethodMetadata] = [
    ag_140_metadata,
    ebm_metadata,
    limix_metadata,
    mitra_metadata,
    realmlp_gpu_metadata,
    xrfm_metadata,
    betatabpfn_metadata,
    tabflex_metadata,
]

methods_2025_10_20: list[MethodMetadata] = [
    lr_metadata,
    knn_metadata,
    portfolio_metadata_paper_cr,
]

methods_misc: list[MethodMetadata] = [
    gbm_aio_0808_metadata,
    # prep_gbm_v6_metadata,
]

methods_tabprep = [
    tabprep_gbm_metadata,
    tabprep_lr_metadata,
    tabprep_realtabpfnv250_metadata,  # only first 3 splits
    tabprep_tabm_metadata,  # only first 3 splits
]

updated_methods_camera_ready = [
    "LinearModel",
    "KNeighbors",
    "Portfolio-N200-4h",
]
methods_2025_10_20_camera_ready = [
    m for m in methods_2025_06_12 if m.method not in updated_methods_camera_ready
] + methods_2025_10_20


# The latest results for each method — exactly the methods on the TabArena LB (one per method),
# each referencing its per-model `info.py` MethodMetadata directly. TabArenaContext uses this
# collection as-is (no separate name allowlist). To add a newly processed/uploaded method, import its
# `info.py` metadata above and add it here under the appropriate group.
tabarena_method_metadata_collection = MethodMetadataCollection(
    method_metadata_lst=[
        # Systems
        ag_140_bq_4h8c_metadata,
        ag_150_eq_4h8c_metadata,
        ag_160_eq_4h_metadata,
        ag_160_noncomm_4h_metadata,
        autoprognosis_method_metadata,
        chakra_tab_full_metadata,
        chakra_tab_medium_metadata,
        hyperbox_standard_metadata,
        hyperbox_fast_metadata,
        hyperbox_best_metadata,
        tabfm_plus_method_metadata,
        tabldm_plus_method_metadata,
        tabpfn_3_5_thinking_xhigh_metadata,
        tabpfn_4_thinking_xhigh_metadata,
        tabpfn_4_plus_method_metadata,
        # Config-systems: hosted as configs, shown as their tuned + ensemble row
        lgbm_prep_fte200_method_metadata,
        # Default tabular models (CPU)
        aplr_method_metadata,
        catboost_new_method_metadata,
        chimeraboost_v030_method_metadata,
        ctboost_method_metadata,
        ebm_new_method_metadata,
        extra_trees_new_method_metadata,
        knn_metadata,
        lightgbm_method_metadata,
        lr_2026_09_method_metadata,
        fastai_method_metadata,
        nn_torch_method_metadata,
        prismboost_method_metadata,
        random_forest_method_metadata,
        xgboost_method_metadata,
        # Neural / GPU / foundation models
        agentic_mlp_method_metadata,
        agentic_tabm_method_metadata,
        mitra_metadata,
        modernnca_gpu_method_metadata,
        realmlp_gpu_metadata,
        tabdpt_metadata,
        tabdpt_turbo_method_metadata,
        tabicl_method_metadata,
        tabm_new_method_metadata,
        tabpfnv2_gpu_metadata,
        xrfm_metadata,
        betatabpfn_metadata,
        tabflex_metadata,
        realtabpfn25_metadata,
        contexttab_metadata,
        tabiclv2_2026_09_method_metadata,
        tabstar_v1p1_method_metadata,
        perpetualbooster_metadata,
        tabpfn26_metadata,
        limix_metadata,
        orionmsp_metadata,
        tabpfn_3_2026_09_method_metadata,
        iltm_method_metadata,
        nori_new_method_metadata,
        nori30m_new_method_metadata,
        tabfm_2026_09_method_metadata,
        tabswift_2026_09_method_metadata,
        exaone_tabular_new_method_metadata,
        causilo_new_method_metadata,
        mitra_v2_new_method_metadata,
        tabldm_new_method_metadata,
        tabpfn_3_5_method_metadata,
        tabpfn_3_5_fast_method_metadata,
        limix_2_1016_method_metadata,
        tabdpt_v13_method_metadata,
        kumo_tabular_method_metadata,
        kumo_tabular_medium_method_metadata,
        kumo_tabular_small_method_metadata,
        lightpfn_method_metadata,
        lightpfn_2_method_metadata,
        ftfm_method_metadata,
        tababax_method_metadata,
        seldon_method_metadata,
        seldon_mini_method_metadata,
        tabpack_method_metadata,
        tabh2o_method_metadata,
        inpriora_method_metadata,
        lattice_method_metadata,
        lattice_tiny_method_metadata,
        tabsil_method_metadata,
        tabsil_1_5_method_metadata,
        boosticl_method_metadata,
        causilo15_method_metadata,
        firepfn_method_metadata,
        exaone_tabular_v15_method_metadata,
        epicl_method_metadata,
        refineicl2_method_metadata,
        tabpoint_method_metadata,
    ],
)

# Metadata that a rerun, or a newer version of the same model, has replaced. These belong to no dated
# suite list above, so they are named here to keep their hosted artifacts reachable through the complete
# collection. Append a method here whenever another method takes over its slot in the collection.
methods_superseded: list[MethodMetadata] = [
    chimeraboost_method_metadata,  # 0.14.1 before the untimed warm-up (suite tabarena-2026-06-30)
    chimeraboost_new_method_metadata,  # 0.14.1 with the warm-up (suite tabarena-2026-07-13)
    nori_method_metadata,
    tabfm_method_metadata,
    tabswift_method_metadata,
    tabpfnv3_method_metadata,
    tabiclv2_metadata,
    tabiclv2_new_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    tabpfn_3_new_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    nori30m_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    tabfm_new_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    tabswift_new_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    exaone_tabular_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    causilo_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    mitra_v2_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    tabldm_method_metadata,  # rerun tabarena-2026-09-16 replaced it
    tabstar_metadata,  # TabSTAR-v1.1 (models/tabstar_v1p1) replaced it
    seldon_classification_method_metadata,  # classification only; tabarena-2026-11-08 adds regression
    seldon_mini_classification_method_metadata,  # classification only; tabarena-2026-11-08 adds regression
    lightpfn_1p0_method_metadata,  # lightpfn 1.0.0, classification only; 1.5.1 (tabarena-2026-11-11) replaced it
    limix_2_method_metadata,  # the #648 checkpoint, with its leakage warning; LimiX-2-1016 replaced it
    lattice_1911_method_metadata,  # Lattice e106f9f (tabarena-2026-11-19); the #745 rerun (tabarena-2026-11-24) replaced it
    lattice_tiny_1911_method_metadata,  # 8 members (tabarena-2026-11-19); the #745 rerun with 4 members replaced it
]

# All historical results for each method = the latest collection + every superseded variant: the
# replaced / CPU-only / extra-AutoGluon-preset / non-paper entries from the dated suite lists (and
# misc) that the collection above does not keep.
_collection_methods = tabarena_method_metadata_collection.method_metadata_lst
methods_historical = [
    m
    for m in [
        *methods_2025_06_12,
        *methods_2025_09_03,
        *methods_2025_10_20,
        *methods_2025_11_01_ag,
        *methods_2026_08_05_ag,
        *methods_misc,
        *methods_superseded,
    ]
    if m not in _collection_methods
]
tabarena_method_metadata_complete_collection = tabarena_method_metadata_collection.with_additional_methods(
    methods_historical,
)

# Every hosted TabArena result was produced under TabArena-v0.1's protocol (8 folds x 1 set; the
# cluster runs used `TabArenaV0pt1ExperimentBundle`, the 2025-06-12 runner baked the same counts), and
# systems own their validation. Declared once here for every roster entry that leaves it unset, so
# legacy methods never read as unknown next to newly processed ones.
declare_validation_protocol(
    [
        *tabarena_method_metadata_complete_collection.method_metadata_lst,
        *methods_2025_06_12,
        *methods_2025_10_20_camera_ready,
    ],
    model_protocol=TABARENA_V0PT1_VALIDATION_PROTOCOL.key(),
)

# All historical results for each method
tabarena_method_metadata_2025_06_12_collection = MethodMetadataCollection(
    method_metadata_lst=methods_2025_10_20_camera_ready,
)

tabarena_method_metadata_2025_06_12_collection_main = MethodMetadataCollection(
    method_metadata_lst=[
        m for m in tabarena_method_metadata_2025_06_12_collection.method_metadata_lst if m.method in methods_main_paper
    ]
)

tabarena_method_metadata_2025_06_12_collection_gpu_ablation = MethodMetadataCollection(
    method_metadata_lst=[
        m
        for m in tabarena_method_metadata_2025_06_12_collection.method_metadata_lst
        if m.method in methods_gpu_ablation
    ]
)
