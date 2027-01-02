from __future__ import annotations

from typing import TYPE_CHECKING

from tabarena.models._model_info import ModelInfo
from tabarena.models._registry import (
    discover_models,
    get_model_registry,
    register_model_info,
)

if TYPE_CHECKING:
    from tabarena.models._method_metadata import MethodMetadata
    from tabarena.models.agentic_mlp.model import AgenticMLPModel
    from tabarena.models.agentic_tabm.model import AgenticTabMModel
    from tabarena.models.aplr.model import APLRModel
    from tabarena.models.boosticl.model import BoostICLModel
    from tabarena.models.causilo.model import Causilo15Model, CausiloModel
    from tabarena.models.chimeraboost.model import ChimeraBoostModel
    from tabarena.models.ctboost.model import CTBoostModel
    from tabarena.models.epicl.model import EpICLModel
    from tabarena.models.exaone_tabular.model import EXAONETabularModel
    from tabarena.models.exaone_tabular.model_v15 import EXAONETabularV15Model
    from tabarena.models.firepfn.model import FirePFNModel
    from tabarena.models.ftfm.model import FTFMModel
    from tabarena.models.iltm.model import ILTMModel
    from tabarena.models.inpriora.model import InprioraModel
    from tabarena.models.knn.model import KNNNewModel
    from tabarena.models.kumo_tabular.model import (
        KumoTabularMediumModel,
        KumoTabularModel,
        KumoTabularSmallModel,
    )
    from tabarena.models.lattice.model import LatticeModel, LatticeTinyModel
    from tabarena.models.lattice_1_1.model import Lattice11Model, Lattice11TinyModel
    from tabarena.models.lgbm_prep_fte.model import LGBMPrepFTE25Model, LGBMPrepModel
    from tabarena.models.lightpfn.model import LightPFNModel
    from tabarena.models.lightpfn_2.model import LightPFN2Model
    from tabarena.models.limix.model import LimiXModel
    from tabarena.models.limix_2.model import LimiX2Model
    from tabarena.models.mitra_v2.model import MitraV2Model
    from tabarena.models.modernnca.model import ModernNCAModel
    from tabarena.models.nori.model import Nori30MModel, NoriModel
    from tabarena.models.orionmsp.model import OrionMSPModel
    from tabarena.models.perpetual_booster.model import PerpetualBoosterModel
    from tabarena.models.prismboost.model import PrismBoostModel
    from tabarena.models.realmlp.model import RealMLPModel
    from tabarena.models.refineicl2.model import RefineICLModel
    from tabarena.models.sap_rpt_oss.model import SAPRPTOSSModel
    from tabarena.models.seldon.model import SeldonMiniModel, SeldonModel
    from tabarena.models.tababax.model import TabAbaxModel
    from tabarena.models.tabdpt.model import TabDPTModel, TabDPTTurboModel, TabDPTv13Model
    from tabarena.models.tabfm.model import TabFMModel
    from tabarena.models.tabh2o.model import TabH2OModel
    from tabarena.models.tabicl.model import TabICLModel, TabICLv2Model
    from tabarena.models.tabldm.model import TabLDMModel
    from tabarena.models.tabm.model import TabMModel
    from tabarena.models.tabpack.model import TabPackModel
    from tabarena.models.tabpfn_3.model import TabPFN3Model
    from tabarena.models.tabpfn_3_5.model import TabPFN35FastModel, TabPFN35Model
    from tabarena.models.tabpfnv2_5.model import RealTabPFNv25Model, TabPFNv26Model
    from tabarena.models.tabpfnwide.model import TabPFNWideModel
    from tabarena.models.tabpoint.model import TabPOINTModel
    from tabarena.models.tabsil.model import TabSilModel
    from tabarena.models.tabstar_v1p1.model import TabSTARv1p1Model
    from tabarena.models.tabswift.model import TabSwiftModel
    from tabarena.models.xrfm.model import XRFMModel


# Maps top-level public name -> module to import it from. Resolved lazily by
# `__getattr__` so that `import tabarena.models` stays cheap — model wrappers
# pull in heavy ML libraries, and `_method_metadata.py` carries S3 / paper /
# repository transitive imports we don't want to charge every consumer for.
_LAZY_CLASSES: dict[str, str] = {
    "MethodMetadata": "tabarena.models._method_metadata",
    "AgenticMLPModel": "tabarena.models.agentic_mlp.model",
    "AgenticTabMModel": "tabarena.models.agentic_tabm.model",
    "APLRModel": "tabarena.models.aplr.model",
    "BoostICLModel": "tabarena.models.boosticl.model",
    "TabAbaxModel": "tabarena.models.tababax.model",
    "CausiloModel": "tabarena.models.causilo.model",
    "Causilo15Model": "tabarena.models.causilo.model",
    "ChimeraBoostModel": "tabarena.models.chimeraboost.model",
    "CTBoostModel": "tabarena.models.ctboost.model",
    "EpICLModel": "tabarena.models.epicl.model",
    "EXAONETabularModel": "tabarena.models.exaone_tabular.model",
    "EXAONETabularV15Model": "tabarena.models.exaone_tabular.model_v15",
    "FirePFNModel": "tabarena.models.firepfn.model",
    "FTFMModel": "tabarena.models.ftfm.model",
    "ILTMModel": "tabarena.models.iltm.model",
    "InprioraModel": "tabarena.models.inpriora.model",
    "KNNNewModel": "tabarena.models.knn.model",
    "KumoTabularMediumModel": "tabarena.models.kumo_tabular.model",
    "KumoTabularModel": "tabarena.models.kumo_tabular.model",
    "KumoTabularSmallModel": "tabarena.models.kumo_tabular.model",
    "Lattice11Model": "tabarena.models.lattice_1_1.model",
    "Lattice11TinyModel": "tabarena.models.lattice_1_1.model",
    "LatticeModel": "tabarena.models.lattice.model",
    "LatticeTinyModel": "tabarena.models.lattice.model",
    "LGBMPrepFTE25Model": "tabarena.models.lgbm_prep_fte.model",
    "LGBMPrepModel": "tabarena.models.lgbm_prep_fte.model",
    "LightPFN2Model": "tabarena.models.lightpfn_2.model",
    "LightPFNModel": "tabarena.models.lightpfn.model",
    "LimiXModel": "tabarena.models.limix.model",
    "LimiX2Model": "tabarena.models.limix_2.model",
    "MitraV2Model": "tabarena.models.mitra_v2.model",
    "ModernNCAModel": "tabarena.models.modernnca.model",
    "NoriModel": "tabarena.models.nori.model",
    "Nori30MModel": "tabarena.models.nori.model",
    "OrionMSPModel": "tabarena.models.orionmsp.model",
    "PerpetualBoosterModel": "tabarena.models.perpetual_booster.model",
    "PrismBoostModel": "tabarena.models.prismboost.model",
    "RealMLPModel": "tabarena.models.realmlp.model",
    "RealTabPFNv25Model": "tabarena.models.tabpfnv2_5.model",
    "RefineICLModel": "tabarena.models.refineicl2.model",
    "SAPRPTOSSModel": "tabarena.models.sap_rpt_oss.model",
    "SeldonMiniModel": "tabarena.models.seldon.model",
    "SeldonModel": "tabarena.models.seldon.model",
    "TabDPTModel": "tabarena.models.tabdpt.model",
    "TabDPTTurboModel": "tabarena.models.tabdpt.model",
    "TabDPTv13Model": "tabarena.models.tabdpt.model",
    "TabFMModel": "tabarena.models.tabfm.model",
    "TabH2OModel": "tabarena.models.tabh2o.model",
    "TabICLModel": "tabarena.models.tabicl.model",
    "TabICLv2Model": "tabarena.models.tabicl.model",
    "TabLDMModel": "tabarena.models.tabldm.model",
    "TabMModel": "tabarena.models.tabm.model",
    "TabPackModel": "tabarena.models.tabpack.model",
    "TabPFN35FastModel": "tabarena.models.tabpfn_3_5.model",
    "TabPFN35Model": "tabarena.models.tabpfn_3_5.model",
    "TabPFN3Model": "tabarena.models.tabpfn_3.model",
    "TabPFNWideModel": "tabarena.models.tabpfnwide.model",
    "TabPOINTModel": "tabarena.models.tabpoint.model",
    "TabPFNv26Model": "tabarena.models.tabpfnv2_5.model",
    "TabSilModel": "tabarena.models.tabsil.model",
    "TabSTARv1p1Model": "tabarena.models.tabstar_v1p1.model",
    "TabSwiftModel": "tabarena.models.tabswift.model",
    "XRFMModel": "tabarena.models.xrfm.model",
}


def __getattr__(name: str):
    module_path = _LAZY_CLASSES.get(name)
    if module_path is None:
        raise AttributeError(f"module 'tabarena.models' has no attribute {name!r}")
    import importlib

    obj = getattr(importlib.import_module(module_path), name)
    globals()[name] = obj  # cache so subsequent lookups skip __getattr__
    return obj


# Names imported eagerly at the top of this module. Kept as a tuple so
# `__all__` can be derived alongside the lazy entries with one source of
# truth per surface (eager vs lazy).
_EAGER_EXPORTS = (
    "ModelInfo",
    "discover_models",
    "get_model_registry",
    "register_model_info",
)

# `__all__` is derived: any name added to `_LAZY_CLASSES` or `_EAGER_EXPORTS`
# is automatically part of the public surface. The `TYPE_CHECKING` block
# above still needs static `from … import …` lines so IDEs and static
# analysers can resolve lazy names — that's the one duplication we can't
# fold away.
__all__ = sorted({*_LAZY_CLASSES, *_EAGER_EXPORTS})  # noqa: PLE0605  # sorted() returns a valid list for __all__
