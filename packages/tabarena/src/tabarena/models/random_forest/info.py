from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.random_forest.hpo import gen_randomforest
from tabarena.models.random_forest.model import RFModel

random_forest_descriptor = ModelDescriptor(
    display_name="RandomForest",
    compute="cpu",
    is_bag=True,
    reference_url="https://link.springer.com/article/10.1023/A:1010933404324",
    organization="scikit-learn",
    license="BSD-3-Clause",
    date_introduced="2001-10",
)

random_forest_method_metadata = random_forest_descriptor.method_metadata(
    method="RandomForest",
    suite="tabarena-2025-06-12",
    ag_key="RF",
    config_default="RandomForest_c1_BAG_L1",
    cache_type="s3",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache", "upload_as_public": True},
    date="2025-06-12",
    # FIXME: technically baselines are not verified
)


random_forest_info = ModelInfo(
    model_cls=RFModel,
    search_space=gen_randomforest,
    method_metadata=random_forest_method_metadata,
)
