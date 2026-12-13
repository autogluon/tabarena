from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
from autogluon.common.features.types import (
    R_BOOL,
    R_CATEGORY,
    R_OBJECT,
    S_DATETIME_AS_OBJECT,
    S_IMAGE_BYTEARRAY,
    S_IMAGE_PATH,
    S_TEXT,
    S_TEXT_SPECIAL,
)
from autogluon.features import BulkFeatureGenerator, IdentityFeatureGenerator
from autogluon.features.generators.category import CategoryFeatureGenerator

from tabarena.legacy.benchmark.preprocessing.text_feature_generators import (
    TextEmbeddingDimensionalityReductionFeatureGenerator,
)


class ModelSpecificFeatureGenerator(BulkFeatureGenerator):
    """A ``BulkFeatureGenerator`` renamed only so its logs read clearly.

    Behaviourally identical to ``BulkFeatureGenerator``; the subclass exists so the
    model-specific preprocessing logs ``Fitting ModelSpecificFeatureGenerator...`` instead of the
    generic ``Fitting BulkFeatureGenerator...`` (the logged name is the class name).
    """


class TabArenaModelSpecificPreprocessing:
    """Model-specific preprocessing.

    Applies two transformations on top of the model-agnostic feature generator:

    1. **Ordinal encoding** — ``CategoryFeatureGenerator`` maps ``R_CATEGORY``
       features to integer codes.  This step is deliberately absent from
       ``TabArenaModelAgnosticPreprocessing`` so that model classes that natively
       support categoricals (e.g. LightGBM, CatBoost) can decide how to consume
       them; model classes that require integers receive them here.

    2. **Text-embedding dimensionality reduction** —
       ``TextEmbeddingDimensionalityReductionFeatureGenerator`` compresses
       ``S_TEXT_EMBEDDING`` / ``S_TEXT_SPECIAL`` features with per-source-column
       PCA, keeping components that explain 99 % of variance (≤ 30 per group).
       All other features are passed through unchanged by ``IdentityFeatureGenerator``.
    """

    hp_key_kwargs: str = "ag.model_specific_feature_generator_kwargs"
    use_pca: bool = False

    @staticmethod
    def add_to_hyperparameters(hyperparameters: dict, verbosity: int = 2) -> dict:
        """Inject the model-specific preprocessing into a *single model's* parameter dict.

        ``hyperparameters`` is the parameter dict for **one model** (e.g. ``{}`` for
        LightGBM with default settings).

        The returned dict gains the ``ag.model_specific_feature_generator_kwargs``
        key recognised by AutoGluon's ``AbstractModel``.  Callers that use
        ``TabularPredictor`` directly should therefore wrap the result themselves::

            gbm_params = TabArenaModelSpecificPreprocessing.add_to_hyperparameters({})
            predictor.fit(train_data, hyperparameters={"GBM": gbm_params})

        Inside the TabArena experiment framework (``AGSingleWrapper``) this wrapping
        happens automatically.

        ``verbosity`` is applied to both the model-specific feature generators and to the
        ``BulkFeatureGenerator`` AutoGluon wraps them in (via ``init_kwargs``). The latter
        matters: without it AutoGluon defaults that wrapper to ``verbosity=0``, which
        silences the model-specific preprocessing logs even when the logger is at INFO — so
        the model-specific step would never log while the model-agnostic one does. With the
        default ``2`` it logs whenever the (AutoGluon) logger is at INFO, like every other
        feature generator.
        """
        hyperparameters = deepcopy(hyperparameters)
        hp_key_kwargs = TabArenaModelSpecificPreprocessing.hp_key_kwargs
        # `init_kwargs` sets the verbosity of the BulkFeatureGenerator AutoGluon wraps the
        # model-specific generators in (see AbstractModel._get_preprocessor_single).
        preprocessor_params = {
            "feature_generators": [
                TabArenaModelSpecificPreprocessing.get_model_specific_generator(verbosity=verbosity)
            ],
            "init_kwargs": {"verbosity": verbosity},
        }
        # That wrapper passes through every input feature missing from its output. This keeps
        # features no inner generator consumes (e.g. raw text or image paths), but would also
        # re-add the text embeddings replaced by PCA, so `passthrough_types` excludes those.
        passthrough_types = TabArenaModelSpecificPreprocessing.get_passthrough_types()
        if passthrough_types is not None:
            preprocessor_params["passthrough_types"] = passthrough_types

        if hp_key_kwargs not in hyperparameters:
            hyperparameters[hp_key_kwargs] = preprocessor_params
        elif (
            isinstance(hyperparameters[hp_key_kwargs], dict)
            and "feature_generators" not in hyperparameters[hp_key_kwargs]
        ):
            hyperparameters[hp_key_kwargs].update(preprocessor_params)
        else:
            if isinstance(hyperparameters[hp_key_kwargs], dict):
                hyperparameters[hp_key_kwargs] = [hyperparameters[hp_key_kwargs]]
            hyperparameters[hp_key_kwargs] = [preprocessor_params, *hyperparameters[hp_key_kwargs]]
        return hyperparameters

    @staticmethod
    def get_passthrough_types() -> dict | None:
        """Return the ``passthrough_types`` for AutoGluon's wrapper around the model-specific generator.

        ``None`` passes through all input features missing from the output. With PCA, the text
        embeddings it consumes are excluded, as otherwise the raw embeddings would be kept next to
        their PCA components.
        """
        if TabArenaModelSpecificPreprocessing.use_pca:
            return TextEmbeddingDimensionalityReductionFeatureGenerator.get_infer_features_in_args_to_drop()
        return None

    @staticmethod
    def get_model_specific_generator(verbosity: int = 2) -> list:
        """Return a BulkFeatureGenerator that ordinal-encodes and reduces text embeddings.

        The three parallel generators inside the bulk group cover the full feature space:

        * ``CategoryFeatureGenerator`` — ordinal-encodes ``R_CATEGORY`` features.
        * ``IdentityFeatureGenerator`` — passes every other feature through (numerics,
          bools, raw text, datetime-derived), excluding text embeddings/specials handled
          by the DR generator below.
        * ``TextEmbeddingDimensionalityReductionFeatureGenerator`` — PCA-reduces
          ``S_TEXT_EMBEDDING`` / ``S_TEXT_SPECIAL`` features, grouped by source column.
        """
        # TODO: figure out how to more easily pass IdentityFeatureGenerator / dont drop other columns.

        generators = [
            [
                # The other features are consumed, and thus can be dropped.
                IdentityFeatureGenerator(
                    infer_features_in_args=NoCatAsStringCategoryFeatureGenerator.get_infer_features_in_args_to_drop(),
                ),
                NoCatAsStringCategoryFeatureGenerator(),
            ],
        ]
        if TabArenaModelSpecificPreprocessing.use_pca:
            generators.append(
                [
                    IdentityFeatureGenerator(
                        infer_features_in_args=TextEmbeddingDimensionalityReductionFeatureGenerator.get_infer_features_in_args_to_drop(),
                    ),
                    TextEmbeddingDimensionalityReductionFeatureGenerator(),
                ],
            )

        bulk_kwargs = dict(
            generators=generators,
            verbosity=verbosity,
        )

        return [(ModelSpecificFeatureGenerator, bulk_kwargs)]


class NoCatAsStringCategoryFeatureGenerator(CategoryFeatureGenerator):
    """CategoryFeatureGenerator that does not treat each string column as a category.

    CategoryFeatureGenerator that preserves unseen categories to be handled by
    the downstream model instead of setting them to NaN.
    """

    def __init__(self, **kwargs) -> None:
        # Disable memory minimization to keep the original cat dtypes and pass them to the model
        # This avoids issues where we have to count up for unseen categories and leave it to the model to handle.
        kwargs.pop("minimize_memory", None)
        super().__init__(minimize_memory=False, **kwargs)

    def _fit_transform(self, X: pd.DataFrame, **kwargs) -> tuple[pd.DataFrame, dict]:
        X, type_group_map_special = super()._fit_transform(X=X, **kwargs)

        text_as_category_features = type_group_map_special.pop("text_as_category", None)
        X = X.drop(columns=text_as_category_features) if text_as_category_features else X

        return X, type_group_map_special

    def _generate_category_map(self, X: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        from autogluon.common.features.types import S_TEXT

        # Remove text features from input to cat maker
        # (Only a sanity check, should be removed from input)
        type_group_map_special = self.feature_metadata_in.type_group_map_special
        if S_TEXT in type_group_map_special:
            text_features = type_group_map_special[S_TEXT]
            X = X.drop(columns=text_features)
            self._remove_features_in(text_features)

        return super()._generate_category_map(X=X)

    def _generate_features_category(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.features_in:
            X_category = dict()
            if self.category_map is not None:
                for column, column_map in self.category_map.items():
                    X_category[column] = self._encode_column(X[column], column_map)
                X_category = pd.DataFrame(X_category, index=X.index)
                if self._fillna_map is not None:
                    for column, col_fill in self._fillna_map.items():
                        X_category[column] = X_category[column].fillna(col_fill)
        else:
            X_category = pd.DataFrame(index=X.index)
        return X_category

    @staticmethod
    def _encode_column(col_values: pd.Series, column_map: pd.Index) -> pd.Categorical:
        """The column as a categorical over the train-time categories, unseen values appended.

        Non-NaN values absent from `column_map` are kept as extra categories, in order of first
        appearance. A column that already is categorical is read through its codes, so no value
        is hashed or converted.
        """
        known = set(column_map)
        if isinstance(col_values.dtype, pd.CategoricalDtype):
            codes = col_values.cat.codes.to_numpy()
            present = np.asarray(col_values.cat.categories)[pd.unique(codes[codes >= 0])]
            unseen_vals = [value for value in present.tolist() if value not in known]
            if not unseen_vals:
                return col_values.cat.set_categories(column_map).array
            cats = pd.Index(list(column_map) + unseen_vals, dtype=object)
            return pd.Categorical(col_values.astype(object), categories=cats)
        is_unseen = col_values.notna() & ~col_values.astype(object).isin(known)
        if is_unseen.any():
            col_values = col_values.astype(object)
            unseen_vals = col_values[is_unseen].unique().tolist()
            cats = pd.Index(list(column_map) + unseen_vals, dtype=object)
        else:
            cats = column_map
        return pd.Categorical(col_values, categories=cats)

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return {
            "valid_raw_types": [R_OBJECT, R_CATEGORY, R_BOOL],
            # Filter more than normally, as we also have text preprocessing
            # and we don't want to encode text-object columns.
            "invalid_special_types": [
                S_DATETIME_AS_OBJECT,
                S_IMAGE_PATH,
                S_IMAGE_BYTEARRAY,
                S_TEXT,
                S_TEXT_SPECIAL,
            ],
        }

    @staticmethod
    def get_infer_features_in_args_to_drop() -> dict:
        return {"invalid_raw_types": [R_OBJECT, R_CATEGORY, R_BOOL]}
