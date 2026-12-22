from __future__ import annotations

import numpy as np
import pandas as pd


def test_unsigned_categories_become_int64_with_the_same_codes_and_values():
    from tabarena.models.seldon.model import signed_categories

    values = pd.Series(np.array([3, 1, 2, 3, 94], dtype="uint32"))
    X = pd.DataFrame(
        {
            "level": pd.Categorical(values),
            "name": pd.Categorical(["a", "b", "a", "c", "b"]),
            "num": np.arange(5, dtype="float32"),
        }
    )
    assert X["level"].cat.categories.dtype == "uint32"  # as the categories of cooking_time_1m reach the model
    out = signed_categories(X)
    assert out["level"].cat.categories.dtype == "int64"
    np.testing.assert_array_equal(out["level"].cat.codes, X["level"].cat.codes)
    assert out["level"].astype("int64").tolist() == [3, 1, 2, 3, 94]
    pd.testing.assert_series_equal(out["name"], X["name"])
    pd.testing.assert_series_equal(out["num"], X["num"])
    assert signed_categories(X[["name", "num"]]) is not None


def test_a_category_tensor_of_the_cast_categories_is_signed():
    """The library makes the category values a tensor of their dtype; after the cast it is int64, which CUDA indexes."""
    import torch

    X = pd.DataFrame({"level": pd.Categorical(np.array([5, 7, 5], dtype="uint32"))})
    from tabarena.models.seldon.model import signed_categories

    categories = signed_categories(X)["level"].cat.categories.to_numpy()
    assert torch.from_numpy(categories).dtype == torch.int64
