"""The core splits of TabArena-v0.2: the rule per dataset, the committed counts and the splits that reads them."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bencheval.split_allocation import cost_weighted_path
from tabarena.contexts.tabarena_v0pt2 import TabArenaV0pt2Alpha
from tabarena.contexts.tabarena_v0pt2.core import CORE_COUNTS, CoreRule, load_counts, main, write_counts
from tabarena.contexts.tabarena_v0pt2.splits import core_splits
from tests.tabarena.contexts.test_tabarena_v0pt2 import context  # noqa: F401  (fixture)


def test_a_dataset_keeps_the_floor_and_at_most_its_splits():
    rule = CoreRule(floor=3, price=1e-3, complete_repeats=False)
    assert rule.count(sigma=0.0, hours=1.0, available=60) == 3
    assert rule.count(sigma=0.0, hours=1.0, available=2) == 2
    assert rule.count(sigma=1.0, hours=1e-9, available=9) == 9


def test_the_count_grows_with_the_noise_and_falls_with_the_cost():
    rule = CoreRule(floor=3, price=3e-4, complete_repeats=False)
    counts = [rule.count(sigma=s, hours=0.1, available=60) for s in (0.05, 0.1, 0.2, 0.4)]
    assert counts == sorted(counts) and counts[0] < counts[-1]
    counts = [rule.count(sigma=0.2, hours=h, available=60) for h in (0.01, 0.1, 1.0, 10.0)]
    assert counts == sorted(counts, reverse=True) and counts[0] > counts[-1]


def test_the_count_stops_where_one_more_split_removes_less_than_the_price():
    rule = CoreRule(floor=1, price=1e-3, complete_repeats=False)
    sigma, hours = 0.2, 0.5
    n = rule.count(sigma=sigma, hours=hours, available=100)
    assert sigma**2 / (n * (n + 1) * hours) < rule.price <= sigma**2 / ((n - 1) * n * hours)


def test_complete_repeats_round_up_and_stay_within_the_splits():
    rule = CoreRule(floor=3, price=3e-4, complete_repeats=True)
    raw = CoreRule(floor=3, price=3e-4, complete_repeats=False)
    for sigma in (0.05, 0.12, 0.25):
        n = raw.count(sigma=sigma, hours=0.05, available=60, folds_per_repeat=3)
        rounded = rule.count(sigma=sigma, hours=0.05, available=60, folds_per_repeat=3)
        assert rounded % 3 == 0 and n <= rounded < n + 3
    assert rule.count(sigma=0.25, hours=0.0001, available=8, folds_per_repeat=3) == 8


def test_the_rule_is_the_stopping_point_of_the_greedy_path():
    """At the total the rule reaches, core2k's greedy path from the same floor gives every dataset the same count."""
    rng = np.random.default_rng(0)
    sigma = dict(zip("abcdefgh", rng.uniform(0.05, 0.3, 8), strict=True))
    hours = dict(zip("abcdefgh", rng.uniform(0.01, 5, 8), strict=True))
    rule = CoreRule(floor=3, price=2e-4, complete_repeats=False)
    counts = {d: rule.count(sigma[d], hours[d], 30) for d in sigma}
    path = cost_weighted_path(
        dict.fromkeys(sigma, 3), {d: [hours[d]] * 30 for d in sigma}, sigma, [sum(counts.values())]
    )
    assert path[sum(counts.values())] == counts


def _results(noise: dict[str, float], splits: int = 6, methods: int = 5, folds: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    cells, entries = [], []
    for d, scale in noise.items():
        for split in range(splits):
            cells.append({"dataset": d, "repeat": split // folds, "outer_fold": split % folds, "fold": split})
            for m in range(methods):
                error = m + rng.normal(0, scale)
                entries.append(
                    {
                        "dataset": d,
                        "fold": split,
                        "method": f"M{m} (default)",
                        "base_method": f"M{m}",
                        "variant": "default",
                        "metric_error": error,
                        "time_to_deploy_s": 60.0,
                        "time_infer_s": 30.0,
                    }
                )
    return pd.DataFrame(entries), pd.DataFrame(cells)


def test_counts_read_the_noise_and_the_compute_of_the_entries():
    entries, cells = _results({"steady": 0.0, "noisy": 10.0}, splits=30)
    table = CoreRule(floor=3, price=1e-3).counts(entries, cells).set_index("dataset")
    assert table.loc["steady", "rank_noise"] == 0 and table.loc["steady", "core"] == 3
    assert table.loc["noisy", "core"] > 3 and table.loc["noisy", "core"] % 3 == 0
    assert table.loc["noisy", "hours_per_split"] == pytest.approx(5 * 90 / 3600)
    assert set(table["splits"]) == {30} and set(table["folds_per_repeat"]) == {3}


def test_counts_need_every_method_on_every_split():
    entries, cells = _results({"a": 1.0})
    with pytest.raises(ValueError, match="need every method on every split"):
        CoreRule().counts(entries.iloc[1:], cells)
    with pytest.raises(ValueError, match="need every method on every split"):
        CoreRule().counts(entries[entries.fold != 2], cells)


def test_a_new_dataset_adds_its_count_and_leaves_the_others(tmp_path):
    path, rule = tmp_path / "core.json", CoreRule()
    entries, cells = _results({"a": 1.0, "b": 2.0})
    assert write_counts(rule.counts(entries, cells), rule, methods=["M0"], release="r", path=path) == ["a", "b"]
    known = json.loads(path.read_text())
    known["datasets"]["a"]["core"] = 6
    path.write_text(json.dumps(known))
    entries, cells = _results({"a": 0.0, "c": 1.0}, seed=1)
    assert write_counts(rule.counts(entries, cells), rule, methods=["M0"], release="r", path=path) == ["c"]
    assert load_counts(path)["a"] == 6 and set(load_counts(path)) == {"a", "b", "c"}
    with pytest.raises(ValueError, match="recompute all"):
        write_counts(rule.counts(entries, cells), CoreRule(price=1e-3), methods=["M0"], release="r", path=path)
    write_counts(rule.counts(entries, cells), rule, methods=["M0"], release="r", path=path, recompute=True)
    assert set(load_counts(path)) == {"a", "c"}


class ToyConfig:
    core = CoreRule()
    release = "r"

    @classmethod
    def core_methods(cls):
        return {f"M{m}": None for m in range(5)}


def test_the_command_counts_the_core_roster_of_the_config_from_saved_entries(tmp_path, capsys):
    entries, cells = _results({"a": 1.0, "b": 0.0})
    other = entries.assign(base_method="Other", method="Other (default)", metric_error=0.0)
    pd.concat([entries, other]).to_parquet(tmp_path / "entries.parquet")
    cells.to_parquet(tmp_path / "cells.parquet")
    out = tmp_path / "core.json"
    args = [
        "--config",
        f"{__name__}:ToyConfig",
        "--entries",
        str(tmp_path / "entries.parquet"),
        "--cells",
        str(tmp_path / "cells.parquet"),
        "--write",
        "--path",
        str(out),
    ]
    assert main(args) == 0
    assert set(load_counts(out)) == {"a", "b"}
    assert json.loads(out.read_text())["datasets"]["a"]["methods"] == "M0,M1,M2,M3,M4"
    assert "wrote the counts of 2 datasets" in capsys.readouterr().out


def test_the_committed_counts_follow_the_rule_of_the_config():
    committed = json.loads(CORE_COUNTS.read_text())
    rule = TabArenaV0pt2Alpha.core
    assert CoreRule(**committed["rule"]) == rule
    for name, row in committed["datasets"].items():
        assert row["core"] == rule.count(
            row["rank_noise"], row["hours_per_split"], row["splits"], row["folds_per_repeat"]
        ), name
        assert min(rule.floor, row["splits"]) <= row["core"] <= row["splits"]


def test_the_core_subset_keeps_the_first_splits_by_repeat_and_fold(context):  # noqa: F811
    spec = context.specs()["toy_reg"]
    full = context.split_set("full").pairs(spec)
    assert core_splits({"toy_reg": 2}).pairs(spec) == full[:2]
    assert core_splits({"toy_reg": 9}).pairs(spec) == full
    with pytest.raises(KeyError, match="no core split count"):
        core_splits({}).pairs(spec)
    with pytest.raises(KeyError, match="no core split count"):
        context.split_set("core").pairs(spec)
