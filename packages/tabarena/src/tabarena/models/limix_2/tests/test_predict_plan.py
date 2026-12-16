from __future__ import annotations

import itertools

import pytest

from tabarena.models.limix_2.model import (
    LIMIX2_FORWARD_CELLS,
    LIMIX2_MAX_TEST_BATCH_SIZE,
    LIMIX2_MIN_ESTIMATORS,
    LIMIX2_MIN_ROWS,
    LIMIX2_PREDICT_SHARE,
    LIMIX2_TEST_BATCH_SIZE,
    limix2_predict_plan,
    limix2_predict_seconds,
    limix2_query_chunks,
    limix2_test_batch,
)


def test_a_narrow_table_takes_larger_batches_within_the_forward_cells():
    assert limix2_test_batch(30_000, 24) == LIMIX2_MAX_TEST_BATCH_SIZE
    assert limix2_test_batch(30_000, 108) == LIMIX2_FORWARD_CELLS // 108 - 30_000
    assert limix2_test_batch(30_000, 246) == LIMIX2_TEST_BATCH_SIZE  # no room: the smallest batch


@pytest.mark.parametrize(
    ("n_train", "n_rows", "n_cols", "task_type", "measured"),
    [
        (1_000_000, 30_000, 17, "Classification", 9_330),  # duolingo_spaced_repetition_recall_1m, 500k query rows
        (1_000_000, 30_000, 246, "Classification", 72_937),  # amex_non_iid_1m, 7 of 32 members in 4.4 h
        (1_000_000, 30_000, 24, "Regression", 23_174),  # ashrae_great_energy_predictor_iii_1m, 22 of 32
    ],
)
def test_the_cost_at_a_batch_of_4096_is_what_the_first_trial_measured(n_train, n_rows, n_cols, task_type, measured):
    at_4096 = limix2_predict_seconds(500_000, n_rows, n_cols, members=32, task_type=task_type)
    batch = limix2_test_batch(n_rows, n_cols)
    at_4096 *= ((n_rows + 4096) / 4096) / ((n_rows + batch) / batch)
    assert at_4096 == pytest.approx(measured, rel=0.15)


LIMIT = 14_400  # the predict limit of the first TabArena-v0.2 trial


def test_a_plan_keeps_the_table_that_is_within_the_time():
    plan = limix2_predict_plan(12_839, 12_839, 500, members=32, task_type="Regression", limit_s=LIMIT)
    assert plan == (32, 12_839, 500)
    # 500k query rows on 30k x 24: larger batches alone bring it within the time
    plan = limix2_predict_plan(1_000_000, 30_000, 24, members=32, task_type="Regression", limit_s=LIMIT)
    assert plan == (32, 30_000, 24)


def test_a_longer_limit_cuts_less_and_stated_members_are_kept():
    short = limix2_predict_plan(1_000_000, 30_000, 246, members=32, task_type="Classification", limit_s=LIMIT)
    long = limix2_predict_plan(1_000_000, 30_000, 246, members=32, task_type="Classification", limit_s=4 * LIMIT)
    assert long[0] >= short[0] and long[1] >= short[1]
    members, rows, _ = limix2_predict_plan(
        1_000_000, 30_000, 246, members=32, task_type="Classification", limit_s=LIMIT, keep_members=True
    )
    assert members == 32 and rows < 30_000


@pytest.mark.parametrize(
    ("n_train", "n_rows", "n_cols", "task_type"),
    [
        (1_000_000, 30_000, 246, "Classification"),
        (1_000_000, 30_000, 108, "Regression"),
        (804_162, 20_000, 500, "Classification"),
    ],
)
def test_a_plan_cuts_members_then_rows_then_columns_to_the_time(n_train, n_rows, n_cols, task_type):
    members, rows, cols = limix2_predict_plan(n_train, n_rows, n_cols, members=32, task_type=task_type, limit_s=LIMIT)
    n_query = min(500_000, n_train // 2)
    seconds = limix2_predict_seconds(n_query, rows, cols, members=members, task_type=task_type)
    assert seconds <= LIMIX2_PREDICT_SHARE * LIMIT
    assert members >= LIMIX2_MIN_ESTIMATORS and rows >= min(n_rows, LIMIX2_MIN_ROWS)
    assert rows == n_rows or members == LIMIX2_MIN_ESTIMATORS  # rows go only once members are at their floor
    assert cols == n_cols or rows == min(n_rows, LIMIX2_MIN_ROWS)  # columns only once rows are at theirs


def test_query_chunks_are_whole_batches_and_cover_every_row():
    parts = limix2_query_chunks(500_000, 65_536)
    assert all((p.stop - p.start) % 65_536 == 0 for p in parts[:-1])
    assert parts[0].start == 0 and parts[-1].stop == 500_000
    assert all(a.stop == b.start for a, b in itertools.pairwise(parts))
    assert limix2_query_chunks(10, 4096) == [slice(0, 10)]


def test_the_predict_sizing_is_a_fallback_step():
    from tabarena.method.registry import build, fallback_steps

    assert build("LimiX-2-1016", 0).hyperparameters == {}  # native: the caps alone, batches of 4096
    assert fallback_steps("LimiX-2-1016") == 2
    assert build("LimiX-2-1016", 0, fallback=1).hyperparameters == {"plan_predict": True, "max_members": 16}
    assert build("LimiX-2-1016", 0, fallback=2).hyperparameters == {
        "plan_predict": True,
        "predict_share": 0.5,
        "max_members": 8,
    }


def test_a_smaller_share_cuts_more():
    args = (1_000_000, 30_000, 108)
    wide = limix2_predict_plan(*args, members=32, task_type="Regression", limit_s=LIMIT)
    tight = limix2_predict_plan(*args, members=32, task_type="Regression", limit_s=LIMIT, share=0.5)
    assert tight[0] <= wide[0] and tight[1] <= wide[1] and tight != wide
    assert limix2_predict_seconds(500_000, *tight[1:], members=tight[0], task_type="Regression") <= 0.5 * LIMIT


def test_the_output_coding_counts_its_sub_estimators():
    pytest.importorskip("tabpfn_extensions")
    from tabarena.models.limix_2.model import limix2_ecoc_passes

    assert limix2_ecoc_passes(None, 10) == limix2_ecoc_passes(10, 10) == 1
    assert limix2_ecoc_passes(11, 10) == 8  # force_2020


def test_a_plan_counts_every_prediction_of_the_output_coding():
    """force_2020 (11 classes, 30k x 76 after the caps): one prediction fits the time, its 8 sub-estimators do not."""
    from tabarena.models.limix_2.model import limix2_predict_plan, limix2_predict_seconds

    one = limix2_predict_plan(973_462, 30_000, 76, members=32, task_type="Classification", limit_s=14_400)
    assert one == (32, 30_000, 76)
    members, rows, cols = limix2_predict_plan(
        973_462, 30_000, 76, members=32, task_type="Classification", limit_s=14_400, passes=8
    )
    assert (members, cols) == (8, 76)
    assert rows < 30_000
    seconds = limix2_predict_seconds(486_731, rows, cols, members=members, task_type="Classification", passes=8)
    assert seconds <= 0.75 * 14_400
