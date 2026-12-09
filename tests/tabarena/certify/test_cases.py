"""The cases of the element suites: real Data Foundry tasks on which every default element passes its suite."""

from __future__ import annotations

import pytest

from tabarena.certify import cases, toys
from tabarena.pipeline import DEFAULT_FEATURES, ContainerSample, DefaultValidation, PassOrResample
from tabarena.pipeline.checks import (
    check_feature_step,
    check_row_sampler,
    check_validation_splitter,
    check_weighting,
    steps_of,
)

STEP_CASES = {
    "types": ["regression", "mixed"],
    "text": ["mixed"],
    "datetime": ["mixed"],
    "smiles": ["smiles"],
    "spectrum": ["spectrum"],
    "group_context": ["group_context", "past_context"],
}
"""Per default feature step: the cases that hold a column it consumes."""


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    return cases.case_tasks(tmp_path_factory.mktemp("cases"))


def test_the_cases_state_what_a_default_element_reads(tasks):
    info = {name: task.info for name, task in tasks.items()}
    assert info["budget"].row_budget.train == 600
    assert info["grouped"].column_roles.group_labels == "per_group"
    assert info["temporal"].column_roles.gap == 5
    assert info["weighted"].column_roles.sample_weight == toys.WEIGHT
    assert (info["mixed"].columns("text"), info["mixed"].columns("datetime")) == (["text"], ["when"])
    assert info["smiles"].columns("smiles") == [toys.SMILES]
    (spectrum,) = info["spectrum"].special
    assert (spectrum.technique, spectrum.state, len(spectrum.columns)) == ("mass_spectrometry", "raw", 24)
    assert info["spectrum"].columns("spectrum") == list(spectrum.columns)
    assert (info["group_context"].grouping_context, info["past_context"].grouping_context) == ("all_rows", "past_rows")
    past = cases.train_cases({"past": tasks["past_context"]})[0]
    # the group is no feature; the time that orders its rows is one, as it is known when a row is predicted
    assert past.time.name == toys.STEP and toys.STEP in past.X.columns and toys.GROUP not in past.X.columns
    assert set(STEP_CASES) == {name for name, _ in DEFAULT_FEATURES.steps}


@pytest.mark.parametrize(("name", "case"), [(name, case) for name, held in STEP_CASES.items() for case in held])
def test_a_default_feature_step_passes_its_suite_on_a_case_that_holds_its_columns(tasks, name, case):
    if name == "smiles":
        pytest.importorskip("rdkit")
    # the suite fails when the case has no column the step consumes
    check_feature_step(DEFAULT_FEATURES[name], cases.train_cases({case: tasks[case]}))


def test_every_default_feature_step_passes_its_suite_on_all_cases(tasks):
    pytest.importorskip("rdkit")
    for step in steps_of(DEFAULT_FEATURES):
        check_feature_step(step, cases.train_cases(tasks))


def test_the_other_default_elements_pass_their_suites_on_the_cases(tasks):
    check_row_sampler(ContainerSample(), cases.sampler_cases(tasks))
    check_validation_splitter(DefaultValidation(), cases.train_cases(tasks))
    check_weighting(PassOrResample(), cases.weighting_cases(tasks))
