"""A result store read through a ledger: entrants stored apart, entrants with a scope, and the comparison."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from tabarena.contexts.tabarena_v0pt2 import AS_METHOD, TabArenaV0pt2Alpha
from tabarena.contexts.tabarena_v0pt2.dataset_subsets import build_facts, measure_release, write_facts
from tabarena.contexts.tabarena_v0pt2.ledger import Answer, Decision, Entrant, Ledger, LedgerError, Run
from tabarena.contexts.tabarena_v0pt2.ledger.__main__ import main
from tabarena.contexts.tabarena_v0pt2.ledger.model import Scope
from tabarena.contexts.tabarena_v0pt2.ledger.read import Reader, changes
from tabarena.contexts.tabarena_v0pt2.ledger.report import entrant_status, run_status, version_notes
from tabarena.pipeline import GroupKey, Temperature
from tabarena.run import RunEnv, run_item
from tabarena.store import ResultStore, pack, upload, write_references
from tabarena.store.folder import folder_bucket
from tests.tabarena.store.conftest import host
from tests.tabarena.store.helpers import ARENA, RELEASE, register_toys, release

DATASETS = ("toy_binary", "toy_multi", "toy_reg")
SYSTEM, FIRST, NEW = "ToySystem@2026-01-01", "ToyCalibrated@2026-01-01", "ToyTuned@2026-01-07"
ON_MULTI, ON_REG, UNRUN = "ToyCalibrated@2026-01-05", "ToyCalibrated@2026-01-06", "ToyCalibrated@2026-01-08"
CALIBRATED = Temperature(min_rows=50)
SCOPES = (
    Scope("multi", "the multiclass task", lambda spec: spec.name == "toy_multi"),
    Scope("reg", "the regression task", lambda spec: spec.name == "toy_reg"),
)


def _ledger() -> Ledger:
    on = {"calibration": CALIBRATED}
    entrants = (
        Entrant(SYSTEM, version="1", validation=AS_METHOD),
        Entrant(FIRST, version="1", validation=AS_METHOD),
        Entrant(ON_MULTI, "1", AS_METHOD, parent=FIRST, note="calibrated", pipeline=on, scope="multi"),
        Entrant(ON_REG, "1", AS_METHOD, parent=FIRST, note="calibrated", pipeline=on, scope="reg"),
        Entrant(NEW, version="1", validation=AS_METHOD),
        Entrant(UNRUN, "1", AS_METHOD, parent=FIRST, note="calibrated", pipeline=on, scope="multi"),
    )
    runs = (
        Run("first", "datasets", "How do the toys do?", (SYSTEM, FIRST, NEW), subset="full"),
        Run("on-multi", "model", "What does a calibration add?", (ON_MULTI,), subset="full"),
        Run("on-reg", "model", "What does a calibration add?", (ON_REG,), subset="full"),
        Run("on-unrun", "model", "What does a calibration add?", (UNRUN,), subset="full"),
    )
    decisions = (Decision("2026-01-01", "choose", (SYSTEM, FIRST), evidence="the first run"),)
    return Ledger(entrants, runs, decisions, SCOPES)


@pytest.fixture(scope="module")
def read(tmp_path_factory):
    """Three toy methods on every split under their own keys, as the config runs them (without a calibration),
    and two runs of entrants with one, stored apart.
    """
    tmp = tmp_path_factory.mktemp("ledger")
    with pytest.MonkeyPatch.context() as monkeypatch:
        register_toys()
        release(tmp, monkeypatch)
        ledger = _ledger()
        monkeypatch.setattr(TabArenaV0pt2Alpha, "ledger", ledger)
        monkeypatch.setattr(TabArenaV0pt2Alpha, "roster", ledger.roster())
        monkeypatch.setattr(TabArenaV0pt2Alpha, "release", RELEASE)
        monkeypatch.setattr(TabArenaV0pt2Alpha, "subset", "full")
        monkeypatch.setattr(TabArenaV0pt2Alpha, "reference", ("ToySystem (default)",))
        for name in ("first", "on-multi", "on-reg"):
            settings = TabArenaV0pt2Alpha.settings(run=name)
            batch = settings.plan(settings.context(certificates=tmp / "certificates"), uncertified="a test")
            assert {item.study_name for item in batch.items} == {"" if name == "first" else name}
            for item in batch.items:
                run_item(item, env=RunEnv(out=tmp / "items", scratch=tmp / "scratch"))
            if name == "first":
                for method in settings.roster:
                    host(tmp, method, name=method)
                continue
            pack(tmp / "items" / "ToyCalibrated", tmp / f"packed-{name}", study=name)
            upload(tmp / f"packed-{name}", arena=ARENA, method="ToyCalibrated", bucket=folder_bucket(tmp / "bucket"))
        write_references(RELEASE, tmp / "bucket", datasets=list(DATASETS))
        yield Reader(TabArenaV0pt2Alpha, ResultStore(tmp / "bucket", ARENA))


def test_the_first_entrant_of_a_method_holds_its_keys_and_a_later_one_is_stored_under_its_run(read):
    ledger = read.ledger
    assert [ledger.apart(found) for found in (SYSTEM, FIRST, ON_MULTI, NEW)] == [False, False, True, False]
    assert (ledger.study_of(FIRST), ledger.study_of(ON_MULTI), ledger.study_of(ON_REG)) == ("", "on-multi", "on-reg")
    assert read.side(ON_MULTI).study == "on-multi" and read.side(FIRST).study == ""
    settings = TabArenaV0pt2Alpha.settings(run="on-multi")
    assert (settings.study, settings.apart) == ("on-multi", True)
    assert settings.dataset_names(read.context()) == ["toy_multi"], "the datasets of its scope alone"
    assert TabArenaV0pt2Alpha.pipeline() == {"calibration": None, "decision": None}
    assert settings.overrides("ToyCalibrated") == {"calibration": CALIBRATED, "decision": None}
    assert TabArenaV0pt2Alpha.settings(run="first").study == "", "a first entrant runs under its own keys"
    assert TabArenaV0pt2Alpha.method_pipeline("ToyCalibrated") == TabArenaV0pt2Alpha.pipeline()


def test_an_entrant_with_a_scope_reads_its_own_results_inside_it_and_its_parents_outside(read):
    assert read.own_datasets(ON_MULTI) == ["toy_multi"] and read.own_datasets(FIRST) == list(DATASETS)
    state = read.state(ON_MULTI)
    assert (state.state, state.planned, state.missing) == ("complete", 9, 0)
    entries, parent = read.entries(ON_MULTI), read.entries(FIRST)
    assert set(entries.method) == {"ToyCalibrated (default)"} and len(entries) == 9
    holds = entries.groupby("dataset").entrant.unique().map(list).to_dict()
    assert holds == {"toy_binary": [FIRST], "toy_multi": [ON_MULTI], "toy_reg": [FIRST]}
    at = ["dataset", "fold"]
    mine, theirs = entries.set_index(at).metric_error.astype(float), parent.set_index(at).metric_error.astype(float)
    outside = mine.index.get_level_values("dataset") != "toy_multi"
    assert (mine[outside] == theirs.reindex(mine.index)[outside]).all()
    assert (mine[~outside] != theirs.reindex(mine.index)[~outside]).any(), "the calibration changes a log loss"


def test_an_entrant_with_a_scope_is_read_as_one_with_its_parent_when_both_run_one_version(read):
    assert read.scope_faults(FIRST) == [] and read.scope_faults(ON_MULTI) == [] and read.scope_faults(ON_REG) == []
    entries = read.entries(ON_REG)
    holds = entries.groupby("dataset").entrant.unique().map(list).to_dict()
    assert holds == {"toy_binary": [FIRST], "toy_multi": [FIRST], "toy_reg": [ON_REG]}
    assert read.scope_faults(UNRUN) == []
    (why,) = read.why_not(UNRUN)
    assert why.startswith("Its results are incomplete"), "its run has no upload"

    other = Entrant("ToyCalibrated@2026-01-09", "2", AS_METHOD, parent=FIRST, scope="multi")
    ledger = read.ledger.extended(
        entrants=(other,), runs=(Run("other-code", "model", "What does version 2 add?", (other.id,)),)
    )

    class Extended(TabArenaV0pt2Alpha):
        pass

    Extended.ledger = ledger
    extended = Reader(Extended, read.store)
    (fault,) = extended.scope_faults(other.id)
    assert "version 2 of ToyCalibrated and its parent version 1" in fault
    with pytest.raises(LedgerError, match="not read as one with its parent"):
        extended.entries(other.id)
    assert extended.why_not(other.id) == [fault]


def test_the_leaderboard_of_the_ledger_is_the_contexts_until_an_entrant_stands_in(read):
    evaluation = read.evaluate()
    assert read.board() == {"ToySystem": SYSTEM, "ToyCalibrated": FIRST}
    assert set(evaluation.entries.method) == {"ToySystem (default)", "ToyCalibrated (default)"}
    context = TabArenaV0pt2Alpha.context()
    theirs = context.evaluate(read.store, ["ToySystem", "ToyCalibrated"], settings=TabArenaV0pt2Alpha.evaluation())
    key = ["method", "dataset", "fold"]
    pd.testing.assert_frame_equal(
        evaluation.results.sort_values(key).reset_index(drop=True),
        theirs.results.sort_values(key).reset_index(drop=True),
    )
    swapped = read.evaluate([ON_MULTI])
    assert read.board([ON_MULTI])["ToyCalibrated"] == ON_MULTI
    multi = swapped.results[(swapped.results.dataset == "toy_multi") & swapped.results.method.str.startswith("ToyCal")]
    own = read.entries(ON_MULTI)
    assert sorted(multi.metric_error) == sorted(own[own.dataset == "toy_multi"].metric_error.astype(float))
    assert set(read.evaluate([NEW]).states) == {"ToySystem", "ToyCalibrated", "ToyTuned"}, "a line of its own"
    reg = read.evaluate([ON_REG]).results
    reg = reg[(reg.dataset == "toy_reg") & reg.method.str.startswith("ToyCal")]
    own = read.entries(ON_REG)
    assert sorted(reg.metric_error) == sorted(own[own.dataset == "toy_reg"].metric_error.astype(float))


def test_a_comparison_holds_an_entrant_against_the_chosen_one_of_its_line(read):
    found = read.compare(ON_MULTI)
    assert (found.line, found.against, found.faults) == ("ToyCalibrated", FIRST, ())
    (row,) = found.entries.itertuples(index=False)
    assert (row.variant, row.entry_chosen, row.entry_entrant) == ("default", *["ToyCalibrated (default)"] * 2)
    assert row.difference == pytest.approx(row.elo_entrant - row.elo_chosen)
    assert row.low_entrant <= row.elo_entrant <= row.high_entrant
    assert list(found.datasets.dataset) == list(DATASETS) and list(found.datasets.own) == [False, True, False]
    outside = found.datasets[~found.datasets.own]
    assert (outside.difference == 0).all(), "outside its scope the entrant is its parent"
    keeps = row.difference <= 0
    assert ("the recommendation is to keep it" in found.recommendation) == keeps
    assert "The decision is a maintainer's" in found.recommendation
    assert FIRST in found.text() and "results of its own (1)" in found.text()

    refused = read.compare(UNRUN)
    assert refused.faults and refused.entries.empty and refused.recommendation.startswith("No recommendation")

    new = read.compare(NEW)
    assert (new.against, new.faults) == (None, ()) and "would open the line ToyTuned" in new.recommendation
    held = read.compare(FIRST)
    assert held.recommendation.startswith(f"{FIRST} is the chosen entrant of its line")
    assert held.recommendation.endswith("No decision is open on it.") and "elo_chosen" not in held.text()


def test_the_view_of_a_line_gives_every_entrant_its_elo_in_place_of_the_chosen_one(read):
    view = read.line_view("ToyCalibrated").set_index("entrant")
    assert list(view.index) == [FIRST, ON_MULTI, ON_REG, UNRUN]
    assert list(view.state) == ["chosen", "candidate", "candidate", "candidate"]
    assert list(view.stored) == ["the method's own keys", "on-multi", "on-reg", "on-unrun"]
    assert view.loc[FIRST, "against_chosen"] == 0
    assert view.loc[ON_MULTI, "against_chosen"] == pytest.approx(read.compare(ON_MULTI).entries.difference.iloc[0])
    assert view.loc[ON_REG, "against_chosen"] == pytest.approx(read.compare(ON_REG).entries.difference.iloc[0])
    assert pd.isna(view.loc[UNRUN, "elo"]) and view.loc[UNRUN, "results"] == "incomplete", "its run has no upload"
    with pytest.raises(KeyError, match="has no line"):
        read.line_view("Other")


def test_the_status_reads_every_entrant_where_its_results_are(read):
    status = entrant_status(TabArenaV0pt2Alpha, read.store).set_index("entrant")
    assert list(status.stored) == ["", "", "on-multi", "on-reg", "", "on-unrun"]
    assert list(status.scope) == ["", "", "multi", "reg", "", "multi"]
    assert list(status.results) == ["complete"] * 5 + ["none"]
    assert status.loc[ON_MULTI, "record_versions"] == "none: 3", "its own records are those of its scope"
    runs = run_status(TabArenaV0pt2Alpha, read.store).set_index("run")
    assert (runs.loc["on-multi", "results"], runs.loc["on-multi", "planned"]) == ("complete", 3), "its scope"
    assert (runs.loc["on-unrun", "results"], runs.loc["on-unrun", "planned"]) == ("none", 3)
    assert runs.loc["on-multi", "answer"] == "to answer", "complete, and no answer yet"
    assert runs.loc["on-unrun", "answer"] == "open"

    class Answered(TabArenaV0pt2Alpha):
        pass

    answer = Answer("2026-01-11", "Yes on the multiclass task: the temperature lowers the log loss.", "Elo +3")
    Answered.ledger = dataclasses.replace(
        read.ledger,
        runs=tuple(
            dataclasses.replace(run, answer=answer) if run.name == "on-multi" else run for run in read.ledger.runs
        ),
    )
    answered = run_status(Answered, read.store, ["on-multi"]).set_index("run")
    assert answered.loc["on-multi", "answer"] == answer.text
    notes = version_notes(TabArenaV0pt2Alpha, read.store)
    assert f"{ON_MULTI} runs version 1; of its 3 records, 3 state version none." in notes


def test_an_entrant_built_on_a_replaced_entrant_is_flagged(read):
    decisions = (Decision("2026-01-10", "choose", (ON_MULTI,), evidence="a comparison", run="on-multi"),)

    class Moved(TabArenaV0pt2Alpha):
        pass

    Moved.ledger = read.ledger.extended(decisions=decisions)
    moved = Reader(Moved, read.store)
    assert moved.board()["ToyCalibrated"] == ON_MULTI
    assert moved.built_on(ON_REG) == f"built on {FIRST}; the line shows {ON_MULTI}"
    assert moved.built_on(ON_MULTI) == "" and moved.built_on(FIRST) == "" and read.built_on(ON_REG) == ""
    results = moved.evaluate().results
    multi = results[(results.dataset == "toy_multi") & (results.method == "ToyCalibrated (default)")]
    own = read.entries(ON_MULTI)
    assert sorted(multi.metric_error) == sorted(own[own.dataset == "toy_multi"].metric_error.astype(float))


def test_the_changes_of_an_entrant_are_read_from_its_entry_and_its_parents(read):
    ledger = read.ledger
    assert changes(ledger, ledger.entrant(FIRST), TabArenaV0pt2Alpha) == ""
    assert changes(ledger, ledger.entrant(ON_MULTI), TabArenaV0pt2Alpha) == (
        f"calibration: {CALIBRATED!r}; on the scope multi"
    )
    newer = Entrant("ToyCalibrated@2026-02-01", "2", None, parent=FIRST)
    assert changes(ledger.extended(entrants=(newer,)), newer, TabArenaV0pt2Alpha) == (
        "version 2 in place of 1; validation: NoValidation()"
    )
    # other feature steps are named by the steps that differ
    steps = TabArenaV0pt2Alpha.features.without("text").plus("group_key", GroupKey())
    first = ledger.entrant(FIRST)
    keyed = Entrant("ToyCalibrated@2026-02-02", "1", first.validation, parent=FIRST, pipeline={"features": steps})
    assert changes(ledger.extended(entrants=(keyed,)), keyed, TabArenaV0pt2Alpha) == (
        "features: with group_key GroupKey(), without text"
    )


def test_the_commands_compare_an_entrant_and_show_a_line(read, capsys):
    store = ["--store", str(read.store.root), "--arena", ARENA]
    assert main(["compare", ON_MULTI, *store]) == 0
    assert f"{ON_MULTI} (line ToyCalibrated) against {FIRST}" in capsys.readouterr().out
    assert main(["line", "ToyCalibrated", *store]) == 0
    assert ON_REG in capsys.readouterr().out
    assert main(["line", "Other", *store]) == 2
    assert "has no line" in capsys.readouterr().err
    assert main(["status", *store]) == 0
    assert f"{ON_MULTI} runs version 1; of its 3 records" in capsys.readouterr().out, "a note, no refusal"


def test_the_leaderboard_command_gives_the_chosen_entrants_and_their_dataset_subsets(read, tmp_path, capsys):
    store = ["--store", str(read.store.root), "--arena", ARENA]
    context = read.context()
    facts = write_facts(build_facts(context, measure_release(context)), RELEASE, tmp_path / "facts.json")

    assert main(["leaderboard", *store]) == 0
    printed = capsys.readouterr().out
    assert "full subset, 3 datasets, anchored at ToySystem (default):" in printed
    assert "ToyCalibrated (default)" in printed
    assert "ToyTuned" not in printed, "an entrant no decision chose is not on the leaderboard"

    out = tmp_path / "scores"
    asked = ["--subsets", "task-binary", "task-regression", "--facts", str(facts), "--out", str(out)]
    assert main(["leaderboard", *store, *asked]) == 0
    assert "task-regression" in capsys.readouterr().out
    board = pd.read_csv(out / "leaderboard.csv", index_col=0)
    subsets = pd.read_csv(out / "dataset_subsets.csv")
    assert list(subsets.subset.unique()) == ["all", "task-binary", "task-regression"]
    assert set(subsets.method) == set(board.index) == {"ToySystem (default)", "ToyCalibrated (default)"}
    assert (subsets[subsets.method == "ToySystem (default)"].elo == 1000).all()
    of_all = subsets[subsets.subset == "all"].set_index("method")
    assert of_all.elo.to_dict() == pytest.approx(board.elo.to_dict())

    assert main(["leaderboard", *store, "--subsets", "task-binary"]) == 2, "the committed facts are of the arena"
    assert "holds the facts of" in capsys.readouterr().err
    assert main(["leaderboard", *store, "--subsets", "rows-huge", "--facts", str(facts)]) == 2
    assert "no dataset subset 'rows-huge'" in capsys.readouterr().err
