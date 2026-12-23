"""The ledger of TabArena-v0.2: entrants, runs and decisions, the leaderboard they give, and what is stored."""

from __future__ import annotations

import json
import shlex
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from tabarena.contexts.tabarena_v0pt2 import (
    AS_METHOD,
    CORE_COUNTS,
    SPLIT_SETS,
    VALIDATION,
    Method,
    TabArenaV0pt2Alpha,
)
from tabarena.contexts.tabarena_v0pt2.arena.dataset_subsets import DATASET_SUBSETS
from tabarena.contexts.tabarena_v0pt2.arena.ledger import CORE_ROSTER, LEDGER
from tabarena.contexts.tabarena_v0pt2.ledger import (
    Answer,
    Decision,
    Entrant,
    Ledger,
    LedgerError,
    Question,
    Run,
)
from tabarena.contexts.tabarena_v0pt2.ledger.__main__ import main
from tabarena.contexts.tabarena_v0pt2.ledger.model import PICKS_SINCE
from tabarena.contexts.tabarena_v0pt2.ledger.report import (
    ROSTER_PAGE,
    entrant_status,
    history_faults,
    plan_command,
    roster_page,
    run_status,
)
from tabarena.contexts.tabarena_v0pt2.run_config import PICKS
from tabarena.pipeline import DEFAULT_FEATURES, DefaultValidation, NoValidation, TileText
from tabarena.store import ResultStore, write_references
from tests.tabarena.store.conftest import host
from tests.tabarena.store.helpers import ARENA, RELEASE, register_toys, release, run

A, A2, B, C = "A@2026-01-01", "A@2026-02-01", "B@2026-01-01", "C@2026-01-05"
ENTRANTS = (
    Entrant(A, version="1"),
    Entrant(B, version="1", validation=None),
    Entrant(A2, version="2", parent=A, note="more trees"),
    Entrant(C, version="1", parent=A, note="A with another loss, as code of its own"),
)


def _ledger(*decisions: Decision, runs: tuple[Run, ...] = ()) -> Ledger:
    return Ledger(ENTRANTS, runs, decisions)


def _decision(day: str, action: str | tuple[str, ...], *entrants: str, **more) -> Decision:
    return Decision(day, action, entrants, evidence="a comparison", **more)


TILE = {"features": DEFAULT_FEATURES.swap("text", TileText())}


def _scoped(*runs: Run) -> Ledger:
    """The entrants with ``A2`` on the text datasets, as its pipeline has another text step."""
    entrants = (ENTRANTS[0], ENTRANTS[1], Entrant(A2, version="1", parent=A, pipeline=TILE), ENTRANTS[3])
    return Ledger(entrants, runs, subsets=DATASET_SUBSETS)


# ------------------------------------------------------------------------------------------------- the entries
def test_an_entrant_is_named_by_its_method_and_the_day_it_was_defined():
    entrant = Entrant("Kumo-Tabular@2027-01-15b", version="3")
    assert (entrant.method, entrant.date, entrant.validation) == ("Kumo-Tabular", "2027-01-15", VALIDATION)
    assert entrant.as_method(4) == Method(configs=4)
    assert Entrant(B, version="1", validation=None).as_method() == Method(configs=1, validation=None)
    for name in ("LightGBM", "LightGBM (text: e5)", "LightGBM@2027-1-5", "LightGBM@2027-01-15B"):
        with pytest.raises(LedgerError, match="named <method>@<YYYY-MM-DD>"):
            Entrant(name, version="1")
    with pytest.raises(ValueError, match="month must be"):
        Entrant("LightGBM@2027-13-01", version="1")


def test_a_run_states_its_kind_its_question_and_its_entrants():
    assert Run("tuning", "model", "What do more configs add?", (A,), configs=20).splits == "core"
    for changes, match in (
        ({"name": "two words"}, "named with letters"),
        ({"kind": "pilot"}, "of no kind"),
        ({"question": " "}, "needs a question"),
        ({"entrants": ()}, "needs a question"),
        ({"configs": 0}, "needs a question"),
        ({"start_steps": (("A", "toy", 1),)}, "why they were picked together"),
        ({"kind": "datasets"}, "the default config on the full splits"),
        ({"kind": "datasets", "splits": "full", "configs": 2}, "the default config on the full splits"),
    ):
        stated = {"name": "run", "kind": "model", "question": "Why?", "entrants": (A,)} | changes
        with pytest.raises(LedgerError, match=match):
            Run(**stated)


def test_a_run_is_open_until_it_states_its_answer():
    assert Run("tuning", "model", "What do more configs add?", (A,)).answer is None
    answer = Answer("2026-01-03", "Yes for A: 20 configs.", evidence="Elo +12, outside the intervals")
    assert Run("tuning", "model", "What do more configs add?", (A,), answer=answer).answer.decided_by == "maintainers"
    for changes, match in (
        ({"date": "soon"}, "Invalid isoformat"),
        ({"text": " "}, "states what was found and who answered"),
        ({"decided_by": ""}, "states what was found and who answered"),
    ):
        with pytest.raises((LedgerError, ValueError), match=match):
            Answer(**{"date": "2026-01-03", "text": "Yes."} | changes)


def test_a_decision_that_follows_from_an_answered_run_takes_its_evidence_from_the_answer():
    answer = Answer("2026-01-03", "Yes for A: 20 configs.", evidence="Elo +12.")
    asked = Run("tuning", "model", "What do more configs add?", (A,))
    follows = Decision("2026-01-04", "admit", (A,), run="tuning")
    ledger = _ledger(follows, runs=(replace(asked, answer=answer),))
    assert ledger.evidence_of(follows) == "Yes for A: 20 configs. Elo +12."
    assert ledger.decisions_of("tuning") == (follows,) and ledger.decisions_of("other") == ()
    own = _decision("2026-01-04", "admit", A, run="tuning")
    assert _ledger(own, runs=(asked,)).evidence_of(own) == "a comparison", "its own evidence where it states one"
    with pytest.raises(LedgerError, match="which has no answer yet"):
        _ledger(follows, runs=(asked,))
    with pytest.raises(LedgerError, match="names the answered run it follows from"):
        Decision("2026-01-04", "admit", (A,))


def test_a_decision_states_its_evidence_and_who_decided():
    assert _decision("2026-01-02", "choose", A).decided_by == "maintainers"
    for changes, match in (
        ({"action": "promote"}, "A decision is one or more of"),
        ({"action": ("admit", "admit")}, "each once"),
        ({"action": ()}, "A decision is one or more of"),
        ({"action": ("retire", "admit")}, "does nothing else to them"),
        ({"action": ("admit", "configs")}, "states the config count"),
        ({"evidence": ""}, "states its evidence, or names the answered run"),
        ({"entrants": ()}, "names entrants and who decided"),
        ({"decided_by": " "}, "names entrants and who decided"),
        ({"action": "configs"}, "states the config count"),
        ({"configs": 5}, "states the config count"),
        ({"action": "configs", "configs": 0}, "states the config count"),
        ({"action": "post-hoc"}, "states its elements by place"),
        ({"post_hoc": {"decision": None}}, "states its elements by place"),
        ({"action": "post-hoc", "post_hoc": {"validation": None}}, "states its elements by place"),
    ):
        stated = {"date": "2026-01-02", "action": "admit", "entrants": (A,), "evidence": "numbers"} | changes
        with pytest.raises(LedgerError, match=match):
            Decision(**stated)
    both = Decision("2026-01-02", ("core-roster", "choose", "configs"), (A, B), evidence="numbers", configs=5)
    assert both.actions == ("core-roster", "choose", "configs") and _decision("2026-01-02", "admit", A).actions == (
        "admit",
    )
    standing = Ledger(ENTRANTS, (), (both,)).standing()
    assert (standing.core_roster, standing.chosen, standing.configs) == ((A, B), {"A": A, "B": B}, {A: 5, B: 5})


def test_a_ledger_refuses_entries_that_do_not_fit_together():
    for build, match in (
        (lambda: Ledger((*ENTRANTS, Entrant(A, version="9"))), "used once"),
        (lambda: Ledger((Entrant(A2, version="2", parent=A),)), "is no entrant of the ledger"),
        (
            lambda: Ledger((Entrant(A, version="1", parent=A2), Entrant(A2, version="2", parent=A))),
            "run in a circle",
        ),
        (lambda: _ledger(runs=(Run("r", "model", "Why?", (A,)), Run("r", "model", "Why?", (B,)))), "Run names"),
        (lambda: _ledger(runs=(Run("r", "model", "Why?", ("D@2026-01-01",)),)), "No entrants of the ledger"),
        (lambda: _ledger(runs=(Run("r", "model", "Why?", (A, A2)),)), "two entrants of one method"),
        (lambda: _ledger(_decision("2026-02-01", "admit", A), _decision("2026-01-01", "admit", B)), "in the order"),
        (lambda: _ledger(_decision("2026-01-01", "admit", "D@2026-01-01")), "No entrants of the ledger"),
        (lambda: _ledger(_decision("2026-01-01", "admit", A), _decision("2026-01-01", "choose", A)), "one decision"),
        (lambda: _ledger(runs=(Run("r", "model", "Why?", (A,)), Run("s", "model", "Why?", (A,)))), "keeps its entry"),
        (lambda: _ledger(_decision("2026-01-01", "admit", A, run="none")), "names no run of the ledger"),
        (lambda: _ledger(_decision("2026-01-01", "retire", A)), "which is not admitted"),
        (lambda: _ledger(_decision("2026-01-01", "configs", A, configs=20)), "which is not admitted"),
        (lambda: _scoped(Run("r", "study", "Why?", (A2, C))), "differ in their scope"),
        (lambda: _ledger(runs=(Run("r", "study", "Why?", (A2, B)),)), "stores its results in one place"),
        (
            lambda: _ledger(runs=(Run("r", "model", "Why?", (A2,)), Run("s", "model", "Why?", (A2,)))),
            "one run holds it",
        ),
        (lambda: _ledger(runs=(Run("r", "study", "Why?", (A, B), subset="odd"),)), "is on is not in the catalog"),
        (lambda: _scoped(Run("r", "model", "Why?", (A2,), subset="can-threshold")), "a scope of their own"),
        (lambda: _ledger(_decision("2026-01-01", "post-hoc", A, post_hoc={"decision": None})), "is not admitted"),
    ):
        with pytest.raises(LedgerError, match=match):
            build()


def test_a_post_hoc_decision_sets_the_elements_a_read_applies_to_every_entrant_of_a_line():
    from tabarena.pipeline import Temperature, Threshold

    config = {"calibration": None, "decision": Threshold()}
    calibrated = _decision("2026-01-03", "post-hoc", A, post_hoc={"calibration": Temperature()})
    ledger = Ledger(
        (*ENTRANTS[:3], Entrant(C, "1", parent=A, pipeline={"calibration": None})),
        (),
        (_decision("2026-01-02", "admit", A, B), calibrated),
    )
    assert ledger.standing().post_hoc == {"A": {"calibration": Temperature()}}
    assert ledger.post_hoc(A2, config) == {"calibration": Temperature(), "decision": Threshold()}, "the whole line"
    assert ledger.post_hoc(B, config) == config, "another line keeps the config's"
    assert ledger.post_hoc(C, config) == {"decision": Threshold()}, "an entrant's own pipeline states its own"
    assert ledger.standing(on="2026-01-02").post_hoc == {}
    assert ledger.protocol_entrant("A") == A and ledger.protocol_entrant("D") is None


def test_a_later_entrant_of_a_method_is_stored_under_the_name_of_its_run():
    ledger = _scoped(Run("first", "study", "How do they do?", (A, B)), Run("more-trees", "model", "Why?", (A2,)))
    assert [ledger.apart(found) for found in (A, B, A2, C)] == [False, False, True, False]
    assert [ledger.study_of(found) for found in (A, A2, C)] == ["", "more-trees", ""]
    assert Ledger(ENTRANTS).study_of(A2) is None, "no run holds it yet"
    assert ledger.scope_of(A2) == ("modality-text",) and ledger.subset("modality-text").label == "Free-text columns"
    with pytest.raises(KeyError, match="has no dataset subset 'even'"):
        ledger.subset("even")


def test_an_entrant_states_the_other_pipeline_elements_it_replaces():
    entrant = Entrant(A2, "1", None, parent=A, pipeline={"calibration": None})
    method = entrant.as_method(configs=3)
    assert method == Method(configs=3, validation=None, pipeline={"calibration": None})
    assert method.overrides() == {"calibration": None, "validation": NoValidation()}
    assert Method(configs=1, validation=AS_METHOD, pipeline={"decision": None}).overrides() == {"decision": None}
    with pytest.raises(ValueError, match="its validation is stated on its own"):
        Method(configs=1, pipeline={"validation": None})


# -------------------------------------------------------------------------------------------- what they give
def test_the_entrants_that_share_a_root_are_a_line():
    ledger = _ledger()
    assert [ledger.line(found) for found in (A, A2, B, C)] == ["A", "A", "B", "A"]
    assert ledger.lines() == {"A": (A, A2, C), "B": (B,)}
    assert ledger.entrant(C).method == "C", "an entrant with code of its own keeps its name and joins the line"
    with pytest.raises(KeyError, match="has no entrant"):
        ledger.entrant("D@2026-01-01")


def test_the_decisions_give_one_chosen_entrant_per_line_and_a_view_of_the_others():
    ledger = _ledger(
        _decision("2026-01-02", ("core-roster", "choose"), A, B),
        _decision("2026-01-10", "admit", C),
        _decision("2026-02-02", "choose", A2),
        _decision("2026-02-03", "configs", A2, configs=20),
    )
    standing = ledger.standing()
    assert standing.chosen == {"A": A2, "B": B}, "one row per line: the newer entrant took the place of the first"
    assert standing.admitted == (A, B, C, A2), "the first entrant and the one with other code stay in the view"
    assert [standing.state(found) for found in (A, A2, B, C)] == ["admitted", "chosen", "chosen", "admitted"]
    assert (standing.configs, standing.core_roster) == ({A2: 20}, (A, B))
    assert ledger.roster() == {"A": Method(configs=20), "B": Method(configs=1, validation=None)}
    assert ledger.core_methods() == {"A": Method(configs=1), "B": Method(configs=1, validation=None)}
    before = ledger.standing(on="2026-01-31")
    assert (before.chosen, before.configs) == ({"A": A, "B": B}, {}), "the leaderboard as it was on a day"

    retired = Ledger(ENTRANTS, (), (*ledger.decisions, _decision("2026-03-01", "retire", A2, B)))
    assert retired.standing().chosen == {}, "a line whose chosen entrant was retired has no row until one is chosen"
    assert [retired.standing().state(found) for found in (A, A2, B)] == ["admitted", "retired", "retired"]
    assert retired.roster() == {}
    again = Ledger(ENTRANTS, (), (*retired.decisions, _decision("2026-03-02", "choose", A)))
    assert again.standing().chosen == {"A": A} and again.standing().retired == (A2, B)
    assert _ledger().standing().state(A) == "candidate"


def test_a_run_of_the_ledger_is_its_entrants_with_its_configs():
    runs = (Run("tuning", "model", "What do more configs add?", (A, B), configs=20, splits="lite"),)
    ledger = _ledger(_decision("2026-01-02", "choose", A), runs=runs)
    assert ledger.run_methods("tuning") == {"A": Method(configs=20), "B": Method(configs=20, validation=None)}
    with pytest.raises(KeyError, match="has no run 'other'; it has"):
        ledger.run("other")
    assert ledger.protocol_method("A") == Method(configs=1), "the first entrant of a method"
    assert ledger.protocol_method("B") == Method(configs=1, validation=None)
    assert ledger.protocol_method("D") is None


def test_a_ledger_takes_the_entries_of_another_repository_after_its_own():
    ledger = _ledger(_decision("2026-01-02", "choose", A), _decision("2026-03-01", "choose", A2))
    private = Entrant("P@2026-02-01", version="1", validation=None)
    more = ledger.extended(
        (private,),
        (Run("private", "model", "How does P do?", (private.id,)),),
        (_decision("2026-02-15", "choose", private.id),),
    )
    assert [decision.date for decision in more.decisions] == ["2026-01-02", "2026-02-15", "2026-03-01"]
    assert list(more.roster()) == ["A", "P"] and more.run("private").entrants == (private.id,)
    assert list(ledger.roster()) == ["A"], "the ledger itself is as it was"


# ------------------------------------------------------------------------------- the ledger of TabArena-v0.2
def test_the_leaderboard_is_the_chosen_entrants_of_the_ledger_on_the_core_subset():
    config = TabArenaV0pt2Alpha
    assert (config.ledger, config.splits) == (LEDGER, "core")
    assert config.splits in SPLIT_SETS and all(run.splits in SPLIT_SETS for run in LEDGER.runs)
    assert dict(config.roster) == LEDGER.roster() and len(config.roster) == 22
    standing = LEDGER.standing()
    assert set(standing.core_roster) == set(CORE_ROSTER)
    assert {LEDGER.entrant(found).method for found in CORE_ROSTER} == set(standing.chosen), "a line keeps its row"
    tile = set(LEDGER.run("text-tile").entrants) - {"TabPFN-3.5@2026-12-23"}
    assert set(standing.chosen.values()) - set(CORE_ROSTER) == tile, "TILE for every model of its run but TabPFN-3.5"
    parents = {LEDGER.entrant(found).method: LEDGER.entrant(found).parent for found in tile}
    assert standing.second == parents, "with TF-IDF as the second row of each"
    assert set(config.configs().values()) == {1}, "every entrant is on the leaderboard with its default config"
    without = {name for name, method in config.roster.items() if method.validation is None}
    assert len(without) == 12 and {"KNN", "TabPFN-3.5", "Seldon"} <= without
    assert config.methods()["XGBoost"].validation == DefaultValidation(folds=5)


def test_the_ledger_and_the_histories_of_its_methods_agree():
    assert history_faults(LEDGER) == []
    behind = Ledger((Entrant("LightGBM@2026-12-17", version="1"), Entrant("XGBoost@2026-12-18", version="9")))
    faults = history_faults(behind)
    assert any("XGBoost@2026-12-18 runs version 9, which the history of its method lacks" in fault for fault in faults)
    assert any("LightGBM is at version" in fault and "add an entrant" in fault for fault in faults)


def test_the_core_counts_were_computed_from_the_core_roster():
    stored = json.loads(CORE_COUNTS.read_text())["datasets"]
    methods = {tuple(row["methods"].split(",")) for row in stored.values()}
    assert methods == {tuple(sorted(TabArenaV0pt2Alpha.core_methods()))}, (
        "another core roster than the committed core counts were computed from: compute them again "
        "(core --write --recompute), or state in the ledger why they stay"
    )


def test_the_settings_of_a_run_of_the_ledger_plan_its_entrants_under_the_protocol():
    config = TabArenaV0pt2Alpha
    tuning = config.settings(run="tuning-20-configs")
    assert (tuning.name, tuning.splits, tuning.study, tuning.datasets) == ("tuning-20-configs", "core", "", None)
    tuned = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "ExtraTrees", "Linear", "TabM-A"]
    assert tuning.configs() == dict.fromkeys(tuned, config.tuning.configs)
    later = config.settings(run="realmlp-tuning")
    assert (later.splits, later.study, later.configs()) == ("core", "realmlp-tuning", {"RealMLP": 20}), (
        "a later version of a method keeps its results apart from the row on the leaderboard"
    )
    assert (tuning.policy, tuning.hardware) == (config.policy(), config.hardware())
    core = config.settings(run="core-protocol-rc8")
    assert (core.splits, core.study, set(core.configs().values())) == ("full", "", {1})
    assert core.roster == config.core_methods()
    assert core.overrides("TabPFN-3.5")["validation"] == NoValidation()
    with pytest.raises(KeyError, match="has no run"):
        config.settings(run="other")
    assert plan_command(config, "tuning-20-configs", "gs://bucket/run", "/bucket") == (
        f"tabflow plan --store gs://bucket/run --release {config.release} --arena tabarena-v0.2 --results /bucket "
        "--splits core --configs 20 " + " ".join(f"--method {name}" for name in tuned) + " "
        "--start-step XGBoost:gse40279_methylation_age:1 --start-step CatBoost:gse40279_methylation_age:1 "
        f"--start-reason {shlex.quote(tuning.start_reason)}"
    )


def test_a_run_plans_the_datasets_it_names_and_an_entrant_off_the_leaderboard_under_the_protocol(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)
    toy, tuned = "ToySystem@2026-01-01", "ToyTuned@2026-01-02"
    ledger = Ledger(
        (Entrant(toy, version="1", validation=AS_METHOD), Entrant(tuned, version="1", validation=None)),
        (Run("new-model", "model", "How does ToyTuned do?", (tuned,), splits="lite", datasets=("toy_reg",)),),
        (Decision("2026-01-01", "choose", (toy,), evidence="the first run"),),
    )

    class Toy(TabArenaV0pt2Alpha):
        name, release = "toy", RELEASE
        ledger = None
        roster = {"ToySystem": Method(configs=1, validation=AS_METHOD)}

    with pytest.raises(ValueError, match="has no ledger"):
        Toy.settings(run="new-model")
    assert list(Toy.core_methods()) == ["ToySystem"], "a config without a ledger takes its own roster"

    monkeypatch.setattr(TabArenaV0pt2Alpha, "ledger", ledger)
    monkeypatch.setattr(TabArenaV0pt2Alpha, "roster", ledger.roster())
    assert TabArenaV0pt2Alpha.method_pipeline("ToyTuned")["validation"] == NoValidation()
    settings = TabArenaV0pt2Alpha.settings(run="new-model").replace(release=RELEASE)
    assert (settings.study, settings.datasets) == ("", ("toy_reg",)), "its validation is the protocol's, so no study"
    batch = settings.plan(settings.context(certificates=tmp_path / "certificates"), uncertified="a test")
    assert {(item.method, item.task.name, item.study_name) for item in batch.items} == {("ToyTuned", "toy_reg", "")}
    assert {item.study["validation"]["id"] for item in batch.items} == {"no_validation"}
    assert len(batch.items) == 1, "the first split of the one dataset"


# -------------------------------------------------------------------------------------------- what is stored
@pytest.fixture
def stored(tmp_path, monkeypatch):
    """ToySystem on every split of two datasets and ToyTuned on the first split of one, as live uploads."""
    register_toys()
    release(tmp_path, monkeypatch)
    for dataset in ("toy_binary", "toy_reg"):
        for fold in range(3):
            run(tmp_path, "ToySystem", dataset, fold=fold)
    run(tmp_path, "ToyTuned", "toy_reg")
    write_references(RELEASE, tmp_path / "bucket", datasets=["toy_binary", "toy_reg"])
    host(tmp_path, "ToySystem", name="system")
    host(tmp_path, "ToyTuned", name="tuned")
    toy, tuned, other = "ToySystem@2026-01-01", "ToyTuned@2026-01-02", "ToyCalibrated@2026-01-03"
    ledger = Ledger(
        (
            Entrant(toy, version="1", validation=AS_METHOD),
            Entrant(tuned, version="1", validation=AS_METHOD),
            Entrant(other, version="1", validation=AS_METHOD),
        ),
        (
            Run(
                "two-datasets",
                "datasets",
                "How many splits?",
                (toy,),
                splits="full",
                datasets=("toy_binary", "toy_reg"),
            ),
            Run("new-model", "model", "How does ToyTuned do?", (tuned,), splits="lite", datasets=("toy_reg",)),
        ),
        (Decision("2026-01-01", "choose", (toy,), evidence="the first run"),),
    )

    class Toy(TabArenaV0pt2Alpha):
        name, release, splits = "toy", RELEASE, "full"

    Toy.ledger, Toy.roster = ledger, ledger.roster()
    return Toy, ResultStore(tmp_path / "bucket", ARENA)


def test_the_status_holds_every_entrant_against_the_leaderboards_subset(stored):
    config, store = stored
    status = entrant_status(config, store).set_index("entrant")
    system = status.loc["ToySystem@2026-01-01"]
    assert (system.line, system.state, system.splits) == ("ToySystem", "chosen", "full")
    assert (system.results, system.planned, system.missing) == ("incomplete", 9, 3), "toy_multi has no record"
    tuned = status.loc["ToyTuned@2026-01-02"]
    assert (tuned.state, tuned.results, tuned.planned, tuned.missing) == ("candidate", "incomplete", 9, 8)
    assert status.loc["ToyCalibrated@2026-01-03", "results"] == "none", "no upload of the method"
    assert status.loc["ToyCalibrated@2026-01-03", "planned"] == 9


def test_the_status_holds_every_run_against_its_own_plan(stored):
    config, store = stored
    runs = run_status(config, store).set_index("run")
    assert (runs.loc["two-datasets", "results"], runs.loc["two-datasets", "planned"]) == ("complete", 6)
    assert (runs.loc["new-model", "results"], runs.loc["new-model", "planned"]) == ("complete", 1)
    assert list(run_status(config, store, ["new-model"]).run) == ["new-model"]
    assert set(runs.answer) == {"to answer"}, "complete, and no run states its answer yet"


# ------------------------------------------------------------------------------------------- the roster page
def test_the_roster_page_is_what_the_ledger_and_the_histories_give():
    page = roster_page(TabArenaV0pt2Alpha)
    assert ROSTER_PAGE.read_text() == page, (
        "ROSTER.md is not up to date: python -P -m tabarena.contexts.tabarena_v0pt2.ledger write"
    )
    assert (
        "| XGBoost | XGBoost@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Threshold on read | 1 of 25 |"
        in page
    )
    assert (
        "| TabPFN-3.5 | TabPFN-3.5@2026-12-17 | 1 (2026-12-17) | model | GPU | none, one fit; Holdout 0.2 on threshold "
        "tasks | Threshold on read | 1 of 2 |"
    ) in page
    assert (
        "| RandomForest@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Temperature on read, Threshold on" in page
    )
    assert "| decision-holdout | study | core, on can-threshold | 1 |" in page
    assert "| tuning-20-configs | study | core | 20 |" in page and "the 22 of the core roster" in page
    assert "| Run | Kind | Splits | Configs | Entrants | Results under | Question | Answer | Decisions |" in page
    assert "| open |" in page, "a run without an answer is open"
    assert "| 2026-12-20 core-roster, choose |" in page, "the decisions that name the run"


def test_the_commands_write_and_check_the_roster_page_and_print_a_plan(tmp_path, capsys):
    path = tmp_path / "ROSTER.md"
    assert main(["write", "--check", "--path", str(path)]) == 1
    assert "write it again" in capsys.readouterr().err
    assert main(["write", "--path", str(path)]) == 0 and path.read_text() == ROSTER_PAGE.read_text()
    assert main(["write", "--check", "--path", str(path)]) == 0
    capsys.readouterr()
    assert main(["plan", "core-protocol-rc8", "--store", "gs://bucket/run"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("tabflow plan --store gs://bucket/run") and "--splits full --configs 1" in printed
    assert printed.count("--method ") == 22
    assert main(["plan", "other"]) == 2 and "has no run 'other'" in capsys.readouterr().err


def _task(
    problem="binary",
    kinds=(),
    time=None,
    group=(),
    metric="roc_auc",
    prediction="proba",
    unit="row",
    labels="per_sample",
):
    from data_foundry.schema import MetricSpec

    roles = SimpleNamespace(time=time, group=group, group_labels=labels if group else None, gap=None)
    better = metric == "roc_auc"
    scored = MetricSpec(
        name=metric, kind="standard", prediction=prediction, greater_is_better=better, origin="fallback"
    )
    outer = SimpleNamespace(kind="temporal" if time else "grouped" if group else "iid")
    info = SimpleNamespace(
        problem_type=problem,
        feature_kinds=kinds,
        column_roles=roles,
        metric=scored,
        outer=outer,
        grouping_context=None,
        classes=("a", "b", "c") if problem == "multiclass" else ("a", "b"),
        columns=lambda kind: [name for name, held in kinds or () if held == kind],
    )
    return SimpleNamespace(name="task", info=info, scoring=SimpleNamespace(prediction_unit=unit))


def test_the_subsets_the_steps_act_on_are_read_from_a_task_alone():
    from tabarena.pipeline import DEFAULT_FEATURES, GroupKey, Temperature, Threshold, TileText
    from tabarena.pipeline.element import acts_on

    steps = [step for _, step in DEFAULT_FEATURES.steps] + [GroupKey(), TileText(), Temperature(), Threshold()]
    keys = {acts_on(step) for step in steps} - {None}
    assert keys == {
        "modality-text",
        "features-datetime",
        "modality-molecules",
        "modality-spectra",
        "grouped-label-per-row",
        "can-calibrate",
        "can-threshold",
    }

    def held_by(spec) -> set[str]:
        return {key for key in keys if LEDGER.holds((key,), spec)}

    assert held_by(_task()) == set(), "ROC AUC over every row reads the order alone"
    assert held_by(_task("regression", (("a", "numeric"), ("note", "text")), metric="rmse", prediction="value")) == {
        "modality-text"
    }
    assert held_by(_task("multiclass", (("s", "smiles"), ("d", "datetime")), group=("g",), metric="log_loss")) == {
        "modality-molecules",
        "features-datetime",
        "grouped-label-per-row",
        "can-calibrate",
    }
    # a group key is for rows with labels of their own: where a group has one label, the group is predicted
    assert held_by(_task(group=("g",), labels="per_group")) == set()
    # a temperature or a threshold can move the error: probabilities read as values, or labels
    assert held_by(_task(metric="log_loss")) == {"can-calibrate"}
    assert "can-threshold" in held_by(_task(metric="cost_matrix", prediction="label"))
    assert held_by(_task(unit="group")) == set() and held_by(_task(metric="precision_at_k")) == set()
    assert "can-threshold" not in held_by(_task("multiclass", metric="cost_matrix", prediction="label"))
    assert held_by(_task(kinds=None)) == set(), "a task that states no feature kinds"


def test_a_feature_step_touches_no_column_outside_the_subset_it_acts_on():
    from tabarena.pipeline import DEFAULT_FEATURES, GroupKey, TileText
    from tabarena.pipeline.element import acts_on

    kinds = ("numeric", "categorical", "datetime", "text", "smiles", "spectrum")
    tasks = [_task(kinds=((kind, kind),)) for kind in kinds]
    tasks += [_task(kinds=(("n", "numeric"),), group=("g",), labels=labels) for labels in ("per_sample", "per_group")]
    steps = [step for _, step in DEFAULT_FEATURES.steps] + [GroupKey(), TileText()]
    for step in (step for step in steps if acts_on(step) is not None):
        touched = [bool(step.consumes(task.info) or step.adds(task.info)) for task in tasks]
        assert touched == [LEDGER.holds((acts_on(step),), task) for task in tasks], step


def test_the_scope_of_an_entrant_follows_from_the_steps_it_replaces():
    from tabarena.pipeline import DEFAULT_FEATURES, GroupKey, Holdout, KFold, Temperature, TileText, Types

    def scope(parent=None, **changes):
        first = Entrant(A, version="1", **(parent or {}))
        stated = {"version": "1", "parent": A, "validation": first.validation} | changes
        return Ledger((first, Entrant(A2, **stated)), subsets=DATASET_SUBSETS).scope_of(A2)

    tile = {"features": DEFAULT_FEATURES.swap("text", TileText())}
    keyed = {"features": DEFAULT_FEATURES.plus("group_key", GroupKey())}
    both = {"features": DEFAULT_FEATURES.swap("text", TileText()).plus("group_key", GroupKey())}
    assert scope(pipeline=tile) == ("modality-text",) and scope(pipeline=keyed) == ("grouped-label-per-row",)
    assert scope(pipeline=both) == ("grouped-label-per-row", "modality-text")
    assert scope(pipeline=both, parent={"pipeline": tile}) == ("grouped-label-per-row",), "against its parent alone"
    assert scope(pipeline={"calibration": Temperature()}) == ("can-calibrate",)
    assert scope(decision_validation=None) == ("can-threshold",)
    # what can change any task has no scope: another version, validation or a step that reads every column
    assert scope(version="2") is None and scope(validation=KFold(3)) is None and scope() is None
    assert scope(pipeline={"features": DEFAULT_FEATURES.swap("types", Types()).without("types")}) is None
    # a holdout in place of no validation refits on every row, so what it is there for says where it matters
    held_out = {"validation": Holdout(fraction=0.2), "parent": {"validation": None}}
    assert scope(**held_out, pipeline={"calibration": Temperature()}) == ("can-calibrate",)
    ledger = Ledger((Entrant(A, "1"), Entrant(C, "1", parent=A, pipeline=tile)), subsets=DATASET_SUBSETS)
    assert ledger.scope_of(A) is None and ledger.scope_of(C) is None, "another method changes every task"
    with pytest.raises(LedgerError, match="an element of A@2026-02-01 acts on is not in the catalog: 'modality-text'"):
        Ledger((Entrant(A, "1"), Entrant(A2, "1", parent=A, pipeline=tile)))
    assert {e.id: LEDGER.scope_of(e.id) for e in LEDGER.entrants if e.parent and "features" in e.pipeline} == {
        "TabPFN-3.5@2026-12-21": ("grouped-label-per-row",),
        **dict.fromkeys(LEDGER.run("text-tile").entrants, ("modality-text",)),
    }


def test_certify_shows_the_pipeline_a_gpu_machine_is_given(capsys):
    assert main(["certify", "KNN@2026-12-23", "--show"]) == 0
    steps = dict(json.loads(capsys.readouterr().out)["features"]["params"]["steps"])
    assert steps["text"]["id"] == "text_tile"


def test_an_entrant_joins_its_line_with_a_pick_for_every_open_step():
    picks = dict.fromkeys(PICKS, "own")
    assert Entrant(A, "1", picks={"text": "TILE"}).picks == {"text": "TILE"}
    with pytest.raises(LedgerError, match="picks .*scaler"):
        Entrant(A, "1", picks={"scaler": "robust"})
    choose = _decision(PICKS_SINCE, "choose", A)
    assert Ledger((Entrant(A, "1", picks=picks),), (), (choose,)).standing().chosen == {"A": A}
    with pytest.raises(LedgerError, match="without a pick for .*ensemble"):
        Ledger((Entrant(A, "1", picks={"text": "TILE"}),), (), (choose,))
    earlier = _decision("2026-01-02", "admit", A)
    assert Ledger((Entrant(A, "1"),), (), (earlier, choose)).standing().chosen == {"A": A}, "it was in its line already"


def test_a_line_shows_its_cheaper_version_as_a_second_row():
    admitted = (_decision("2026-01-02", "choose", A), _decision("2026-02-02", "choose", A2))
    ledger = _ledger(*admitted, _decision("2026-02-03", "second-row", A))
    standing = ledger.standing()
    assert (standing.second, standing.chosen) == ({"A": A}, {"A": A2}) and standing.state(A) == "second row"
    assert list(ledger.roster()) == ["A"], "the second row is no method of the leaderboard's roster"
    retired = _ledger(*ledger.decisions, _decision("2026-02-04", "retire", A)).standing()
    assert retired.second == {} and retired.state(A) == "retired"
    back = _ledger(*ledger.decisions, _decision("2026-02-04", "choose", A)).standing()
    assert (back.second, back.chosen) == ({}, {"A": A})
    with pytest.raises(LedgerError, match="stands next to another chosen entrant"):
        _ledger(admitted[0], _decision("2026-02-03", "second-row", A))
    with pytest.raises(LedgerError, match="which is not admitted"):
        _ledger(admitted[0], _decision("2026-02-03", "second-row", A2))


def test_an_open_question_says_what_holds_and_what_opens_it_again(capsys):
    stated = {"name": "q", "asks": "Is it better?", "holds": "The old one.", "state": "parked", "reopen": "Ten tasks."}
    question = Question(**stated, datasets=("can-threshold", 2))
    for changes, match in (
        ({"name": "two words"}, "named with letters"),
        ({"state": "open"}, "not 'open'"),
        ({"holds": ""}, "what holds now"),
        ({"reopen": " "}, "what would open it again"),
    ):
        with pytest.raises(LedgerError, match=match):
            Question(**(stated | changes))
    ledger = Ledger(ENTRANTS, questions=(question,), subsets=DATASET_SUBSETS)
    facts = pd.DataFrame({"can_threshold": [True, False, None]}, index=["a", "b", "c"])
    assert not ledger.met(question, facts) and ledger.met(question, facts.assign(can_threshold=True))
    with pytest.raises(LedgerError, match="counts is not in the catalog"):
        Ledger(ENTRANTS, questions=(question,))
    with pytest.raises(LedgerError, match="Question names are used once"):
        Ledger(ENTRANTS, questions=(question, question), subsets=DATASET_SUBSETS)
    asked = Run("r", "model", "Is it better?", (A,))
    answered = replace(asked, answer=Answer("2026-01-03", "Yes."))
    named = replace(question, datasets=None, run="r")
    assert Ledger(ENTRANTS, (asked,), questions=(named,)).questions == (named,)
    for runs, match in (((), "names no run"), ((answered,), "so the question leaves the list")):
        with pytest.raises(LedgerError, match=match):
            Ledger(ENTRANTS, runs, questions=(named,))
    assert main(["questions"]) == 0
    printed = capsys.readouterr().out
    assert (
        "tile-refresh (parked)" in printed and "can-threshold holds 1 of the 10 datasets it needs: not met" in printed
    )


def test_the_config_states_the_values_the_code_runs_with():
    TabArenaV0pt2Alpha.check_values()
    config = TabArenaV0pt2Alpha
    for field, change in (
        ("post_hoc_rules", {"min_rows": 100}),
        ("tuning", {"ensemble_size": 10}),
        ("failures", {"kill_grace_s": 1.0}),
        ("rating", {"bootstrap_rounds": 5}),
        ("certify", {"joint_prediction": 0.5}),
        ("updates", {"picks": ("text",)}),
    ):
        other = type("Other", (config,), {field: replace(getattr(config, field), **change)})
        with pytest.raises(ValueError, match=f"states other values than the code runs with: {field}"):
            other.check_values()
    with pytest.raises(ValueError, match="goes past the 20 of a tuned model"):
        replace(config.tuning, trajectory=(2, 25))


def test_an_entrant_that_replaces_feature_steps_needs_a_certificate_made_with_them(tmp_path, monkeypatch):
    from tabarena.contexts.tabarena_v0pt2.ledger.report import certificate_notes, entrant_pipeline
    from tabarena.pipeline import DEFAULT_FEATURES, GroupKey

    keyed = Entrant(
        "A@2026-03-01", "1", parent=A, pipeline={"features": DEFAULT_FEATURES.plus("group_key", GroupKey())}
    )
    ledger = Ledger((*ENTRANTS, keyed), subsets=DATASET_SUBSETS)
    (note,) = certificate_notes(ledger, tmp_path)
    assert note.startswith("A@2026-03-01: it replaces feature steps") and "ledger certify A@2026-03-01" in note

    pipeline = entrant_pipeline(keyed)
    assert [step[0] for step in pipeline["features"]["params"]["steps"]][-1] == "group_key"
    asked = []

    def certificates(method, folder, *, pipeline=None):
        asked.append((method, pipeline))
        gates = {"respects_groups": "pass"}
        return [SimpleNamespace(gates=lambda tier: gates, stale=list)]

    monkeypatch.setattr("tabarena.certify.certificate.read_certificates", certificates)
    assert certificate_notes(ledger, tmp_path) == []
    assert asked == [("A", pipeline)], "only the entrant that replaces feature steps, with its own pipeline"


def test_a_plan_with_other_feature_steps_needs_a_certificate_made_with_them(tmp_path, monkeypatch):
    from tabarena.contexts.tabarena_v0pt2.context import CertificateError, TabArenaV0pt2Context

    register_toys()
    release(tmp_path, monkeypatch)
    covered = SimpleNamespace(gates=lambda tier: {"respects_groups": "pass"}, stale=list)
    held = {None: [], "with the step": []}
    monkeypatch.setattr(
        "tabarena.certify.certificate.read_certificates",
        lambda method, folder, *, pipeline=None: held[None if pipeline is None else "with the step"],
    )
    monkeypatch.setattr(TabArenaV0pt2Context, "certificate", lambda self, method: SimpleNamespace(key="own"))
    context = TabArenaV0pt2Context(RELEASE)
    options = {"splits": "lite", "datasets": ["toy_reg"], "study_name": "tile"}
    assert context.plan(["ToySystem"], **options, study={"decision": None}).items, "no feature step, so its own holds"
    with pytest.raises(CertificateError, match="ToySystem: it replaces feature steps and has no certificate made with"):
        context.plan(["ToySystem"], **options, study=TILE)
    batch = context.plan(["ToySystem"], **options, study=TILE, uncertified="a pilot")
    assert "it replaces feature steps" in batch.uncertified["ToySystem"]
    held["with the step"].append(covered)
    assert context.plan(["ToySystem"], **options, study=TILE).uncertified == {}
