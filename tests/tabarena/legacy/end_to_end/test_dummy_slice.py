"""A dummy slice of TabArena-v0.2 from the plan to the leaderboard: two toy methods on two splits of two toy tasks.

Every stage is the one a real run uses: the context plans certified items, ``run_item`` runs them, ``pack`` and
``upload`` write them to a bucket (in memory here), and the context evaluates what the result store holds. The
slice needs no network and takes a few seconds, so it runs on every pull request.
"""

from __future__ import annotations

import pytest

from tabarena.certify import CheckResult, new_certificate, write_certificate
from tabarena.certify.certificate import gate_names
from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings, SplitSet
from tabarena.run import RunEnv, run_item
from tabarena.store import Bucket, RecordSource, ResultStore, layout, pack, upload, write_references
from tabarena.store.r2 import upload_references
from tests.tabarena.store.helpers import RELEASE, FakeS3, register_toys, release

METHODS = ("ToySystem", "ToyTuned")
DATASETS = ("toy_binary", "toy_reg")
SLICE = SplitSet("slice", tasks=lambda spec: spec.name in DATASETS, splits=lambda spec: [(0, 0), (0, 1)])


def test_a_dummy_slice_runs_from_the_plan_to_the_leaderboard(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)
    context = TabArenaV0pt2Context(RELEASE, n_configs=2, certificates=tmp_path / "certificates")
    certificates = {}
    for method in METHODS:
        gates = [CheckResult(name=name, kind="gate", tier="fast", status="pass") for name in gate_names("fast")]
        certificate = new_certificate(method, (0, 1), modules={}, packages={}, results=gates)
        certificates[method] = (certificate, write_certificate(certificate, context.certificates))

    batch = context.plan(list(METHODS), splits=SLICE)
    assert len(batch.items) == 2 * 2 * 2 * 2 and batch.uncertified == {}
    env = RunEnv(out=tmp_path / "items", scratch=tmp_path / "scratch")
    assert {run_item(item, env=env).status for item in batch.items} == {"ok"}

    bucket = Bucket(FakeS3(), "results")
    write_references(RELEASE, tmp_path / "mirror", datasets=list(DATASETS))
    assert upload_references(bucket, tmp_path / "mirror" / layout.REFERENCE) == 2 * 3
    for method in METHODS:
        key, path = certificates[method][0].key, certificates[method][1]
        manifest = pack(tmp_path / "items" / method, tmp_path / "packed" / method, certificate=path)
        assert (manifest["items"], manifest["ok"], manifest["certificate"]) == (8, 8, key)
        upload(tmp_path / "packed" / method, arena=context.name, method=method, bucket=bucket)

    store = ResultStore(bucket, context.name, cache=tmp_path / "cache")
    for method in METHODS:
        assert store.certificate(method) == certificates[method][0]
        state = context.state(store, method, splits=SLICE)
        assert (state.state, state.planned, state.missing, state.open) == ("complete", 8, 0, 0)
    assert len(RecordSource(store, "ToyTuned", dataset="toy_reg").rows) == 4
    store.verify(store.record(method="ToyTuned", config=1, dataset="toy_reg", repeat=0, fold=1))

    settings = EvaluationSettings(reference=("ToySystem (default)",))
    evaluation = context.evaluate(store, list(METHODS), splits=SLICE, settings=settings)
    assert len(evaluation.entries) == 2 * 5, "the default, tuned@2, tuned@T and the ensembles of the two"
    assert evaluation.entries.headline.all() and not evaluation.results.imputed.any()
    assert evaluation.results.metric_error.notna().all() and len(evaluation.results) == 10 * 4
    errors = evaluation.results.set_index(["method", "dataset", "fold"]).metric_error
    for dataset in DATASETS:
        for fold in (0, 1):
            of_configs = store.records("ToyTuned", dataset=dataset, fold=fold).test_error
            tuned = errors["ToyTuned (tuned@2)", dataset, fold]
            assert any(tuned == pytest.approx(error) for error in of_configs), "the error of one of its configs"

    leaderboard = evaluation.leaderboard(include_elo=False)
    assert sorted(leaderboard.index) == sorted(evaluation.entries.method)
    assert {"rank", "improvability"} <= set(leaderboard.columns) and leaderboard["rank"].between(1, 10).all()
