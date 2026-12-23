"""The command line on a run store in a folder: work, status and triage as a maintainer runs them."""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import subprocess
import sys

import pytest
import yaml

from tabarena.certify import CheckResult, new_certificate, write_certificate
from tabarena.certify.certificate import ENV_CERTIFICATES, gate_names
from tabarena.run import code_sha, lock_hash, record_failure, run_item
from tabflow import RunStore
from tabflow.cli import main, parser
from tests.tabarena.run.helpers import toy_env
from tests.tabarena.store.helpers import RELEASE, register_toys, release


def _certify(method: str) -> str:
    """Write a certificate of ``method`` with every fast gate passing into the environment's folder; its key."""
    gates = [CheckResult(name=name, kind="gate", tier="fast", status="pass") for name in gate_names("fast")]
    certificate = new_certificate(method, (0,), modules={}, packages={}, results=gates)
    write_certificate(certificate)
    return certificate.key


def test_work_status_and_triage_on_a_folder(flow, capsys):
    store = flow.tmp / "run"
    batch = flow.batch(flow.item(method="FlowToy"), flow.item(5, method="FlowToy"))
    RunStore.open(store).save_batch(batch)
    work = [sys.executable, "-P", "-m", "tabflow", "work", "--store", str(store), "--no-verify-environment"]

    done = subprocess.run([*work, "--local", str(flow.tmp / "local")], capture_output=True, text=True, check=False)  # noqa: S603
    assert done.returncode == 0, done.stderr[-2000:]

    assert main(["status", "--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "FlowToy" in out and "0.0% of 2 items left" in out and "failed: exception 1" in out
    assert main(["triage", "--store", str(store), "--worklists", str(flow.tmp / "triage")]) == 1
    out = capsys.readouterr().out
    assert "FlowToy 0: 1 signatures, 1 items in open entries" in out
    assert "1 failures without a closed entry" in out
    assert (store / "items" / "FlowToy" / batch.items[0].key / "record.json").is_file()
    assert len(list((store / "machines").iterdir())) == 1


def test_a_worker_checks_its_environment_unless_told_not_to(flow):
    store = flow.tmp / "run"
    RunStore.open(store).save_batch(flow.batch(flow.item(method="FlowToy")))

    refused = subprocess.run(  # noqa: S603
        [sys.executable, "-P", "-m", "tabflow", "work", "--store", str(store)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert refused.returncode != 0
    assert "EnvironmentMismatchError" in refused.stderr
    assert not (store / "items").exists()


def test_a_launch_passes_on_that_its_items_require_their_cached_steps(flow, tmp_path, monkeypatch, capsys):
    from tabarena.run import RunEnv
    from tabarena.run.machine import ENV_FEATURES_MODE

    folder, mirror = flow.tmp / "run", tmp_path / "mirror"
    mirror.mkdir()
    RunStore.open(folder).save_batch(flow.batch(flow.item()))
    launch = ["launch", "--store", str(folder), "--backend", "slurm", "--dry-run", "--mirror", str(mirror)]
    assert main([*launch, "--folder", str(tmp_path / "plain")]) == 0
    assert "--require-features" not in next((tmp_path / "plain").glob("*.sbatch")).read_text()
    assert main([*launch, "--require-features", "--folder", str(tmp_path / "strict")]) == 0
    assert " --require-features " in next((tmp_path / "strict").glob("*.sbatch")).read_text()

    seen = {}
    monkeypatch.setattr(
        "tabflow.worker.work",
        lambda queue, mirror, **options: seen.update(mode=RunEnv(out=tmp_path).feature_cache_mode) or 0,
    )
    monkeypatch.delenv(ENV_FEATURES_MODE, raising=False)
    assert main(["work", "--store", str(folder)]) == 0 and seen == {"mode": "use"}
    monkeypatch.setenv(ENV_FEATURES_MODE, "use")  # the worker states the mode for the processes of its items
    work = ["work", "--store", str(folder), "--require-features"]
    assert main([*work, "--mirror", str(mirror)]) == 0 and seen == {"mode": "require"}

    # without a mirror there is no entry to read, and every step would be computed without a word
    capsys.readouterr()
    seen.clear()
    monkeypatch.setenv(ENV_FEATURES_MODE, "use")
    assert main(work) == 2 and not seen and os.environ[ENV_FEATURES_MODE] == "use"
    assert "without a mirror (--mirror) there is no entry to read" in capsys.readouterr().err
    bare = ["launch", "--store", str(folder), "--backend", "slurm", "--dry-run", "--require-features"]
    assert main([*bare, "--folder", str(tmp_path / "bare")]) == 2 and not (tmp_path / "bare").exists()
    assert "without a mirror (--mirror) there is no entry to read" in capsys.readouterr().err


def test_a_launch_that_requires_cached_steps_starts_no_machine_without_their_entries(
    flow, tmp_path, capsys, monkeypatch
):
    folder, mirror = flow.tmp / "run", tmp_path / "mirror"
    mirror.mkdir()
    RunStore.open(folder).save_batch(flow.batch(flow.item()))
    asked = []

    def lacking(batch, mirror, *, methods, datasets):
        asked.append((str(mirror), tuple(methods), tuple(datasets)))
        return [] if datasets else [f"text_tfidf@1 for task_{i} (3 splits)" for i in range(7)]

    monkeypatch.setattr("tabarena.run.features_lacking", lacking)
    launched = ["launch", "--store", str(folder), "--backend", "skypilot", "--mirror", str(mirror), "--dry-run"]
    # a launch that computes what is missing does not ask
    assert main([*launched, "--folder", str(tmp_path / "loose")]) == 0 and not asked
    capsys.readouterr()
    assert main([*launched, "--require-features", "--method", "ForkToy", "--folder", str(tmp_path / "refused")]) == 2
    said = capsys.readouterr().err
    assert "lacks feature cache entries that the items of this launch require: text_tfidf@1 for task_0" in said
    assert "task_4 (3 splits); and 2 more." in said and "task_5" not in said
    assert f"tabflow features --store {folder} --mirror {mirror}" in said
    assert f"tabflow prepare --store {folder} --mirror {mirror} --features CACHE" in said
    assert not (tmp_path / "refused").exists()  # nothing was written or started
    assert main([*launched, "--require-features", "--dataset", "toy", "--folder", str(tmp_path / "started")]) == 0
    assert asked == [(str(mirror), ("ForkToy",), ()), (str(mirror), (), ("toy",))]

    # a launch that ships its mirror asks before it ships anything
    monkeypatch.setattr("tabflow.worker.check_environment", lambda batch: None)
    monkeypatch.setattr("tabflow.ship.ship", lambda *args, **kwargs: pytest.fail("shipped before the mirror was read"))
    shipped = [*launched, "--ship", "--require-features", "--folder", str(tmp_path / "shipped")]
    assert main(shipped) == 2 and "lacks feature cache entries" in capsys.readouterr().err
    assert asked[-1] == (str(mirror), (), ()) and not (tmp_path / "shipped").exists()

    # a sampler that raises where the launch draws its rows refuses the launch with what it said
    from tabarena.run import SamplerDrawError

    def raising(batch, mirror, *, methods, datasets):
        raise SamplerDrawError("The sampler some_sampler@1 of ForkToy raised on toy: RuntimeError: no rows today")

    monkeypatch.setattr("tabarena.run.features_lacking", raising)
    assert main([*launched, "--require-features", "--folder", str(tmp_path / "raised")]) == 2
    said = capsys.readouterr().err
    assert "some_sampler@1 of ForkToy raised on toy" in said and "lacks feature cache entries" not in said
    assert "RuntimeError: no rows today. The launch draws the rows of each item" in said
    assert not (tmp_path / "raised").exists()
    monkeypatch.setattr("tabarena.run.features_lacking", lacking)

    # a mirror that is no folder here: a typo on this machine, the disk of the workers on a cluster
    gone = str(tmp_path / "no_such_mirror")
    far = ["launch", "--store", str(folder), "--mirror", gone, "--dry-run", "--require-features"]
    count = len(asked)
    assert main([*far, "--backend", "local", "--folder", str(tmp_path / "typo")]) == 2
    assert f"The mirror {gone} is no folder on this machine." in capsys.readouterr().err
    assert main([*far, "--backend", "skypilot", "--ship", "--folder", str(tmp_path / "typo")]) == 2
    assert f"The mirror {gone} is no folder on this machine." in capsys.readouterr().err
    assert not (tmp_path / "typo").exists()
    assert main([*far, "--backend", "slurm", "--folder", str(tmp_path / "cluster")]) == 0
    assert "are not checked before it starts" in capsys.readouterr().out and len(asked) == count


def test_a_worker_is_told_of_a_gpu_only_by_a_launch_that_has_one(flow, tmp_path, monkeypatch):
    """Every launch said ``--gpus 0`` before, and a worker read that as "ask no card": no card was ever asked."""
    folder = flow.tmp / "run"
    RunStore.open(folder).save_batch(flow.batch(flow.item()))
    monkeypatch.setattr("tabflow.backends.torch_kernels", lambda: ("2.13.0+cu129", (120,)))
    launch = ["launch", "--store", str(folder), "--backend", "slurm", "--dry-run"]
    assert main([*launch, "--folder", str(tmp_path / "cpu")]) == 0
    assert "--gpus" not in next((tmp_path / "cpu").glob("*.sbatch")).read_text().split("tabflow work")[1]
    assert main([*launch, "--gpus", "1", "--folder", str(tmp_path / "gpu")]) == 0
    assert " --gpus 1 " in next((tmp_path / "gpu").glob("*.sbatch")).read_text().split("tabflow work")[1]

    # a card without a GPU to put it in: the machines of that launch would have none
    assert (
        main([*launch, "--backend", "skypilot", "--accelerator", "RTXPRO6000", "--folder", str(tmp_path / "no")]) == 2
    )
    assert not (tmp_path / "no").exists()
    sky = [*launch, "--backend", "skypilot", "--gpus", "1", "--folder", str(tmp_path / "l4")]
    assert main(sky) == 0  # a GPU launch that names no card gets the card of the GPU track
    assert yaml.safe_load(next((tmp_path / "l4").glob("*.yaml")).read_text())["resources"]["accelerators"] == {"L4": 1}

    seen = {}
    monkeypatch.setattr("tabflow.worker.work", lambda queue, mirror, **options: seen.update(options) or 0)
    assert main(["work", "--store", str(folder)]) == 0 and seen["gpus"] == 0
    assert main(["work", "--store", str(folder), "--gpus", "1"]) == 0 and seen["gpus"] == 1


def test_every_command_names_its_store():
    for command in ("plan", "prepare", "features", "explain", "launch", "work", "status", "triage"):
        with pytest.raises(SystemExit):
            parser().parse_args([command])
    args = parser().parse_args(["launch", "--store", "s", "--backend", "slurm", "--workers", "4", "--dry-run"])
    assert (args.backend, args.workers, args.dry_run) == ("slurm", 4, True)


def test_features_computes_the_entries_of_a_batch_in_its_mirror_and_publishes_them(flow, monkeypatch, capsys):
    store, mirror, seen = flow.tmp / "run", flow.tmp / "mirror", {}
    batch = flow.batch(flow.item(method="FlowToy"))
    RunStore.open(store).save_batch(batch)

    def build(planned, into, say=None, cells=None):
        seen.update(items=planned.items, mirror=into)
        say("toy r0_f0: split steps")
        return ["slow@1-abc/toy/k/r0_f0-ff.parquet", "slow@1-abc/toy/k/r0_f1-ee-0123456789ab.unused"]

    def publish(cache):
        seen.update(hub=cache.hub, local=cache.local)
        return ["slow@1-abc/toy/k/r0_f0-ff.parquet", "slow@1-abc/step.json"]

    monkeypatch.setattr("tabarena.run.build_features", build)
    monkeypatch.setattr("tabarena.pipeline.FeatureCache.publish", publish)
    assert main(["features", "--store", str(store), "--mirror", str(mirror)]) == 0
    assert seen == {"items": batch.items, "mirror": str(mirror)}  # nothing is published unless a cache is named
    out = capsys.readouterr().out
    assert "2 feature cache entries computed into" in out
    assert ", 1 of them notes of a step that has no column left on a split." in out
    assert main(["features", "--store", str(store), "--mirror", str(mirror), "--publish", "org/name@cache"]) == 0
    assert (seen["hub"], seen["local"]) == ("org/name@cache", mirror / "features")
    assert "2 feature cache files published to org/name@cache" in capsys.readouterr().out


def test_features_on_a_backend_is_one_job_that_keeps_its_entries_in_the_store(flow, capsys):
    """An entry stores the seconds of the machine that computed it, so a run computes its entries on such a one."""
    store, mirror, launch = flow.tmp / "run", flow.tmp / "mirror", flow.tmp / "launch"
    RunStore.open(store).save_batch(flow.batch(flow.item(method="FlowToy")))
    sky = ["--backend", "skypilot", "--cpus", "8", "--dry-run", "--folder", str(launch)]
    assert main(["features", "--store", str(store), "--mirror", str(mirror), *sky]) == 0
    (task_file,) = launch.glob("feat-*.yaml")
    task = yaml.safe_load(task_file.read_text())
    assert task["resources"] == {"use_spot": True, "cpus": "8+", "memory": "64+"}
    ran = f"-P -m tabflow features --store {store} --mirror {mirror} --backend local --keep"
    assert task["run"].strip().endswith(ran)
    printed = capsys.readouterr().out
    assert "would run: sky jobs launch" in printed
    assert f"tabflow features --store {store} --mirror {mirror} --collect" in printed
    assert not (store / "features").exists()  # a dry run computes nothing and keeps nothing


def test_a_machine_keeps_the_entries_it_computes_and_collect_brings_them_home(flow, monkeypatch, capsys):
    """Three machines on one run store: one that is preempted, the one that replaces it, and the maintainer's."""
    store, entries = flow.tmp / "run", ["slow@1-abc/toy/k/r0_f0-ff.parquet", "slow@1-abc/toy/k/r0_f1-ff.parquet"]
    RunStore.open(store).save_batch(flow.batch(flow.item(method="FlowToy")))
    computed = []

    def build(preempted_after: int | None = None):
        def run(planned, into, say=None, cells=None):
            written = []
            for number, entry in enumerate(entries):
                say(f"toy split {number}")
                if number == preempted_after:
                    raise KeyboardInterrupt
                file = flow.tmp / into / "features" / entry
                if not file.exists():
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(f"{into} {entry}".encode())
                    (file.parents[2] / "step.json").write_text("{}")
                    written.append(entry)
            computed.append(written)
            return written

        return run

    def features(mirror: str, *more: str) -> int:
        return main(["features", "--store", str(store), "--mirror", str(flow.tmp / mirror), *more])

    monkeypatch.setattr("tabarena.run.build_features", build(preempted_after=1))
    with pytest.raises(KeyboardInterrupt):
        features("first", "--keep")
    kept = sorted(p.relative_to(store / "features").as_posix() for p in (store / "features").rglob("*") if p.is_file())
    assert kept == ["slow@1-abc/step.json", entries[0]], "what was whole when the machine was lost is in the store"

    monkeypatch.setattr("tabarena.run.build_features", build())
    assert features("second", "--keep") == 0
    assert computed == [[entries[1]]], "the machine that replaces it computes what the store lacks"
    assert (flow.tmp / "second" / "features" / entries[0]).read_bytes().endswith(b"first " + entries[0].encode())
    printed = capsys.readouterr().out
    assert "2 of the 2 feature cache files" in printed and "1 feature cache files kept in the run store" in printed

    published = []
    monkeypatch.setattr("tabarena.pipeline.FeatureCache.publish", lambda cache: published.append(cache.entries()) or [])
    monkeypatch.setattr("tabarena.run.build_features", lambda *a, **k: pytest.fail("collect computes nothing"))
    assert features("home", "--collect", "--publish", "org/name@cache") == 0
    assert published == [["slow@1-abc/step.json", *entries]]
    assert "3 of the 3 feature cache files" in capsys.readouterr().out
    assert features("home", "--collect") == 0
    assert "0 of the 3 feature cache files" in capsys.readouterr().out, "a file the mirror holds is left as it is"
    assert not list((flow.tmp / "home").rglob("*.part"))

    monkeypatch.setattr("tabarena.run.build_features", build())
    assert features("alone") == 0  # without --keep nothing reads or writes the store's entries
    assert computed[-1] == entries and len(list((store / "features").rglob("*.parquet"))) == 2


def test_features_keeps_the_cells_of_row_encoders_outside_the_mirror_and_in_the_run_store(flow, monkeypatch, capsys):
    """A row encoder's output is built once per dataset: next to the mirror, kept in the store, never shipped."""
    store, mirror, launch = flow.tmp / "run", flow.tmp / "mirror", flow.tmp / "launch"
    item = flow.item(method="FlowToy")
    RunStore.open(store).save_batch(flow.batch(item))
    array, about, seen = "enc@1-abc/toy/fp/cells-note/0000000000.npy", "enc@1-abc/toy/fp/block-0000000000.json", []

    def build(planned, into, say=None, cells=None):
        seen.append([item.task.name for item in planned.items])
        for name in (array, about, f"{array}.part", "enc@1-abc/toy/fp/cells.json.part"):
            (cells / name).parent.mkdir(parents=True, exist_ok=True)
            (cells / name).write_bytes(b"cells")
        say("toy r0_f0: split steps")
        return []

    monkeypatch.setattr("tabarena.run.build_features", build)
    features = ["features", "--store", str(store), "--mirror", str(mirror)]
    assert main([*features, "--cells", str(mirror / "cells")]) == 2
    assert "outside the mirror" in capsys.readouterr().err
    assert main([*features, "--dataset", "no_such_task"]) == 2 and "has no item on" in capsys.readouterr().err
    only = ["--dataset", item.task.name]  # a machine that is given tasks computes those of the batch and no other
    assert main([*features, "--cells", str(flow.tmp / "first"), "--keep", *only]) == 0 and seen == [[item.task.name]]
    kept = sorted(p.relative_to(store / "cells").as_posix() for p in (store / "cells").rglob("*") if p.is_file())
    assert kept == [about, array], "what is still being written stays on the machine"
    assert not list(mirror.rglob("*.npy"))

    monkeypatch.setattr("tabarena.run.build_features", lambda *a, **k: pytest.fail("collect computes nothing"))
    assert main([*features, "--cells", str(flow.tmp / "home"), "--collect"]) == 0
    assert (flow.tmp / "home" / array).read_bytes() == b"cells"
    assert "2 of the 2 files of row encoders" in capsys.readouterr().out

    sky = ["--backend", "skypilot", "--gpus", "1", "--disk-gb", "500", "--dry-run", "--folder", str(launch)]
    assert main([*features, "--cells", str(flow.tmp / "home"), *only, *sky]) == 0
    (task_file,) = launch.glob("feat-*.yaml")
    task = yaml.safe_load(task_file.read_text())
    ran = f"features --store {store} --mirror {mirror} --backend local --keep --cells cells --dataset {item.task.name}"
    assert task["run"].strip().endswith(ran), "a machine writes them on its own disk"
    assert task["resources"]["disk_size"] == 500

    # before a machine is started, what the row encoders read from the Hub is fetched into the mirror it gets
    order = []
    monkeypatch.setattr("tabflow.cli._on_a_machine", lambda *a, **k: order.append("machine"))
    monkeypatch.setattr("tabarena.run.fetch_encoder_weights", lambda planned, into: order.append(into) or {})
    assert main([*features, "--cells", str(flow.tmp / "home"), "--backend", "skypilot", "--gpus", "1"]) == 0
    assert order == [str(mirror), "machine"]


def test_prepare_fetches_from_the_feature_cache_it_is_told(flow, monkeypatch, capsys):
    store, seen = flow.tmp / "run", []
    RunStore.open(store).save_batch(flow.batch(flow.item(method="FlowToy")))
    monkeypatch.setattr("tabarena.run.prepare", lambda batch, mirror, env: seen.append(env.feature_cache) or [])
    monkeypatch.setenv("TABARENA_FEATURE_CACHE", "org/from-the-environment")
    assert main(["prepare", "--store", str(store), "--mirror", str(flow.tmp / "mirror")]) == 0
    assert "No feature cache file of this batch was fetched from org/from-the-environment" in capsys.readouterr().out
    assert main(["prepare", "--store", str(store), "--mirror", str(flow.tmp / "mirror"), "--features", "org/x"]) == 0
    assert seen == ["org/from-the-environment", "org/x"]


def test_a_plan_of_an_arena_needs_a_certificate_or_a_reason(tmp_path, monkeypatch, capsys):
    register_toys()
    release(tmp_path, monkeypatch)
    monkeypatch.setenv(ENV_CERTIFICATES, str(tmp_path / "certificates"))
    plan = ["plan", "--release", RELEASE, "--method", "ToySystem", "--configs", "1"]
    arena = [*plan, "--arena", "tabarena-v0.2", "--splits", "lite", "--no-results", "a test plan"]

    assert main([*plan, "--store", str(tmp_path / "generic")]) == 2
    assert "needs --budget-a and --budget-b" in capsys.readouterr().err
    budget = ["--budget-a", "1", "--budget-b", "0.5", "--uncertified", "a reason that nothing would read"]
    assert main([*plan, *budget, "--store", str(tmp_path / "generic")]) == 2
    assert "a plan without --arena asks for none" in capsys.readouterr().err
    generic = str(tmp_path / "generic")
    assert main([*plan, "--budget-a", "1", "--budget-b", "0.5", "--splits", "lite", "--store", generic]) == 2
    assert "names a split set of an arena" in capsys.readouterr().err
    assert main([*plan, "--budget-a", "1", "--budget-b", "0.5", "--study", "smoke", "--store", generic]) == 2
    assert "smoke is a study of an arena" in capsys.readouterr().err
    assert main([*plan, "--study", "smoke", "--store", generic]) == 2
    assert "smoke is a study of an arena" in capsys.readouterr().err, "the arena is what the command lacks"
    for empty in (["--splits", ""], ["--uncertified", " "]):  # an empty text is given, and states nothing
        for kind in ([*plan, "--budget-a", "1", "--budget-b", "0.5"], arena):
            with pytest.raises(SystemExit):
                main([*kind, *empty, "--store", generic])
            assert f"{empty[0]}: takes a text" in capsys.readouterr().err
    assert main([*plan, "--budget-a", "1", "--budget-b", "0.5", "--fit-max-s", "5", "--store", generic]) == 2
    assert "0 <= fit_min_s <= fit_max_s, not 3600 and 5" in capsys.readouterr().err
    assert main([*plan, "--budget-a", "1", "--budget-b", "0.5", "--seed-replicate", "1", "--store", generic]) == 2
    assert "is a study" in capsys.readouterr().err
    assert not (tmp_path / "generic").exists()
    least = ["--budget-a", "0.5", "--budget-b", "0", "--fit-min-s", "0", "--study", "mine"]
    assert main([*plan, *least, "--store", str(tmp_path / "least")]) == 0
    capsys.readouterr()
    named = RunStore.open(tmp_path / "least").batch().items
    assert {item.budget.fit_s for item in named} == {0.5 * 4}, "a least budget of 0 is given, not absent"
    assert {item.study_name for item in named} == {"mine"}, "a name no arena has is the name of the plan"
    most = ["--budget-a", "1", "--budget-b", "0.5", "--fit-min-s", "0", "--fit-max-s", "5"]
    assert main([*plan, *most, "--store", str(tmp_path / "most")]) == 0
    capsys.readouterr()
    assert {item.budget.fit_s for item in RunStore.open(tmp_path / "most").batch().items} == {5.0 * 4}
    limits = ["--budget-a", "0", "--budget-b", "1", "--fit-min-s", "7", "--fit-max-s", "9", "--splits", "first"]
    assert main([*plan, *limits, "--store", str(tmp_path / "limits")]) == 0
    capsys.readouterr()
    limited = RunStore.open(tmp_path / "limits").batch().items
    assert {item.budget.fit_s for item in limited} == {7.0 * 4}, "the least budget, times four for a system"
    assert len({item.task.name for item in limited}) == len(limited), "the first split of each task"
    refused_alone = (["--splits", "first"], ["--budget-a", "0"], ["--budget-b", "0.5"])
    for own in (*refused_alone, ["--fit-min-s", "0"], ["--fit-max-s", "60"]):
        assert main([*arena, *own, "--store", str(tmp_path / "refused"), "--uncertified", "a smoke run"]) == 2
        said = capsys.readouterr().err
        assert own[0] in said and "takes its budgets from the arena" in said
    assert main([*arena, "--store", str(tmp_path / "refused")]) == 2
    assert "ToySystem: it has no certificate" in capsys.readouterr().err
    assert not (tmp_path / "refused").exists()

    assert main([*arena, "--store", str(tmp_path / "study"), "--uncertified", "a smoke run"]) == 0
    assert "ToySystem is planned without a certificate: a smoke run (it has no certificate)" in capsys.readouterr().out
    study = RunStore.open(tmp_path / "study").batch()
    assert (len(study.items), {item.certificate for item in study.items}) == (3, {""})
    assert study.uncertified == {"ToySystem": "a smoke run (it has no certificate)"}

    seeds = [*arena, "--uncertified", "a smoke run", "--seed-replicate", "1"]
    assert main([*seeds, "--store", str(tmp_path / "unnamed")]) == 2
    assert "is a study: give it a study_name" in capsys.readouterr().err
    assert main([*seeds, "--study", "seeds", "--store", str(tmp_path / "seeds")]) == 0
    capsys.readouterr()
    planned = RunStore.open(tmp_path / "seeds").batch().items
    assert {(item.seed_replicate, item.study_name) for item in planned} == {(1, "seeds")}

    key = _certify("ToySystem")
    assert main([*arena, "--store", str(tmp_path / "run")]) == 0
    planned = RunStore.open(tmp_path / "run").batch()
    assert ({item.certificate for item in planned.items}, planned.uncertified) == ({key}, {})


def test_a_study_the_arena_names_is_planned_by_its_name(tmp_path, monkeypatch, capsys):
    register_toys()
    release(tmp_path, monkeypatch, temporal=True)
    monkeypatch.setenv(ENV_CERTIFICATES, str(tmp_path / "certificates"))
    plan = [
        "plan",
        "--release",
        RELEASE,
        "--method",
        "ToySystem",
        "--configs",
        "1",
        "--arena",
        "tabarena-v0.2",
        "--no-results",
        "a test plan",
    ]
    plan += ["--uncertified", "a smoke run"]
    temporal = [*plan, "--splits", "full"]  # the toy tasks have no core split count

    assert main([*temporal, "--study", "temporal-gap", "--store", str(tmp_path / "gap")]) == 0
    capsys.readouterr()
    planned = RunStore.open(tmp_path / "gap").batch().items
    assert {(item.task.name, item.study_name) for item in planned} == {("toy_time_gap", "temporal-gap")}
    assert {item.study["validation"]["params"]["gap"] for item in planned} == {True}

    assert main([*temporal, "--study", "temporal-entities-together", "--store", str(tmp_path / "none")]) == 2
    assert "runs on no task" in capsys.readouterr().err
    assert not (tmp_path / "none").exists()

    smoke = [argument for argument in plan if argument not in ("--configs", "1")]
    assert main([*smoke, "--study", "smoke", "--store", str(tmp_path / "smoke")]) == 0
    planned = RunStore.open(tmp_path / "smoke").batch().items
    assert len(planned) == 5, "the first split of the five tasks, the default config"
    assert {(item.repeat, item.fold, item.config) for item in planned} == {(0, 0, 0)}
    # the fits of the sample are short, and a prediction is of a sample of the test side under the same limit
    assert {(item.budget.fit_s, item.budget.predict_s) for item in planned} == {(1_800.0, 1_800.0)}
    assert {(item.machine, item.test_sample["max_rows"]) for item in planned} == {("default", 10_000)}


def test_a_rerun_of_certified_items_needs_a_certificate_of_the_fixed_version(flow, monkeypatch, capsys):
    monkeypatch.setenv(ENV_CERTIFICATES, str(flow.tmp / "certificates"))
    folder, worklists = flow.tmp / "run", flow.tmp / "triage"
    raised = dataclasses.replace(flow.item(5), certificate="0123456789abcdef")
    store = RunStore.open(folder)
    store.save_batch(flow.batch(raised))
    run_item(raised, env=toy_env(flow.tmp / "out"))
    store.commit(raised, flow.tmp / "out" / "results" / raised.method / raised.key)
    triage = ["triage", "--store", str(folder), "--worklists", str(worklists)]
    assert main(triage) == 1
    path = worklists / "ForkToy" / "0.yaml"
    (entry,) = yaml.safe_load(path.read_text())
    entry.update({"class": "wrapper_bug", "rerun": "affected", "decided_by": "maintainer"})
    entry["status"] = "fixed_in_version_1"
    path.write_text(yaml.safe_dump([entry], sort_keys=False))
    capsys.readouterr()

    assert main([*triage, "--rerun-store", str(flow.tmp / "refused")]) == 2
    assert "ForkToy cannot rerun: it has no certificate." in capsys.readouterr().err
    assert not (flow.tmp / "refused").exists()

    assert main([*triage, "--rerun-store", str(flow.tmp / "study"), "--uncertified", "the fix is on a branch"]) == 0
    study = RunStore.open(flow.tmp / "study").batch()
    assert [item.certificate for item in study.items] == [""]
    assert [item.key for item in study.items] == [raised.retry().key], "planned as the attempt after the failed one"
    assert study.uncertified == {"ForkToy": "the fix is on a branch (it has no certificate)"}

    key = _certify("ForkToy")
    assert main([*triage, "--rerun-store", str(flow.tmp / "rerun")]) == 0
    rerun = RunStore.open(flow.tmp / "rerun").batch()
    assert ([item.certificate for item in rerun.items], rerun.uncertified) == ([key], {})

    # the fix is in the plan: the items are planned again into a store, and the rerun takes its limits from there
    longer = dataclasses.replace(raised.budget, predict_s=raised.budget.predict_s + 600.0)
    today = dataclasses.replace(flow.batch(dataclasses.replace(raised, budget=longer)), **_here())
    RunStore.open(flow.tmp / "plan").save_batch(today)
    assert main([*triage, "--rerun-store", str(flow.tmp / "replanned"), "--replan", str(flow.tmp / "plan")]) == 0
    (replanned,) = RunStore.open(flow.tmp / "replanned").batch().items
    assert (replanned.key, replanned.budget, replanned.certificate) == (raised.retry().key, longer, key)

    # a plan that does not fit the run is an error line and plans nothing, and so is --replan with no store to plan
    capsys.readouterr()
    RunStore.open(flow.tmp / "empty").save_batch(dataclasses.replace(today, items=()))
    assert main([*triage, "--rerun-store", str(flow.tmp / "unfit"), "--replan", str(flow.tmp / "empty")]) == 2
    assert "The plan to rerun from lacks ForkToy" in capsys.readouterr().err
    assert not (flow.tmp / "unfit").exists()
    assert main([*triage, "--replan", str(flow.tmp / "plan")]) == 2
    assert "name the store to plan" in capsys.readouterr().err
    assert main([*triage, "--uncertified", "a reason that nothing would read"]) == 2
    assert "name the store to plan" in capsys.readouterr().err


def _here() -> dict[str, str]:
    """The environment and the code a plan of this process is made for."""
    return {"lock_hash": lock_hash(), "code_sha": code_sha()}


def test_features_refuses_the_arguments_it_would_ignore(flow, tmp_path, capsys):
    folder = flow.tmp / "run"
    RunStore.open(folder).save_batch(flow.batch(flow.item()))
    features = ["features", "--store", str(folder), "--mirror", str(tmp_path / "mirror")]

    assert main([*features, "--backend", "skypilot", "--dry-run", "--collect"]) == 2
    assert "follow on this machine" in capsys.readouterr().err
    assert main([*features, "--dry-run"]) == 2
    assert "on this machine there is none" in capsys.readouterr().err
    assert not (tmp_path / "mirror" / "features").exists(), "nothing was computed"
    # a card without a GPU to put it in, as for a launch: the machine would have none
    card = ["--backend", "skypilot", "--dry-run", "--accelerator", "RTXPRO6000", "--folder", str(tmp_path / "job")]
    assert main([*features, *card]) == 2
    assert "names the card of a machine with --gpus, and this one has none" in capsys.readouterr().err
    assert not (tmp_path / "job").exists()


def test_rerun_asks_for_one_more_attempt_of_the_failures_it_is_narrowed_to(flow, capsys):
    folder = flow.tmp / "run"
    raised, killed = flow.item(5), flow.item(1)
    store = RunStore.open(folder)
    store.save_batch(flow.batch(raised, killed))
    run_item(raised, env=toy_env(flow.tmp / "out"))
    store.commit(raised, flow.tmp / "out" / "results" / raised.method / raised.key)
    record_failure(killed, "oom_gpu", -9, "killed", store=flow.tmp / "killed")
    store.commit(killed, flow.tmp / "killed" / killed.method / killed.key)
    asked = ["rerun", "--store", str(folder), "--reason", "a card with 48 GB", "--by", "maintainer"]

    assert main([*asked, "--cause", "oom_gpu", "--dry-run"]) == 0
    assert "1 failed items would run once more" in capsys.readouterr().out
    assert store.read_json(store.key(killed, "rerun.json")) is None

    assert main([*asked, "--cause", "oom_gpu"]) == 0
    out = capsys.readouterr().out
    assert f"ForkToy/{killed.key}: oom_gpu" in out and raised.key not in out
    assert store.read_json(store.key(killed, "rerun.json"))["reason"] == "a card with 48 GB"
    assert store.read_json(store.key(raised, "rerun.json")) is None
    assert main(["status", "--store", str(folder)]) == 0
    status = capsys.readouterr().out
    assert "failed: exception 1" in status and "oom_gpu" not in status, "the asked item waits for its next attempt"


def test_a_launch_can_name_the_datasets_and_the_gpu_of_its_workers(flow, tmp_path):
    folder = flow.tmp / "run"
    RunStore.open(folder).save_batch(flow.batch(flow.item()))
    launched = ["launch", "--store", str(folder), "--backend", "skypilot", "--gpus", "1", "--dry-run"]
    larger = ["--accelerator", "RTXPRO6000", "--dataset", "toy", "--folder", str(tmp_path / "launch")]

    assert main([*launched, *larger]) == 0

    (path,) = (tmp_path / "launch").glob("*.yaml")
    task = yaml.safe_load(path.read_text())
    assert task["resources"]["accelerators"] == {"RTXPRO6000": 1}
    assert "--machine default" in task["run"] and "--dataset toy --rank" in task["run"]


def test_an_on_demand_launch_can_take_the_items_planned_for_preemptible_machines(flow, tmp_path, capsys):
    folder = flow.tmp / "run"
    RunStore.open(folder).save_batch(flow.batch(flow.item()))
    launched = ["launch", "--store", str(folder), "--backend", "skypilot", "--dry-run", "--all-items"]

    assert main([*launched, "--folder", str(tmp_path / "spot")]) == 2
    assert "--all-items is for machines that are not preempted" in capsys.readouterr().err
    assert not (tmp_path / "spot").exists()

    assert main([*launched, "--on-demand", "--folder", str(tmp_path / "kept")]) == 0
    (path,) = (tmp_path / "kept").glob("*.yaml")
    task = yaml.safe_load(path.read_text())
    assert task["resources"]["use_spot"] is False and "--preemptible" not in task["run"]
    assert main([*launched[:-1], "--on-demand", "--folder", str(tmp_path / "planned")]) == 0
    (path,) = (tmp_path / "planned").glob("*.yaml")
    assert " --preemptible 0 " in yaml.safe_load(path.read_text())["run"]


def test_a_launch_that_ships_refuses_a_card_the_installed_torch_has_no_kernels_for(flow, tmp_path, capsys, monkeypatch):
    folder = flow.tmp / "run"
    RunStore.open(folder).save_batch(dataclasses.replace(flow.batch(flow.item()), **_here()))
    monkeypatch.setattr("tabflow.backends.torch_kernels", lambda: ("2.13.0+cu126", (75, 80, 86, 90)))
    sky = ["--backend", "skypilot", "--gpus", "1", "--ship", "--dry-run", "--accelerator", "RTXPRO6000"]

    assert main(["launch", "--store", str(folder), *sky, "--folder", str(tmp_path / "launch")]) == 2
    assert "none that runs on RTXPRO6000 (sm_120)" in capsys.readouterr().err
    features = ["features", "--store", str(folder), "--mirror", str(tmp_path / "mirror")]
    assert main([*features, *sky, "--folder", str(tmp_path / "launch")]) == 2
    assert "none that runs on RTXPRO6000 (sm_120)" in capsys.readouterr().err
    assert not (tmp_path / "launch").exists() and not (folder / "shipped").exists(), "nothing shipped, no job written"
    # certify asks before it mirrors a dataset for the machine
    monkeypatch.setattr(
        "tabflow.cli._mirrored_datasets", lambda args: pytest.fail("mirrored before the card was asked")
    )
    certify = ["certify", "--store", str(folder), "--method", "LightGBM", "--tier", "contamination"]
    assert main([*certify, "--release", "toy@1", *sky, "--folder", str(tmp_path / "launch")]) == 2
    assert "none that runs on RTXPRO6000 (sm_120)" in capsys.readouterr().err
    # a launch on this machine or on SLURM names no card: a build without CUDA computes on none
    monkeypatch.setattr("tabflow.backends.torch_kernels", lambda: ("2.13.0+cpu", None))
    here = ["launch", "--store", str(folder), "--gpus", "1", "--dry-run", "--folder", str(tmp_path / "launch")]
    for backend in ("local", "slurm"):
        assert main([*here, "--backend", backend]) == 2
        assert "built without CUDA" in capsys.readouterr().err
    assert not (tmp_path / "launch").exists()
    assert main(["launch", "--store", str(folder), "--dry-run", "--folder", str(tmp_path / "launch")]) == 0


def test_a_launch_starts_no_machine_with_a_mirror_that_lacks_what_its_items_read(flow, tmp_path, capsys, monkeypatch):
    folder, mirror = flow.tmp / "run", tmp_path / "mirror"
    mirror.mkdir()
    RunStore.open(folder).save_batch(flow.batch(flow.item()))
    asked = []

    def lacks(batch, mirror, *, methods, datasets):
        asked.append((len(batch.items), str(mirror), tuple(methods), tuple(datasets)))
        return [] if datasets else ["the weights toy/net@abc of ForkToy"]

    monkeypatch.setattr("tabarena.run.mirror_lacks", lacks)
    launched = ["launch", "--store", str(folder), "--backend", "skypilot", "--mirror", str(mirror), "--dry-run"]

    assert main([*launched, "--method", "ForkToy", "--folder", str(tmp_path / "refused")]) == 2
    said = capsys.readouterr().err
    assert "lacks what the items of this launch read: the weights toy/net@abc of ForkToy" in said
    assert f"tabflow prepare --store {folder} --mirror {mirror}" in said
    assert not (tmp_path / "refused").exists()  # nothing was written or started
    assert main([*launched, "--dataset", "toy", "--folder", str(tmp_path / "started")]) == 0
    assert asked == [(1, str(mirror), ("ForkToy",), ()), (1, str(mirror), (), ("toy",))]
    # a mirror this machine does not see is one of the workers: nothing can be read of it here
    elsewhere = [*launched[:-3], "--mirror", "/not/on/this/machine", "--dry-run", "--folder", str(tmp_path / "far")]
    assert main(elsewhere) == 0 and len(asked) == 2


def test_a_launch_is_for_one_machine_tier_and_says_what_waits_for_the_other(flow, tmp_path, capsys, monkeypatch):
    folder = flow.tmp / "run"
    big = dataclasses.replace(flow.item(method="FlowToy"), machine="large")
    RunStore.open(folder).save_batch(flow.batch(flow.item(), big))
    launched = ["launch", "--store", str(folder), "--backend", "skypilot", "--gpus", "1", "--dry-run"]

    assert main([*launched, "--folder", str(tmp_path / "usual")]) == 0
    assert "1 items are planned for the large machine tier: this launch takes none" in capsys.readouterr().out
    larger = ["--machine", "large", "--accelerator", "RTXPRO6000", "--folder", str(tmp_path / "large")]
    assert main([*launched, *larger]) == 0
    assert "1 items are planned for the default machine tier" in capsys.readouterr().out
    (path,) = (tmp_path / "large").glob("*.yaml")
    task = yaml.safe_load(path.read_text())
    assert task["resources"]["accelerators"] == {"RTXPRO6000": 1} and "--machine large" in task["run"]
    queue = ["work", "--store", str(folder), "--machine", "large"]
    assert parser().parse_args(queue).machine == "large" and parser().parse_args(queue[:3]).machine is None
    elsewhere = [*launched, "--dataset", "another", "--folder", str(tmp_path / "narrow")]
    assert main(elsewhere) == 0 and "machine tier" not in capsys.readouterr().out  # no item of the dataset waits

    seen = []
    monkeypatch.setattr("tabflow.worker.work", lambda queue, *args, **kwargs: seen.append(queue) or 0)
    assert main(queue) == 0 and main(queue[:3]) == 0
    assert [[item.method for item in q.items] for q in seen] == [["FlowToy"], ["ForkToy", "FlowToy"]]


def test_certify_keeps_certificates_in_the_store_and_collect_brings_them_home(tmp_path, monkeypatch, capsys):
    """What a machine of a backend runs, and what the maintainer runs afterwards on the machine that plans."""
    import tabflow.cli as flow_cli

    asked = []

    def certify(argv: list[str], mirror: str | None = None) -> int:
        """Stands in for the checks: one passing gate, written where it is told."""
        assert mirror is None
        asked.append(argv)
        gate = CheckResult(name="ignores_test_labels", kind="gate", tier="fast", status="pass")
        write_certificate(new_certificate(argv[0], (0,), modules={}, packages={}, results=[gate]), argv[-1])
        return 0

    monkeypatch.setattr(flow_cli, "_run_certify", certify)
    store, machine, home = tmp_path / "run", tmp_path / "on_the_machine", tmp_path / "at_home"
    made = ["certify", "--store", str(store), "--method", "LightGBM", "--method", "TabICLv2", "--only", "weights"]
    assert main([*made, "--out", str(machine)]) == 0
    assert [call[:6] for call in asked] == [
        [name, "--tier", "fast", "--config", "0", "--only"] for name in ("LightGBM", "TabICLv2")
    ]
    kept = sorted(path.relative_to(store).parts[:2] for path in (store / "certificates").rglob("*.json"))
    assert kept == [("certificates", "LightGBM"), ("certificates", "TabICLv2")]

    capsys.readouterr()
    assert main(["certify", "--store", str(store), "--collect", "--out", str(home)]) == 0
    printed = capsys.readouterr().out
    assert sorted(path.parent.name for path in home.rglob("*.json")) == ["LightGBM", "TabICLv2"]
    assert printed.count("holds for the installed code") == 2  # the same code and lock made them
    with pytest.raises(SystemExit, match="--method"):
        main(["certify", "--store", str(store)])


def test_the_certificate_of_a_pipeline_comes_home_apart_from_the_method_s_own(tmp_path, monkeypatch):
    import tabflow.cli as flow_cli
    from tabarena.certify.certificate import read_certificates

    steps = {"features": {"id": "feature_steps", "version": 1}}

    def certify(argv: list[str], mirror: str | None = None) -> int:
        stated = json.loads(argv[argv.index("--pipeline") + 1])
        gate = CheckResult(name="respects_groups", kind="gate", tier="fast", status="pass")
        made = new_certificate(argv[0], (0,), modules={}, packages={}, results=[gate], pipeline=stated)
        write_certificate(made, argv[-1])
        return 0

    monkeypatch.setattr(flow_cli, "_run_certify", certify)
    store, home = str(tmp_path / "run"), str(tmp_path / "at_home")
    made = ["certify", "--store", store, "--method", "LightGBM", "--pipeline", json.dumps(steps)]
    assert main([*made, "--out", str(tmp_path / "machine")]) == 0
    assert main(["certify", "--store", store, "--collect", "--out", home]) == 0
    assert len(read_certificates("LightGBM", home, pipeline=steps)) == 1
    assert read_certificates("LightGBM", home) == []


def test_certify_on_a_backend_is_one_job_that_runs_the_same_command_there(tmp_path, capsys):
    store = tmp_path / "run"
    args = ["certify", "--store", str(store), "--method", "TabICLv2"]
    sky = ["--backend", "skypilot", "--gpus", "1", "--on-demand", "--dry-run", "--folder", str(tmp_path / "launch")]
    assert main([*args, *sky]) == 0
    (task_file,) = (tmp_path / "launch").glob("cert-*.yaml")
    task = yaml.safe_load(task_file.read_text())
    assert task["resources"] == {"use_spot": False, "accelerators": {"L4": 1}, "cpus": "16+", "memory": "64+"}
    assert (
        task["run"]
        .strip()
        .endswith(f"-P -m tabflow certify --store {store} --backend local --method TabICLv2 --tier fast --config 0")
    )
    printed = capsys.readouterr().out
    assert "would run: sky jobs launch" in printed and "--collect" in printed
    # the pipeline of an entrant reaches the machine as it was given
    stated = '{"features": {"id": "feature_steps", "version": 1}}'
    assert main([*args, *sky[:-1], str(tmp_path / "steps"), "--only", "respects_groups", "--pipeline", stated]) == 0
    (task_file,) = (tmp_path / "steps").glob("cert-*.yaml")
    run = shlex.split(yaml.safe_load(task_file.read_text())["run"])
    assert run[-4:] == ["--only", "respects_groups", "--pipeline", stated]
    with pytest.raises(SystemExit):
        main([*args, *sky, "--pipeline", "features"])
    capsys.readouterr()
    assert not (store / "launches").exists()  # a dry run starts nothing and records nothing
    # the card that is named is the card of the machine, and a card without a GPU is refused
    assert main([*args, *sky[:-1], str(tmp_path / "large"), "--accelerator", "RTXPRO6000"]) == 0
    (task_file,) = (tmp_path / "large").glob("cert-*.yaml")
    assert yaml.safe_load(task_file.read_text())["resources"]["accelerators"] == {"RTXPRO6000": 1}
    no_gpu = ["--backend", "skypilot", "--dry-run", "--accelerator", "RTXPRO6000", "--folder", str(tmp_path / "no")]
    assert main([*args, *no_gpu]) == 2
    assert "names the card of a machine with --gpus, and this one has none" in capsys.readouterr().err
    assert not (tmp_path / "no").exists()


def test_certify_sends_the_tasks_the_contamination_tier_probes_to_the_machine(tmp_path, monkeypatch, capsys):
    """The tier probes the tasks of a release with plain features: those are mirrored, and no other."""
    from data_foundry.release import RELEASE_STORE_ENV, build_release, get_release

    from tabarena.certify.certificate import TIERS
    from tests.tabflow.test_end_to_end import (
        RELEASE as TOY_RELEASE,
        _source,
    )

    sources = [_source(name, "binary", "roc_auc", 240) for name in ("toy_a", "toy_b", "toy_c")]
    build_release(TOY_RELEASE, sources, tmp_path / "released")
    monkeypatch.setenv(RELEASE_STORE_ENV, str(tmp_path / "released"))
    store, launch = tmp_path / "run", tmp_path / "launch"
    tier = ["--tier", "contamination", "--release", TOY_RELEASE, "--datasets", "toy_a", "toy_c"]
    sky = ["--backend", "skypilot", "--dry-run", "--folder", str(launch)]

    assert main(["certify", "--store", str(store), "--method", "TabICLv2", *tier, *sky]) == 0

    monkeypatch.delenv(RELEASE_STORE_ENV)
    mirrored = get_release(TOY_RELEASE, store=launch / "mirror" / "data")
    assert [spec.name for spec in mirrored.tasks()] == ["toy_a", "toy_b", "toy_c"], "the probe reads every spec"
    assert mirrored.task("toy_c").spec.name == "toy_c"
    with pytest.raises(FileNotFoundError, match="a mirror holds the datasets that were copied to it"):
        mirrored.task("toy_b")
    (task_file,) = launch.glob("cert-*.yaml")
    command = yaml.safe_load(task_file.read_text())["run"].strip()
    assert command.endswith(
        f"--mirror {launch / 'mirror'} --tier contamination --config 0 --release {TOY_RELEASE} --datasets toy_a toy_c"
    )

    with pytest.raises(SystemExit, match="name it with --release"):
        main(["certify", "--store", str(store), "--method", "TabICLv2", "--tier", "contamination"])
    (commands,) = [action for action in parser()._actions if action.choices and "certify" in action.choices]
    (tier,) = [action for action in commands.choices["certify"]._actions if action.dest == "tier"]
    assert set(tier.choices) == set(TIERS), "the command offers every tier of certify"


def test_a_plan_without_an_arena_sizes_a_task_by_the_columns_a_model_gets(tmp_path, monkeypatch, capsys):
    """The time column of the task reaches a model as its parts, and the budget counts them."""
    from data_foundry.release import get_release

    from tabarena.pipeline import DEFAULT_FEATURES
    from tabarena.run.budget import BudgetPolicy

    register_toys()
    release(tmp_path, monkeypatch, temporal=True)
    size = ["--budget-a", "1", "--budget-b", "1", "--fit-min-s", "0", "--fit-max-s", "1000000"]
    plan = ["plan", "--release", RELEASE, "--method", "ToySystem", "--configs", "1", "--splits", "first"]
    assert main([*plan, *size, "--store", str(tmp_path / "sized")]) == 0
    capsys.readouterr()
    planned = {item.task.name: item.budget.fit_s for item in RunStore.open(tmp_path / "sized").batch().items}
    spec = {spec.name: spec for spec in get_release(RELEASE).tasks()}["toy_time"]
    limits = {"a": 1.0, "b": 1.0, "fit_min_s": 0.0, "fit_max_s": 1_000_000.0}
    shipped = BudgetPolicy(**limits).budget(spec, system=True).fit_s
    handed = BudgetPolicy(**limits, features=DEFAULT_FEATURES).budget(spec, system=True).fit_s
    assert handed > shipped and planned["toy_time"] == handed


def test_certify_with_a_mirror_reads_the_weights_it_holds(tmp_path, monkeypatch):
    import tabflow.cli as flow_cli
    from tabarena.certify.probe import HUB_MIRROR_ENV

    seen = {}

    def run(command, check, env):
        seen.update(env)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(flow_cli.subprocess, "run", run)
    (tmp_path / "data").mkdir()
    assert flow_cli._run_certify(["LightGBM"], str(tmp_path)) == 0
    assert HUB_MIRROR_ENV not in seen  # a mirror without weights leaves the probe to fetch them
    (tmp_path / "hub").mkdir()
    assert flow_cli._run_certify(["LightGBM"], str(tmp_path)) == 0
    assert seen[HUB_MIRROR_ENV] == str((tmp_path / "hub").resolve())
