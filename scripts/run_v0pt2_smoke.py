"""The smoke run of TabArena-v0.2: a small roster through every stage, from a plan to a leaderboard.

The arena names a study ``smoke`` (:data:`tabarena.contexts.tabarena_v0pt2.STUDY_PLANS`): the first split of every
task of a release, at most 10,000 train rows and a million train cells drawn with the seed all methods share,
three inner folds, and 30 minutes for a fit, for the fit of a system and for a prediction. The test side is
sampled under the same bounds, so every task runs on the default machine tier. This script plans a roster under
it and turns the finished run stores into a leaderboard. The stages between the two are those of a real run, and the
plan prints their commands.

    # 1. Plan: one run store per machine kind below --store, and the commands of the next steps.
    python -P scripts/run_v0pt2_smoke.py plan --release TabArena-v0.2-dev-hub@2026.12.0-rc5 \
        --store gs://<bucket>/<prefix>/smoke

    # 2. Certify, prepare, compute the feature cache entries that are missing and launch with tabflow, as the
    #    plan prints them, and copy the run stores back.

    # 3. Evaluate: pack and upload the run stores into a folder that stands for the results bucket, then
    #    write the leaderboard, a figure of it and the website output.
    python -P scripts/run_v0pt2_smoke.py evaluate --release TabArena-v0.2-dev-hub@2026.12.0-rc5 \
        --run smoke/cpu --run smoke/gpu --out smoke/evaluation

A smoke run passes when every planned item of every method finished. ``evaluate`` lists the failed items and
exits with 1 while there is one, and no cell of the leaderboard is imputed. A failure of a smoke run is something to
fix, never something to sign off:

* a crash outside the method (the machine, Ray, a network read): ``tabflow rerun --store <run> --cause exception
  --reason ... --by ...`` asks for one more attempt, and ``tabflow launch`` starts workers for it;
* a fit that does not fit its machine: the method fits less (fewer rows, folds in sequence, a smaller batch) or
  the study changes. No item gets a larger machine than the other items of its task;
* a bug in the method or the run path: fix it, close the entries of ``tabflow triage`` as ``fixed_in_version_N``,
  plan the reruns into a new run store (``tabflow triage --rerun-store``), and pass both stores as ``--run``;
* a limit of the study that a method of the roster cannot meet: change the study, plan the roster again into
  a root of its own, and give that plan to the rerun (``tabflow triage --rerun-store ... --replan <its run
  store>``), so the failed items run again under the study as it is now.

A smoke test of one method on a few tasks is the same three steps with ``plan --method NAME --dataset TASK``
(both repeat): ``evaluate`` writes the leaderboard of the tasks the run stores planned. A leaderboard compares entries,
so it needs two of them: a second method, or a second config of the one (``--method NAME=2``). With one entry
``evaluate`` writes its results per task and no leaderboard. The feature cache of the study serves any method, because
an entry is keyed by the step, the dataset build, the split and the sampled rows.

The default roster holds one method of every kind the run path treats differently: three CPU models with a second
config, so tuning and the ensemble have something to choose from, a system, a network on a GPU and two foundation
models. ``--method NAME`` or ``--method NAME=CONFIGS`` names another roster. The results are those of a study, so
they are in no leaderboard of the arena, and the numbers are never published: a fit on 10,000 rows that stops
after 30 minutes says that the run path works, and little about the method.

Every method's default is a reference of the leaderboard, in the order of the roster, and the first one anchors the
Elo. ``--allow-failures`` evaluates a run that is not finished: a method with a failed or missing item is left
out, and the methods that are complete give the leaderboard, or the results per task when one entry is left. No cell is
imputed for an item that failed: it is fixed and run again. Such an output is no result of a smoke run.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

STUDY = "smoke"
LARGE_ACCELERATOR = "RTXPRO6000"
"""The card of the large machine tier on the GPU track, for the launch commands the plan prints."""
ARENA = "tabarena-v0.2"
DEFAULT_ROSTER = {
    "LightGBM": 2,
    "RandomForest": 2,
    "Linear": 2,
    "AutoGluon": 1,
    "RealMLP": 1,
    "Kumo-Tabular": 1,
    "Causilo-1.5": 1,
}
"""Method to config count."""


def _roster(named: list[str] | None) -> dict[str, int]:
    if not named:
        return dict(DEFAULT_ROSTER)
    roster = {}
    for text in named:
        name, _, count = text.partition("=")
        roster[name] = int(count) if count else 1
    return roster


def _machine_kind(method: str) -> str:
    """``gpu`` for a method whose settings ask for a GPU, else ``cpu``."""
    from tabarena.method import method_entry
    from tabarena.method.registry import settings_of

    entry = method_entry(method)
    default = entry.configs(0) if callable(entry.configs) else entry.configs[0]
    return "gpu" if settings_of(entry.cls, default).gpus else "cpu"


def _launch_commands(store: str, kind: str, methods: list[str], items) -> list[str]:
    """The ``tabflow launch`` commands of a run store: one per method and machine tier that has items.

    Workers take the items of their machine tier, so the items a plan puts on the large machine have a launch
    of their own, with the larger card on the GPU track; the study's own plan has none. Every item reads its cached feature steps from the
    mirror and fails without an entry (``--require-features``), so every method of the run gets the same columns.
    """
    from tabarena.run import DEFAULT_MACHINE

    gpus, lines = (" --gpus 1" if kind == "gpu" else ""), []
    for tier in sorted({item.machine for item in items}):
        large = "" if tier == DEFAULT_MACHINE else f" --machine {tier}"
        large += f" --accelerator {LARGE_ACCELERATOR}" if large and kind == "gpu" else ""
        for name in methods:
            count = sum(item.method == name and item.machine == tier for item in items)
            if count:
                lines.append(
                    f"tabflow launch --store {store} --mirror <mirror> --backend skypilot --ship{gpus}{large} "
                    f"--require-features --method {name} --workers <n> --hours 4  # {count:,} items"
                )
    return lines


def _plan(args: argparse.Namespace) -> int:
    from tabarena.contexts import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2 import FEATURE_CACHE, CertificateError
    from tabflow.estimate import estimate
    from tabflow.store import RunStore

    roster = _roster(args.method)
    context = TabArenaV0pt2Context(args.release)
    by_kind: dict[str, list[str]] = {}
    for method in roster:
        by_kind.setdefault(_machine_kind(method), []).append(method)
    root = args.store.rstrip("/")
    for kind, methods in sorted(by_kind.items()):
        try:
            batch = context.plan_study(
                STUDY, methods, configs=roster, datasets=args.dataset or None, uncertified=args.uncertified
            )
        except CertificateError as error:
            print(error, file=sys.stderr)
            print(
                "\nCertify the roster first (the fast tier, on the machine kind of each method), or pass "
                "--uncertified with a reason:",
                file=sys.stderr,
            )
            for other, names in sorted(by_kind.items()):
                gpus = " --gpus 1" if other == "gpu" else ""
                flags = " ".join(f"--method {name}" for name in names)
                print(
                    f"  tabflow certify --store {root}/{other} {flags} --backend skypilot --ship{gpus}\n"
                    f"  tabflow certify --store {root}/{other} {flags} --collect",
                    file=sys.stderr,
                )
            return 2
        store = f"{root}/{kind}"
        RunStore.open(store).save_batch(batch)
        found = estimate(batch)
        hours = sum(found.hours(preemptible=preemptible) for preemptible in (True, False))
        counts = ", ".join(f"{name} x{roster[name]}" for name in methods)
        print(
            f"{kind}: {len(batch.items):,} items planned into {store} ({counts}); at most {hours:,.1f} machine hours."
        )
        print(f"  tabflow prepare --store {store} --mirror <mirror> --features {FEATURE_CACHE}")
        print(
            f"  tabflow features --store {store} --mirror <mirror>  # the entries the cache lacks: none when "
            "the study ran before with these steps and this sampler. --backend skypilot --ship computes them on a "
            f"run machine (then --collect), --publish {FEATURE_CACHE} keeps them"
        )
        for line in _launch_commands(store, kind, methods, batch.items):
            print(f"  {line}")
    print(f"Then copy every run store into a folder and run: {Path(__file__).name} evaluate --run <folder> ...")
    print("A failed item is fixed and run again (tabflow rerun, or tabflow triage --rerun-store after a fix).")
    return 0


def _counts(run: Path) -> dict[str, int]:
    """The configs per method that a run store planned."""
    from tabarena.run import WorkBatch

    counts: dict[str, int] = {}
    for item in WorkBatch.load(run / "batch.json").items:
        counts[item.method] = max(counts.get(item.method, 0), item.config + 1)
    return counts


def _planned_subset(pilot, runs: list[Path]):
    """The subset ``pilot`` on the tasks the run stores planned, and their number.

    A plan with ``--dataset`` names some tasks of the release. The leaderboard of such a run is of those tasks: on the
    whole subset every method would lack the items nobody planned.
    """
    import dataclasses

    from tabarena.run import WorkBatch

    planned = {item.task.name for run in runs for item in WorkBatch.load(run / "batch.json").items}
    return dataclasses.replace(pilot, tasks=lambda spec: pilot.tasks(spec) and spec.name in planned), len(planned)


def _figure(leaderboard, path: Path, title: str) -> None:
    """The Elo of every entry of a leaderboard with its interval, best on top."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = leaderboard.sort_values("elo")
    figure, axis = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4))
    spread = [rows["elo-"].to_numpy(), rows["elo+"].to_numpy()] if {"elo-", "elo+"} <= set(rows.columns) else None
    axis.errorbar(rows["elo"], range(len(rows)), xerr=spread, fmt="none", ecolor="#1f4e79", capsize=3)
    at = range(len(rows))
    axis.scatter(rows["elo"], at, color="#1f4e79", zorder=3)
    axis.set_yticks(at, [str(name) for name in rows.index])
    axis.set_xlabel("Elo")
    axis.set_title(title, fontsize=10)
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _unfinished(runs: list[Path], method: str) -> list[str]:
    """The planned items of a method whose latest attempt over the run stores did not finish, each with its cause."""
    from tabarena.run import WorkBatch
    from tabarena.store.pack import find_items

    def slot(item) -> tuple:
        return (item.dataset, item.repeat, item.fold, item.config)

    planned: dict[tuple, int] = {}  # per slot, the latest attempt a batch planned: the one a rerun asks for
    for run in runs:
        for item in WorkBatch.load(run / "batch.json").items:
            if item.method == method:
                at = (item.task.name, item.repeat, item.fold, item.config)
                planned[at] = max(planned.get(at, 0), item.attempt)
    last: dict[tuple, object] = {}
    folders = [run / "items" for run in runs if any((run / "items" / method).rglob("record.json"))]
    for found in find_items(folders, method, STUDY) if folders else ():
        record = found.record
        if slot(record.item) not in last or record.item.attempt > last[slot(record.item)].item.attempt:
            last[slot(record.item)] = record
    lines = []
    for at, attempt in sorted(planned.items()):
        record = last.get(at)
        if record is None:
            lines.append(f"{method} {at[0]} r{at[1]}_f{at[2]} c{at[3]}: no record")
        elif record.item.attempt < attempt:
            lines.append(
                f"{method} {at[0]} r{at[1]}_f{at[2]} c{at[3]}: attempt a{attempt} is planned and has no record"
            )
        elif record.status != "ok":
            failure = record.failure
            cause = "failed" if failure is None else f"{failure.exit_cause} in {failure.stage}"
            lines.append(f"{method} {at[0]} r{at[1]}_f{at[2]} c{at[3]} a{record.item.attempt}: {cause}")
    return lines


def _has_record(run: Path, method: str) -> bool:
    """Whether an item of ``method`` ended in a run store: a folder with a heartbeat alone is of an item that did not."""
    return any((run / "items" / method).rglob("record.json"))


def _packed(runs: list[Path], methods: list[str], bucket: Path, packs: Path, release: str) -> bool:
    """Pack every method over its run stores and upload it into the folder that stands for the bucket."""
    from tabarena.store.cli import main as store_cli

    for method in methods:
        pack = packs / method
        packed = ["pack", "--out", str(pack), "--method", method, "--study", STUDY]
        for run in runs:
            if _has_record(run, method):
                packed += ["--items", str(run / "items")]
        uploaded = ["upload", "--run", str(pack), "--arena", ARENA, "--method", method, "--root", str(bucket)]
        if store_cli(packed) or store_cli([*uploaded, "--no-dry-run"]):
            return False
    return not store_cli(["references", "--release", release, "--out", str(bucket)])


def _evaluate(args: argparse.Namespace) -> int:
    import pandas as pd

    from tabarena.contexts import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings
    from tabarena.store import ResultStore

    out = Path(args.out)
    bucket, packs = out / "bucket", out / "packs"
    shutil.rmtree(out, ignore_errors=True)
    packs.mkdir(parents=True)
    runs = [Path(run) for run in args.run]
    counts: dict[str, int] = {}
    for run in runs:
        for method, count in _counts(run).items():
            counts[method] = max(counts.get(method, 0), count)
    unfinished = [line for method in counts for line in _unfinished(runs, method)]
    if unfinished:
        print(f"{len(unfinished):,} planned items did not finish:", file=sys.stderr)
        print("\n".join(f"  {line}" for line in unfinished), file=sys.stderr)
        if not args.allow_failures:
            print(
                "A smoke run passes when every item finished. Fix what failed and run it again: `tabflow rerun` "
                "for a crash outside the method, `tabflow triage --rerun-store` after a fix in the code. "
                "--allow-failures evaluates the methods that are complete.",
                file=sys.stderr,
            )
            return 1
    absent = [method for method in counts if not any(_has_record(run, method) for run in runs)]
    if absent:  # reached with failures allowed only
        print(f"Left out, as none of its items has a record: {', '.join(absent)}.", file=sys.stderr)
        counts = {method: count for method, count in counts.items() if method not in absent}
    if not counts:
        print("No leaderboard: no planned item has a record.", file=sys.stderr)
        return 1
    if not _packed(runs, list(counts), bucket, packs, args.release):
        return 1

    context = TabArenaV0pt2Context(args.release).of_study(STUDY, n_configs=counts)
    subset, planned = _planned_subset(context.subset("pilot"), runs)
    of_release = len(context.tasks("pilot"))
    if planned < of_release:
        print(
            f"The run stores planned {planned:,} of the {of_release:,} tasks of the release: the evaluation is of those."
        )
    store = ResultStore(bucket, ARENA).of_study(STUDY)
    first = [args.reference] if args.reference else []
    reference = tuple(f"{name} (default)" for name in dict.fromkeys([*first, *counts]))
    # No entry with an imputed cell is on this leaderboard: a method with a failed item is left out instead.
    settings = EvaluationSettings(reference=reference, max_imputed_share=0.0)
    evaluation = context.evaluate(store, list(counts), subset=subset, settings=settings, workers=args.workers)
    for method, state in evaluation.states.items():
        print(f"{method}: {state.state}. {state.why}")
    states = {state.state for state in evaluation.states.values()}
    if states == {"incomplete"} or (states != {"complete"} and not unfinished):
        print("No leaderboard: a method is not complete, as the lines above say.", file=sys.stderr)
        return 1
    results = evaluation.results
    unfilled = sorted(set(results[results.metric_error.isna()].dataset))
    if unfilled:
        print(f"Left out, as no reference has a result there: {', '.join(unfilled)}.")
        evaluation = evaluation.on(set(results.dataset) - set(unfilled))
    entries = sorted(set(evaluation.results.method))
    if len(entries) < 2:  # an Elo compares entries
        evaluation.results.to_csv(out / "results.csv", index=False)
        if unfinished or absent:
            missing = "no other planned method is complete, as the lines above say."
        else:
            missing = "plan a second config (--method NAME=2) or a second method for a leaderboard."
        print(
            f"One entry ({', '.join(entries)}) is no leaderboard. Its results per task are {out / 'results.csv'}; "
            + missing
        )
    else:
        leaderboard = evaluation.leaderboard()
        leaderboard.to_csv(out / "leaderboard.csv")
        pd.set_option("display.width", 200, "display.max_columns", 20)
        columns = (
            "elo",
            "elo+",
            "elo-",
            "improvability",
            "imputed",
            "n_datasets",
            "time_end_to_end_s",
            "cost_end_to_end_usd",
        )
        print(leaderboard[[name for name in columns if name in leaderboard]].to_string())
        _figure(leaderboard, out / "leaderboard.png", f"TabArena-v0.2 smoke run\n{args.release}")
        if not args.no_website:
            tables = context.write_website_grid(store, evaluation, out / "site", count_categories=True)
            print(f"{len(tables):,} website tables written below {out / 'site'}.")
        print(f"The leaderboard is {out / 'leaderboard.csv'}, its figure {out / 'leaderboard.png'}.")
    if unfinished:
        print("Planned items did not finish: this is no result of a smoke run.", file=sys.stderr)
        return 1
    print("The smoke run passed: every planned item of every method finished, and no cell is imputed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Plan the roster under the smoke study, one run store per machine kind.")
    plan.add_argument("--release", required=True, help="the Data Foundry release, as name@version")
    plan.add_argument("--store", required=True, help="the folder, gs://... or s3://... that holds the run stores")
    plan.add_argument("--method", action="append", help="NAME or NAME=CONFIGS; repeat. The default roster when absent")
    plan.add_argument("--dataset", action="append", help="a task of the release; every task when absent")
    plan.add_argument("--uncertified", help="the reason to plan methods without a certificate that holds")
    plan.set_defaults(run_command=_plan)
    evaluate = commands.add_parser("evaluate", help="Turn finished run stores into a leaderboard.")
    evaluate.add_argument("--release", required=True)
    evaluate.add_argument(
        "--run", action="append", required=True, help="a local copy of a run store; repeat, also for a rerun store"
    )
    evaluate.add_argument("--out", required=True, help="a folder for the bucket stand-in and the outputs; replaced")
    evaluate.add_argument("--reference", help="the method whose default anchors the Elo; the first one when absent")
    evaluate.add_argument(
        "--allow-failures",
        action="store_true",
        help="evaluate the methods that are complete while items of others failed; the command still exits with 1",
    )
    evaluate.add_argument("--workers", type=int, default=1)
    evaluate.add_argument("--no-website", action="store_true", help="leave out the website output")
    evaluate.set_defaults(run_command=_evaluate)
    args = parser.parse_args(argv)
    return args.run_command(args)


if __name__ == "__main__":
    sys.exit(main())
