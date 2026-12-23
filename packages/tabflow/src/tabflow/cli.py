"""The command line of tabflow: plan a run, fill its mirror, start workers, and read its progress and failures.

```text
tabflow plan     --store RUN --release NAME@VERSION --method LightGBM --arena tabarena-v0.2
tabflow plan     --store RUN --release NAME@VERSION --method LightGBM --budget-a 0.5 --budget-b 0.6
tabflow prepare  --store RUN --mirror MIRROR --features ORG/NAME
tabflow features --store RUN --mirror MIRROR --publish ORG/NAME
tabflow features --store RUN --mirror MIRROR --backend skypilot --ship
tabflow features --store RUN --mirror MIRROR --collect --publish ORG/NAME
tabflow estimate --store RUN --price-preemptible 0.25 --workers 50
tabflow launch   --store RUN --mirror MIRROR --backend slurm --workers 50
tabflow status   --store RUN
tabflow rerun    --store RUN --cause infra --reason "the bucket could not be reached for an hour" --by NAME
tabflow triage   --store RUN --worklists triage/ --rerun-store RERUN
```

A failed item runs again in one of two ways. ``rerun`` asks for one more attempt in the same run and the same
environment, for a crash that came from outside the method. After a fix in the code the environment is another
one, so ``triage --rerun-store`` plans the items into a new run store. When the fix is in the plan itself (a
limit or an element of a study), the items are planned again into a store of their own and ``--replan`` names
it, so the reruns take their limits and their study from the plan of today. Neither gives an item another
machine than its task is planned for: the machine tier follows from the size of the task (``launch --machine``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from tabflow.store import RunStore

SHIP_COPY_HELP = (
    "SkyPilot with --ship: copy the shipped files to a store per continent, as continent=root with a continent of "
    "us, eu or asia (us=gs://bucket); the store is the run store's path below root. A machine reads the copy on "
    "its continent, else the run store; repeat for more"
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from tabarena.run import WorkBatch
    from tabflow.ship import Shipped

ARENAS = ("tabarena-v0.2",)
"""The arenas ``tabflow plan --arena`` knows."""

MACHINE_TIERS = ("default", "large")
"""The machine tiers of a plan: those of :data:`tabarena.run.budget.MACHINES`."""
CERTIFY_TIERS = ("fast", "contamination")
"""The tiers ``tabflow certify --tier`` offers: those of :data:`tabarena.certify.certificate.TIERS`."""


def _text(value: str) -> str:
    """The value of an option that takes a text: an empty one states nothing and is refused where it is parsed."""
    if not value.strip():
        raise argparse.ArgumentTypeError("takes a text, and an empty one states nothing")
    return value


def _arena_studies() -> tuple[str, ...]:
    """The names of the studies the arenas of :data:`ARENAS` plan with a change of their own."""
    from tabarena.contexts.tabarena_v0pt2 import STUDY_PLANS

    return tuple(STUDY_PLANS)


def _arena_plan(args: argparse.Namespace) -> WorkBatch | None:
    """The plan of an arena: its budget policy, config count and splits, and a certificate per method."""
    from tabarena.contexts.tabarena_v0pt2 import STUDY_PLANS, CertificateError, TabArenaV0pt2Context
    from tabarena.run.fallback_carry import UnmappedFallbackError
    from tabarena.store import ResultStore

    context = TabArenaV0pt2Context(args.release)
    options = {
        "datasets": args.dataset or None,
        "configs": args.configs,
        "seed_replicates": args.seed_replicate or (0,),
        "on_demand_above_s": args.on_demand_above_s,
        "uncertified": args.uncertified,
        "results": None if args.results is None else ResultStore(args.results, "TabArena-v0.2"),
        "start_steps": _start_steps(args.start_step),
        "start_reason": args.start_reason,
    }
    try:
        if args.study in STUDY_PLANS:  # a study the arena names brings its change, its tasks and its budget
            return context.plan_study(args.study, args.method, splits=args.splits, **options)
        return context.plan(args.method, splits=args.splits, study_name=args.study, **options)
    except (CertificateError, UnmappedFallbackError, ValueError) as error:  # no certificate, a study without a
        print(error, file=sys.stderr)  # name or without a task, a fallback step no longer held
        return None


def _start_steps(given: list[str] | None) -> dict[str, dict[str, int]]:
    """The start steps of ``--start-step METHOD:DATASET:STEP``, per method and dataset."""
    out: dict[str, dict[str, int]] = {}
    for text in given or ():
        method, dataset, step = text.rsplit(":", 2)
        out.setdefault(method, {})[dataset] = int(step)
    return out


def _plan_refusal(args: argparse.Namespace) -> str | None:
    """Why the options of a plan do not go together: one its kind of plan would not read, or one it lacks."""
    if args.arena is not None and (args.results is None) == (args.no_results is None):
        return (
            "a plan with --arena starts each dataset at the fallback step its earlier run needed: give the store "
            "of the earlier results with --results, or say with --no-results why there are none to read."
        )
    if args.arena is None and (args.results or args.no_results or args.start_step):
        return "--results, --no-results and --start-step plan an arena's run: give --arena."
    if args.arena is not None:
        numbers = ("budget_a", "budget_b", "fit_min_s", "fit_max_s")
        own = {f"--splits {args.splits}": args.splits in ("all", "first")}
        own |= {f"--{name.replace('_', '-')}": getattr(args, name) is not None for name in numbers}
        if not any(own.values()):
            return None
        named = ", ".join(flag for flag, given in own.items() if given)
        return (
            f"{named}: a plan with --arena takes its budgets from the arena and names a split set of it "
            "(--splits full, core or lite, the first split of every task)."
        )
    reasons = {  # what only an arena reads comes first: the arena is then what the command lacks, not a budget
        "--uncertified is the reason to plan a method of an arena without its certificate: a plan without "
        "--arena asks for none.": args.uncertified is not None,
        f"--splits {args.splits} names a split set of an arena: a plan without --arena takes all or first.": (
            args.splits not in (None, "all", "first")
        ),
        f"{args.study} is a study of an arena, which brings its change, its tasks and its budget: plan it with "
        "--arena. A plan without --arena would only carry the name.": args.study in _arena_studies(),
        "a plan without --arena needs --budget-a and --budget-b.": args.budget_a is None or args.budget_b is None,
    }
    return next((reason for reason, given in reasons.items() if given), None)


def _plan(args: argparse.Namespace) -> int:
    from tabarena.pipeline import DEFAULT_FEATURES
    from tabarena.run import BudgetPolicy, plan

    refusal = _plan_refusal(args)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2
    if args.arena is not None:
        batch = _arena_plan(args)
        if batch is None:
            return 2
    else:
        limits = {"fit_min_s": args.fit_min_s, "fit_max_s": args.fit_max_s}
        limits = {name: value for name, value in limits.items() if value is not None}
        first = lambda spec: [(f.repeat, f.fold) for f in spec.split_facts[:1]]
        try:
            batch = plan(
                args.release,
                args.method,
                policy=BudgetPolicy(a=args.budget_a, b=args.budget_b, features=DEFAULT_FEATURES, **limits),
                configs=args.configs,
                datasets=args.dataset or None,
                splits=None if args.splits in (None, "all") else first,
                seed_replicates=args.seed_replicate or (0,),
                study_name=args.study,
                on_demand_above_s=args.on_demand_above_s,
            )
        except ValueError as error:  # fit limits that cross, a seed replicate without a study, a name no study has
            print(error, file=sys.stderr)
            return 2
    RunStore.open(args.store).save_batch(batch)
    print(f"{len(batch.items):,} items planned into {args.store} (lock {batch.lock_hash}, code {batch.code_sha}).")
    for method, reason in batch.uncertified.items():
        print(f"{method} is planned without a certificate: {reason}")
    if args.no_results is not None:
        print(f"No earlier results were read, so every dataset starts at fallback step 0: {args.no_results}")
    for method, by in batch.fallbacks.items():
        for dataset, why in sorted(by.items()):
            if why.get("source") == "carried":
                print(
                    f"{method} starts {dataset} at fallback step {why['step']}: version {why['from_version']} "
                    f"needed step {why['from_step']} on {why['splits']} splits ({', '.join(why['causes']) or 'no cause kept'})."
                )
            else:
                print(f"{method} starts {dataset} at fallback step {why['step']}, picked: {why['reason']}")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    import dataclasses

    from tabarena.run import RunEnv, prepare

    env = RunEnv.from_environment()
    if args.features:
        env = dataclasses.replace(env, feature_cache=args.features)
    fetched = prepare(RunStore.open(args.store).batch(), args.mirror, env=env)
    if fetched:
        print(f"{len(fetched):,} feature cache files fetched into {args.mirror}/features.")
    elif env.feature_cache:
        print(f"No feature cache file of this batch was fetched from {env.feature_cache}.")
    return 0


FEATURES = "features"
"""The folder of a run mirror that holds its feature cache entries, and the folder of a run store that keeps the
entries a machine of a backend computed for it."""


CELLS = "cells"
"""The folder of a run store that keeps the output of row encoders a machine of a backend computed for it."""


def _collect_features(store: RunStore, local: Path, folder: str = FEATURES) -> tuple[int, int]:
    """Copy the feature cache files a run store keeps into a local folder: how many were copied, and of how many.

    A file the folder holds is left as it is. ``folder`` is the folder of the store: the entries, or the cells.
    """
    kept = sorted(store.storage.list(f"{folder}/"))
    new = [key for key in kept if not (local / key.removeprefix(f"{folder}/")).exists()]
    for key in new:
        target = local / key.removeprefix(f"{folder}/")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.part")
        if store.storage.get(key, partial):
            os.replace(partial, target)  # a copy that was cut off leaves no file that counts as an entry
    return len(new), len(kept)


def _cell_files(cells: Path | None) -> list[str]:
    """The whole files of row encoders in a folder: the arrays of the blocks that are done, and their notes."""
    if cells is None or not cells.is_dir():
        return []
    found = (p for p in cells.glob("*@*/**/*") if p.is_file() and p.suffix in (".npy", ".json"))
    return sorted(p.relative_to(cells).as_posix() for p in found)


def _features_refused(args: argparse.Namespace, cells: Path | None, tasks: set[str]) -> str | None:
    """Why the arguments of ``features`` name nothing that can be done, or ``None``."""
    if cells is not None and cells.resolve().is_relative_to(Path(args.mirror).resolve()):
        return "--cells names a folder outside the mirror: a mirror is shipped whole to every worker."
    if args.backend != "local" and (args.collect or args.keep or args.publish):
        return (
            "A machine of a backend computes the entries into the run store and nothing else: --collect and "
            "--publish follow on this machine when its job is done."
        )
    if args.backend == "local" and args.dry_run:
        return "--dry-run prints the job of a backend: on this machine there is none."
    unknown = sorted(set(args.dataset or ()) - tasks)
    return f"The batch of {args.store} has no item on {unknown}." if unknown else None


def _features(args: argparse.Namespace) -> int:
    """Compute the feature cache entries of a batch in its mirror, and publish them when a cache is named.

    An entry stores the seconds its step took, and a run that reads it counts them on its clocks, so the entries
    of a run are computed on the kind of machine its items run on. With a backend, one machine of it runs this
    command with ``--backend local --keep``, with ``--ship`` in the environment and with the mirror this machine
    ships. It keeps every entry in the run store as soon as the entries of a task and split are computed, and
    starts from the entries the store keeps, so a machine that replaces a preempted one goes on where that one
    stopped. ``--collect`` copies the entries of the store into the mirror here, from where a launch ships them
    to its workers and ``--publish`` sends them to a cache.

    ``--cells`` names a folder outside the mirror for the output of row encoders (a language model's reading of
    each row of a dataset), from which the split entries of a step are built. It is kept in the run store and
    collected like the entries, and is never shipped or published: no run reads it. The Hub commits such an
    encoder declares are fetched into the mirror before a backend's machine is started, which reads them there.
    """
    from tabarena.pipeline import FeatureCache
    from tabarena.pipeline.feature_cache import UNUSED
    from tabarena.run import build_features

    store = RunStore.open(args.store)
    cache = FeatureCache(args.publish, Path(args.mirror) / FEATURES)
    cells = Path(args.cells).expanduser() if args.cells else None
    batch = store.batch()
    refused = _features_refused(args, cells, {item.task.name for item in batch.items})
    if refused:
        print(refused, file=sys.stderr)
        return 2
    if args.dataset:
        batch = dataclasses.replace(batch, items=tuple(i for i in batch.items if i.task.name in args.dataset))
    if args.backend != "local":
        if _refused_card(args):
            return 2
        name = time.strftime("feat-%m%d-%H%M%S")

        def command(mirror: str | None) -> list[str]:
            on_its_disk = ["--cells", CELLS] if cells is not None else []
            only = [part for name in args.dataset or () for part in ("--dataset", name)]
            return [
                *("features", "--store", args.store, "--mirror", str(mirror), "--backend", "local", "--keep"),
                *on_its_disk,
                *only,
            ]

        if cells is not None and not args.dry_run:
            from tabarena.run import fetch_encoder_weights

            # the machine has no account on the Hub: what a row encoder reads goes into the mirror it is shipped
            fetched = fetch_encoder_weights(batch, args.mirror)
            print(f"the weights of the row encoders are in the mirror: {sorted(fetched) or 'none declared'}")
        _on_a_machine(args, store, name, args.folder or f"tabflow_launches/{name}", args.mirror, command)
        print(f"when the job is done: tabflow features --store {args.store} --mirror {args.mirror} --collect")
        return 0
    if args.collect or args.keep:
        copied, kept = _collect_features(store, cache.local)
        print(f"{copied:,} of the {kept:,} feature cache files of {args.store} copied into {cache.local}.")
        if cells is not None:
            copied, kept = _collect_features(store, cells, CELLS)
            print(f"{copied:,} of the {kept:,} files of row encoders of {args.store} copied into {cells}.")
    if not args.collect:
        held, count = set(cache.entries()), 0
        held_cells = set(_cell_files(cells))

        def keep() -> None:
            nonlocal count
            new = sorted(set(cache.entries()) - held)
            for path in new:
                store.storage.put(cache.local / path, f"{FEATURES}/{path}")
            held.update(new)
            count += len(new)
            done = sorted(set(_cell_files(cells)) - held_cells)
            for path in done:
                store.storage.put(cells / path, f"{CELLS}/{path}")
            held_cells.update(done)

        def say(line: str) -> None:  # called before the entries of a task and split: those before it are whole
            print(line, flush=True)
            if args.keep:
                keep()

        written = build_features(batch, args.mirror, say=say, cells=cells)
        notes = sum(path.endswith(UNUSED) for path in written)
        noted = f", {notes:,} of them notes of a step that has no column left on a split" if notes else ""
        print(f"{len(written):,} feature cache entries computed into {cache.local}{noted}.")
        if args.keep:
            keep()
            print(f"{count:,} feature cache files kept in the run store {args.store}.")
    if args.publish:
        published = cache.publish()
        print(f"{len(published):,} feature cache files published to {args.publish}.")
    return 0


def _explain(args: argparse.Namespace) -> int:
    print(RunStore.open(args.store).batch().explain())
    return 0


def _estimate(args: argparse.Namespace) -> int:
    from tabflow.estimate import estimate, measured_seconds

    batch = RunStore.open(args.store).batch()
    seconds = None if args.measured is None else measured_seconds(RunStore.open(args.measured))
    found = estimate(batch, seconds=seconds, methods=args.method or ())
    print(found)
    prices = {True: args.price_preemptible, False: args.price_on_demand}
    # A price is needed for the kinds of machine the batch uses.
    priced = all(prices[kind] is not None for kind in (True, False) if found.hours(preemptible=kind))
    for expected in (False, True) if seconds is not None else (False,):
        hours = sum(found.hours(preemptible=kind, expected=expected) for kind in (True, False))
        line = f"{'expected' if expected else 'at most'} {hours:,.1f} machine hours"
        if priced:
            line += f", ${found.cost({kind: prices[kind] or 0.0 for kind in prices}, expected=expected):,.0f}"
        if args.workers:
            line += f", {hours / args.workers:,.1f} hours with {args.workers:,} workers"
        print(line)
    large = sum(found.hours(preemptible=kind, machine="large") for kind in (True, False))
    if large:
        print(f"{large:,.1f} of the hours at most are on the large machine tier, which has its own price.")
    if seconds is not None:
        measured, items = sum(line.measured for line in found.lines), sum(line.items for line in found.lines)
        print(f"{measured:,} of {items:,} items are measured; the others count with their limit.")
    return 0


def _launch(args: argparse.Namespace) -> int:
    from tabflow.backends import Launch, submit

    store = RunStore.open(args.store)
    if args.all_items and not args.on_demand:
        print(
            "--all-items is for machines that are not preempted (--on-demand): an item planned to avoid "
            "preemptible machines must not run on one.",
            file=sys.stderr,
        )
        return 2
    if _refused_card(args) or _refused_launch(args, store):
        return 2
    setup = Path(args.setup_file).read_text() if args.setup_file else ""
    shipped: dict = {}
    if args.ship:
        from tabflow.ship import REMOTE_MIRROR, REMOTE_PYTHON, REMOTE_ROOT, ship
        from tabflow.worker import check_environment

        # A machine builds what is shipped for minutes; a worker there would only then find another environment.
        check_environment(store.batch())
    if args.ship:
        sent = _shipped_with_copies(args, ship(store.storage, mirror=args.mirror))
        print(f"shipped the environment ({sent.manifest}) with the code {sent.code}")
        shipped = {"python": REMOTE_PYTHON, "workdir": REMOTE_ROOT}
        setup = sent.setup(args.store) + setup
        args.mirror = REMOTE_MIRROR if sent.mirror else None
    launch = Launch(
        store=args.store,
        mirror=args.mirror,
        backend=args.backend,
        workers=args.workers,
        cpus=args.cpus,
        memory_gb=args.memory_gb,
        gpus=args.gpus,
        hours=args.hours,
        preemptible=not args.on_demand,
        all_items=args.all_items,
        methods=tuple(args.method or ()),
        datasets=tuple(args.dataset or ()),
        machine=args.machine,
        stage_to=args.stage_to,
        require_features=args.require_features,
        instance_type=args.instance_type,
        accelerator=args.accelerator,
        setup=setup,
        options=tuple(args.sbatch or ()),
        **shipped,
    )
    folder = args.folder or f"tabflow_launches/{launch.name}"
    for command in submit(launch, store, folder, dry_run=args.dry_run):
        print(("would run: " if args.dry_run else "ran: ") + " ".join(command))
    wanted = [
        item
        for item in store.batch().items
        if (not launch.methods or item.method in launch.methods)
        and (not launch.datasets or item.task.name in launch.datasets)
    ]
    for tier in sorted({item.machine for item in wanted} - {launch.machine}):
        count = sum(item.machine == tier for item in wanted)
        print(f"{count:,} items are planned for the {tier} machine tier: this launch takes none of them (--machine).")
    return 0


NO_FEATURES_TO_REQUIRE = (
    "--require-features reads the cached feature steps from the run mirror and fails an item without an entry: "
    "without a mirror (--mirror) there is no entry to read."
)


def _refused_launch(args: argparse.Namespace, store: RunStore) -> bool:
    """Whether a launch requires features it cannot read, or its mirror lacks what its items read; says why."""
    if args.require_features and not args.mirror:
        problem = NO_FEATURES_TO_REQUIRE
    else:
        problem = _mirror_problem(args, store) if args.mirror else None
    if problem:
        print(problem, file=sys.stderr)
    return problem is not None


def _mirror_problem(args: argparse.Namespace, store: RunStore) -> str | None:
    """What the mirror of a launch lacks for its items, or ``None``.

    A mirror that is a folder of this machine is read before a machine starts: the one a launch ships, or one on
    a shared disk. A mirror of the workers alone, on a cluster or on the machines of SkyPilot without ``--ship``,
    cannot be read here, and a launch that requires cached steps says so.
    """
    if not Path(args.mirror).is_dir():
        if args.backend == "local" or args.ship:  # the mirror of such a launch is a folder of this machine
            return f"The mirror {args.mirror} is no folder on this machine."
        if args.require_features:
            print(
                f"The mirror {args.mirror} is not on this machine, so the feature cache entries this launch "
                "requires are not checked before it starts: an item fails on its machine where one is missing."
            )
        return None
    from tabarena.run import SamplerDrawError, features_lacking, mirror_lacks

    only = {"methods": args.method or (), "datasets": args.dataset or ()}
    lacks = mirror_lacks(store.batch(), args.mirror, **only)
    if lacks:
        return (
            f"The mirror {args.mirror} lacks what the items of this launch read: {'; '.join(lacks)}. "
            f"A mirror is filled for one batch: tabflow prepare --store {args.store} --mirror {args.mirror}"
        )
    try:
        lacks = features_lacking(store.batch(), args.mirror, **only) if args.require_features else []
    except SamplerDrawError as err:  # no entry is known to lack: the rows that name it could not be drawn
        said = str(err).rstrip(". ")
        return f"{said}. The launch draws the rows of each item to look for their feature cache entries."
    if lacks:
        more = f"; and {len(lacks) - 5:,} more" if len(lacks) > 5 else ""
        return (
            f"The mirror {args.mirror} lacks feature cache entries that the items of this launch require: "
            f"{'; '.join(lacks[:5])}{more}. Compute them (tabflow features --store {args.store} --mirror "
            f"{args.mirror}), or fetch them from a cache that holds them (tabflow prepare --store {args.store} "
            f"--mirror {args.mirror} --features CACHE)."
        )
    return None


def _refused_card(args: argparse.Namespace) -> bool:
    """Whether the machines of a launch, of ``features`` or of ``certify`` cannot have the card they name; says why.

    A card is the card of a machine with a GPU: without ``--gpus`` the machine would have none, so naming one is
    refused, and a machine with a GPU that names none gets the card of the GPU track. A SkyPilot launch that
    ships this environment names its card, and the torch of this environment has to compute on it. A launch on
    this machine or on SLURM runs in this environment on a card that is not named here, so it is asked about
    the build alone.
    """
    from tabflow.backends import DEFAULT_ACCELERATOR, card_problem

    problem = None
    if args.accelerator and not args.gpus:
        problem = (
            f"--accelerator {args.accelerator} names the card of a machine with --gpus, and this one has none: "
            "it would have no GPU."
        )
    elif args.gpus and args.backend == "skypilot" and args.ship:
        problem = card_problem(args.accelerator or DEFAULT_ACCELERATOR)
    elif args.gpus and args.backend != "skypilot":
        problem = card_problem(None)
    args.accelerator = args.accelerator or DEFAULT_ACCELERATOR
    if problem:
        print(problem, file=sys.stderr)
    return problem is not None


CERTIFICATES = "certificates"
"""The folder of a run store that holds the certificates made for it: ``certificates/<method>/<key>.json``."""


def _certify_arguments(args: argparse.Namespace) -> list[str]:
    """The arguments of ``tabarena.certify`` that every method of the command shares."""
    out = ["--tier", args.tier, "--config", str(args.config)]
    if args.release:
        out += ["--release", str(args.release)]
    if args.datasets:
        out += ["--datasets", *args.datasets]
    if args.only:
        out += ["--only", *args.only]
    if args.fit_budget is not None:
        out += ["--fit-budget", str(args.fit_budget)]
    if args.pipeline:
        out += ["--pipeline", args.pipeline]
    return out


def _json_object(text: str) -> str:
    """``text`` as it is, once it reads as a JSON object."""
    if not isinstance(json.loads(text), dict):
        raise ValueError(text)
    return text


def _run_certify(argv: list[str], mirror: str | None = None) -> int:
    """Run ``python -m tabarena.certify`` in a process of its own and return its exit code.

    Its entry point starts again without the thread-pool variables of the shell, which SkyPilot sets to one
    thread for a job's commands, so the checks measure what an item does. With a run mirror, the dataset of a
    release is read from it, as an item of a run reads it.
    """
    env = dict(os.environ)
    if mirror:
        from data_foundry.release import RELEASE_STORE_ENV

        from tabarena.certify.probe import HUB_MIRROR_ENV
        from tabarena.method.weights import HUB_FOLDER
        from tabarena.run.item import DATA_FOLDER

        env[RELEASE_STORE_ENV] = str(Path(mirror).resolve() / DATA_FOLDER)
        hub = Path(mirror).resolve() / HUB_FOLDER
        if hub.is_dir():
            env[HUB_MIRROR_ENV] = str(hub)
    command = [sys.executable, "-P", "-m", "tabarena.certify", *argv]
    return subprocess.run(command, check=False, env=env).returncode  # noqa: S603


def _certify(args: argparse.Namespace) -> int:
    """Certify methods on this machine or on one a backend starts, and keep the certificates in the run store.

    A certificate holds for the code and the locked environment it was made with, wherever it was made. On a
    backend the machine runs this command with ``--backend local``: with ``--ship`` in the environment this one
    ships, so the certificate holds here too. The datasets of a release are mirrored here and sent along, so the
    machine reads them without access to the release's store. The contamination tier
    probes many tasks of ``--release``: all of them with numeric and categorical features only, or
    ``--datasets``, and those are mirrored. ``--collect`` copies the certificates of the store into the folder a
    plan reads them from.
    """
    from tabarena.certify.certificate import Certificate, certificates_folder, write_certificate

    store = RunStore.open(args.store)
    if args.collect:
        found = sorted(key for key in store.storage.list(f"{CERTIFICATES}/") if key.endswith(".json"))
        for key in found:
            certificate = Certificate.model_validate_json(store.storage.read(key))
            path = write_certificate(certificate, args.out)  # merged with the tiers a local certificate holds
            stale = certificate.stale()
            holds = "holds for the installed code" if not stale else f"stale here: {', '.join(stale[:6])}"
            print(f"{certificate.method}: {path} ({', '.join(certificate.tiers())}; {holds})")
        if not found:
            print(f"no certificate in {args.store}")
        return 0
    if not args.method:
        raise SystemExit("tabflow certify: name a --method, or --collect the certificates of the store.")
    if args.tier == "contamination" and not args.release:
        raise SystemExit(
            "tabflow certify: the contamination tier probes the tasks of a release, name it with --release."
        )
    if args.backend == "local":
        code = 0
        for method in args.method:
            out = ["--out", str(args.out)] if args.out else []
            code = max(code, _run_certify([method, *_certify_arguments(args), *out], args.mirror))
            home = certificates_folder(args.out) / method
            for path in sorted(home.rglob("*.json")):  # one made with a pipeline is in a folder of the pipeline
                store.storage.put(path, f"{CERTIFICATES}/{method}/{path.relative_to(home).as_posix()}")
        return code

    name = time.strftime("cert-%m%d-%H%M%S")
    folder, mirror = args.folder or f"tabflow_launches/{name}", args.mirror
    if _refused_card(args):
        return 2
    probed = _mirrored_datasets(args)
    if probed:
        # The machine reads the datasets of a release from a mirror, as an item does: it needs no access to the
        # release's own store.
        from data_foundry.release import get_release

        from tabarena.run.item import DATA_FOLDER

        mirror = mirror or str(Path(folder) / "mirror")
        get_release(args.release).mirror(Path(mirror) / DATA_FOLDER, datasets=probed)
    weights = [] if args.dry_run else _declared_weights(args)
    if weights:
        # The weights the methods declare are fetched here and sent along, as `prepare` does for a run: the
        # machine needs no access to a gated repository.
        from tabarena.method.weights import HUB_FOLDER, fetch_weights

        mirror = mirror or str(Path(folder) / "mirror")
        fetch_weights(weights, Path(mirror) / HUB_FOLDER)

    def command(mirror: str | None) -> list[str]:
        out = ["certify", "--store", args.store, "--backend", "local"]
        for method in args.method:
            out += ["--method", method]
        if mirror:
            out += ["--mirror", mirror]
        return [*out, *_certify_arguments(args)]

    _on_a_machine(args, store, name, folder, mirror, command, methods=tuple(args.method))
    print(f"when the job is done: tabflow certify --store {args.store} --collect")
    return 0


def _declared_weights(args: argparse.Namespace) -> list:
    """The Hub weights the certified configs of ``args.method`` declare."""
    from tabarena.method import method_entry, settings_of

    out = []
    for name in args.method:
        entry = method_entry(name)
        out += settings_of(entry.cls, entry.config(args.config)).weights
    return out


def _shipped_with_copies(args: argparse.Namespace, sent: Shipped) -> Shipped:
    """``sent`` with the copies of its files on the continents of ``--ship-copy``, which are written first."""
    if not getattr(args, "ship_copy", None):
        return sent
    from tabflow.ship import parse_replicas, replicate

    replicas = replicate(args.store, sent.token, parse_replicas(args.ship_copy))
    for continent, url in replicas.items():
        print(f"copied the shipped files to {url} for the machines on {continent}")
    return dataclasses.replace(sent, replicas=replicas)


def _on_a_machine(
    args: argparse.Namespace,
    store: RunStore,
    name: str,
    folder: str,
    mirror: str | None,
    command: Callable[[str | None], list[str]],
    methods: tuple[str, ...] = (),
) -> None:
    """Start one machine of the backend of ``args`` that runs a command of tabflow, and print what was run.

    With ``--ship`` the machine builds the environment of this one and gets the mirror. ``command`` is given the
    mirror as the machine sees it and returns the arguments that follow ``-m tabflow``.
    """
    from tabflow.backends import Launch, submit

    setup, python, shipped = (Path(args.setup_file).read_text() if args.setup_file else ""), sys.executable, {}
    if args.ship:
        from tabflow.ship import REMOTE_MIRROR, REMOTE_PYTHON, REMOTE_ROOT, ship

        sent = _shipped_with_copies(args, ship(store.storage, mirror=mirror))
        print(f"shipped the environment ({sent.manifest}) with the code {sent.code}")
        python, shipped = REMOTE_PYTHON, {"workdir": REMOTE_ROOT}
        setup = sent.setup(args.store) + setup
        mirror = REMOTE_MIRROR if sent.mirror else None
    launch = Launch(
        store=args.store,
        mirror=None,
        backend=args.backend,
        workers=1,
        cpus=args.cpus,
        memory_gb=args.memory_gb,
        gpus=args.gpus,
        disk_gb=args.disk_gb,
        hours=args.hours,
        preemptible=not args.on_demand,
        methods=methods,
        instance_type=args.instance_type,
        accelerator=args.accelerator,
        setup=setup,
        options=tuple(args.sbatch or ()),
        python=python,
        command=" ".join(shlex.quote(part) for part in [python, "-P", "-m", "tabflow", *command(mirror)]),
        name=name,
        **shipped,
    )
    for started in submit(launch, store, folder, dry_run=args.dry_run):
        print(("would run: " if args.dry_run else "ran: ") + " ".join(started))


def _mirrored_datasets(args: argparse.Namespace) -> list[str]:
    """The datasets of ``--release`` that a certify job on a backend reads: the tasks the contamination tier probes."""
    names: list[str] = []
    if args.release and args.tier == "contamination":
        from data_foundry.release import get_release

        from tabarena.certify.contamination import plain_tasks

        names += [spec.name for spec in plain_tasks(get_release(args.release).tasks(), args.datasets)]
    return list(dict.fromkeys(names))


def _work(args: argparse.Namespace) -> int:
    from tabflow.worker import Queue, work

    if args.require_features:
        from tabarena.run.machine import ENV_FEATURES_MODE

        if not args.mirror:
            print(NO_FEATURES_TO_REQUIRE, file=sys.stderr)
            return 2
        os.environ[ENV_FEATURES_MODE] = "require"  # the process of an item reads it (``RunEnv``)
    store = RunStore.open(args.store)
    preemptible = None if args.preemptible is None else bool(args.preemptible)
    queue = Queue(
        store,
        rank=args.rank,
        methods=args.method or None,
        datasets=args.dataset or None,
        preemptible=preemptible,
        machine=args.machine,
        max_attempts=args.max_attempts,
    )
    return work(
        queue,
        args.mirror,
        local=None if args.local is None else Path(args.local),
        stage_to=args.stage_to,
        verify_environment=not args.no_verify_environment,
        gpus=args.gpus,
    )


def _status(args: argparse.Namespace) -> int:
    from tabflow.progress import progress

    print(progress(RunStore.open(args.store)))
    return 0


def _rerun_failed(args: argparse.Namespace) -> int:
    from tabflow.triage import failures

    store = RunStore.open(args.store)
    wanted = {
        "method": lambda f: f.item.method,
        "dataset": lambda f: f.item.task.name,
        "cause": lambda f: f.record.failure.exit_cause,
        "signature": lambda f: f.signature,
    }
    found = [
        failure
        for failure in failures(store, max_attempts=args.max_attempts)
        if all(not getattr(args, name) or read(failure) in getattr(args, name) for name, read in wanted.items())
    ]
    for failure in found:
        cause = failure.record.failure.exit_cause
        asked = args.dry_run or store.ask_rerun(failure.item, args.reason, by=args.by)
        print(f"{failure.item.method}/{failure.item.key}: {cause}" + ("" if asked else " (already asked)"))
    verb = "would run" if args.dry_run else "run"
    print(f"{len(found):,} failed items {verb} once more. Start workers for them with `tabflow launch`.")
    return 0


def _triage(args: argparse.Namespace) -> int:
    from tabflow.triage import triage, untriaged

    if (args.replan or args.earlier_rerun or args.uncertified is not None) and not args.rerun_store:
        print(
            "--replan, --earlier-rerun and --uncertified state how --rerun-store plans: name the store to plan.",
            file=sys.stderr,
        )
        return 2
    store = RunStore.open(args.store)
    for (method, version), entries in triage(store, args.worklists).items():
        waiting = sum(entry["count"] for entry in entries if entry["status"] == "open")
        print(f"{method} {version}: {len(entries)} signatures, {waiting:,} items in open entries")
    left = untriaged(store, args.worklists)
    print(f"{len(left):,} failures without a closed entry in {args.worklists}")
    if args.rerun_store:
        batch = _rerun(store, args)
        if batch is None:
            return 2
        RunStore.open(args.rerun_store).save_batch(batch)
        print(f"{len(batch.items):,} items to rerun planned into {args.rerun_store}")
    return 1 if left else 0


def _rerun(store: RunStore, args: argparse.Namespace) -> WorkBatch | None:
    """The rerun batch of a run. A method that was planned under a certificate needs one for its fixed version."""
    from tabflow.triage import rerun_batch

    planned = store.batch()
    earlier = [RunStore.open(url) for url in args.earlier_rerun or ()]
    shared = {"earlier": earlier, "replanned": RunStore.open(args.replan).batch() if args.replan else None}
    try:
        rerun = rerun_batch(store, args.worklists, planned, **shared)
    except ValueError as error:  # a plan to rerun from that does not fit the run
        print(error, file=sys.stderr)
        return None
    gated = sorted({item.method for item in rerun.items if item.certificate})
    if not gated:
        return rerun
    from tabarena.certify import valid_certificate, why_no_certificate

    found = {method: valid_certificate(method) for method in gated}
    keys = {method: certificate.key for method, certificate in found.items() if certificate is not None}
    without = {method: why_no_certificate(method) for method in gated if method not in keys}
    if without and args.uncertified is None:
        for method, why in without.items():
            print(f"{method} cannot rerun: {why}.", file=sys.stderr)
        print("Certify the fixed versions, or pass --uncertified REASON.", file=sys.stderr)
        return None
    reasons = {method: f"{args.uncertified} ({why})" for method, why in without.items()}
    return rerun_batch(store, args.worklists, planned, certificates=keys, uncertified=reasons, **shared)


def parser() -> argparse.ArgumentParser:
    """The argument parser of ``tabflow``."""
    top = argparse.ArgumentParser(
        prog="tabflow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = top.add_subparsers(dest="command", required=True)

    def command(name: str, run, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("--store", required=True, help="the run store: a folder, gs://... or s3://...")
        sub.set_defaults(run=run)
        return sub

    def one_machine(sub: argparse.ArgumentParser) -> None:
        """The arguments of a command that one machine of a backend can run in place of this one."""
        sub.add_argument("--backend", choices=("local", "slurm", "skypilot"), default="local")
        sub.add_argument("--cpus", type=int, default=16, help="virtual CPUs of the machine")
        sub.add_argument("--memory-gb", type=int, default=64)
        sub.add_argument("--gpus", type=int, default=0)
        sub.add_argument(
            "--disk-gb", type=int, help="SkyPilot: the size of the machine's disk; its default when absent"
        )
        sub.add_argument("--hours", type=float, default=6.0, help="the backend's limit on the job")
        sub.add_argument("--on-demand", action="store_true", help="a machine that is not preempted")
        sub.add_argument("--instance-type", help="SkyPilot: the machine type")
        sub.add_argument("--accelerator", help="SkyPilot: the GPU of the machine with --gpus; L4 when not named")
        sub.add_argument("--setup-file", help="shell lines that make or activate the environment on the machine")
        sub.add_argument("--ship", action="store_true", help="SkyPilot: build this environment on the machine")
        sub.add_argument(
            "--ship-copy",
            action="append",
            metavar="CONTINENT=ROOT",
            help=SHIP_COPY_HELP,
        )
        sub.add_argument("--sbatch", action="append", help="SLURM: one more #SBATCH line")
        sub.add_argument("--folder", help="where the launch's files and logs go")
        sub.add_argument("--dry-run", action="store_true", help="write the files and print the commands")

    sub = command("plan", _plan, "Write the work items of methods on a release into a new run store.")
    sub.add_argument("--release", required=True, help="the Data Foundry release, as name@version")
    sub.add_argument("--method", action="append", required=True, help="a registry name; repeat for more")
    sub.add_argument("--configs", type=int, help="configs per method, counted from the default; all when absent")
    sub.add_argument("--dataset", action="append", help="a task of the release; every task when absent")
    sub.add_argument(
        "--splits",
        type=_text,
        help="with --arena: a split set of the arena (full, core, lite); when absent, the one of a named study, else "
        "the config's. Without --arena: all, every outer split and the default, or first, the first of each task",
    )
    sub.add_argument(
        "--arena", choices=ARENAS, help="plan as this arena does: its budgets, config count and certificate gate"
    )
    sub.add_argument(
        "--seed-replicate",
        type=int,
        action="append",
        help="a seed replicate; repeat for more. 0, the leaderboard, when absent",
    )
    sub.add_argument(
        "--study",
        default="",
        help="the name of a study; a plan with a seed replicate other than 0 needs one. With --arena, a study the "
        "arena names (temporal-forward-windows, temporal-gap, temporal-entities-together, smoke) is planned with "
        "its change, on the tasks it runs on; without --arena such a name is refused. smoke is the end-to-end check: the first split of every task, the "
        "default config, a small sample of the train rows and of the test rows, 30 minutes per fit",
    )
    sub.add_argument(
        "--uncertified",
        type=_text,
        help="with --arena: the reason to plan methods without a certificate that holds",
    )
    sub.add_argument(
        "--results",
        help="with --arena: the store of the methods' earlier results (a packed bucket folder); a dataset where "
        "an earlier run passed at a fallback step starts at that step",
    )
    sub.add_argument(
        "--no-results",
        type=_text,
        help="with --arena, in place of --results: why there are no earlier results to read",
    )
    sub.add_argument(
        "--start-step",
        action="append",
        metavar="METHOD:DATASET:STEP",
        help="with --arena: a start step a person picked, over the carried one; repeat for more. Needs --start-reason",
    )
    sub.add_argument("--start-reason", type=_text, help="why a person picked the --start-step values")
    sub.add_argument(
        "--budget-a",
        type=float,
        help="without --arena: fit budget = clamp(a * cells ** b, min, max), with the cells of a task as its train "
        "rows times the columns the default feature steps hand a model",
    )
    sub.add_argument("--budget-b", type=float)
    sub.add_argument("--fit-min-s", type=float, help="without --arena: the least fit budget; an hour when absent")
    sub.add_argument("--fit-max-s", type=float, help="without --arena: the largest fit budget; ten hours when absent")
    sub.add_argument(
        "--on-demand-above-s", type=float, help="items with a longer fit budget avoid preemptible machines"
    )

    sub = command("prepare", _prepare, "Fill the run mirror: the tasks of the batch and what the methods fetch.")
    sub.add_argument("--mirror", required=True)
    sub.add_argument(
        "--features",
        help="the feature cache to fetch the entries of the batch from: a Hub dataset repository (org/name or "
        "org/name@branch) or a folder; the one TABARENA_FEATURE_CACHE names when absent",
    )

    sub = command(
        "features",
        _features,
        "Compute the feature cache entries the items of the batch can read, in the mirror that prepare filled. "
        "An entry stores the seconds its step took, so run this on the kind of machine the items run on: "
        "--backend starts one such machine, which keeps the entries in the run store, and --collect copies them "
        "into the mirror here.",
    )
    sub.add_argument("--mirror", required=True)
    sub.add_argument(
        "--keep",
        action="store_true",
        help="copy every computed entry into the run store and start from the entries it keeps: what the machine "
        "of a backend does",
    )
    sub.add_argument(
        "--collect",
        action="store_true",
        help="compute nothing: copy the entries the run store keeps into the mirror, and publish with --publish",
    )
    sub.add_argument(
        "--cells",
        help="a folder outside the mirror for the output of row encoders (a language model's reading of every row "
        "of a dataset), computed once per dataset and read for every split; with a backend, a folder on the "
        "machine's disk that the run store keeps. Without it such an encoder runs again on the rows of every split",
    )
    sub.add_argument(
        "--dataset",
        action="append",
        help="compute the entries of this task of the batch only; repeat for more. Machines that are given "
        "different tasks share the work of one run store",
    )
    one_machine(sub)
    sub.add_argument(
        "--publish",
        help="copy every entry of the mirror to this cache: a Hub dataset repository that exists (org/name or "
        "org/name@branch, the branch is created) or a folder. An entry the cache holds is left as it is",
    )

    command("explain", _explain, "Print the resolved pipeline, the largest fit and the limits of every item.")

    sub = command(
        "estimate",
        _estimate,
        "Print the machine hours of the planned items: the bound from their limits, and the hours a finished run "
        "measured.",
    )
    sub.add_argument("--method", action="append", help="a method of the batch; every method when absent")
    sub.add_argument(
        "--measured",
        help="a run store with finished items of the same methods and tasks, such as the pilot's: an item is "
        "expected to take the mean time of the finished items of its method on its task",
    )
    sub.add_argument("--price-preemptible", type=float, help="dollars per hour of a machine that may be preempted")
    sub.add_argument("--price-on-demand", type=float, help="dollars per hour of a machine that is not preempted")
    sub.add_argument("--workers", type=int, help="print the hours the run takes with this many workers")

    sub = command("launch", _launch, "Start workers on a backend.")
    sub.add_argument("--mirror")
    sub.add_argument("--backend", choices=("local", "slurm", "skypilot"), default="local")
    sub.add_argument("--workers", type=int, default=1)
    sub.add_argument("--cpus", type=int, default=16, help="virtual CPUs per worker")
    sub.add_argument("--memory-gb", type=int, default=64)
    sub.add_argument("--gpus", type=int, default=0)
    sub.add_argument("--hours", type=float, default=24.0, help="the backend's limit on a worker's job")
    sub.add_argument(
        "--on-demand", action="store_true", help="machines that are not preempted, for the items planned so"
    )
    sub.add_argument(
        "--all-items",
        action="store_true",
        help="with --on-demand: also the items planned for preemptible machines, for one that lost its machine in "
        "every attempt (the machine tier stays the one of --machine)",
    )
    sub.add_argument("--method", action="append")
    sub.add_argument("--dataset", action="append", help="only items of this dataset; repeat for more")
    sub.add_argument("--stage-to", help="a folder on each worker's local disk for the task of an item")
    sub.add_argument(
        "--require-features",
        action="store_true",
        help="an item fails on a cached feature step (text, group context, SMILES, spectrum) that has no entry in the "
        "mirror, in place of computing it: every method then reads the same columns and counts the same seconds. "
        "tabflow features computes the entries of a batch",
    )
    sub.add_argument("--instance-type", help="SkyPilot: the machine type")
    sub.add_argument(
        "--machine",
        choices=MACHINE_TIERS,
        default="default",
        help="the machine tier of the workers: they take the items planned for it. The large tier is for the "
        "tasks above the size bound of the plan, on a machine with more memory (--memory-gb, --accelerator)",
    )
    sub.add_argument("--accelerator", help="SkyPilot: the GPU of a worker with --gpus; L4 when not named")
    sub.add_argument("--setup-file", help="shell lines that make or activate the environment on a worker")
    sub.add_argument(
        "--ship",
        action="store_true",
        help="SkyPilot: write this environment and the mirror into the run store, and build both on each machine. "
        "The files are written with --dry-run too, because the task file names them",
    )
    sub.add_argument(
        "--ship-copy",
        action="append",
        metavar="CONTINENT=ROOT",
        help=SHIP_COPY_HELP,
    )
    sub.add_argument("--sbatch", action="append", help="SLURM: one more #SBATCH line, such as --partition=cpu")
    sub.add_argument("--folder", help="where the launch's files and logs go")
    sub.add_argument("--dry-run", action="store_true", help="write the files and print the commands")

    sub = command(
        "certify",
        _certify,
        "Certify methods here or on a machine of a backend; the certificates are kept in the run store.",
    )
    sub.add_argument("--method", action="append", help="a registry name; repeat for more")
    sub.add_argument("--tier", choices=CERTIFY_TIERS, default="fast")
    sub.add_argument("--config", type=int, default=0, help="the config the checks run")
    sub.add_argument("--only", nargs="+", help="names of the checks to run")
    sub.add_argument(
        "--fit-budget",
        type=float,
        help="seconds of fit budget of a run; an hour for a model and two minutes for a system when absent",
    )
    sub.add_argument(
        "--pipeline",
        type=_json_object,
        help=(
            "pipeline elements every run replaces, as JSON of element name to its stored reference; for an entrant of "
            "a ledger, `ledger certify <entrant> --show` prints it. The certificate is kept apart from the method's own. "
            "The weights a feature step loads are not sent along: check it with --only respects_groups, whose tasks "
            "have no text"
        ),
    )
    sub.add_argument("--release", help="the release the contamination tier probes")
    sub.add_argument("--datasets", nargs="+", help="contamination tier: the tasks of --release to probe")
    sub.add_argument(
        "--mirror",
        help="a run mirror that holds the datasets of --release; on a backend they are mirrored and sent along",
    )
    sub.add_argument("--out", help="the local folder of certificates; the one a plan reads when absent")
    sub.add_argument("--collect", action="store_true", help="copy the certificates of the store into --out")
    one_machine(sub)

    sub = command("work", _work, "Run items of the queue on this machine until none is left: what a backend starts.")
    sub.add_argument("--mirror")
    sub.add_argument("--rank", type=int, default=0, help="the worker's number in its launch")
    sub.add_argument("--method", action="append")
    sub.add_argument("--dataset", action="append", help="only items of this dataset; repeat for more")
    sub.add_argument("--preemptible", type=int, choices=(0, 1), help="only items planned for such machines")
    sub.add_argument("--machine", choices=MACHINE_TIERS, help="only items planned for this machine tier")
    sub.add_argument("--max-attempts", type=int, default=3)
    sub.add_argument("--local", help="the worker's folder on local disk")
    sub.add_argument("--stage-to")
    sub.add_argument("--require-features", action="store_true", help="as for launch, which passes it on")
    sub.add_argument(
        "--gpus",
        type=int,
        default=0,
        help="the GPUs the launch gave the worker: with one or more, the torch of the environment has to compute "
        "on them. A worker without it checks the cards its machine has, and passes a torch built without CUDA",
    )
    sub.add_argument(
        "--no-verify-environment",
        action="store_true",
        help="development only: skip the lock and code check and the check of the machine's GPUs",
    )

    command("status", _status, "Count the planned items by status.")

    sub = command(
        "rerun",
        _rerun_failed,
        "Ask for one more attempt of items that failed for good, in the same run and environment: for a crash "
        "that came from outside the method. After a fix in the code, plan a rerun with `triage --rerun-store`.",
    )
    sub.add_argument("--reason", required=True, help="what ended the attempt from outside; kept next to it")
    sub.add_argument("--by", required=True, help="who asks")
    sub.add_argument("--method", action="append", help="only items of this method; repeat for more")
    sub.add_argument("--dataset", action="append", help="only items of this dataset; repeat for more")
    sub.add_argument("--cause", action="append", help="only items with this exit cause; repeat for more")
    sub.add_argument("--signature", action="append", help="only items with this failure signature; repeat for more")
    sub.add_argument(
        "--max-attempts", type=int, default=3, help="the attempts the workers of the run give an item by themselves"
    )
    sub.add_argument("--dry-run", action="store_true", help="print the items and ask for nothing")

    sub = command("triage", _triage, "Group the failures by signature into worklists; exit 1 while one is open.")
    sub.add_argument("--worklists", required=True, help="the folder of the worklists")
    sub.add_argument("--rerun-store", help="plan the reruns the worklists decide into this new run store")
    sub.add_argument(
        "--earlier-rerun",
        action="append",
        help="with --rerun-store: the run store of a rerun planned from this run before, whose attempts are taken; "
        "repeat for more",
    )
    sub.add_argument(
        "--replan",
        help="with --rerun-store: a run store that holds a plan of today for the same items (tabflow plan into a "
        "new store). The reruns take their limits and their study from it, which a fix in the plan itself needs: "
        "a changed limit or element of a study. Without it every item reruns as it was planned",
    )
    sub.add_argument("--uncertified", help="the reason to rerun methods without a certificate of the fixed version")
    return top


def main(argv: list[str] | None = None) -> int:
    """Run one ``tabflow`` command."""
    args = parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
