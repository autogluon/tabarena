# tabflow

tabflow runs the work items of a TabArena plan: one process per item, on this machine, a SLURM cluster or
SkyPilot. It knows nothing about what a run computes. Everything about the benchmark protocol is in
`tabarena.run`, and tabflow calls seven of its functions: `plan`, the batch's `save` and `load`, `prepare`,
`stage`, `item_status`, `run_item` and `record_failure`.

## A run from plan to triage

```bash
tabflow plan     --store gs://bucket/runs/lightgbm --release TabArena-v0.2@2026.12.1 \
                 --method LightGBM --configs 25 --budget-a 0.5 --budget-b 0.6
tabflow prepare  --store gs://bucket/runs/lightgbm --mirror /mnt/mirror
tabflow estimate --store gs://bucket/runs/lightgbm --price-preemptible 0.25 --workers 50
tabflow launch   --store gs://bucket/runs/lightgbm --mirror /mnt/mirror --backend slurm --workers 50
tabflow status   --store gs://bucket/runs/lightgbm
tabflow triage   --store gs://bucket/runs/lightgbm --worklists triage/
```

`plan` writes `batch.json` with the lock hash and the code sha of the environment it ran in. A worker in
another environment refuses to run, and so does one on a machine whose GPU the installed torch cannot compute
on: a build of torch holds kernels for a list of cards (the CUDA 12.6 build of torch 2.13 for none that runs on
an RTX PRO 6000, the 12.9 build for the L4 and that card), and `launch --ship --gpus` asks the same of the card
it names before it starts a machine. No launch with `--gpus` that runs in this environment (local, SLURM, or
SkyPilot with `--ship`) starts with a build of torch without CUDA. A worker asks every card its machine has,
whatever its launch gave it. `launch` can be repeated: it adds workers, and they pick up whatever is
left.

Every machine of a launch with `--ship` reads the whole environment and mirror from the run store, which
for a full run is about 120 GB. A machine on another continent than the bucket pays for that transfer each
time it starts, again after each preemption. `--ship-copy us=gs://cache-us` (repeat it per continent: `us`,
`eu`, `asia`) copies the shipped files once, bucket to bucket, into the run store's path below that root, and a
machine reads the copy on its own continent, which it takes from its zone. A copy is read only once it is
complete for this ship: the launch writes its marker after every other file. Without a copy on its continent a
machine reads the run store. The copies keep the files of earlier ships, so delete them with the run store.

`features` computes the feature cache entries a batch can read (the text, group-context, SMILES and spectrum
steps) into the mirror, and `prepare --features` fetches the ones a cache holds. A worker computes a cached step
that has no entry. `launch --require-features` fails the item instead, so every method of a run reads the same
columns with the same seconds: launch a leaderboard run with it, after `features` computed what was missing. It needs
`--mirror`. With a mirror the launching machine sees (the one it ships, or a shared disk), it starts no machine
while a cached step has no entry there for a task of its items. Where a step has no column left on a split,
`features` writes a note in place of the entry, which that check reads.

`estimate` prints the machine hours of the planned items by method and kind of machine. Without a finished run
it is a bound: every item at its deadlines. With `--measured STORE` an item is expected to take the mean time
of the finished items of its method on its task in that store, which is what a pilot on the first split of
every task provides for the full run. The time a machine needs to start and the work a preemption throws away
are not counted.

`--study NAME` plans a study the arena names in place of the leaderboard: the study carries its change to the
pipeline, the tasks it runs on and, when it has them, a budget policy, a subset, a config count and a sample
of the test side of its own.
`smoke` is the study for a check of the whole path (the first split of every task, a small sample of its
train rows and of its test rows, 30 minutes per fit and three inner folds, every task on the default machine tier); `scripts/run_v0pt2_smoke.py` in the repository root plans a roster under it and
evaluates the result to a leaderboard.

## The run store

```text
batch.json
launches/<name>.json          backend, lock hash, code shas: written at each launch
machines/<id>.json            CPU model, micro-benchmark: written once per machine
items/<method>/<item key>/
    heartbeat.json            the claim, then the phase and progress while the item runs
    test.parquet  fit.parquet  children.parquet  info.json
    log.txt                   the end of the item's output, for a failed item
    record.json               written last: its presence is the commit
```

The store is a folder or a prefix of an object store (`gs://` with the `gcs` extra, `s3://` with `s3`). A
worker claims an attempt by creating its heartbeat, which the storage lets one caller do. The launcher renews
the heartbeat every 30 seconds while the item's process lives, so the status of an item follows from two
files:

| Status | Record | Heartbeat |
|---|---|---|
| `done`, `failed` | present | any |
| `running` | absent | younger than five minutes |
| `stale` | absent | older |
| `missing` | absent | absent |

A stale attempt gets a failure record with the cause `infra` from the next worker that sees it. Attempts
that failed as `infra` or `preempted` run again as the next attempt, up to three attempts. Every other
failure waits for triage.

A stale attempt that stopped at the same point of its fit as the attempt before it, at the same fallback
step (fit times within 15% of each other and at least a minute into the fit), gets the cause `oom_host`
instead, and the next attempt takes the method's next fallback step. A host that runs out of memory faster
than any look at it can act freezes, and its scheduler takes it for a lost machine and starts the job
again; spot preemptions do not repeat at the same second of a fit. `tabflow triage` lists the fit time of
every lost attempt of an entry's examples under `lost_at`.

## The launcher

`tabflow.launcher.launch` starts the item in a session of its own, reads the heartbeat the item writes, and
kills the session when:

- a phase that was opened with a limit is past `1.1 * limit + 120 s`, the point where the item itself would
  raise (`hard_kill_timeout`, or `predict_timeout` for the predict clock);
- the item spent longer than the set-up deadline outside its fit and predict clocks in one stretch: before
  the fit, between fit and predict, or after predict (`hard_kill_timeout`);
- less than 2% of the memory limit, or less than a gigabyte, is free (`oom_host`);
- the worker got SIGTERM (`preempted`).

An item that ends without a record gets one from the launcher, with the stage and the progress of its last
heartbeat. After every item the launcher kills what the item left running, removes its local files, and on a
GPU machine checks that no process holds GPU memory. A worker whose GPU is not free ends with exit code 2.
A worker with a GPU then computes on the card again before it claims the next item, since a card can fail
while the worker runs and a method that falls back to the CPU would run every later item there. A card that
fails this probe ends the worker with exit code 5.

A method with `fork_certified=True` in its settings runs in a fork of the worker, which saves the interpreter
start and the imports. Every other method gets a fresh interpreter.

## Methods outside TabArena's registry

An item's process learns methods that another package registers from `TABARENA_METHOD_MODULES`, a
comma-separated list of modules that call `register_method` when imported.

## Tests

`tests/tabflow/` runs the launcher and the worker against a storage in memory, with a toy system in real
processes: kills at each deadline, out of memory, stale items, retries, a GPU that is not free.

## TabArena-v0.1 and BeyondArena

`tabflow.legacy` runs the two legacy arenas the way they have always run: a `TabArenaBenchmarkPlan` that
writes SLURM array jobs or SkyPilot jobs (`src/tabflow/legacy/README.md`), with the run scripts in
`experiments/legacy/`. It imports nothing of the v0.2 runner, and the v0.2 runner imports nothing of it.
`BENCHMARK_LOG.md` records the real runs of both. When the legacy arenas retire, `src/tabflow/legacy/`,
`experiments/legacy/` and `tests/tabflow/legacy/` are removed.

