# Benchmark Log

A historical record of benchmark setups run on the SLURM cluster. **Each entry is a
frozen snapshot** of the exact `setup_jobs()` call used at that time — it is *not*
kept in sync with the current `tabflow_slurm` API and is not expected to import or
run against `main`. To reproduce an entry, check out its recorded **git SHA**.

## Conventions

- **Append-only, newest-first.** Add new runs at the top of the log below.
- **Never refactor old code blocks.** They document what was literally run; the API
  changes over time (`BenchmarkSetup` → `BenchmarkSetup2026` → `TabArenaBenchmarkPlan`),
  so a snippet only makes sense against the commit it ran on.
- **Always record the git SHA** (`git -C tabarena rev-parse --short HEAD`). It is the
  only thing that makes an old snippet reproducible.
- Keep the *why* (config counts, partition choices, constraints) in the notes — that's
  the context that isn't recoverable from the code alone.

### Entry template

```markdown
## YYYY-MM-DD — <benchmark_name>

- **Model(s):** <Model> (<n_configs>)
- **Git SHA:** `<short-sha>`
- **Validation protocol:** <the context's key, e.g. `8x1`; name any `official_validation_protocol=False` run>
- **Purpose:** <one line>
- **Notes:** <partition, constraints, runtime, anything non-obvious>

​```python
<verbatim setup_jobs() call as run>
​```
```

---

## 2026-12-22 — tabpoint_22122026 and beyondarena_tabpoint_22122026

- **Model(s):** TabPOINT (0, default only), a GPU in-context foundation model from the UofT RGK Lab
  (autogluon/tabarena#829, 21.7M parameters).
- **Git SHA:** `1229acd3` (PR head, run from the detached worktree `../tabarena-run-tabpoint`).
  `tabpoint[fast]` 0.2.1 at `b8722447`, `flash-attn-4==4.0.0b44`, torch 2.16.0, AutoGluon 1.6.5.dev0, weights
  `kingofabs/tabpoint@a1086a03` (gated, seeded into the bucket, `offline_weights=True`).
  Venv `~/.venvs/tabarena_tabpoint_22122026`, env manifest `033f672e5f40` for both runs.
- **Validation protocol:** `8x1` (TabArena), the BeyondArena context's default.
- **Purpose:** the maintainer runs of PR #829 on TabArena-v0.1 and BeyondArena `core2k`. Hosted as suites
  `tabarena-2026-12-22` (`tabpoint_method_metadata`) and `beyondarena-2026-12-22` (`beyond_tabpoint_metadata`),
  verified.
- **Notes:** before the runs, the review found that the library's categorical permutation was built from the rows
  being predicted. The author fixed it in 0.2.1 (`values` from the full support column; `load_model` under
  `fork_rng`), and the wrapper now checks FlashAttention once per process. On 0.2.1 the transduction audit passes
  on all three problem types, the pickle holds 49 B per training row, and the warm-up audit is clean.
  Protocol: 8 views × 12 rounds; under TabArena's 1 h limit the wrapper's size rule uses 4 × 10 on tables with
  ≥30k rows and ≥1M cells, or ≥4M cells. BeyondArena's limits (≥4000 s) always run the full protocol.
  Hardware: SkyPilot job pools of spot `g4-standard-48` (RTX PRO 6000, 96 GB), `fake_memory_for_estimates=96`,
  one item per bundle, up to 32 workers.
  - TabArena: pool `tabpoint-2212`, regions us-east1, us-west1, us-east4, us-central1 ($1.17–1.79/h), widened to
    also try us-south1, asia-northeast1, europe-west1, europe-west4, us-west4, us-west3, europe-north1 by
    editing the pool YAML and re-applying it (pool version 2), since the US regions gave only 2–9 of 32 workers in
    the first 20 min; the pool then reached 32. Jobs 100389–100420, launch `tabpoint_22122026_gpu-20261222-174109-d971`,
    18:44–21:27 CET. 816/816 items, none failed, none hit the time limit, no FlashAttention fallback;
    11 spot restarts.
  - BeyondArena, two jobs from one setup: 1816 items on the tiny and small tables at 4 h (pool `tabpoint-by-2212`,
    the same pinned and widened regions, jobs 100453–100484, launch
    `beyondarena_tabpoint_22122026_gpu-20261222-174626-2325`, 18:46–21:02 CET, 9 spot restarts) and 184 items
    on the medium and large tables at 16 h (pool `tabpoint-by-2212-l`, default placement, jobs 100421–100452, launch
    `beyondarena_tabpoint_22122026_gpu_16h-20261222-174513-807d`, 18:45 CET to 14:05 CET the next day, 13 spot
    restarts). 2000/2000 items, none failed. The longest item was home_credit_default_stability_1m fold 0 at
    15.5 h (55818 s); the other 1M-row tables took 8 to 15 h.
  - Results: TabArena rank 1 of 119 (Elo 2066, +176/−112), regression rank 2 of 114 behind Causilo-1.5.
    BeyondArena `core2k` rank 1 of 52 (Elo 1443.9 against 1443.5 for Causilo-1.5), large tables rank 15 of 46.
    Median train time 10.5 s per 1K rows on TabArena and 33.7 s on BeyondArena. Warm-up ok on all 2816 items, no
    package imported inside the timed fit or predict.

```python
# TabArena-v0.1 (tmp_scripts/run_tabpoint.py setup)
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabpoint_22122026",
    model_jobs=[
        ModelJob(
            models=("TabPOINT", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpoint_22122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabpoint-2212",
        infra=("gcp/us-east1", "gcp/us-west1", "gcp/us-east4", "gcp/us-central1"),
    ),
).setup_jobs()

# BeyondArena core2k (tmp_scripts/run_tabpoint_beyondarena.py setup)
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}


def job(name, tasks, time_limit, scheduler_override=None):
    return ModelJob(
        models=("TabPOINT", 0),
        name=name,
        resources={**gpu, "time_limit": time_limit},
        tasks=TaskSubset(subset=tasks),
        scheduler=scheduler_override or {},
    )


TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_tabpoint_22122026",
    model_jobs=[
        job("gpu_16h", ["core2k", "medium|large"], 16 * 3600, {"infra": None, "pool_name": "tabpoint-by-2212-l"}),
        job("gpu", ["core2k", "!medium", "!large"], 4 * 3600),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpoint_22122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabpoint-by-2212",
        infra=("gcp/us-east1", "gcp/us-west1", "gcp/us-east4", "gcp/us-central1"),
    ),
).setup_jobs()
```

## 2026-12-23 — boosticl_23122026

- **Model(s):** BoostICL (0 configs: the one fixed configuration), a GPU model (autogluon/tabarena#832),
  classification only. Hosted as suite `tabarena-2026-12-23` (`boosticl_method_metadata`, raw included),
  registered in the TabArena roster, verified (the maintainer's call).
- **Git SHA:** `677e4d55` (the PR head: the authors' `a4538af3` plus the maintainer fix that states
  `needs_validation` and passes the budget left after preprocessing). boosticl 0.4.1 at `bbb6912e`, torch 2.14.1
  from PyPI, AutoGluon 1.6.5.dev0; venv `~/.venvs/tabarena_boosticl_23122026`, env manifest `eba6cb156bf0`.
- **Validation protocol:** `8x1`.
- **Purpose:** the maintainer run of PR #832 on the 38 TabArena-v0.1 classification tasks, all splits.
- **Notes:** SkyPilot job pool `boosticl-2312` of spot RTX PRO 6000 workers (`g4-standard-48`, 96 GB) pinned to
  us-east1 and us-west1 ($1.165/h), one item per bundle, 32 workers, `fake_memory_for_estimates=96`, default 1 h time
  limit. 594 items, launched 08:42 UTC, done 09:33 UTC. No item failed, no imputation. Result in the models-only
  field: all classification rank 79 of 117 (Elo 1257), binary rank 66 (1316), multiclass rank 107 (989, below the
  default RandomForest: uncalibrated one-vs-rest softmax, worst on SDSS17, hiva_agnostic and MIC). Fastest median
  predict time per 1K rows of all 117 entries (0.005 s), fit 0.24 s. The review before the run (three agents,
  verified) found no leakage and row-wise predictions; `audit_pickle`, `audit_transduction` and `audit_warmup` pass.
  Upstream suggestions (encoded train rows in `model.pkl`, a per-class copy of them in multiclass, the fit-time
  estimate) are in the PR.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="boosticl_23122026",
    model_jobs=[
        ModelJob(
            models=("BoostICL", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_boosticl_23122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        use_pool=True,
        pool_name="boosticl-2312",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
).setup_jobs()
```

## 2026-12-23 — refineiclv2_23122026

- **Model(s):** RefineICLV2 (default config only; `thinking=False`, 8 members), autogluon/tabarena#833, on the full
  TabArena-v0.1 task set, 816 items
- **Git SHA:** `3f57a5e1` (PR #833 head, the authors' pin bump to refineicl 2.0.0rc3) in the worktree
  `../tabarena-wt-refineicl2`
- **Validation protocol:** `8x1`
- **Purpose:** Rerun of `refineiclv2_22122026` with the library's fix that keeps the fitted context cache through
  saving (refineicl at HF commit `4794be33`, weights `f91ddf9c`), asked for in the PR because every predict after a
  load encoded the context again.
- **Notes:** SkyPilot pool `refineicl2-2312` (32 spot RTX PRO 6000 workers pinned to us-east1 and us-west1 at $1.107
  per GPU hour; at most 19 came up), env `4c9dad8c7469`, one item per bundle, `fake_memory_for_estimates=96`. Same
  venv as the first run with refineicl upgraded. Launched 08:05 UTC, all 816 items done at 08:57, no failures, no
  reruns. Wrapper unchanged: the library keeps the cache by default, and AutoGluon keeps the bagged fold models in
  memory without saving them while the refit is pending, so only the refit model writes its cache
  (`model_tensors.pt`). Before the run: the library diff read in full, `audit_pickle` OK (393 KB per training row in
  `model_tensors.pt` on the CPU in float32, nothing in `model.pkl`), `audit_transduction` OK on all three problem
  types, a fresh-process save-and-reload probe (identical predictions, no re-encode), smoke fit OK. Elo identical
  to the first run (rank 5 of 119, 1969). Median per 1K rows 2.29 s train (+6%), 0.33 s inference (was 0.84 s);
  regression still 1.13 s, as `NativeRegressor` streams the cache once per 128 query rows.
  Hosted as suite `tabarena-2026-12-23` (`refineicl2_method_metadata` in `models/refineicl2/info.py`), verified,
  registered in the TabArena roster in commit `a7a5bfca` on the PR branch. The first run `refineiclv2_22122026` was
  not hosted.

```python
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="refineiclv2_23122026",
    model_jobs=[
        ModelJob(
            models=("RefineICLV2", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_refineicl2_22122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=32, use_pool=True, pool_name="refineicl2-2312",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
)
plan.setup_jobs()
```

---

## 2026-12-22 — epicl_22122026 and beyondarena_epicl_22122026

- **Model(s):** EpICL-Kumo (0, default only), autogluon/tabarena#782, a subset submission agreed by the steering group:
  regression tasks with at most 10,000 training rows (exact conditioning is O(n^3) in the training rows). Hosted as
  suite `tabarena-2026-12-22` (`epicl_method_metadata`, method `EpICL-Kumo`) and `beyondarena-2026-12-22`
  (`beyond_epicl_kumo_metadata`, method `TA-EpICL-Kumo`), verified. Both were first uploaded unverified; their
  `metadata.yaml` was re-uploaded the same day with `verified: true` (the old files are under `cache/_backup/`).
- **Git SHA:** `596fbf80` (local merge of the PR head `67fd99df` and main `b575c148`) plus the review fixes, committed
  afterwards as `c2275c2f` (rename to EpICL-Kumo, `epicl==0.1.0`, weights PotoSacho/epicl at commit `55c16395`, the
  fitted model's training copies dropped from the pickle). torch 2.14.1 from PyPI; venv
  `~/.venvs/tabarena_epicl_22122026`, env manifest `a29b3c3da220`.
- **Validation protocol:** `8x1` on TabArena; BeyondArena's official protocol on `core2k`.
- **Purpose:** the maintainer run of PR #782 on its agreed subset, TabArena-v0.1 and BeyondArena.
- **Notes:** SkyPilot job pools of spot RTX PRO 6000 (`g4-standard-48`, 96 GB, `fake_memory_for_estimates=96`) in
  us-east1 / us-west1, one item per bundle, 32 workers per pool. TabArena: 177 items (`["regression", "small"]`, every
  split) on `epicl-2212`, jobs 100247-100278; BeyondArena: 496 items (`core2k` regression without `medium` and
  `large`, 4 h limit) on `epicl-ba-2212`, jobs 100279-100310. No item failed. `audit_transduction` passes with little
  margin (largest probe difference 6.0e-6 on the default config against a tolerance of 1e-5).

`_path_setup()` is `PathSetup(workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_epicl_22122026/bin/python")`; `_scheduler_setup` returns
`SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name=<pool>, infra=("gcp/us-east1", "gcp/us-west1"))`
(pool `epicl-2212` on TabArena, `epicl-ba-2212` on BeyondArena) and 96 GB VRAM.

TabArena `setup()` as run:

```python
def setup(scheduler: str = DEFAULT_SCHEDULER) -> None:
    """Generate the job files and emit the launch command(s) for ``scheduler``."""
    scheduler_setup, vram_gb = _scheduler_setup(scheduler)
    plan = TabArenaV0pt1BenchmarkPlan(
        benchmark_name="epicl_22122026",
        model_jobs=[
            ModelJob(
                models=("EpICL-Kumo", 0),
                name="gpu",
                resources={
                    "num_gpus": 1,
                    "fake_memory_for_estimates": vram_gb,
                },
            ),
        ],
        # Subset submission: regression datasets with at most 10,000 training rows, every split.
        task_subset=TaskSubset(subset=["regression", "small"]),
        path_setup=_path_setup(),
        experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
        resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
        scheduler_setup=scheduler_setup,
    )
    plan.setup_jobs()
```

BeyondArena `setup()` as run:

```python
def setup(scheduler: str = DEFAULT_SCHEDULER) -> None:
    """Generate the job files and emit the launch command(s) for ``scheduler``."""
    scheduler_setup, vram_gb = _scheduler_setup(scheduler)
    gpu = {"num_gpus": 1, "fake_memory_for_estimates": vram_gb}

    def job(name: str, tasks: list[str], time_limit: int) -> ModelJob:
        return ModelJob(
            models=[(model, 0) for model in ("EpICL-Kumo",)],
            name=name,
            resources={**gpu, "time_limit": time_limit},
            tasks=TaskSubset(subset=tasks),
        )

    plan = TabArenaBenchmarkPlan(
        benchmark_name="beyondarena_epicl_22122026",
        model_jobs=[job("gpu", ["core2k", "regression", "!medium", "!large"], 4 * 3600)],
        task_subset=TaskSubset(subset=["core2k"]),
        context=BeyondArenaContext(),
        experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
        path_setup=_path_setup(),
        resources_setup=BeyondArenaResourcesSetup(),
        scheduler_setup=scheduler_setup,
    )
    plan.setup_jobs()
```

---

## 2026-12-22 — refineiclv2_22122026

- **Model(s):** RefineICLV2 (default config only; `thinking=False`, 8 members), autogluon/tabarena#833, on the full
  TabArena-v0.1 task set, 816 items
- **Git SHA:** `09f0efff` (PR #833 head, after the maintainer commit that simplified the wrapper) in the worktree
  `../tabarena-wt-refineicl2`
- **Validation protocol:** `8x1`
- **Purpose:** Maintainer rerun of the model submission (refineicl at HF commit `003bdf68`, weights `f91ddf9c`).
- **Notes:** SkyPilot pool `refineicl2-2212` (32 spot RTX PRO 6000 workers pinned to us-east1 and us-west1 at $1.165
  per GPU hour; at most 11 came up), env `9d64d62202a2`, one item per bundle, `fake_memory_for_estimates=96`. Venv
  `~/.venvs/tabarena_refineicl2_22122026` (torch 2.12.1 from PyPI). Launched 17:05 UTC, all 816 items done at 18:37,
  no failures, no reruns, one spot recovery. Before the run: three reviewer agents (no blocker), `audit_pickle` OK,
  `audit_transduction` OK on all three problem types, smoke fit OK on the CPU; `audit_contamination` not run
  (training data undisclosed). The wrapper commit dropped `threadpool_limits`, `fork_rng` and the query padding,
  added the missing-class columns and the library's deadline reserve, and moved the CUDA warm-up into
  `warmup_modules`. Full leaderboard (models only): rank 5 of 119, Elo 1969 (+120/-85); binary 2 of 117, multiclass
  7 of 117, regression 5 of 114. Median per 1K rows 2.16 s train, 0.84 s inference (the library re-encodes its
  context after each load). Not hosted: superseded by `refineiclv2_23122026` with identical predictions, and its
  raw results were deleted on 2026-12-23 (the logs stay in the private run records).

```python
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="refineiclv2_22122026",
    model_jobs=[
        ModelJob(
            models=("RefineICLV2", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_refineicl2_22122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=32, use_pool=True, pool_name="refineicl2-2212",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
)
plan.setup_jobs()
```

---

## 2026-12-22 — autoprognosis_22122026

- **Model(s):** AutoPrognosis, a local CPU system for classification (autogluon/tabarena#811), one manual config
  `AutoPrognosis_c1_default`, on the 38 classification datasets of TabArena-v0.1 (594 splits). Hosted as suite
  `tabarena-2026-12-22` (`autoprognosis_method_metadata`), verified.
- **Git SHA:** `efe7bc76` (the PR head as submitted; main's later commits up to `b575c148` touch TabArena-v0.2 only).
  autoprognosis-icml 0.5.0 at git `d1264fac`, xgboost-cpu 3.5.0, scikit-learn 1.9.1, AutoGluon 1.6.5.dev0; venv
  `~/.venvs/tabarena_pr811_22122026` on the worktree `../tabarena-pr811`, env manifest `e7100cf51b07`.
- **Validation protocol:** `system` (the library runs its own stratified 3-fold CV and 3-fold calibration CV).
- **Purpose:** the maintainer run of PR #811 after the review (three agents, verified: no blocker) and
  `audit_system` (18 PASS, 0 WARN; `tmp_scripts/eval_output/autoprognosis_audit/audit_system.json`).
- **Notes:** SkyPilot job pool `autoprognosis-2212` of spot 16 vCPU / 64 GB CPU VMs (default placement), up to 100
  workers, `num_cpus=None` (the system uses `min(num_cpus, 3)` threads), default 1 h time limit. First launch
  11:36 CET with ten items per bundle: 581 items done by 12:47, but the kddcup09_appetency splits (1,245 to 3,351 s
  each) sat one after another in two bundles, so those two jobs were cancelled and `setup` re-run with
  `bundle_size=1`; the 13 missing items ran in parallel from 12:51 and the last ended 13:51. No item failed, no
  imputation. Full classification field (models only): rank 90 of 117, Elo 1207 (+46/-53); binary 87 of 117
  (1222), multiclass 96 of 117 (1155). Reproduction of the submitted Lite CSV: PASS, 28 of 38 splits within rtol
  1e-4, median ratio 1.000, largest gap anneal (0.0567 against 0.0455 log loss; the submitter had xgboost-cpu 3.4.1).

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="autoprognosis_22122026",
    model_jobs=[ModelJob(models=(get_system_registry()["AutoPrognosis"].config_generator, 0), name="cpu")],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_pr811_22122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2, system_experiments=True),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=10,  # 1 for the relaunch of the last 13 items
        workers=100, use_pool=True, pool_name="autoprognosis-2212", infra=None,
    ),
    prefetch_model_weights=False,
).setup_jobs()
```

## 2026-12-18 — hyperbox_18122026

- **Model(s):** Hyperbox, a local CPU system (autogluon/tabarena#795), three manual configs: `Hyperbox_c1_default`
  (standard), `Hyperbox_c2_default` (fast) and `Hyperbox_c3_default` (best). Hosted as suite `tabarena-2026-12-18`,
  one method per preset (`hyperbox_standard_metadata`, `hyperbox_fast_metadata`, `hyperbox_best_metadata`), verified.
- **Git SHA:** `7b61c8f4` (local merge of the PR head `02d55238` and main `ad7f5ed6`). hyperbox-gbdt 0.1.2 from PyPI,
  AutoGluon 1.6.5b20261217; venv `~/.venvs/tabarena_hyperbox_18122026`, env manifest `538f93257762`.
- **Validation protocol:** `system` (the library runs its own 8-fold CV and OOF stacking).
- **Purpose:** the maintainer run of PR #795 on TabArena-v0.1. BeyondArena was left out on purpose: the library
  README says its presets were developed on TabArena-v0.1 fold 0, and the author reported no BeyondArena numbers.
- **Notes:** SkyPilot job pool `hyperbox-1812` of spot `n4-standard-16` (16 vCPU / 64 GB, the cluster's default
  placement, europe-north1 at $0.31/h), ten items per bundle, up to 100 workers, `num_cpus=None` (all 16), default
  1 h time limit. 2448 items in 245 bundles, launched 06:28 CET, done 07:10 CET. No item failed, no imputation; the
  slowest item was best on superconductivity at 375 s. Full-set result in the models-only field: best rank 34 of
  121 (Elo 1446), standard rank 43 (1407), fast rank 63 (1332). The review before the run (three agents, verified)
  found no leakage, row-wise predictions, threads capped at `n_jobs` and the seed forwarded; the time limit is
  checked per boosting round and per chain, and the follow-ups for the author are in the PR.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="hyperbox_18122026",
    model_jobs=[ModelJob(models=(get_system_registry()["Hyperbox"].config_generator, 0), name="cpu")],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_hyperbox_18122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2, system_experiments=True),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=10, workers=100, use_pool=True, pool_name="hyperbox-1812", infra=None
    ),
    prefetch_model_weights=False,
).setup_jobs()
```

## 2026-12-18 — exaone15_17122026 and beyondarena_exaone15_17122026

- **Model(s):** EXAONE-Tabular-1.5 (0, default only) and EXAONE-Tabular-1.5-Fast (0, default only), autogluon/tabarena#798.
  Only EXAONE-Tabular-1.5 is hosted: Fast is the same model with one member (its checkpoints differ from the default
  ones by 0.02% / 2% relative L2 norm), so it gets no entry of its own, as Causilo 1.5 (Light) in #754. Hosted as
  suite `tabarena-2026-12-18` (`exaone_tabular_v15_method_metadata`) and `beyondarena-2026-12-18`
  (`beyond_exaone_tabular_15_metadata`), verified.
- **Git SHA:** `fb68485d` (local merge of the PR head `d3ff5523` and main `89c5b7d8`, so the run includes #801, #802
  and #804). exaonetabular[kernels] at `4e9b5fba`, weights LG-AI-Research/EXAONE-Tabular at revision `cc9242c2`,
  AutoGluon 1.6.4b20261216, torch 2.15.0, triton 3.9.0; venv `~/.venvs/tabarena_exaone15_16122026`, env manifest
  `f2081c942a93`.
- **Validation protocol:** `8x1` on TabArena; BeyondArena's official protocol on `core2k`.
- **Purpose:** the submission run of PR #798 after the second review round (fixed 32-member Base ensemble in folds and
  refit, `keep_context` only on the refit).
- **Notes:** SkyPilot job pools of spot RTX PRO 6000 (`g4-standard-48`, 96 GB, `fake_memory_for_estimates=96`), one
  item per bundle, 32 workers per pool. TabArena: 1632 items on `exaone15-1712`; BeyondArena: 368 medium and large
  items (16 h limit) on `exaone15-by-1712-l` with the default placement, 3632 others (4 h) on `exaone15-by-1712`.
  The two pinned pools started in us-east1 / us-west1 and got 2 to 4 of 32 workers in 15 minutes (US spot capacity
  short); us-east4 and us-central1 were added to their pool YAMLs. Launched 2026-12-18 00:21 CET; BeyondArena's
  short items done by 02:25 CET, TabArena 02:41 CET, BeyondArena's last item (Base on
  home_credit_default_stability_1m) 03:00 CET. No item failed. One TabArena item (Base, QSAR-TID-11, fold 0)
  hung on a worker whose GPU fell off the bus (Xid 119 GSP timeout two minutes into the item, `nvidia-smi` ERR!);
  its job was cancelled, the pool taken down and the item relaunched with `setup` on a new worker, where it took
  about 3 minutes like its siblings. Base on the 1M-row tables: amex about 1 h, home_credit about 2 h.

`_path_setup()` is `PathSetup(workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_exaone15_16122026/bin/python")`; `_scheduler_setup` returns the
SkyPilot pool setup (pool `exaone15-1712` on TabArena, `exaone15-by-1712` on BeyondArena) and 96 GB VRAM.

TabArena `setup()` as run:

```python
def setup(scheduler: str = DEFAULT_SCHEDULER) -> None:
    """Generate the job files and emit the launch command(s) for ``scheduler``."""
    # TabArenaV0pt1BenchmarkPlan pre-wires the v0.1 defaults (TabArenaContext,
    # TabArenaV0pt1ExperimentBundle, GCPSlurmSetup, TabArenaV0pt1ResourcesSetup);
    # the explicit fields below are deliberate overrides on those defaults.
    scheduler_setup, vram_gb = _scheduler_setup(scheduler)
    plan = TabArenaV0pt1BenchmarkPlan(
        benchmark_name="exaone15_17122026",
        model_jobs=[
            ModelJob(
                models=[(m, 0) for m in ("EXAONE-Tabular-1.5", "EXAONE-Tabular-1.5-Fast")],
                name="gpu",  # CPU model: use name="cpu" and drop the resources dict below
                resources={
                    "num_gpus": 1,
                    # REQUIRED for every GPU model: the VRAM in GB of the card the scheduler lands on
                    # (from _scheduler_setup: RTX PRO 6000 -> 96 on both schedulers by default).
                    # AutoGluon budgets parallel bagging folds against this memory figure;
                    # without it folds are budgeted by node RAM and can OOM the GPU.
                    "fake_memory_for_estimates": vram_gb,
                },
            ),
        ],
        task_subset=TaskSubset(),  # the full task set (all splits); TaskSubset(subset="lite") for a first-split trial
        path_setup=_path_setup(),
        # model_verbosity=2 quiets every model's fit log (the bundle default is 4 with CatBoost at 2).
        experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
        # num_cpus=None resolves to the node's CPU affinity count at run time (24 on gpurtxpro6000flex),
        # which is what the runner's CPU consistency check expects on an exclusive node.
        resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
        scheduler_setup=scheduler_setup,
    )
    plan.setup_jobs()


```

BeyondArena `setup()` as run (`LONG_DATA = ["core2k", "medium|large"]`, `SHORT_DATA = ["core2k", "!medium", "!large"]`):

```python
def setup(scheduler: str = DEFAULT_SCHEDULER) -> None:
    """Generate the job files and emit the launch command(s) for ``scheduler``."""
    scheduler_setup, vram_gb = _scheduler_setup(scheduler)
    # REQUIRED for every GPU model: AutoGluon budgets parallel bagging folds against this memory figure.
    gpu = {"num_gpus": 1, "fake_memory_for_estimates": vram_gb}
    long_scheduler = {"infra": None, "pool_name": "exaone15-by-1712-l"} if scheduler == "skypilot-pool" else {}

    plan = TabArenaBenchmarkPlan(
        benchmark_name="beyondarena_exaone15_17122026",
        # The medium and large tables first, so their failures show early, on a pool of their own with the default
        # placement (a preemption there repeats hours); the rest on the pool pinned to the cheap regions.
        model_jobs=[
            ModelJob(
                models=[(m, 0) for m in ("EXAONE-Tabular-1.5", "EXAONE-Tabular-1.5-Fast")],
                name="gpu_16h",
                resources={**gpu, "time_limit": 16 * 3600},
                tasks=TaskSubset(subset=LONG_DATA),
                scheduler=long_scheduler,
            ),
            ModelJob(
                models=[(m, 0) for m in ("EXAONE-Tabular-1.5", "EXAONE-Tabular-1.5-Fast")],
                name="gpu",
                resources={**gpu, "time_limit": 4 * 3600},
                tasks=TaskSubset(subset=SHORT_DATA),
            ),
        ],
        task_subset=TaskSubset(subset=["core2k"]),
        context=BeyondArenaContext(),
        # model_verbosity=2 quiets every model's fit log.
        experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
        path_setup=_path_setup(),
        # CPUs and memory auto-detected on the worker.
        resources_setup=BeyondArenaResourcesSetup(),
        scheduler_setup=scheduler_setup,
    )
    plan.setup_jobs()


```

---

## 2026-12-17 — beyondarena_grouplast_17122026

- **Model(s):** every method of the BeyondArena roster (36) on the `core2k` splits of the four tasks of
  autogluon/tabarena#800 (mice_protein_trisomy_discriminant, musk, micro_mass, pancreatic_cancer_mouse_detection;
  49 splits), with the configs of each method's hosted suite: the default plus 25 random configs for RandomForest,
  ExtraTrees, CatBoost, LightGBM, XGBoost, RealMLP, TabM and iLTM, the default plus 200 for LinearModel, the 26 manual
  configs of LightGBM-Prep-FTE25, the default for every foundation model and the hosted config of each API system.
  Six benchmark names: `beyondarena_grouplast_17122026` (the CPU and GPU models of the main venv),
  `beyondarena_grouplast_seldon_17122026` (Seldon, Seldon-Mini), `beyondarena_grouplast_limix_17122026`
  (LimiX-2-1016), `beyondarena_grouplast_tabdpt11_17122026` (TabDPT v1.1), `beyondarena_grouplast_causilo15_17122026`
  (Causilo-1.5) and `beyondarena_grouplast_api_17122026` (TabPFN-3.5-Thinking and TabPFN-4-Thinking at effort max,
  TabPFN-4-Plus).
- **Git SHA:** `1d172423` (autogluon/tabarena#801 on `ca1c1f81`): the group features compute `last` only with a time
  column. AutoGluon 1.6.4b20261216, torch 2.15.0, tabpfn 10.5.0, tabdpt 1.3.2, tabicl 2.2.1, causilo 1.5.1, lightpfn
  2.0.1, firepfn 0.0.3, iltm 0.1.8, tabpfn-client 0.11.2, catboost 1.2.10, lightgbm 4.7.0, xgboost 3.4.1,
  scikit-learn 1.9.0. Venvs `~/.venvs/tabarena_bagrouplast_17122026` (main), `..._seldon_17122026` (neuralk-oss
  0.3.0, which conflicts with Kumo's library), `..._tabdpt11_17122026` (tabdpt 1.1.14: tabdpt 1.3 cannot read the
  v1.1 checkpoint config) and `..._causilo15_17122026` (torch 2.14.1, the version of Causilo-1.5's hosted run).
- **Validation protocol:** `8x1+tiny5x5<=500+task-specific+adapt-classes` (BeyondArena's official protocol); `system`
  for the API systems.
- **Purpose:** the default group features computed `last` without a time column to order a group's rows, so a test
  group's `last` was whichever row came last after BeyondArena shuffled the test rows (#800). The four tasks group
  their rows without a time column; every method ran them again with the fix.
- **Notes:** SkyPilot job pools of spot VMs, one item per bundle on the GPU pools and four (later one) on the CPU pools.
  CPU (17,493 items): `bagl-cpu-1712`, `-cpu2-`, `-cpu3-` (16 vCPU / 64 GB, 100 workers each), then `bagl-cpur-1712`
  (32 workers, one item per bundle) for the 22 CatBoost and LinearModel items left on micro_mass, where a CatBoost
  config ran 1 to 2.5 h. GPU (RTX PRO 6000, 96 GB, `fake_memory_for_estimates=96`): `bagl-gpu-1712` (US, pinned),
  `bagl-gpuw-1712` (default placement), `bagl-gpu2/3/4-1712` (other US regions, EU, Asia) after US spot capacity ran
  short, then `bagl-gpur-1712` (1 TB boot disk, 48 workers) for the 101 missing items: RealMLP on
  pancreatic_cancer_mouse_detection (6.8k features, 25 saved children) and one Kumo-Tabular item filled the 128 GB boot
  disk, and a worker that lost its CUDA device failed about 30 items (its jobs were cancelled and the VM deleted).
  Env manifests `cee1e3f86f76` (main), `d5834bf26606` (Seldon), `d9c8995759ee` (TabDPT v1.1), `4cae154f073f`
  (Causilo-1.5). LimiX-2-1016 failed in the main launch on a missing dependency (kditransform, the `limix` extra) and
  ran as its own benchmark on `bagl-limix-1712`; Causilo-1.5 crashed with an illegal memory access on
  pancreatic_cancer_mouse_detection under torch 2.15.0 and ran all 49 splits from the torch 2.14.1 venv on
  `bagl-causilo-1712`. The API systems ran from one on-demand CPU node (SLURM `cpuhighmem16`, 5 workers, the 8 h
  systems limit). Launched 2026-12-17 05:50 CET, last result 13:21 CET. Every item finished except TabDPT v1.1 on both
  micro_mass splits (log loss on 20 classes: "Only ndim=2 is supported"; its hosted run had them), which are imputed
  now. Effect on the core2k leaderboard: at most 3.8 Elo among the models and 4.0 with the systems, no move of more
  than one rank; binary at most 7.7, multiclass at most 13.9 (TabDPT v1.1, from the imputed micro_mass splits).
- **Upload:** per method, suite `beyondarena-2026-12-17-grouplast` holds the rerun alone (raw, processed, results) and
  `beyondarena-2026-12-17` the hosted suite with every split of the four tasks replaced by the rerun (processed and
  results, no raw tier; on the suite `beyond_iid_benchmark_2026` the four tasks also lose their splits outside
  core2k). The merged results tables are the hosted rows of the other tasks plus the rerun's, simulated with the
  hosted HPO-trajectory settings; per method, the simulator reproduced the hosted tables on one untouched dataset
  first. The roster in `contexts/beyondarena/methods.py` points at the merged suite (`with_grouplast_fix`); the hosted
  entries and the rerun alone are superseded. Metadata otherwise unchanged (`verified` as before).

```python
# The main run; the other five differ as noted above (benchmark name, venv, models, pool).
TASKS = TaskSubset(
    subset=["core2k"],
    dataset_names=[
        "mice_protein_trisomy_discriminant",
        "musk",
        "micro_mass",
        "pancreatic_cancer_mouse_detection",
    ],
)
GPU = {"num_gpus": 1, "fake_memory_for_estimates": 96}
CPU_MODELS = [
    ("LinearModel", 200),
    ("RandomForest", 25),
    ("ExtraTrees", 25),
    ("CatBoost", 25),
    ("LightGBM", 25),
    ("XGBoost", 25),
    ("LightGBM-Prep-FTE25", 0),
]
GPU_TUNED_MODELS = [("RealMLP", 25), ("TabM", 25), ("iLTM", 25)]
GPU_FOUNDATION_MODELS = [
    "TabPack", "TabPFN-v2.6", "TabICLv2", "TabPFN-3", "TabPFN-3.5", "TabPFN-3.5-Fast", "Causilo", "TabFM",
    "EXAONE-Tabular", "RealTabPFN-v2.5", "TabDPT-1.3", "TabSwift", "Kumo-Tabular", "Kumo-Tabular-Medium",
    "Kumo-Tabular-Small", "TabAbax", "FirePFN", "LightPFN-2",
]
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_grouplast_17122026",
    model_jobs=[
        ModelJob(
            models=CPU_MODELS,
            name="cpu",
            scheduler={"pool_name": "bagl-cpu-1712", "bundle_size": 4, "workers": 100, "cpu_cpus": "16",
                       "cpu_memory": "64"},
        ),
        ModelJob(
            models=GPU_TUNED_MODELS + [(m, 0) for m in GPU_FOUNDATION_MODELS],
            name="gpu",
            resources=GPU,
            scheduler={"pool_name": "bagl-gpur-1712", "disk_size": 1024, "workers": 48, "infra": None},
        ),
    ],
    task_subset=TASKS,
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_bagrouplast_17122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=64, use_pool=True, pool_name="bagl-gpu-1712", infra=("gcp/us-east1", "gcp/us-west1")
    ),
).setup_jobs()
```

## 2026-12-08 — beyondarena_lightpfn201_08122026

- **Model(s):** LightPFN-2 (0 configs: the default config only), all 2,000 BeyondArena `core2k` splits (binary,
  multiclass, regression)
- **Git SHA:** `3fee815d`, the head of autogluon/tabarena#781 on `f5bb2253`. lightpfn 2.0.1 (an untimed Triton
  warm-up through `lightpfn.warmup()`, infinite cells to NaN inside the library), weights `ueuegio/LightPFN@9bada837`,
  torch 2.15.0 (CUDA 13.2), AutoGluon 1.6.4b20261208.
- **Validation protocol:** `8x1+tiny5x5<=500+task-specific+adapt-classes` (BeyondArena's official protocol)
- **Purpose:** rerun of LightPFN-2 with lightpfn 2.0.1, replacing the 2.0.0 results of `beyondarena_lightpfn2_08122026`
  under the same name, as its authors asked in #779.
- **Notes:** the setup of `beyondarena_lightpfn2_08122026` with new pool names. SkyPilot job pools on spot RTX PRO 6000
  (96 GB) VMs, one item per bundle, env manifest `65b8f3c53345`, 64 workers per pool. Medium and large tables (184
  items, 16 h limit) on `lightpfn201-by-0812-l` with the default spot placement; the other 1,816 items (4 h default)
  on `lightpfn201-by-0812`, pinned to `gcp/us-east1` and `gcp/us-west1`, plus `lightpfn201-by-eu-0812` (europe-west1,
  -west4, -west2, 64 workers) added at 22:30 CET on the same queue because spot capacity in the US zones was short.
  At 22:38 CET 32 more jobs of this queue (and 32 of `lightpfn201_08122026`) were launched on the large-table pool once
  its items were all claimed. Launched 2026-12-08 22:15 CET, done 23:15 CET; 2,000 items, no failures. Before the
  launch: smoke fit, the model's tests and `audit_pickle` passed; `audit_transduction` OK for classification and one
  regression probe at 2.55e-5 (a row predicted alone; 2.0.0 had 1.00e-5; `content`, `twin`, `order` 0). Elo
  unchanged against 2.0.0 (1214 on core2k, rank 15 of 50); median train time 0.65 s per 1K rows on core2k (2.0.0:
  0.80 s), inference 0.081 s (0.097 s); the large tables unchanged.
- **Upload:** processed and uploaded as suite `beyondarena-2026-12-08`, overwriting the 2.0.0 results there, metadata
  `beyond_lightpfn_2_metadata` in `contexts/beyondarena/methods.py`, raw included, `verified=True`.

```python
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_lightpfn201_08122026",
    model_jobs=[
        ModelJob(
            models=("LightPFN-2", 0),
            name="gpu_16h",
            resources={**gpu, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "medium|large"]),
            scheduler={"infra": None, "pool_name": "lightpfn201-by-0812-l"},
        ),
        ModelJob(
            models=("LightPFN-2", 0),
            name="gpu",
            resources={**gpu, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lightpfn201_08122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=64,
        use_pool=True,
        pool_name="lightpfn201-by-0812",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
).setup_jobs()
```

## 2026-12-08 — lightpfn201_08122026

- **Model(s):** LightPFN-2 (0 configs: the default config only), all 816 TabArena-v0.1 splits
- **Git SHA:** `3fee815d` (see `beyondarena_lightpfn201_08122026` above for the versions)
- **Validation protocol:** `8x1`
- **Purpose:** rerun of LightPFN-2 with lightpfn 2.0.1, replacing the 2.0.0 results of `lightpfn2_08122026` under the
  same name, as its authors asked in #779.
- **Notes:** SkyPilot job pool `lightpfn201-0812` on spot RTX PRO 6000 (96 GB) VMs in `gcp/us-east1` and
  `gcp/us-west1`, one item per bundle, 64 workers, the 1 h default time limit, env manifest `65b8f3c53345`; pool
  `lightpfn201-eu-0812` (europe-west1, -west4, -west2, 32 workers) added at 22:30 CET on the same queue, and 32 jobs on
  the idle large-table pool of `beyondarena_lightpfn201_08122026` from 22:38 CET. Launched 2026-12-08 22:15 CET, done
  23:06 CET; 816 items, no failures. Elo unchanged against 2.0.0 (1619, rank 21 of 117); median train time 0.28 s per
  1K rows (2.0.0: 0.48 s) and inference 0.027 s (0.054 s), since the Triton kernels now compile in the untimed warm-up.
- **Upload:** processed and uploaded as suite `tabarena-2026-12-08`, overwriting the 2.0.0 results there, metadata
  `lightpfn_2_method_metadata` in `models/lightpfn_2/info.py`, raw included, `verified=True`.

```python
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lightpfn201_08122026",
    model_jobs=[ModelJob(models=("LightPFN-2", 0), name="gpu", resources=gpu)],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lightpfn201_08122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=64, use_pool=True, pool_name="lightpfn201-0812", infra=("gcp/us-east1", "gcp/us-west1")
    ),
).setup_jobs()
```

## 2026-12-08 — beyondarena_lightpfn2_08122026

- **Model(s):** LightPFN-2 (0 configs: the default config only), all 2,000 BeyondArena `core2k` splits (binary,
  multiclass, regression)
- **Git SHA:** `c121d179`, the head of autogluon/tabarena#779 after our fix commit (infinite cells to NaN, a
  25,000-row warm-up dummy fit for the Triton and fp16 paths), on `045697d1`. lightpfn 2.0.0, weights
  `ueuegio/LightPFN@9bada837`, torch 2.15.0 (CUDA 13.2), AutoGluon 1.6.4b20261208.
- **Validation protocol:** `8x1+tiny5x5<=500+task-specific+adapt-classes` (BeyondArena's official protocol)
- **Purpose:** maintainer run of the LightPFN-2 submission (#779) on BeyondArena.
- **Notes:** SkyPilot job pools on spot RTX PRO 6000 (96 GB) VMs, one item per bundle, env manifest `408ec5ed3d15`,
  64 workers per pool (the policy accepted it). Medium and large tables (184 items, 16 h limit) on
  `lightpfn2-by-0812-l` with the default spot placement (asia-south1 and asia-northeast1 in practice); the other
  1,816 items (4 h default) on `lightpfn2-by-0812`, pinned to `gcp/us-east1` and `gcp/us-west1`, plus
  `lightpfn2-by-eu-0812` (europe-west1, -west4, -west2, 64 workers) added at 13:03 CET on the same queue because the
  cheap US zones were rated low on spot capacity. A second large-table pool was created and taken down at once,
  since every large item was already claimed. Launched 2026-12-08 12:52 CET, done 13:33 CET; 2,000 items, no
  failures. The context follows the package default `max_context="auto"`: whole up to 200,000 training rows, a
  stratified 200k to 500k rows per member above that (15 datasets). Before the launch: three-lens agent review (no
  blocker; the paper says `n_estimators=8` and the 200k base context were chosen on the Lite suites),
  `audit_pickle` OK (160 B per training row for the fold models), `audit_warmup` OK, `audit_transduction` OK for
  classification and one regression probe at 1.00e-5 (a row predicted alone; `content`, `twin`, `order` 0), smoke
  fit and the model's tests passed. Rank 16 of 50 on core2k (Elo 1214), 31 of 44 on the large tables (Elo 801);
  median train time 0.80 s per 1K rows.
- **Upload:** processed and uploaded as suite `beyondarena-2026-12-08`, metadata `beyond_lightpfn_2_metadata` in
  `contexts/beyondarena/methods.py`, raw included, `verified=True` (maintainer sign-off on 2026-12-08). Replaced in
  the same suite by the lightpfn 2.0.1 rerun on 2026-12-09 (entry above).

```python
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_lightpfn2_08122026",
    model_jobs=[
        ModelJob(
            models=("LightPFN-2", 0),
            name="gpu_16h",
            resources={**gpu, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "medium|large"]),
            scheduler={"infra": None, "pool_name": "lightpfn2-by-0812-l"},
        ),
        ModelJob(
            models=("LightPFN-2", 0),
            name="gpu",
            resources={**gpu, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lightpfn2_08122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=64,
        use_pool=True,
        pool_name="lightpfn2-by-0812",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
).setup_jobs()
```

## 2026-12-08 — lightpfn2_08122026

- **Model(s):** LightPFN-2 (0 configs: the default config only), all 816 TabArena-v0.1 splits
- **Git SHA:** `c121d179` (see `beyondarena_lightpfn2_08122026` above for the versions)
- **Validation protocol:** `8x1`
- **Purpose:** maintainer run of the LightPFN-2 submission (#779), a separate entrant from LightPFN 1.5.1.
- **Notes:** SkyPilot job pool `lightpfn2-0812` on spot RTX PRO 6000 (96 GB) VMs in `gcp/us-east1` and
  `gcp/us-west1`, one item per bundle, 64 workers, the 1 h default time limit, env manifest `408ec5ed3d15`; pool
  `lightpfn2-eu-0812` (europe-west1, -west4, -west2, 32 workers) added at 13:03 CET on the same queue. Launched
  2026-12-08 12:47 CET; 815 items done by 13:21 CET. The last one (Is-this-a-good-customer, repeat 9, fold 0) lost its
  spot VM and waited 40 min for a recovery, so the launch was cancelled at 13:33 CET and the item restaged and run on
  the EU pool (launch `lightpfn2_08122026_gpu-20261208-123324-573f`, done 13:40 CET). 816 items, no failures. Rank 21
  of 117 (Elo 1619; LightPFN 1.5.1 rank 35, 1424); median train time 0.48 s and inference 0.054 s per 1K rows.
- **Upload:** processed and uploaded as suite `tabarena-2026-12-08`, metadata `lightpfn_2_method_metadata` in
  `models/lightpfn_2/info.py`, raw included, `verified=True` (maintainer sign-off on 2026-12-08). Replaced in
  the same suite by the lightpfn 2.0.1 rerun on 2026-12-09 (entry above).

```python
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lightpfn2_08122026",
    model_jobs=[ModelJob(models=("LightPFN-2", 0), name="gpu", resources=gpu)],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lightpfn2_08122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=64, use_pool=True, pool_name="lightpfn2-0812", infra=("gcp/us-east1", "gcp/us-west1")
    ),
).setup_jobs()
```

## 2026-12-07 — beyondarena_firepfn003_07122026

- **Model(s):** FirePFN (0 configs: the default config only)
- **Git SHA:** `0d8a9d4c`
- **Validation protocol:** `8x1+tiny5x5<=500+task-specific+adapt-classes` (BeyondArena's official protocol)
- **Purpose:** rerun of FirePFN with `FirePFN==0.0.3` (vendored Triton kernels, kernel autotuning moved into the
  warm-up; autogluon/tabarena#771) on every core2k classification split. It replaces the 0.0.1a0 run
  `beyondarena_firepfn_04122026`.
- **Notes:** SkyPilot job pools on spot RTX PRO 6000 (96 GB) VMs, one item per bundle, up to 32 workers per pool, the
  same split of the task set as the 0.0.1a0 run: medium and large tables with a 16 h time limit on
  `firepfn3-by-0712-l` (default spot placement), the rest with the 4 h default on `firepfn3-by-0712`, pinned to
  `gcp/us-east1` and `gcp/us-west1`. Spot capacity was scarce at the start (the first worker took about 70 min to
  come up). Launched 2026-12-07 23:26 CET, done 2026-12-08 01:10 CET; 1,446 items, no failures. The context stays at
  the package default of 100,000 rows: the authors asked for it on #771 (the checkpoint was trained on tables of at
  most 32,000 rows). A `max_context_rows=None` variant was staged and dropped before it ran. Rank 20 of 53 on core2k
  classification (Elo 1185, against 1186 for 0.0.1a0); median train time 0.72 s per 1K rows (0.84 s for 0.0.1a0).
- **Upload:** processed and uploaded as suite `beyondarena-2026-12-07`, metadata `beyond_firepfn_metadata` in
  `contexts/beyondarena/methods.py`, raw included. `verified=True` since 2026-12-08, when the authors confirmed the
  run on #771; the hosted `metadata.yaml` was re-uploaded with it.

```python
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_firepfn003_07122026",
    model_jobs=[
        ModelJob(
            models=("FirePFN", 0),
            name="gpu_16h",
            resources={**gpu, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "classification", "medium|large"]),
            scheduler={"infra": None, "pool_name": "firepfn3-by-0712-l"},
        ),
        ModelJob(
            models=("FirePFN", 0),
            name="gpu",
            resources={**gpu, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "classification", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_firepfn_04122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        use_pool=True,
        pool_name="firepfn3-by-0712",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
).setup_jobs()
```

## 2026-12-07 — firepfn003_07122026

- **Model(s):** FirePFN (0 configs: the default config only)
- **Git SHA:** `0d8a9d4c`
- **Validation protocol:** `8x1`
- **Purpose:** rerun of FirePFN with `FirePFN==0.0.3` (autogluon/tabarena#771) on every TabArena-v0.1 classification
  split. It replaces the 0.0.1a0 run `firepfn_04122026`.
- **Notes:** SkyPilot job pool `firepfn3-0712` on spot RTX PRO 6000 (96 GB) VMs in `gcp/us-east1` and
  `gcp/us-west1`, one item per bundle, up to 32 workers, the 1 h default time limit. The warm-up's dummy fit now runs
  the default configuration, which runs firepfn's kernel sweep (the RTX PRO 6000 has no shipped kernel table) before
  the timed fit: the first split of a worker took 87 s, later ones about 16 s. Launched 2026-12-07 23:26 CET, done
  2026-12-08 00:21 CET; 594 items, no failures. Rank 31 of 114 on classification (Elo 1503, against 1504 for
  0.0.1a0); median train time 0.32 s per 1K rows (0.52 s for 0.0.1a0).
- **Upload:** processed and uploaded as suite `tabarena-2026-12-07`, metadata `firepfn_method_metadata` in
  `models/firepfn/info.py`, raw included. `verified=True` since 2026-12-08, when the authors confirmed the run on
  #771; the hosted `metadata.yaml` was re-uploaded with it.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="firepfn003_07122026",
    model_jobs=[
        ModelJob(models=("FirePFN", 0), name="gpu", resources={"num_gpus": 1, "fake_memory_for_estimates": 96}),
    ],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_firepfn_04122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        use_pool=True,
        pool_name="firepfn3-0712",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
).setup_jobs()
```

---

## 2026-12-06 — tabsil15_06122026

- **Model(s):** TabSil-1.5 (0 configs: the default only, no search space; train context off for the fold models,
  on for the refit)
- **Git SHA:** `0ef88898`, the head of autogluon/tabarena#770 (`55c5ad87`) merged with main `34ca9907`, on the local
  branch `pr-770-tabsil-1-5`; tabsil 0.2.2, weights `aiden-jeon/tabsil-1-5@dc1cdfaf`.
- **Validation protocol:** `8x1`
- **Purpose:** Maintainer run of TabSil 1.5 on all TabArena-v0.1 splits (#770), registered next to the hosted TabSil.
- **Notes:** SkyPilot pool `tabsil15-0612`, 32 spot RTX PRO 6000 workers (`g4-standard-48`) pinned to us-east1 and
  us-west1 ($1.23 per GPU hour at launch), `bundle_size=1`, `fake_memory_for_estimates=96`. Env manifest
  `1317c83afbf2`, launch `tabsil15_06122026_gpu-20261206-065557-f0e6`, jobs 77339 to 77370. 816 of 816 items, none
  failed, 06:59 to 08:00 UTC (the first 15 minutes on 4 workers while the others provisioned); the longest fit was
  484 s (APSFailure). Venv `~/.venvs/tabarena_tabsil15_06122026` (new: torch 2.14.1 from PyPI, AutoGluon
  1.6.4b20261205). Before the launch: three-lens agent review (no blocker), `audit_pickle` OK (160 B per row in
  `model.pkl`), `audit_transduction` OK on the CPU, smoke fit OK, the model's own tests 21 passed / 4 GPU-only skipped.
- **Result:** (models only, the eval default) all tasks #6/115, Elo 1893 (+118/-70); binary #7/113 (1846),
  multiclass #4/113 (1999), regression #5/111 (2231); hosted TabSil #17 (1724). Split 0 of every dataset reproduces
  the authors' Lite submission (`aiden-jeon/tabsil-tabarena-lite@4260244`, scanned with the restricted unpickler):
  identical splits and labels, test errors within 1.23% (median 0.013%), Lite Elo 1921 against their 1921 (models)
  and 1914 against their 1914 (with systems and API methods).
- **Hosted:** suite `tabarena-2026-12-06`, `tabsil_1_5_method_metadata` (verified), registered in the TabArena
  collection next to TabSil (`tabsil_method_metadata`), which stays on the leaderboard.

```python
def _scheduler_setup(kind: str) -> tuple[SchedulerSetup, int]:
    if kind == "slurm":
        return GCPSlurmSetup(gpu_partition="gpurtxpro6000flex", bundle_size=1), 96  # RTX PRO 6000
    sky = SkyPilotSetup(
        bundle_size=1,
        workers=32,
        use_pool=kind == "skypilot-pool",
        pool_name=POOL_NAME if kind == "skypilot-pool" else None,  # "tabsil15-0612"
        infra=CHEAP_SPOT_REGIONS,  # ("gcp/us-east1", "gcp/us-west1")
    )
    return sky, 96


def setup(scheduler: str = DEFAULT_SCHEDULER) -> None:  # scheduler="skypilot-pool"
    scheduler_setup, vram_gb = _scheduler_setup(scheduler)
    plan = TabArenaV0pt1BenchmarkPlan(
        benchmark_name="tabsil15_06122026",
        model_jobs=[
            ModelJob(
                models=("TabSil-1.5", 0),
                name="gpu",
                resources={"num_gpus": 1, "fake_memory_for_estimates": vram_gb},
            ),
        ],
        task_subset=TaskSubset(),
        path_setup=PathSetup(workspace=WORKSPACE, python_path=PYTHON_PATH),
        experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
        resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
        scheduler_setup=scheduler_setup,
    )
    plan.setup_jobs()
```

---

## 2026-12-05 — beyondarena_lgbmprepfte25_05122026

- **Model(s):** LightGBM-Prep-FTE25 (config-system, `NUM_CONFIGS=0`: the LightGBM default plus the first 25 portfolio configs of PR #746, 8 of them with TabPrep) on BeyondArena `core2k`, 142 datasets
- **Git SHA:** `8d62ddcd` for the first launches; the worker start cap `4231d15d` from 2026-12-05 21:06 UTC; the reruns of the out-of-memory items at `08feb98a` (memory estimate, PR commit `44c5783c`)
- **Validation protocol:** BeyondArena default (`8x1`, 5x5 at or below 500 training groups)
- **Purpose:** first run of PR #746 as a config-system (PR #772) on our standard CPU node, to see where it crashes.
- **Notes:** SkyPilot pool `lgbmprep-by-0512`, spot n4-standard-16 (exactly 16 vCPU / 64 GB), us-east1 / us-west1, bundle size 2, 100 workers, model time limit 4 h. 52k items, launched 2026-12-05 13:07 UTC. TabPrep inside 8 parallel bag folds filled the 64 GB node on large tables; SkyPilot's memory monitor killed the whole job and the recovered job resumed the same item forever (one item restarted 39 times). Fixed in two steps: `sky_worker` fails an item as `fail:killed` after 3 starts (`4231d15d`, needs its own PR), and the wrapper estimates TabPrep's fit memory (`44c5783c`: 32 bytes per row and TabPrep column budget, measured peak 2.6 to 3.6 float64 copies) so AutoGluon fits fewer folds at once. Deploying new worker code needed the pool scaled to 0 first: a `pool apply` with a new env does not roll busy workers. 210 items ended `fail:killed`; their rerun (launch `-20261206-062932-9b16`, 207 items) gave 102 results and 105 clean `NotEnoughMemoryError` (one fold estimated above 58 GB): all 8 TabPrep configs on 11 tables of about 1M rows and on electric_motor_temperature_prediction, 16 items on rossmann_store_sales, c10 on ieee_fraud_detection. No time-limit failures. **Divergence (maintainer decision, 2026-12-06):** those 105 items ran on spot 32 vCPU / 256 GB nodes (pool `lgbmprep-bym-0612`, bundle size 1, launch `-20261206-120817-217b`, 12:15 to 17:01 UTC) with the fit still capped at 16 CPUs (`num_cpus=16`; AutoGluon fitted 2 folds at 8 CPUs each) and the same 4 h limit; all 105 got a result, each item started once, none hit the time limit. Every other item ran on the standard node. Result on core2k: #15/46, Elo 1230 (+26/-22), median train time 1,014 s per task; the PR reported 1232 (-23/+28). Without the 105 items (those configs missing on 13 tables) it was Elo 1227 (+27/-21). Tuned + ensembled LightGBM: Elo 1147.
- **Upload:** processed and uploaded as suite `beyondarena-2026-12-05`, method `LightGBM-Prep-FTE25` (`lgbm_prep_fte25_method_metadata` in `models/lgbm_prep_fte/info.py`, 26 configs on 2000 splits, raw included), registered in the BeyondArena roster with the divergence noted, `verified=False`.

```python
sky = SkyPilotSetup(
    bundle_size=2,
    workers=100,
    cpu_cpus="16",
    cpu_memory="64",
    use_pool=True,
    pool_name="lgbmprep-by-0512",
    infra=("gcp/us-east1", "gcp/us-west1"),
)
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_lgbmprepfte25_05122026",
    model_jobs=[ModelJob(models=("LightGBM-Prep-FTE25", 0), name="cpu", resources={"time_limit": 4 * 3600})],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lgbmprepfte_05122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=sky,
).setup_jobs()

# Divergence: the 105 items one 64 GB node cannot fit (NotEnoughMemoryError), on 256 GB nodes, fit capped at 16 CPUs.
# Setup enumerates only items without a result, so this launch covered exactly those.
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_lgbmprepfte25_05122026",
    model_jobs=[
        ModelJob(models=("LightGBM-Prep-FTE25", 0), name="cpu", resources={"time_limit": 4 * 3600, "num_cpus": 16})
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lgbmprepfte_05122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=100,
        cpu_cpus="32",
        cpu_memory="256",
        use_pool=True,
        pool_name="lgbmprep-bym-0612",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
).setup_jobs()
```

---

## 2026-12-05 — lgbmprepfte200_05122026

- **Model(s):** LightGBM-Prep-FTE200 (config-system, `NUM_CONFIGS=0`: the LightGBM default plus the 200 portfolio configs of PR #746)
- **Git SHA:** `8d62ddcd` (run worktree `4231d15d` = `8d62ddcd` plus the `sky_worker` start cap, which TabArena's workers did not use)
- **Validation protocol:** `8x1`
- **Purpose:** first run of PR #746 as a config-system (PR #772) on our standard CPU node, to see where it crashes.
- **Notes:** SkyPilot pool `lgbmprep-ta-0512`, spot n4-standard-16 (exactly 16 vCPU / 64 GB, `cpu_cpus="16"`, `cpu_memory="64"`), us-east1 / us-west1, bundle size 10. 164,020 items in 16,402 bundles, launched 2026-12-05 13:02 UTC on 100 workers. A second pool `lgbmprep-ta2-0512` (same YAML, renamed) added 100 workers on the same queue from 2026-12-06 00:20 UTC; a second pool, unlike a re-apply with more workers, restarts no running item. Done 2026-12-06 09:50 UTC with 0 failed items. One worker died on `gcloud: not found` after its bundle (012032) had fit every item, so only that bundle's done marker was missing; a re-run of `setup` enumerated 0 items. Result: #35/126, Elo 1544 (+48/-40), median train time 4,261 s per task; the PR reported 1548 (-39/+49). Tuned + ensembled LightGBM: Elo 1404.
- **Upload:** processed and uploaded as suite `tabarena-2026-12-05`, method `LightGBM-Prep-FTE200` (`lgbm_prep_fte200_method_metadata` in `models/lgbm_prep_fte/info.py`, 201 configs on 816 splits, raw included), registered in the TabArena roster, `verified=False`. One `Not close TEST` warning: superconductivity fold 5, c167, 0.014% of samples.

```python
sky = SkyPilotSetup(
    bundle_size=10,
    workers=100,
    cpu_cpus="16",
    cpu_memory="64",
    use_pool=True,
    pool_name="lgbmprep-ta-0512",
    infra=("gcp/us-east1", "gcp/us-west1"),
)
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lgbmprepfte200_05122026",
    model_jobs=[ModelJob(models=("LightGBM-Prep-FTE200", 0), name="cpu")],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lgbmprepfte_05122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=sky,
).setup_jobs()
```

---

## 2026-12-04 — beyondarena_firepfn_04122026

- **Model(s):** FirePFN (0 configs: the default config only)
- **Git SHA:** `b7304ab9` (both launches); the rerun of the 16 `audiology_diagnosis` splits ran at `86464159`
- **Validation protocol:** `8x1+tiny5x5<=500+task-specific+adapt-classes` (BeyondArena's official protocol)
- **Purpose:** FirePFN 0.0.1a0 (autogluon/tabarena#771) on every core2k classification split. FirePFN is
  classification only.
- **Notes:** SkyPilot job pools on spot RTX PRO 6000 (96 GB) VMs, one item per bundle, 32 workers per pool. The medium
  and large tables ran first with a 16 h time limit on the pool `firepfn-by-0412-l` (default spot placement), the
  rest with the 4 h default on `firepfn-by-0412`, pinned to `gcp/us-east1` and `gcp/us-west1`. 1,446 items, about 1 h
  20 min wall time. All 16 `audiology_diagnosis` splits first failed with an `IndexError` in firepfn's category
  encoder on a column without categories (fixed upstream in LUH-AI/FirePFN#5). The wrapper now drops those columns,
  chosen at fit (86464159), and the 16 splits were relaunched from that SHA on `firepfn-by-0412` (16 min); all
  succeeded. Processed as suite `beyondarena-2026-12-04`, metadata `beyond_firepfn_metadata` in
  `contexts/beyondarena/methods.py`, hosted unverified (the authors have not confirmed the run). Rank 16 of
  46 on core2k classification (Elo 1179, models-only field).

```python
from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import BeyondArenaContext
from tabflow_slurm import (
    BeyondArenaResourcesSetup,
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaBenchmarkPlan,
)

gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}
plan = TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_firepfn_04122026",
    model_jobs=[
        ModelJob(
            models=("FirePFN", 0),
            name="gpu_16h",
            resources={**gpu, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "classification", "medium|large"]),
            scheduler={"infra": None, "pool_name": "firepfn-by-0412-l"},
        ),
        ModelJob(
            models=("FirePFN", 0),
            name="gpu",
            resources={**gpu, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "classification", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_firepfn_04122026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        use_pool=True,
        pool_name="firepfn-by-0412",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
)
plan.setup_jobs()
```

## 2026-12-04 — firepfn_04122026

- **Model(s):** FirePFN (0 configs: the default config only)
- **Git SHA:** `b7304ab9`
- **Validation protocol:** `8x1`
- **Purpose:** FirePFN 0.0.1a0 (autogluon/tabarena#771) on every TabArena-v0.1 classification split. FirePFN is
  classification only, so its regression tasks are imputed on the full leaderboard.
- **Notes:** SkyPilot job pool `firepfn-0412` on spot RTX PRO 6000 (96 GB) VMs in `gcp/us-east1` and `gcp/us-west1`,
  one item per bundle, 32 workers, the 1 h default time limit. 594 items, about 1 h 15 min wall time, no failures.
  Processed as suite `tabarena-2026-12-04`, metadata `firepfn_method_metadata` in `models/firepfn/info.py`, hosted unverified. Rank 40
  of 124 on classification (Elo 1506, a field that still included systems and API methods).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="firepfn_04122026",
    model_jobs=[
        ModelJob(
            models=("FirePFN", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_firepfn_04122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        use_pool=True,
        pool_name="firepfn-0412",
        infra=("gcp/us-east1", "gcp/us-west1"),
    ),
)
plan.setup_jobs()
```

---

## 2026-12-01 — beyondarena_tabpfn4thinking_core2k_01122026

- **Model(s):** TabPFN-4-Thinking (system, config `TabPFN-4-Thinking_c2`: `{"model_version": "v4", "effort": "max"}`)
  on BeyondArena `core2k`, 142 datasets, 2000 items
- **Git SHA:** `5cfe5c38` on the local branch `add-tabpfn-4-e2e` plus the then uncommitted Prior Labs layout as
  committed in `68d44e8c` (merged in #767), run from the detached worktree `../tabarena-run-tabpfn4thinking` with
  tabpfn-client 0.11.2, venv `~/.venvs/tabarena_tabpfn4thinking_01122026`.
- **Validation protocol:** `system` (the system validates inside its own fit)
- **Purpose:** BeyondArena run of TabPFN v4 in thinking mode through Prior Labs' API, the counterpart of the TabArena
  run `tabpfn4thinking_01122026`, at effort max with the 8 h time limit for systems (sent as `thinking_timeout_s`;
  the API caps max at 16 h).
- **Notes:** One on-demand `cpuhighmem16` node (`SlurmSingleNodeSetup`), the concurrency Prior Labs allowed at each
  point. Job 1500404 (2026-12-01 12:38 to 13:45 UTC, 50 in flight): 1636 OK, cancelled before Prior Labs' production
  deploy; no item was in flight during it. Job 1505618 (14:08 to 17:56 UTC, 15 in flight) ran the other 364: 361 OK,
  3 failed after about 3 h with a server-side `FitFailedError` (home_credit_default_stability_1m r0,
  ieee_fraud_detection r0 and r1). A second server deploy at 16:52 UTC stalled the service until about 17:15 UTC;
  the 21 items in flight at any point of that window (consumer_complaints_1m, lending_club_1m and splits of
  sf_permit_time, parkinsons_biomedical_voice_measurements, early_learning_predictors and 5g_energy_consumption) were
  discarded, as Prior Labs advised, and rerun in job 1512581 (21:18 UTC to 00:35 UTC, 21 OK). The three failed
  items were rerun in job 1512379 (19:19 to 00:25 UTC, 3 OK, the longest 5.1 h). Job 1512578 was a cancelled
  rerun of all 182 results finished after the deploy, which ran no item to the end. Every result records
  `model_path="v4_default"`, effort max and the same service version. The key came from `TABPFN_TOKEN` with
  `TABPFN_CLIENT_DEDUP_DATASETS=false`.
- **Result:** (`BeyondArenaContext` with the run as an extra method, core2k) #1/48 with the other systems, Elo 1574
  (+54/-41), ahead of TabPFN-4-Plus (1514) and TabPFN-3.5-Thinking (max) (1504); #1/46 among the models, Elo 1565.
  #1 on every core2k subset in both pools. Mean 66.5 s train and 23.9 s inference per 1K rows.
- **Upload:** processed and uploaded as suite `beyondarena-2026-12-01`, method `TabPFN-4-Thinking_max`
  (`tabpfn_4_thinking_max_metadata` in `systems/tabpfn_thinking/info.py`, 2000 splits, raw included),
  `verified=True` (signed off by Prior Labs).

```python
TabArenaBenchmarkPlan(
    model_jobs=[ModelJob(models=experiment, name="api", resources={"time_limit": 28800})],
    # experiment: the `TabPFN-4-Thinking_c2` entry of
    # BeyondArenaExperimentBundle(models=[(gen_tabpfn_4_thinking, 0)], system_experiments=True,
    #     model_verbosity=2).build_experiments(time_limit=28800)
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    resources_setup=BeyondArenaResourcesSetup(time_limit=28800),
    benchmark_name="beyondarena_tabpfn4thinking_core2k_01122026",
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpfn4thinking_01122026/bin/python",
    ),
    experiment_bundle=BeyondArenaExperimentBundle(system_experiments=True, model_verbosity=2),
    scheduler_setup=SlurmSingleNodeSetup(partition="cpuhighmem16", num_workers=50, time_limit_hours=14 * 24),
    prefetch_model_weights=False,
).setup_jobs()
# Launched from the worktree root with TABPFN_TOKEN and TABPFN_CLIENT_DEDUP_DATASETS=false exported; the later
# jobs reran setup with num_workers=15 (and 3 for the three failed items), which keeps only the missing items.
```

---

## 2026-12-01 — tabpfn4thinking_01122026

- **Model(s):** TabPFN-4-Thinking (system, config `TabPFN-4-Thinking_c1`: `{"model_version": "v4", "effort": "xhigh"}`)
  on all 816 TabArena-v0.1 splits, 816 items
- **Git SHA:** `5cfe5c38` on the local branch `add-tabpfn-4-e2e` plus the then uncommitted Prior Labs layout (the
  thinking wrapper as committed in `68d44e8c`, before the TabPFN-4-Plus rename), run from the detached worktree
  `../tabarena-run-tabpfn4thinking` with tabpfn-client 0.11.2, venv `~/.venvs/tabarena_tabpfn4thinking_01122026`.
- **Validation protocol:** `system` (the system validates inside its own fit)
- **Purpose:** TabArena run of TabPFN v4 in thinking mode through Prior Labs' API on its launch day; the BeyondArena
  run with effort max is `beyondarena_tabpfn4thinking_core2k_01122026`.
- **Notes:** One on-demand `cpuhighmem16` node (`SlurmSingleNodeSetup`, `num_workers=50`, the concurrency Prior Labs
  allowed that morning), 1 h time limit sent as `thinking_timeout_s` (the API caps xhigh at 4 h). Job 1495674
  (2026-12-01 11:06 to 12:01 UTC): 816 of 816 OK, no call retried. Every result records `model_path="v4_default"`,
  effort xhigh and the same service version. Server-side fit median 30 s, the longest 1361 s; prediction median
  4.7 s. The key came from `TABPFN_TOKEN` with `TABPFN_CLIENT_DEDUP_DATASETS=false`. Live `audit_system` (effort
  micro): 17 PASS, one WARN (shuffled labels on blood-transfusion-service-center keep 80% of the skill, seed
  dependent and the same for TabPFN-4-Plus), `fit-split` PASS for `fits_at_predict=False`.
- **Result:** (`TabArenaContext` with the run as an extra method, 51 datasets, 125 methods) #1, Elo 2081
  (+167/-104); binary #1 (2014), multiclass #1 (2212), regression #2 (2500). Mean 35.6 s train and 7.7 s inference
  per 1K rows.
- **Upload:** processed and uploaded as suite `tabarena-2026-12-01`, method `TabPFN-4-Thinking_xhigh`
  (`tabpfn_4_thinking_xhigh_metadata` in `systems/tabpfn_thinking/info.py`, 816 splits, raw included),
  `verified=True` (signed off by Prior Labs).

```python
TabArenaV0pt1BenchmarkPlan(
    model_jobs=[ModelJob(models=experiment, name="api", resources={"time_limit": 3600})],
    # experiment: the `TabPFN-4-Thinking_c1_default` entry of
    # TabArenaV0pt1ExperimentBundle(models=[(gen_tabpfn_4_thinking, 0)], system_experiments=True,
    #     model_verbosity=2).build_experiments(time_limit=3600)
    task_subset=TaskSubset(),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    benchmark_name="tabpfn4thinking_01122026",
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpfn4thinking_01122026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(system_experiments=True, model_verbosity=2),
    scheduler_setup=SlurmSingleNodeSetup(partition="cpuhighmem16", num_workers=50, time_limit_hours=14 * 24),
    prefetch_model_weights=False,
).setup_jobs()
# Launched from the worktree root with TABPFN_TOKEN and TABPFN_CLIENT_DEDUP_DATASETS=false exported.
```

---

## 2026-11-30 — beyondarena_iltm_full_30112026

- **Model(s):** iLTM (the default config plus 25 random configs) on the 2,000 BeyondArena `core2k` splits, up to the
  1M-row tables, 52,000 items
- **Git SHA:** first launch `50e06f56` on `pr-687-iltm` (the head of autogluon/tabarena#687 then: iltm 0.1.8, halved
  members on small tables, parallel folds, the patience cap 30 / 20 / 10 epochs and `rf_size` 8192, the last two agreed
  with the authors in the PR). Relaunch of the failed and missing items at `8df1359a` (the same plus the CatBoost tree
  embeddings on the CPU). AutoGluon nightly from PyPI, torch 2.14.1.
- **Validation protocol:** BeyondArena `8x1+tiny5x5<=500+task-specific+adapt-classes`
- **Purpose:** BeyondArena run of iLTM with its full random search, for PR #687.
- **Notes:** SkyPilot pool `iltm-full-3011` (at most 32 spot RTX PRO 6000 workers pinned to us-east1 / us-west1, disk
  256 GB, YAML patched by hand), no `fake_memory_for_estimates` (ILTMModel estimates its VRAM and RAM itself), three
  launches per attempt: large (one item per bundle), medium (two) and tiny / small (ten).
  - First launch 2026-11-30 ~21:20 UTC, stopped by the maintainer 2026-12-01 ~08:15 UTC: 19 of the 25 random configs
    failed on nearly every split with GPU out-of-memory errors. Every config with CatBoost tree members
    (`checkpoint="cbrconcat"` or `checkpoint_mix="default"`) trains CatBoost on the GPU with `gpu_ram_part=0.9`
    (`iltm.utils.pick_gpu_ram_part` returns 0.9 whatever the free memory), so one fold reserved ~86 GB and the
    parallel folds ran out. 6,206 items succeeded before the stop.
  - Fix `8df1359a`: the wrapper trains the CatBoost tree embeddings on the CPU during the fit (a developer fix in
    `models/iltm/model.py`). Tested before the relaunch on a CatBoost-heavy config, 500 to 1M rows, no OOM.
  - Relaunch 2026-12-01 13:19 UTC (setup re-enumerated 45,794 items: 741 large, 3,281 medium, 41,772 small), finished
    2026-12-05 before 11:52 UTC with 0 failed items. Many spot preemptions (up to ~40 worker jobs recovering at once);
    the pool stayed at 32 workers. Estimated cost ~$2.7-2.8k for the relaunch plus ~$420 for the stopped launch.
  - Eval (`BeyondArenaContext(only_valid_tasks=True)`, 46 methods, iLTM not imputed): on `core2k` tuned + ensemble
    #14, Elo 1190 (+24/-20); tuned #20 (1165); default #32 (1066). #2 of 40 on `large` (1266), #4 on `temporal`, #6
    on `grouped`.
- **Upload:** processed and uploaded as suite `beyondarena-2026-11-30` (`beyond_iltm_metadata` in
  `contexts/beyondarena/methods.py`, 26 configs x 2,000 splits, raw included), `verified=True` (maintainer).

```python
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_iltm_full_30112026",
    model_jobs=[
        ModelJob(
            models=("iLTM", 25),
            name="gpu_large",
            resources={"num_gpus": 1},
            tasks=TaskSubset(subset=["core2k", "large"]),
            scheduler={"bundle_size": 1},
        ),
        ModelJob(
            models=("iLTM", 25),
            name="gpu_medium",
            resources={"num_gpus": 1},
            tasks=TaskSubset(subset=["core2k", "medium"]),
            scheduler={"bundle_size": 2},
        ),
        ModelJob(
            models=("iLTM", 25),
            name="gpu_small",
            resources={"num_gpus": 1},
            tasks=TaskSubset(subset=["core2k", "tiny|small"]),
            scheduler={"bundle_size": 10},
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_iltm_22112026/bin/python",
    ),
    # BeyondArena's 4 h per config; CPUs and memory auto-detected on the worker.
    resources_setup=BeyondArenaResourcesSetup(),
    # 16 workers per launch at the first launch, 32 at the relaunch.
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="iltm-full-3011"),
).setup_jobs()
```

---

## 2026-11-30 — beyondarena_tabpfn4api_system_30112026

- **Model(s):** TabPFN-4 (E2E) (system, config `TabPFN-4-E2E_c1`: `create_default_for_version(ModelVersion.V4)`) on
  all 2,000 BeyondArena `core2k` splits, 2,000 items
- **Git SHA:** `9620038a` on the local branch `add-tabpfn-v4-api` (base main `694e52d6`), clean, run from the detached
  worktree `../tabarena-run-tabpfn4api` with tabpfn-client 0.11.1, venv `~/.venvs/tabarena_tabpfn4api_29112026`. The
  system code equals `systems/tabpfn_4_api` as merged, up to comments and error messages.
- **Validation protocol:** `system` (the system validates inside its own fit)
- **Purpose:** Pre-launch run of TabPFN v4 end to end through Prior Labs' API (v4 launched 2026-12-01). The pipeline
  gets the raw table with `group_col` and returns predictions; an API model arm of the same endpoint was run as well
  (`beyondarena_tabpfn4api_model_30112026`) and parked unhosted.
- **Notes:** One on-demand `cpuhighmem16` node (`SlurmSingleNodeSetup`, `num_workers=3`, three requests in flight next
  to 17 of the other arms, 20 allowed in total), the job file interleaved so the tables over 20M cells are spread over
  the first half of the run. The key came from `TABPFN_TOKEN` in the launching shell (read from the TabPFN-3.5-Thinking
  run venv's `tabpfn_client` login cache, never written to a file), plus `TABPFN_CLIENT_DEDUP_DATASETS=false`.
  - Job 1453265 (2026-11-30 21:29 to 21:41 UTC, at `c4e97365`) was cancelled after 21 items, none of them grouped, to
    rerun the rest with row blocks that keep whole groups in one prediction call (the server computes the group
    aggregates per call). Job 1453984 (21:42 to 2026-12-01 00:07 UTC, at `9620038a`) ran the other 1,979: 2,000 of
    2,000 OK, no call retried. 264 items had a group column; none of them needed more than one prediction call.
  - The server reported tabpfn 10.3.0 with checkpoint `tabpfn-v4-20261116` on all 2,000 splits, and again on
    2026-12-01 after the launch, before the upload. Server-side prediction median 0.93 s, the longest 781 s.
- **Result:** (`BeyondArenaContext(extra_methods=..., only_valid_tasks=True)`, 142 datasets, 2,000 splits)
  - `core2k`, models only: #1 of 46, Elo 1516 (+43/-40). With the hosted systems: #1 of 47, Elo 1518, ahead of
    TabPFN-3.5-Thinking (max).
  - Models only, #1 on 14 of 15 slices (small #2): binary 1468, multiclass 1580, regression 1583, tiny 1529, small
    1646, medium 1634, large 1573 (of 40), iid 1606, temporal 1404, grouped 1402, low-dim 1529, high-dim 1549, text
    1686, high-cardinality 1544.
  - Mean 7.5 s train (prediction call included, `fits_at_predict=True`) and 8.1 s inference per 1K rows, wall-clock at
    the client.
- **Upload:** processed and uploaded as suite `beyondarena-2026-11-30`, method `TabPFN-4-E2E`
  (`tabpfn_4_api_beyondarena_metadata` in `systems/tabpfn_4_api/info.py`, 2,000 splits, raw included),
  `verified=True`.
- **Renamed 2026-12-01:** the system is TabPFN-4-Plus now (`systems/tabpfn_plus`). The hosted raw results were
  downloaded, `framework` and the warm-up label renamed from `TabPFN-4-E2E` to `TabPFN-4-Plus` (nothing else changed),
  processed again and uploaded as method `TabPFN-4-Plus` under the same suite (`tabpfn_4_plus_beyondarena_metadata`);
  the results table matches the old one apart from the name.

```python
TabArenaBenchmarkPlan(
    model_jobs=[ModelJob(models=(gen_tabpfn_4_api, 0), name="api")],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    resources_setup=BeyondArenaResourcesSetup(),
    benchmark_name="beyondarena_tabpfn4api_system_30112026",
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpfn4api_29112026/bin/python",
    ),
    experiment_bundle=BeyondArenaExperimentBundle(system_experiments=True, model_verbosity=2),
    scheduler_setup=SlurmSingleNodeSetup(partition="cpuhighmem16", num_workers=3, time_limit_hours=14 * 24),
    prefetch_model_weights=False,
).setup_jobs()
# The job file was reordered with tmp_scripts/interleave_jobs.py (`..._api_interleaved.json`) before the sbatch,
# launched from the worktree root with TABPFN_TOKEN and TABPFN_CLIENT_DEDUP_DATASETS=false exported.
```

---

## 2026-11-30 — tabpfn4api_system_30112026

- **Model(s):** TabPFN-4 (E2E) (system, config `TabPFN-4-E2E_c1`: `create_default_for_version(ModelVersion.V4)`) on
  all 816 TabArena-v0.1 splits, 816 items
- **Git SHA:** `c4e97365` on the local branch `add-tabpfn-v4-api` (base main `694e52d6`), clean, run from the detached
  worktree `../tabarena-run-tabpfn4api` with tabpfn-client 0.11.1, venv `~/.venvs/tabarena_tabpfn4api_29112026`.
  TabArena has no grouped tasks, so the later group-aware row blocks (`9620038a`) do not change this run.
- **Validation protocol:** `system` (the system validates inside its own fit)
- **Purpose:** Pre-launch TabArena run of TabPFN v4 end to end through Prior Labs' API, next to
  `beyondarena_tabpfn4api_system_30112026` (same notes on the key and the API arm).
- **Notes:** One on-demand `cpuhighmem16` node (`SlurmSingleNodeSetup`, `num_workers=1`), 1 h time limit. Job
  1453266 (2026-11-30 21:29 to 2026-12-01 00:00 UTC): 816 of 816 OK, no call retried. The server reported tabpfn
  10.3.0 with checkpoint `tabpfn-v4-20261116` on all 816 splits. Server-side prediction median 1.1 s, the longest 8 s.
- **Result:** (`TabArenaContext` with the run as an extra method, 51 datasets, 124 methods) #3, Elo 2007 (+152/-83);
  binary #3 (1955), multiclass #4 (2074), regression #5 (2398). Mean 1.7 s train (prediction call included) and 1.9 s
  inference per 1K rows.
- **Upload:** processed and uploaded as suite `tabarena-2026-11-30`, method `TabPFN-4-E2E`
  (`tabpfn_4_api_method_metadata` in `systems/tabpfn_4_api/info.py`, 816 splits, raw included), `verified=True`.
- **Renamed 2026-12-01:** hosted again as method `TabPFN-4-Plus` under the same suite (`tabpfn_4_plus_method_metadata`
  in `systems/tabpfn_plus/info.py`), the same way as the BeyondArena run above.

```python
TabArenaV0pt1BenchmarkPlan(
    model_jobs=[ModelJob(models=(gen_tabpfn_4_api, 0), name="api", resources={"time_limit": 3600})],
    task_subset=TaskSubset(),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    benchmark_name="tabpfn4api_system_30112026",
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpfn4api_29112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(system_experiments=True, model_verbosity=2),
    scheduler_setup=SlurmSingleNodeSetup(partition="cpuhighmem16", num_workers=1, time_limit_hours=14 * 24),
    prefetch_model_weights=False,
).setup_jobs()
# Launched from the worktree root with TABPFN_TOKEN and TABPFN_CLIENT_DEDUP_DATASETS=false exported.
```

---

## 2026-11-26 — beyondarena_causilo15cat_25112026 (classification rerun)

- **Model(s):** Causilo-1.5 (default config only) on the 1,446 classification items of BeyondArena `core2k`
- **Git SHA:** `33a48e9f` on `causilo-1.5` (autogluon/tabarena#754), clean. causilo 1.5.1 from PyPI, torch 2.14.1,
  AutoGluon 1.6.4b20261125, env `e88df49bb1de`.
- **Validation protocol:** `8x1+tiny5x5<=500+task-specific+adapt-classes`
- **Purpose:** Classification with the 1.5 preset of 4 members (causilo 1.5.1), replacing the 8-member classification
  results of the 2026-11-25 run; its 554 regression results are kept, since 1.5.0 and 1.5.1 predict bit-identically at
  8 members.
- **Notes:** The 1,446 classification results of the 2026-11-25 run were deleted from the bucket and the workspace
  before this launch. SkyPilot pool `causilo15c-by-2611` (32 spot RTX PRO 6000 workers, `min_workers: 0`,
  `max_workers: 32`, `upscale_delay_seconds: 30`, `downscale_delay_seconds: 120` as generated), one item per bundle,
  `fake_memory_for_estimates=96`. Two launches on the pool: the medium and large tables with a 16 h limit
  (`beyondarena_causilo15cat_25112026_gpu_16h-20261126-102407-ebcd`, 126 items, launched first), then the rest with
  4 h (`beyondarena_causilo15cat_25112026_gpu-20261126-102635-3a82`, 1,320 items, launched after the first nine results
  of the long group, amazon_employee_access among them, matched the other foundation models' errors). Run venv
  `~/.venvs/tabarena_causilo15_25112026`.
  - 1,446 of 1,446 items, 0 failed. The short group ran from about 10:40 to 11:25 UTC, the long group to 16:54 UTC.
    The four long-group jobs still running at about 12:45 were preempted and restarted their items from scratch. The
    slowest item was home_credit_default_stability_1m (12,852 s fit, 1,698 s predict), then
    pva_revenue_prediction_kddcup98 (10,457 s) and ieee_fraud_detection (about 7,900 s per split). `audit_warmup
    --results` over all 2,000: warm-up `ok` on every one, no package imported and no CUDA initialized inside a timed
    fit or predict.
- **Result:** Eval (`BeyondArenaContext(only_valid_tasks=True)`, `compare(exclude_systems=True)`, 2,000 splits, 0%
  imputed for Causilo-1.5), compared with the 45 models of the roster, no system in the field:
  - `core2k`: rank 1 of 45, Elo 1446 (+49/-49), ahead of Kumo-Tabular (1427), Kumo-Tabular-Medium (1374) and
    TabPFN-3.5 (1370); Causilo (1.0) is 7th (1320). With 8 members for classification it was rank 1 of 44 at 1438.
  - Rank 1 on every slice but the large tables: without the large tables 1536, binary 1407, multiclass 1486,
    regression 1512 (the same results as before), and tiny, small, medium, iid, temporal, grouped, low-dim, high-dim,
    text and high-cardinality. Large tables: 5 of 39 (1170, behind the tuned and ensembled RealMLP among others).
  - With the systems in the field (46 methods) it is second on every slice but the large tables, behind
    TabPFN-3.5-Thinking max, a closed-source API system (`core2k` 1513 against 1449).
  - Median per 1K rows on `core2k`: 4.15 s train and 0.59 s inference (5.15 s and 0.87 s with 8 members; Kumo-Tabular
    7.99 / 0.77, TabPFN-3.5 5.72 / 1.31). Figures for 16 slices under
    `tmp_scripts/eval_output/beyondarena_causilo15cat_25112026/`.
- **Hosted:** processed and uploaded to r2 on 2026-11-26 as suite `beyondarena-2026-11-26`
  (`beyond_causilo15_metadata` in `contexts/beyondarena/methods.py`, `verified=True`), all 2,000 results with the
  regression ones of the 2026-11-25 run.

```python
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_causilo15cat_25112026",
    model_jobs=[
        ModelJob(
            models=[("Causilo-1.5", 0)],
            name="gpu_16h",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "classification", "medium|large"]),
        ),
        ModelJob(
            models=[("Causilo-1.5", 0)],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "classification", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_causilo15_25112026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="causilo15c-by-2611"),
).setup_jobs()
```

---

## 2026-11-26 — causilo15_25112026 (classification rerun)

- **Model(s):** Causilo-1.5 (default config only) on the 594 classification splits of TabArena-v0.1
- **Git SHA:** `33a48e9f` on `causilo-1.5` (autogluon/tabarena#754), clean. causilo 1.5.1 from PyPI, torch 2.14.1,
  AutoGluon 1.6.4b20261125, env `e88df49bb1de`.
- **Validation protocol:** `8x1`
- **Purpose:** Classification with the 1.5 preset of 4 members, which causilo 1.5.1 and the authors' follow-up on #754
  make the default for classification (the 2026-11-25 run used 8). Regression keeps 8 members, so the 222 regression
  results of the 2026-11-25 run are kept: 1.5.0 and 1.5.1 give bit-identical predictions at 8 members on the CPU and on
  an RTX PRO 6000.
- **Notes:** The 594 classification results of the 2026-11-25 run were deleted from the bucket and the workspace before
  this launch. SkyPilot pool `causilo15c-2611` (16 spot RTX PRO 6000 workers, `min_workers: 0`, `max_workers: 16`,
  `upscale_delay_seconds: 30`, `downscale_delay_seconds: 120` as generated), one item per bundle,
  `fake_memory_for_estimates=96`, the 1 h default time limit, launch `causilo15_25112026_gpu-20261126-102019-c99a`.
  The wrapper still shares the network through the registry workaround (`causilo/_estimators.py`): with
  `SharedWeights` declared on 1.5.1 every saved fit pickled about 1.2 GB of the network's child modules, which
  autogluon/autogluon#6100 fixes.
  - 594 of 594 items, 0 failed, about 10:24 to 11:05 UTC; one job recovered from a spot preemption. `audit_warmup
    --results` over all 816: warm-up `ok` on every one, no package imported and no CUDA initialized inside a timed fit
    or predict.
- **Result:** Eval over all 816 splits (594 new classification, 222 regression from the 2026-11-25 run), nothing
  imputed for Causilo-1.5:
  - Full: rank 1 of 123, Elo 2044 (+166/-104), ahead of LimiX-2 (2016) and TabPFN-3.5-Thinking xhigh (2009); Causilo
    (1.0) is at 1783. With 8 members for classification it was 2053 of 121.
  - Binary: rank 1 of 121 (1967; 1977 with 8 members). Multiclass: rank 2 of 121 (2119, tied with TabPFN-3.5-Thinking
    xhigh at 2119; 2140 and rank 1 with 8 members). Regression: rank 1 of 119 (2577, the same results as before).
  - Median per 1K rows: 0.88 s train and 0.27 s inference (1.16 s and 0.43 s with 8 members).
- **Hosted:** processed and uploaded to r2 on 2026-11-26 as suite `tabarena-2026-11-26` (`causilo15_method_metadata`
  in `models/causilo/info.py`, `verified=True`), all 816 results with the regression ones of the 2026-11-25 run.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="causilo15_25112026",
    model_jobs=[
        ModelJob(
            models=("Causilo-1.5", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="classification"),  # the classification rerun; regression results are kept
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_causilo15_25112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=16, use_pool=True, pool_name="causilo15c-2611"),
).setup_jobs()
```

---

## 2026-11-25 — beyondarena_causilo15cat_25112026

- **Model(s):** Causilo-1.5 (default config only, no search space), the 2,000 splits of the BeyondArena `core2k`
  protocol at every table size
- **Git SHA:** `820ff642` on `causilo-1.5` (autogluon/tabarena#754), clean; causilo 1.5.0, PyPI torch 2.14.1 (CUDA 13.0
  build) with triton 3.8.0, AutoGluon 1.6.4b20261125 from PyPI. The wrapper defaults to `max_context=200_000`: on
  tables above 200k training rows each of the 8 members samples its own 200k-row context (the authors' BeyondArena
  setting); smaller tables use the full context.
- **Validation protocol:** BeyondArena `8x1+tiny5x5<=500+task-specific+adapt-classes`
- **Purpose:** First BeyondArena run of Causilo-1.5, next to the TabArena run below.
- **Notes:** SkyPilot pool `causilo15-bycat-2511` (32 spot RTX PRO 6000 workers, env `94e2c8afe603`), one item per
  bundle, `fake_memory_for_estimates=96`, the pool YAML edited for the admin policy as in the TabArena run. Two launches
  on the pool, the long group first: `..._gpu_16h-20261125-214946-d1c1` (medium and large tables, 184 items, 16 h
  limit) and `..._gpu-20261125-215129-baf8` (tiny and small tables, 1,816 items, BeyondArena's 4 h default), the
  time-limit split of the TFM, Kumo-Tabular and Seldon campaigns. The short group was launched after the long group's
  first nine results, amazon_employee_access among them, were checked. Run venv `~/.venvs/tabarena_causilo15_25112026`.
  - Two earlier launches were cancelled and their results must not be used: `beyondarena_causilo15_25112026` (code
    `456ec378`) and `beyondarena_causilo15fix_25112026` (`b28ec798`). Causilo-1.5 predicted a constant on
    amazon_employee_access (AUC error 0.5 on every split). The wrapper gives integer category labels string labels (the
    1.5 runtime interpolates numeric categories) and decided per call from the dtype; BeyondArena's preprocessing keeps a
    dataset's integer IDs and hands fit an `int64` index but predict an `object` index of Python ints for the same
    column, so fit saw string labels and predict raw ints, and every category was unseen. A full BeyondArena item on
    the CPU reproduced it (validation AUC 0.526) and confirmed the fix (`820ff642`, the labelled columns are decided at
    fit: AUC 0.874 with one member). TabArena's category dtypes are `int64` at fit and predict, so the TabArena run is
    unaffected. The stale outputs of both launches are still in the bucket and the workspace.
  - 2,000 of 2,000 items, 0 failed, 0 recoveries. The short group ran from about 22:45 to 00:00 UTC; the long group
    ended at 09:33 UTC on 2026-11-26. The slowest items were the 1M-row tables: maps_router_eta_1m took 36,071 s to fit,
    35,003 s of it on the out-of-fold predictions (Causilo 1.0 took 5.6 h on it, TabPFN-3.5 7.4 h). `audit_warmup
    --results`: warm-up `ok` on all 2,000, no package imported and no CUDA initialized inside the timed sections.
- **Result:** Eval (`BeyondArenaContext(only_valid_tasks=True)`, 44 methods, 0% imputed for Causilo-1.5):
  - `core2k`: rank 1 of 44, Elo 1438 (+54/-46), ahead of Kumo-Tabular (1425), Kumo-Tabular-Medium (1372) and
    TabPFN-3.5 (1369); Causilo (1.0) is 7th (1318). The authors reported 1446 for one fit per split without bagging.
  - Without the large tables: rank 1 (1525). Binary 1 (1386), multiclass 1 (1502), regression 1 (1510); tiny, small,
    iid, temporal, grouped, low-dim, high-dim and text 1; medium and high-cardinality 2 (behind Kumo-Tabular); large
    6 of 38 (1169, behind the tuned and ensembled RealMLP, GBM and TabM and Kumo-Tabular).
  - Median per 1K rows on `core2k`: 5.15 s train and 0.87 s inference (Kumo-Tabular 7.99 / 0.77, TabPFN-3.5
    5.72 / 1.31). Figures for 16 slices under `tmp_scripts/eval_output/beyondarena_causilo15cat_25112026/`.

```python
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_causilo15cat_25112026",
    model_jobs=[
        ModelJob(
            models=[("Causilo-1.5", 0)],
            name="gpu_16h",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "medium|large"]),
        ),
        ModelJob(
            models=[("Causilo-1.5", 0)],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_causilo15_25112026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="causilo15-bycat-2511"),
).setup_jobs()
# The generated pool YAML then edited to pool: {min_workers: 0, max_workers: 32, upscale_delay_seconds: 30,
# downscale_delay_seconds: 120} for the admin policy.
```

---

## 2026-11-25 — causilo15_25112026

- **Model(s):** Causilo-1.5 (default config only, no search space) on all 816 TabArena-v0.1 splits
- **Git SHA:** `e1f10c26` on `causilo-1.5`, the head of autogluon/tabarena#754 at the launch, clean. causilo 1.5.0 from
  PyPI (checkpoint `nums-ai/causilo-1.5@4ca2275b`, public), PyPI torch 2.14.1 (CUDA 13.0 build) with triton 3.8.0,
  AutoGluon 1.6.4b20261125 from PyPI. The later commits of #754 (`456ec378` the 200k-row `max_context` default,
  `b28ec798` and `820ff642` the category labels) do not change a TabArena fit: the largest TabArena training split has
  100k rows, and TabArena's category dtypes are the same `int64` codes at fit and predict.
- **Validation protocol:** `8x1`
- **Purpose:** First maintainer run of Causilo-1.5 (Nums AI), added next to Causilo in #754.
- **Notes:** SkyPilot pool `causilo15-2511` (16 spot RTX PRO 6000 workers, `g4-standard-48`, env `7e7d53a60428`), one
  item per bundle, `fake_memory_for_estimates=96`, the 1 h default time limit. The generated pool YAML (`workers: 16`)
  was edited to `min_workers: 0`, `max_workers: 16`, `upscale_delay_seconds: 30`, `downscale_delay_seconds: 120` for
  the admin policy; one job was launched first and its first result checked (warm-up `ok`, registry 1 miss in the
  warm-up and 9 hits in the timed fits), then the other 15 under the same launch
  (`causilo15_25112026_gpu-20261125-201826-0f7d`). Run venv `~/.venvs/tabarena_causilo15_25112026`.
  - Before the launch: the add-model review (three reviewer lenses on the wrapper and causilo 1.5.0; findings fixed in
    #754), and on one RTX PRO 6000 the registry fit, shared-weights and warm-up-coverage tests, the model's tests and
    1.0.2 against 1.5.0 with `model_version="1.0"` (bit-identical on 9 fits). On the CPU: the smoke fit (52 s),
    `audit_pickle`, `audit_transduction` and `audit_warmup`, all OK. The wrapper shares the 1.5 network per process
    through a developer fix (`causilo/_estimators.py`), since causilo 1.5.0 has no loader `SharedWeights` can take over.
  - 816 of 816 items, 0 failed, 0 recoveries, from about 20:22 to 21:19 UTC. The warm-up audit over the results found
    816 of 816 warm-ups ok and no import or CUDA initialization inside a timed fit or predict.
  - Reproduction: every one of the 51 datasets within 2% of the authors' mean errors at
    `nums-ai/causilo-1.5@4ca2275b/benchmarks/tabarena/dataset-results.csv` (8 members), median relative difference
    0.05%. The authors fixed `random_state=42` for every fold; this run takes the bag's per-fold seeds.
- **Result:**
  - Full: Causilo-1.5 rank 1 of 121, Elo 2053 (+169/-102), ahead of LimiX-2 (2015) and Kumo-Tabular (1992); Causilo
    (1.0) is at 1786. Nothing imputed. The authors reported 2037 on their leaderboard.
  - Binary: rank 1 of 119 (1977). Multiclass: rank 1 of 119 (2140). Regression: rank 1 of 117 (2569).
  - Median per 1K rows: 1.16 s train and 0.43 s inference (authors: 1.27 s and 0.45 s).

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="causilo15_25112026",
    model_jobs=[
        ModelJob(
            models=("Causilo-1.5", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),  # the full task set, all splits
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_causilo15_25112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=16, use_pool=True, pool_name="causilo15-2511"),
).setup_jobs()
# The generated pool YAML then edited to pool: {min_workers: 0, max_workers: 16, upscale_delay_seconds: 30,
# downscale_delay_seconds: 120} for the admin policy.
```

---

## 2026-11-25 — tabsil_25112026

- **Model(s):** TabSil (default config only, no search space) on all 816 TabArena-v0.1 splits, 816 items
- **Git SHA:** `37b393b2` on `pr-753-add-tabsil`, the head of autogluon/tabarena#753 after the maintainers took it
  over: the authors' `1360e0e8` plus `f87f9f75` (the fixes below) and a merge of `main` at `cf2c145f`, clean.
  tabsil 0.1.0 from PyPI, weights `aiden-jeon/tabsil@bc7c0d9b` (the commit of the `v1` tag), AutoGluon
  1.6.4b20261122 and torch 2.14.1 from PyPI.
- **Validation protocol:** `8x1`
- **Purpose:** Stage-2 run of the TabSil submission (#753).
- **Notes:** SkyPilot pool `tabsil-2511` (spot RTX PRO 6000 workers, env `5b1ac78d3d71`), one item per bundle,
  `fake_memory_for_estimates=96`, the 1 h default time limit. The generated pool YAML (`workers: 32`) was edited to
  `min_workers: 0`, `max_workers: 32`, `upscale_delay_seconds: 30`, `downscale_delay_seconds: 120` for the admin
  policy; one job was launched first and checked (warm-up ok, results in the bucket), then the other 31 under the
  same launch (`tabsil_25112026_gpu-20261125-195500-7720`). Run venv `~/.venvs/tabarena_iltm_22112026` with
  `tabsil==0.1.0` added.
  - Before the launch: three reviewer lenses on the PR and the tabsil 0.1.0 wheel (identical to the repository's
    `v0.1.0` tag), plus `audit_transduction` (clean on all three problem types, largest difference 4e-7),
    `audit_warmup` and `audit_pickle` on the CPU. No blocker. Fixed in `f87f9f75`: `HF_REVISION` pinned the `v1`
    tag object (`41bf9bd3`) instead of its commit; the members' encoded training rows (`X_trains_`, eight float64
    NumPy copies in `model.pkl`, 8x the frame on float64 tables and about 157x on categorical ones) are stored in
    float32 with bit-identical predictions (a developer fix; 640 to 352 B per row on the audit table); the
    shared-weights loader runs on the fit's CPU budget. Notes without action: the authors chose the stage-1
    training length partly on TabArena-Lite (150k vs 225k steps, 1429 vs 1423 Elo, disclosed in the PR; the
    shipped checkpoint is the end of the schedule, not the Lite argmax); category codes follow the string order of
    AutoGluon's integer categories for columns kept as codes (more than 20 levels); the weights were trained in
    the authors' earlier `minipfn` code, so "synthetic data only" rests on their statement.
  - Smoke fit on the CPU passed for all three problem types (1 min 42 s).
  - 816 of 816 items, 0 failed, 0 recoveries, from 20:02 to about 20:35 UTC. The warm-up audit found 816 of 816
    warm-ups ok (2.7 s on average) and no import or CUDA initialization inside a timed fit or predict. The slowest
    item, customer_satisfaction_in_airline, took about 397 s to train and 74 s to predict.
  - Against the authors' TabArena-Lite results (51 `results.pkl`, HF dataset `aiden-jeon/tabsil-tabarena-lite` at
    `1c4beda3`, scanned with the restricted unpickler): split indices and labels hash-identical to this run on all
    51 splits; test errors on split 0 within 0.47% on every dataset (median 0.0016%, 23 better and 28 worse, GPU
    noise); our median fit and inference were 1.18x and 1.22x theirs (RTX PRO 6000 against H100). On Lite this run
    scores 1754 (+89/-73), rank 19 of 121; the authors reported 1755 (+88/-73).
- **Result:**
  - Full (models and systems): rank 20 of 121, Elo 1732 (+75/-57), between AutoGluon 1.6 (extreme, 4h) (1738) and
    Lattice-tiny (1680). Nothing imputed.
  - Binary: rank 21 of 119 (1708). Multiclass: rank 18 of 119 (1763). Regression: rank 18 of 117 (2002).
  - Median per 1K rows: 1.89 s train and 0.637 s inference.
- **Upload:** processed and uploaded as suite `tabarena-2026-11-25` (`tabsil_method_metadata` in
  `models/tabsil/info.py`, 816 splits, raw included), `verified=True` on the maintainer's sign-off, registered in
  the TabArena collection.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabsil_25112026",
    model_jobs=[
        ModelJob(
            models=("TabSil", 0),
            name="gpu",
            resources={
                "num_gpus": 1,
                "fake_memory_for_estimates": 96,
            },
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_iltm_22112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        use_pool=True,
        pool_name="tabsil-2511",
    ),
).setup_jobs()
```

---

## 2026-11-24 — beyondarena_tababax_23112026

- **Model(s):** TabAbax (default config only, no search space) on every split of BeyondArena `core2k` (142 datasets,
  2000 items): 1869 results reused from `beyondarena_tababax_10112026`, 131 fit in this run
- **Git SHA:** `3da1d928` (PR #744 head, `tababax-research:tababax-corrected`, archive clean) for 130 items;
  `f428fe10` for the one item rerun after the wrapper fix, pushed to the PR as `c7080a86` (same tree). The reused
  results ran at main `aed22c87` with tababax `125d2685`. AutoGluon `1.6.4b20261110` and torch 2.15.0 (CUDA 13.2)
  in both runs.
- **Validation protocol:** BeyondArena `[8x1+tiny5x5<=500+task-specific+adapt-classes]`
- **Purpose:** Stage-2 maintainer run of PR #744 (tababax `125d2685` to `1de24dd9`, a per-machine memory and disk
  budget that row-samples each member's context and chunks the test set when the column embedding exceeds the
  machine). The 2026-11-10 run `beyondarena_tababax_10112026` (never evaluated or logged) failed on the three
  datasets with more than 10 classes (device mismatch, 50 items) and on the 1M-row and wide tables (memory or
  disk, or unfinished, 18 items).
- **Notes:**
  - Reuse. A dataset is reused whole or rerun whole. Rerun: what the old run left missing, the datasets with more
    than 10 classes, and every dataset whose column embedding ((train + test rows) x (columns + 4) x 512 bytes)
    is above 4.5 GB. The cut was first set at the offload threshold (20 GB and up, 21 datasets, 74 items, plus 9
    canary splits of reused datasets). The canaries then showed the new pin fits and predicts about 2x slower from
    about 12 GB on (labour_inspection_compliance 1.86x train, kickstarter 1.97x), so 12 more reused datasets
    above 4.5 GB (48 items) were removed from the run and relaunched (`setup_timing`). Before the reuse, a CPU A/B
    on three sklearn datasets gave old-vs-new differences equal to the new code's own run-to-run noise (at most
    5e-7 on probabilities).
  - Old vs new on the 63 items both runs fit (`tmp_scripts/eval_output/beyondarena_tababax_23112026/old_vs_new.csv`):
    metric error within 2e-3 relative on all but prostate_cancer_detection (1.2e-2 on a 108-row test fold).
    Train time unchanged up to about 10 GB (0.97x to 0.99x), then rossmann 1.16x, california_house_prices 1.22x,
    porto_seguro 1.38x, allstate, wids_diabetes, labour, sf_permit_time and kickstarter 1.8x to 2.0x; inference
    also 1.6x to 1.7x on early_learning_predictors and santander_customer_satisfaction.
  - Wrapper fix. sberbank_housing_market_forecasting r3f0 crashed (`TypeError` in the library's `OrdinalEncoder`):
    the PR's `_predict_proba` / `_predict` overrides skipped `self.preprocess`, so the model-specific feature
    generator never ran on the rows being predicted. With the maintainer's go-ahead the overrides were deleted
    (`f428fe10`), the item rerun on its own pool, and the commit pushed to the PR as `c7080a86`. On every other item
    the override and the default path give the same inputs to the library (TabArena's generator keeps category
    values), so no other item was rerun.
  - SkyPilot: the API server's admin policy now rejects fixed-size pools, and `SkyPilotSetup` still wrote
    `pool: workers: N`; the generated pool YAMLs were patched by hand to `min_workers: 0`, `max_workers: 32`
    (`4` for the fix pool), `downscale_delay_seconds: 120`, which `SkyPilotSetup` writes itself since this PR. Pools `tababax-beyond-2311` (env `bcca8d52ee2b`,
    launches `..._gpu_16h-20261123-234223-8b3d`, `..._gpu-20261123-234347-db8a`,
    `..._gpu_16h_timing-20261124-185211-915e`, `..._gpu_16h_timing_rossmann-20261124-185251-606e`) and
    `tababax-fix-2411` (env `49fef2e1bf45`, `..._gpu_fix_sberbank_housing_market_forecast-20261124-194345-3cac`),
    spot RTX PRO 6000 (`g4-standard-48`, 128 GB disk), one item per bundle, `fake_memory_for_estimates=96`,
    16 h per item on medium and large datasets, 4 h on the rest. Launched 2026-11-24 18:11 UTC; the last item
    (maps_router_eta_1m, preempted twice and restarted from scratch each time) finished 2026-11-25 11:19 UTC after
    10.6 h of training. 0 failed items apart from the sberbank crash.
  - The planner's decision line logs at INFO and does not show at `model_verbosity=2`; the 1M-row tables' column
    buffers came out at 80 to 90 GB (CPU offload), the size the budget caps them at, instead of 130 to 640 GB.
  - `audit_warmup --results`: warm-up ok on all 2000, no packages imported inside the timed fit or predict.
  - Eval (`core2k`, 44 methods, 0% imputed): #12, Elo 1236 (+28/-26), median 7.8 s train and 1.1 s inference
    per 1K rows; TabICLv2 (default) #18 with 1167. Binary #13, multiclass #12, regression #10, large #26 of 38.
  - Processed and uploaded as suite `beyondarena-2026-11-24` (`beyond_tababax_metadata` in
    `contexts/beyondarena/methods.py`), `verified=True` on the maintainer's sign-off.
  - Venv `~/.venvs/tabarena_tababax_pr744_23112026` (build script in the worktree's `tmp_scripts/logs/`), worktree
    `tabarena-run-tababax-pr744`.

```python
from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import BeyondArenaContext
from tabflow_slurm import BeyondArenaResourcesSetup, ModelJob, PathSetup, SkyPilotSetup, TabArenaBenchmarkPlan

gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}


def job(name, tasks, time_limit):
    return ModelJob(
        models=("TabAbax", 0), name=name, resources={**gpu, "time_limit": time_limit}, tasks=TaskSubset(subset=tasks)
    )


TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_tababax_23112026",
    model_jobs=[
        job("gpu_16h", ["core2k", "medium|large"], 16 * 3600),
        job("gpu", ["core2k", "!medium", "!large"], 4 * 3600),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tababax_pr744_23112026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="tababax-beyond-2311"),
).setup_jobs()
# The timing and fix launches used the same plan with ModelJob(tasks=TaskSubset(dataset_names=[...],
# split_indices=[...])) restricted to their items, all at 16 h; the fix launch on pool "tababax-fix-2411" (workers=4).
```

---

## 2026-11-24 — lattice_24112026

- **Model(s):** Lattice and Lattice-tiny (default config only, no search space) on all 816 TabArena-v0.1 splits each,
  1,632 items
- **Git SHA:** `90b915af` on `lattice-rerun-24112026`, the head of autogluon/tabarena#745 (the authors' `5943e3a8`:
  Lattice `4ab2558`, torch 2.14.1, triton 3.8.0, `use_amp=True`, Lattice-tiny at 4 members instead of 8) plus the
  maintainer's commit that drops `place_caches` from `prepare_for_inference`, pushed to the PR branch, clean.
  Checkpoints unchanged (`hachure-ai/Lattice@38d704ff`, `hachure-ai/Lattice-tiny@c0ea3161`). AutoGluon
  1.6.4b20261124 from PyPI.
- **Validation protocol:** `8x1`
- **Purpose:** Rerun of Lattice after the authors' update in #745 (categorical preprocessing, cache reuse, the fast
  path on torch 2.9+), to replace lattice_19112026.
- **Notes:** SkyPilot pool `lattice-2411` (spot RTX PRO 6000 workers, env `247c541adf06`), one item per bundle,
  `fake_memory_for_estimates=96`, the 1 h default time limit. The generated pool YAML (`workers: 32`) was edited to
  `min_workers: 0`, `max_workers: 32`, `upscale_delay_seconds: 30`, `downscale_delay_seconds: 120` for the admin
  policy; one job was launched first and checked, then the other 31 under the same launch
  (`lattice_24112026_gpu-20261124-230933-cbd6`). Run venv `~/.venvs/tabarena_lattice_24112026` (PyPI torch
  2.14.1+cu130, which carries `sm_120` kernels, so no direct-URL wheel this time).
  - Before the launch: three reviewer lenses on the PR diff and the Lattice delta `e106f9f..4ab2558`. One protocol
    finding: the PR's `prepare_for_inference` called `place_caches(model)`, which moved the refit's KV cache (the
    encoded training context, about 400 KiB per training row in float32 for Lattice) to the GPU in the untimed
    `pre_predict`, while the library's own `predict_proba` / `predict` places it inside the predict timer. The run
    drops that call so the staging stays timed like every other in-context model; predictions are unchanged. The
    hook contract in `exec_models/base.py` now notes the alternative (place such caches untimed for every
    in-context model, after a rerun of their hosted results). Notes without action: the wrapper's explicit
    `categorical_indices` still switch off Lattice's low-cardinality rule on tables with a `category` column (as in
    #737); the library's new download counter (`hf_hub_download(..., "config.json", revision="main")`) is not reached
    because the wrapper always passes `model_path`; fold-model pickles keep redundant training-support copies.
  - Smoke fit on the CPU passed for both sizes (25 s).
  - 1,632 of 1,632 items, 0 failed, 0 recoveries, from 23:12 to about 23:40 UTC. The warm-up audit found 816 of 816
    warm-ups ok per model and no import or CUDA initialization inside a timed fit or predict. The slowest item,
    APSFailure, took about 96 s (Lattice) and 37 s (Lattice-tiny).
- **Result:**
  - Full: Lattice rank 12 of 122, Elo 1806 (+79/-58), between Kumo-Tabular-Small (1807) and TabFM (1805); Lattice-tiny
    rank 22, Elo 1680 (+60/-41). Nothing imputed. The hosted #737 rows sit at 1802 and 1692; the authors reported
    1803.1 and 1681.6 for their local run.
  - Binary: ranks 16 (1769) and 26 (1642) of 120. Multiclass: ranks 14 (1818) and 19 (1770) of 120. Regression: ranks
    9 (2162) and 22 (1936) of 118.
  - Median per 1K rows: Lattice 0.934 s train and 0.0703 s inference, Lattice-tiny 0.470 s and 0.0304 s (authors:
    0.880 / 0.0472 and 0.441 / 0.0242, with the KV staging untimed). Lattice-tiny is on the Pareto front of Elo
    against inference time.
- **Upload:** processed and uploaded as suite `tabarena-2026-11-24` (`lattice_method_metadata` and
  `lattice_tiny_method_metadata` in `models/lattice/info.py`, 816 splits each, raw included), `verified=True`. They
  replace the 19.11 run in the TabArena collection; that run stays reachable as `lattice_1911_method_metadata` and
  `lattice_tiny_1911_method_metadata` in `methods_superseded`.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lattice_24112026",
    model_jobs=[
        ModelJob(
            models=[("Lattice", 0), ("Lattice-tiny", 0)],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),  # the full task set, all splits
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lattice_24112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="lattice-2411"),
).setup_jobs()
# The generated pool YAML then edited to pool: {min_workers: 0, max_workers: 32, upscale_delay_seconds: 30,
# downscale_delay_seconds: 120} for the admin policy.
```

---

## 2026-11-19 — beyondarena_tabpfn35thinking_core2k_19112026

- **Model(s):** TabPFN-3.5-Thinking (system, config `TabPFN-3.5-Thinking_c2`: thinking mode, effort `max`) on all
  2,000 BeyondArena `core2k` splits, 2,000 items
- **Git SHA:** `95d324f1` on `tabpfn-3-5-thinking-system` (autogluon/tabarena#732 head `eebb0b0c` plus the `max`
  config, base main `9f985c0f`), clean, run from the detached worktree `../tabarena-run-tabpfn35thinking-beyond`
  with tabpfn-client 0.8.0. The reruns ran at `e1700d83` (the pin bump to tabpfn-client 0.10.1). AutoGluon
  1.6.4b20261116 from PyPI, venv `~/.venvs/tabarena_tabpfn35thinking_beyond_19112026` (a copy of the TabArena run's).
- **Validation protocol:** `system` (the system validates inside its own fit)
- **Purpose:** BeyondArena run of TabPFN-3.5-Thinking at effort `max` with the 8 h time limit BeyondArena gives
  systems (#739). The leaderboards name the two entries "TabPFN-3.5-Thinking (xhigh)" (TabArena) and
  "TabPFN-3.5-Thinking (max)" (BeyondArena).
- **Notes:** One on-demand `cpuhighmem16` node (`SlurmSingleNodeSetup`, `num_workers=5`, five requests in flight,
  `--time` 336 h), the job file sorted largest tables first. The wrapper sends the 28,800 s limit as
  `thinking_timeout_s` (the server's cap for `max` is 57,600 s). The key came from `TABPFN_TOKEN` in the launching
  shell (read from the TabArena run venv's `tabpfn_client` login cache, never written to a file), plus
  `TABPFN_CLIENT_DEDUP_DATASETS=false`. The server reported tabpfn 10.2.0 on all 2,000 splits. Smoke 3 of 3
  (grouped, temporal and text splits; `group_col` / `time_col` reach the API).
  - Job 1397736 (2026-11-19 17:26 to 2026-11-20 11:57 UTC, 18 h 31 min): 1,994 OK, 6 FAILED. Client side, two:
    tabpfn-client 0.8.0 checked thinking fits against the non-thinking v3.5 upload limit of 500M cells and refused
    maps_router_eta_1m r0f0 (988M) and home_credit_default_stability_1m r0f0 (711M). Server side, four:
    ieee_fraud_detection r1f0 ("The worker failed to process this request", fit `01a1f4da-1f8b-79a1-a4f4-2aedb51cdab9`,
    after 2.1 h), lending_club_1m r0f0 (the same, fit `01a1f5a4-0c41-7350-9c58-ce2cfa929501`, 1.9 h),
    climate_model_weather_forecasting_1m r0f0 ("abandoned by the worker queue", fit
    `01a1f55e-99e6-7283-91bf-701dc702a905`, 3.1 h) and consumer_complaints_1m r0f0 (about 209M text tokens over the
    server's 50M limit, fit `01a1f674-e666-78f1-b5b5-0b34cf32cb0b`).
  - Job 1400872 (2026-11-20 14:05 to 20:54 UTC, client 0.10.1, a job file of the 5 fixable items): 4 OK. climate
    failed again, this time in the prediction after a successful fit (`PredictFailedError`, prediction
    `01a1f994-1410-78a3-a54e-94a96b6ad684`, `DEADLINE_EXCEEDED`, after 4.1 h). Job 1402397 (2026-11-22 11:19 to
    13:49 UTC) reran it alone: OK, server fit 5,155 s and predict 3,756 s.
  - After Prior Labs raised the text limit, job 1409429 (2026-11-24 18:10 to 2026-11-25 01:22 UTC) ran
    consumer_complaints_1m r0f0: OK, text transform 1,863 s, fit 21,436 s, predict 2,204 s. 2,000 of 2,000 items.
  - Server-side fit time median 12.2 s, 77.7 h in total; 15 fits over 1 h, 3 over 4 h, the longest 21,436 s
    (consumer_complaints_1m). No fit reached the 28,800 s limit.
- **Result:** (`BeyondArenaContext(extra_methods=..., only_valid_tasks=True)`, 142 datasets, 2,000 splits, 43
  methods, nothing imputed)
  - `core2k`: #1 of 43, Elo 1516 (+46/-29), ahead of Kumo-Tabular (1428); the open-weights TabPFN-3.5 is #4 (1369).
  - #1 on all 15 slices: binary 1471, multiclass 1599, regression 1563, tiny 1539, small 1655, medium 1678, large
    1424 (of 37), iid 1609, temporal 1316, grouped 1466, low-dim 1551, high-dim 1490, text 1596, high-cardinality
    1457. On small and iid the lead over the runner-up is inside the 95% interval.
  - Median 22.2 s train and 8.89 s inference per 1K rows, wall-clock at the client. Figures for the 15 slices under
    `tmp_scripts/eval_output/beyondarena_tabpfn35thinking_core2k_19112026/subsets/`.
- **Upload:** processed and uploaded as suite `beyondarena-2026-11-19`, method `TabPFN-3.5-Thinking_max`
  (`tabpfn_3_5_thinking_max_metadata` in `systems/tabpfn_3_5_thinking/info.py`, 2,000 splits, raw included),
  `verified=True`.

```python
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_tabpfn35thinking_core2k_19112026",
    model_jobs=[
        # The `TabPFN-3.5-Thinking_c2` (effort="max") experiment of
        # BeyondArenaExperimentBundle(models=[(gen_tabpfn_3_5_thinking, 0)], system_experiments=True,
        # model_verbosity=2).build_experiments(time_limit=8 * 3600)
        ModelJob(models=experiment_c2, name="api", resources={"time_limit": 8 * 3600}),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2, system_experiments=True),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpfn35thinking_beyond_19112026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(time_limit=8 * 3600),
    scheduler_setup=SlurmSingleNodeSetup(partition="cpuhighmem16", num_workers=5, time_limit_hours=14 * 24),
    prefetch_model_weights=False,  # nothing local to prefetch for an API
).setup_jobs()
# Launched from the worktree root with TABPFN_TOKEN and TABPFN_CLIENT_DEDUP_DATASETS=false exported; the job file
# was re-sorted largest tables first (`..._api_sorted.json`) before the sbatch.
```

---

## 2026-11-19 — lattice_19112026

- **Model(s):** Lattice and Lattice-tiny (default config only, no search space) on all 816 TabArena-v0.1 splits each,
  1,632 items
- **Git SHA:** `dc5a176c` on `add-lattice`, the head of autogluon/tabarena#737 as submitted (Lattice `e106f9f`,
  checkpoints `hachure-ai/Lattice@38d704ff` and `hachure-ai/Lattice-tiny@c0ea3161`), clean. AutoGluon 1.6.4b20261119
  from PyPI.
- **Validation protocol:** `8x1`
- **Purpose:** First maintainer run of Lattice, Nanjing University's in-context tabular foundation model, in its two
  released sizes, submitted in #737.
- **Notes:** SkyPilot pool `lattice-1911` (spot RTX PRO 6000 workers, env `1ab8f3cb956c`), one item per bundle,
  `fake_memory_for_estimates=96`, the 1 h default time limit. The generated pool YAML (`workers: 32`) was edited to
  `min_workers: 0`, `max_workers: 32`, `upscale_delay_seconds: 30`, `downscale_delay_seconds: 120` for the admin
  policy; one job was launched first and checked, then the other 31 under the same launch
  (`lattice_19112026_gpu-20261119-170615-c12a`).
  - Run venv `~/.venvs/tabarena_lattice_19112026`. `lattice[fast]` pins `torch==2.7.1` and `triton==3.3.1`, the only
    stack Lattice's Triton fast path accepts. PyPI's torch 2.7.1 is the CUDA 12.6 build, compiled for `sm_50` to
    `sm_90` without PTX, so it cannot run on the RTX PRO 6000 (`sm_120`); the venv holds the CUDA 12.8 build of torch
    2.7.1, installed by direct URL from `download.pytorch.org/whl/cu128` so the frozen requirements resolve on the
    workers without an extra index.
  - Before the launch: three reviewer lenses on the wrapper and Lattice `e106f9f`, no blocker. On the CPU,
    `audit_transduction` passed for both sizes with `kv_cache=False` (the fold models) and `kv_cache=True` (the
    refit) on binary, multiclass and regression; a 12-class probe of the hierarchical path differed by at most 8.3e-7;
    `audit_pickle`, `audit_warmup` and the smoke fit passed. The review found that the wrapper's `categorical_indices`
    (passed only when a table has a `category` column) switch off Lattice's rule that treats numeric columns with at
    most 3 values as categorical; the run kept the submitted wrapper, and a change to it needs a rerun. The training
    data is claimed synthetic; no contamination audit was run (#723 is open).
  - 1,632 of 1,632 items, 0 failed, 0 recoveries, from 17:12 to 18:03 UTC. The warm-up audit over the results found
    816 of 816 warm-ups ok per model and no import or CUDA initialization inside a timed fit or predict. The slowest
    item, APSFailure, took about 2 min (Lattice) and 1.4 min (Lattice-tiny).
- **Result:**
  - Full: Lattice rank 13 of 120, Elo 1799 (+86/-57), between TabFM (1803) and Causilo (1788); Lattice-tiny rank 20,
    Elo 1692 (+61/-43). Nothing imputed. The authors reported about 1796 and 1691 for their preliminary full run.
  - Binary: ranks 16 (1757) and 23 (1649) of 118. Multiclass: ranks 12 (1829) and 15 (1798) of 118. Regression: ranks
    9 (2154) and 20 (1955) of 116.
  - Median per 1K rows: Lattice 1.36 s train and 0.114 s inference, Lattice-tiny 0.97 s and 0.074 s.
- **Upload:** processed and uploaded as suite `tabarena-2026-11-19` (`lattice_method_metadata` and
  `lattice_tiny_method_metadata` in `models/lattice/info.py`, 816 splits each, raw included), `verified=True`.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lattice_19112026",
    model_jobs=[
        ModelJob(
            models=[("Lattice", 0), ("Lattice-tiny", 0)],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),  # the full task set, all splits
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lattice_19112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="lattice-1911"),
).setup_jobs()
# The generated pool YAML then edited to pool: {min_workers: 0, max_workers: 32, upscale_delay_seconds: 30,
# downscale_delay_seconds: 120} for the admin policy.
```

---

## 2026-11-17 — tabpfn35thinking_17112026

- **Model(s):** TabPFN-3.5-Thinking (system, one config `TabPFN-3.5-Thinking_c1_default`: thinking mode, effort
  `xhigh`) on all 816 TabArena-v0.1 splits, 816 items
- **Git SHA:** `eebb0b0c` on `tabpfn-3-5-thinking-system`, the head of autogluon/tabarena#732 (base main `9f985c0f`),
  clean, run from the detached worktree `../tabarena-run-tabpfn35thinking`. tabpfn-client 0.8.0, AutoGluon
  1.6.4b20261116 from PyPI, venv `~/.venvs/tabarena_tabpfn35thinking_17112026`.
- **Validation protocol:** `system` (the system validates inside its own fit)
- **Purpose:** First maintainer run of TabPFN-3.5-Thinking, Prior Labs' hosted tabular prediction system, submitted
  in #732 as a `closed-source-api` system.
- **Notes:** One on-demand `cpuhighmem16` node (`SlurmSingleNodeSetup`, `num_workers=5`, five requests in flight), the
  1 h default time limit, which the wrapper sends as `thinking_timeout_s=3600` (the server's cap for `xhigh` is
  14400 s; the submitter's run with client 0.7.1 sent none). The key came from `TABPFN_TOKEN` in the launching
  shell (read from the run venv's `tabpfn_client` login cache, never written to a file), plus
  `TABPFN_CLIENT_DEDUP_DATASETS=false` so every split uploads its tables fresh. The server reported tabpfn 9.2.0 and
  checkpoint `tabpfn-v3.5-20260909.safetensors` (`api_server_info` in each `results.pkl`) on all 816 splits.
  - Before the launch: `audit --offline` (`tmp_scripts/eval_output/tabpfn35thinking_17112026/audit_offline.json`),
    then the live audit (`audit_live.json`): 2 FAIL, 1 WARN. Both FAILs were the jitter probe casting `uint8` test
    columns to float against a `uint8` training schema, which the server refuses; the probe now casts the training
    table too (#733), and the re-run with that tool (`audit_live_733.json`) gave 18 PASS, 1 WARN (egress to two hosts,
    `api.priorlabs.ai` and the provider's GCS upload bucket). The earlier maternal_health_risk jitter WARN (+31% error
    with 1% feature noise) is the model's: the local open-weights TabPFN-3.5 degrades +45% on the same probe, and the
    re-run passes it (+23.7% against +16.1% for the reference). Smoke 3 of 3. No per-split results from the
    submitter, so no reproduction check.
  - Job 1390803 (2026-11-17 08:55 UTC) was cancelled after 5 minutes: 2 items OK, 30 failed with HTTP 429 on the
    account's 5M-token daily limit. After Prior Labs lifted the limit, the same `sbatch` ran as job 1391060
    (14:26 to 21:08 UTC, 6 h 41 min): 815 OK (2 of them the cached results of 1390803) and 1 FAILED, SDSS17 r1f1 with
    `FitFailedError: ... request failed after 2 retries and was abandoned by the worker queue` (server side, fit
    `01a1eb27-0349-7213-870e-1a4804eee090`). A job file holding only that item ran as job 1391772 (11 min, OK).
  - Server-side fit time median 18 s, max 1258 s; the slowest split (GiveMeSomeCredit) took 1270 s at the client,
    so no fit reached the 3600-s thinking limit. The account counted about 99M tokens for the live audit re-run and
    the full run together.
- **Result:**
  - Full: #2 of 118, Elo 2008 (+145/-98), nothing imputed, between LimiX-2-1016 (2011) and Kumo-Tabular (1989).
  - Binary: #2 of 116, Elo 1938. Multiclass: #1 of 116, Elo 2123 (+282/-118). Regression: #2 of 114, Elo 2452.
  - Median 19.1 s train and 2.72 s inference per 1K rows, wall-clock at the client (upload, network and the
    provider's queue included), on the Pareto front of Elo against inference time.
  - +141 Elo over the open-weights TabPFN-3.5 default (1867).
- **Upload:** processed and uploaded as suite `tabarena-2026-11-17`, method `TabPFN-3.5-Thinking_xhigh`
  (`tabpfn_3_5_thinking_xhigh_metadata` in `systems/tabpfn_3_5_thinking/info.py`, 816 splits, raw included),
  `verified=True`, registered in `contexts/tabarena/methods.py` as "TabPFN-3.5-Thinking (xhigh)".

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabpfn35thinking_17112026",
    model_jobs=[
        ModelJob(models=(_info().config_generator, 0), name="api", resources={"time_limit": 3600}),  # _info() = the system's SystemInfo
    ],
    task_subset=TaskSubset(),  # the full task set (all splits)
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpfn35thinking_17112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2, system_experiments=True),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SlurmSingleNodeSetup(partition="cpuhighmem16", num_workers=5),
    prefetch_model_weights=False,  # nothing local to prefetch for an API
).setup_jobs()
# Launched from the worktree root with TABPFN_TOKEN and TABPFN_CLIENT_DEDUP_DATASETS=false exported.
```

---

---

## 2026-11-16 — inpriora_16112026

- **Model(s):** Inpriora (default config only, no search space) on all 816 TabArena-v0.1 splits, 816 items
- **Git SHA:** `f06ed3f1` on `add-inpriora`, the head of autogluon/tabarena#730: the author's commit `972ef2a5` from
  #729 (Inpriora `dde547d0`, checkpoint `ai-for-data/inpriora@f8638e83`), merged with main `bfa8c50c`, plus the
  maintainer's wrapper fixes (the network left in place on save, preprocessing moved with the model to the CPU, the
  context budget counted over the kept columns, a test of the cache paths), clean. AutoGluon 1.6.4b20261115 from PyPI.
- **Validation protocol:** `8x1`
- **Purpose:** First maintainer run of Inpriora, Ant Group's in-context tabular foundation model trained on synthetic
  data, submitted in #729 (closed for #730, which keeps the author's commit).
- **Notes:** SkyPilot pool `inpriora-1611` (spot RTX PRO 6000 workers, env `295bd71551e3`), one item per bundle,
  `fake_memory_for_estimates=96`, the 1 h default time limit. Run venv `~/.venvs/tabarena_inpriora_16112026` (PyPI
  torch 2.13.0, triton 3.7.1). The admin policy now rejects fixed-size pools, so the generated pool YAML (`workers:
  32`) was edited by hand to `min_workers: 0`, `max_workers: 32`, `downscale_delay_seconds: 120` before the apply;
  one job was launched first and checked, then the other 31 under the same launch
  (`inpriora_16112026_gpu-20261116-091949-2f72`).
  - Before the launch: three reviewer lenses on the wrapper and Inpriora `dde547d0`, no blocker. On the CPU,
    `audit_transduction` passed with `cache=False` (the fold models) and `cache=True` (the refit) for binary,
    multiclass and regression, 12-class probes (the many-class path) differed by at most 8e-7, cached, uncached and
    `repr` predictions agreed, and `audit_pickle` and the smoke fit passed. The training data is claimed synthetic;
    no contamination audit was run.
  - 816 of 816 items, 0 failed, from 09:24 to 10:01 UTC. The warm-up audit found no import or CUDA initialization
    inside a timed fit or predict. The slowest fit, GiveMeSomeCredit, took about 150 s.
- **Result:**
  - Full: #9 of 117, Elo 1839 (+94/-65), nothing imputed, between TabFM+ (1841) and Seldon-Mini (1818).
  - Binary: #10 of 115, Elo 1808. Multiclass: #13 of 115, Elo 1807 (+375/-182). Regression: #6 of 113, Elo 2221.
  - Median 1.07 s train and 0.063 s inference per 1K rows, on the Pareto front of Elo against inference time.
  - The authors' run in #729 reported Elo 1824 (full), 1795 (binary), 1787 (multiclass) and 2209 (regression).
- **Upload:** processed and uploaded as suite `tabarena-2026-11-16` (`inpriora_method_metadata` in
  `models/inpriora/info.py`, 816 splits, raw included), `verified=True` on the maintainer's sign-off.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="inpriora_16112026",
    model_jobs=[
        ModelJob(
            models=("Inpriora", 0),
            name="gpu",
            # REQUIRED for every GPU model: AutoGluon budgets parallel bagging folds against this memory figure.
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),  # the full task set, all splits
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_inpriora_16112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),  # auto-detect on the node
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="inpriora-1611"),
).setup_jobs()
# The generated pool YAML then edited to pool: {min_workers: 0, max_workers: 32, upscale_delay_seconds: 30,
# downscale_delay_seconds: 120} for the admin policy.
```

---

## 2026-11-12 — beyondarena_limix21016_12112026

- **Model(s):** LimiX-2-1016 (registry `LimiX-2` at launch; default config only) on the 1,962 BeyondArena `core2k`
  splits up to 100k training rows, the scope of the LimiX-2 run, 1,962 items
- **Git SHA:** `f1b37ba9` on `limix2-1016-a917fa0-fixes`, the head of autogluon/tabarena#720 (`890255f5`, LimiX
  `a917fa0` and checkpoint `stable-ai/LimiX-2-1016@bbbf26c5`, by the authors) plus the maintainer's wrapper fixes,
  clean. The 8-item tail ran at `6bb73bf2` (a smoke-config comment on top; model code identical). AutoGluon
  1.6.4b20261111 from PyPI.
- **Validation protocol:** BeyondArena `8x1+tiny5x5<=500+task-specific+adapt-classes`
- **Purpose:** BeyondArena run of LimiX-2-1016, the checkpoint retrained without the tables of #648, with LimiX
  `a917fa0`'s inductive predictions; it replaces LimiX-2 (`beyondarena_tfms_22092026`) in the roster.
- **Notes:** SkyPilot pool `limix2-ba-1211` (64 spot RTX PRO 6000 workers, env `9fb06dfcceae`), one item per bundle,
  `fake_memory_for_estimates=96`, the time-limit split of the TFM runs: launch `..._gpu_16h-20261112-094226-b10c`
  (146 items, the medium tables, 16 h) and `..._gpu-20261112-094331-2bb8` (1,816 items, tiny and small, the 4 h
  default). Run venv `~/.venvs/tabarena_limix21016_11112026` (LimiX installed with `--no-deps`, torch 2.13.0), shared
  with the TabArena run below.
  - With the 4 h group done, the last 8 items of the 16 h group were moved to a small pool at about 15:47 UTC: their
    8 jobs cancelled, `limix2-ba-1211` taken down, the setup rerun (it enumerated exactly those 8) and launched as
    `..._gpu_16h-20261112-154706-8fb4` on `limix2-ba-tail-1211` (8 workers, env `ec92f2c93c20`). The SkyPilot API
    server was unreachable from 16:15 to 16:49 UTC; the claim queue kept progressing. The last item,
    `pva_revenue_prediction_kddcup98` fold 0, finished at 23:24 UTC. 1,962 of 1,962 items, 0 failed.
  - Eval (`BeyondArenaContext(only_valid_tasks=True)`, the 120 covered tasks, 43 methods, 0% imputed): on `core2k`
    #2, Elo 1480 (+64/-50), behind Kumo-Tabular (1511); LimiX-2 #6 (1422). Binary #2, multiclass #4, regression #2;
    #1 on `small` (1627) and `temporal` (1282). Median per 1K rows 105.8 s train and 17.3 s inference (LimiX-2: 66.1 s
    and 16.2 s). LimiX `a917fa0`'s default regression ensemble has 32 members instead of 8, so regression fits and
    predicts about 6x slower than LimiX-2; classification drops the SVD views and takes about 0.6x its time. Figures
    for 15 slices under `tmp_scripts/eval_output/beyondarena_limix21016_12112026/`.
- **Upload:** processed and uploaded as suite `beyondarena-2026-11-12` (`beyond_limix2_1016_metadata` in
  `contexts/beyondarena/methods.py`, 1,962 splits, raw included), `verified=True` after the maintainer's sign-off
  (the hosted `metadata.yaml` re-uploaded alone; the results tables are unchanged). LimiX-2
  (`beyond_limix2_metadata`, suite `beyondarena-2026-09-22`) moved to `beyond_methods_superseded` with its leakage
  warning.

```python
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_limix21016_12112026",
    model_jobs=[
        ModelJob(
            models=("LimiX-2", 0),
            name="gpu_16h",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "medium"]),
        ),
        ModelJob(
            models=("LimiX-2", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_limix21016_11112026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=64, use_pool=True, pool_name="limix2-ba-1211"),
).setup_jobs()
# The tail: the same plan with SkyPilotSetup(bundle_size=1, workers=8, use_pool=True, pool_name="limix2-ba-tail-1211").
```

---

## 2026-11-12 — limix21016_12112026

- **Model(s):** LimiX-2-1016 (registry `LimiX-2` at launch; default config only) on all 816 TabArena-v0.1 splits,
  816 items
- **Git SHA:** `f1b37ba9` on `limix2-1016-a917fa0-fixes`, the head of autogluon/tabarena#720 (`890255f5`, LimiX
  `a917fa0` and checkpoint `stable-ai/LimiX-2-1016@bbbf26c5`, by the authors) plus the maintainer's wrapper fixes
  (one prediction per query row, a seeded ECOC codebook, mixed precision off on the CPU, an inductive test), clean.
  AutoGluon 1.6.4b20261111 from PyPI.
- **Validation protocol:** `8x1`
- **Purpose:** Round 3 of #720: LimiX-2-1016, the checkpoint retrained without the tables that #648 found in LimiX-2's
  training data, with LimiX `a917fa0`, whose predictions no longer depend on the other query rows (rounds 1 and 2
  held the PR on transductive preprocessing). It replaces LimiX-2 (`limix2_17092026`) on the leaderboard.
- **Notes:** SkyPilot pool `limix2-ta-1211` (32 spot RTX PRO 6000 workers, env `9fb06dfcceae`), one item per bundle,
  `fake_memory_for_estimates=96`. The time limits of the LimiX-2 run, a recorded protocol deviation from the 1 h
  default: 2 h, and 8 h on its nine large or wide tables (launch `..._gpu_8h-20261112-093906-62c3`, 81 items; the
  other 735 in `..._gpu-20261112-094013-2f8b`). Two launches staged at 08:2x UTC from `890255f5` were never started;
  their queues stay in the bucket.
  - Before the launch: `audit_transduction` on the CPU passed for binary, multiclass and regression (largest
    difference 8e-7), and on the GPU in fp32 (within 1e-5); the benchmark's bf16 autocast drifts by up to 8e-4 on the
    GPU, so `verify_single_prediction_equivalent_to_multi` stays off in the smoke config. A column-order sweep over
    all 51 datasets (published against reversed order, an order-keeping stripped config) found no ratio above 1.03x,
    where LimiX-2 shows 16.6x on diabetes. Three reviewer lenses on LimiX `a917fa0`: no blocker.
  - 816 of 816 items, 0 failed, done before the final eval at 13:59 UTC.
- **Result:**
  - Full: #1 of 117, Elo 2011 (+136/-82), nothing imputed; LimiX-2 #3 (1966).
  - Binary: #1 of 115, Elo 1958.
  - Multiclass: #2 of 115, Elo 2060, behind Kumo-Tabular (2091).
  - Regression: #2 of 113, Elo 2415, behind Kumo-Tabular (2451).
  - Median 31.2 s train and 8.4 s inference per 1K rows (LimiX-2: 30.9 s and 9.0 s). Per split, regression takes about
    6x LimiX-2's time (LimiX `a917fa0`'s default regression ensemble has 32 members instead of 8) and
    classification about 0.6x (no SVD views).
  - Test 1-AUC on diabetes 0.1550 (LimiX-2 0.1249, best other method 0.1556) and on blood-transfusion 0.2467
    (LimiX-2 0.2333, best other 0.2410).
- **Upload:** processed and uploaded as suite `tabarena-2026-11-12` (`limix_2_1016_method_metadata` in
  `models/limix_2/info.py`, raw included), which the registry now names `LimiX-2-1016`; `verified=True` after the
  maintainer's sign-off (the hosted `metadata.yaml` re-uploaded alone; the results tables are unchanged). LimiX-2
  (`limix_2_method_metadata`, suite `tabarena-2026-09-17`) moved to `methods_superseded` with its leakage warning.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="limix21016_12112026",
    model_jobs=[
        ModelJob(
            models=("LimiX-2", 0),
            name="gpu_8h",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 8 * 60 * 60},
            tasks=TaskSubset(
                dataset_names=[
                    "APSFailure",
                    "Bioresponse",
                    "customer_satisfaction_in_airline",
                    "Diabetes130US",
                    "GiveMeSomeCredit",
                    "hiva_agnostic",
                    "kddcup09_appetency",
                    "QSAR-TID-11",
                    "SDSS17",
                ]
            ),
        ),
        ModelJob(
            models=("LimiX-2", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 2 * 60 * 60},
            # every other TabArena dataset
            tasks=TaskSubset(
                dataset_names=[
                    n
                    for n in TabArenaContext().task_metadata["dataset_name"]
                    if n
                    not in {
                        "APSFailure",
                        "Bioresponse",
                        "customer_satisfaction_in_airline",
                        "Diabetes130US",
                        "GiveMeSomeCredit",
                        "hiva_agnostic",
                        "kddcup09_appetency",
                        "QSAR-TID-11",
                        "SDSS17",
                    }
                ]
            ),
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_limix21016_11112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="limix2-ta-1211"),
).setup_jobs()
```

---

## 2026-11-11 — lightpfn151_11112026

- **Model(s):** LightPFN 1.5.1 (default config only) on all 816 TabArena-v0.1 splits, 816 items
- **Git SHA:** `a90db4b0` on `pr-719-lightpfn-1.5`: the PR head `ae3c4594` (lightpfn 1.5.1, by the author) plus
  `d4ed3867` (drops the 1.5.0 run from the collection) and `a90db4b0` (comments and docstring only), clean. AutoGluon
  1.6.4b20261110 from PyPI.
- **Validation protocol:** `8x1`
- **Purpose:** Rerun after the author's lightpfn 1.5.1 release with the review fixes, which replaces the 1.5.0 run
  `lightpfn15t214_10112026`:
  - one-pass out-of-fold encode-and-predict for fold models, now also for regression;
  - the attention-scale MLP as 2D GEMMs on the GPU;
  - no silent fallback to the root 1.1 weights;
  - `LightPFNRegressor.to()` updates the fit device;
  - the fold inputs moved onto the estimator.
- **Notes:** SkyPilot pool `lightpfn151-1111` (32 spot RTX PRO 6000 workers, `g4-standard-48`, env `27a415f11462`),
  one item per bundle, `fake_memory_for_estimates=96`. Venv `~/.venvs/tabarena_lightpfn151_11112026`: lightpfn 1.5.1,
  tabpfn-extensions 0.6.3 and PyPI torch 2.14.1 (CUDA 13.0 build), as for the 1.5.0 run.
  - Review of the 1.5.0-to-1.5.1 diff (three lenses) before the launch: no blocker. The one-pass path reads only the
    training rows for the column statistics, the categorical tables, the inducing points and the ICL keys and values.
    A CPU check that forced it matched the cached path exactly, and the other out-of-fold rows had no effect.
  - Model tests passed (25, 2 GPU-only skipped). `audit_pickle` and `audit_warmup` were clean for all three problem
    types.
  - Workers READY by 09:04 UTC, last item 09:16. 816 of 816 items, no failures, no recoveries. `audit_warmup
    --results` reports warm-up ok on all 816 items and no packages imported inside the timed fit or predict.
  - Against the 1.5.0 run on the same splits, the errors moved by fp16 rounding only (median relative change 2e-5,
    largest 1.5e-3). The median per-split train time is 0.77x that of 1.5.0 (0.76x for classification, 0.86x for
    regression). Inference is unchanged overall; regression inference is 1.17x at the median.
- **Result:**
  - Full: #36 of 117, Elo 1426 (+48/-56), nothing imputed.
  - Binary: #35 of 115, Elo 1443.
  - Multiclass: #29 of 115, Elo 1550.
  - Regression: #53 of 112, Elo 1417.
  - Median 0.235 s train and 0.019 s inference per 1K rows. LightPFN 1.5.1 is on both full-set Pareto fronts and on
    the regression Elo-against-inference front.
- **Upload:** processed and uploaded as suite `tabarena-2026-11-11` (`lightpfn_method_metadata` in
  `models/lightpfn/info.py`), `verified=True` after the maintainer's sign-off (the hosted `metadata.yaml`
  re-uploaded alone; the results tables are unchanged). The 1.0.0 run stays hosted as
  `lightpfn_1p0_method_metadata` (suite `tabarena-2026-10-09`) in `methods_superseded`.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lightpfn151_11112026",
    model_jobs=[
        ModelJob(
            models=("LightPFN", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lightpfn151_11112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="lightpfn151-1111"),
).setup_jobs()
```

---

## 2026-11-10 — lightpfn15t214_10112026

- **Model(s):** LightPFN 1.5 (default config only) on all 816 TabArena-v0.1 splits (38 classification and 13
  regression datasets), 816 items
- **Git SHA:** `c82b4dad` (PR #719 head, `update-lightpfn-1.5`, checked out as `pr-719-lightpfn-1.5`), clean; archive
  `tabarena-edit-copy-c82b4dad`. AutoGluon 1.6.4b20261110 from PyPI.
- **Validation protocol:** `8x1`
- **Purpose:** Stage-2 maintainer run of the PR #719 update (`lightpfn==1.5.0`, weights `ueuegio/LightPFN@00a2536c`:
  a new classifier with a categorical adapter and a new quantile regressor), so it replaces the classification-only
  1.0.0 entry (`lightpfn_09102026`).
- **Notes:** SkyPilot pool `lightpfn15b-1011` (32 spot RTX PRO 6000 workers, `g4-standard-48`, env `62d7e11b6ef8`),
  one item per bundle, `fake_memory_for_estimates=96`. Venv `~/.venvs/tabarena_lightpfn15_t214_10112026`: lightpfn
  1.5.0, tabpfn-extensions 0.6.3 and PyPI torch 2.14.1 (the CUDA 13.0 build, cuBLAS 13.1.1.3), pinned on purpose:
  - A first launch, `lightpfn15_10112026` (venv `~/.venvs/tabarena_lightpfn_10112026`, torch 2.15.0+cu132 with
    cuBLAS 13.4.1.3, env `a68d7393baf7`, pool `lightpfn15-1011`, 11:24-11:36 UTC), finished 803 of 816 items. The
    other 13 were anneal splits (13 of its 30), each with `CUBLAS_STATUS_INTERNAL_ERROR` in an fp16
    `cublasGemmStridedBatchedEx` and then a CUDA illegal memory access. The failing GEMM is the `nn.Linear` of
    LightPFN's attention scaling (`self.mod(q)`, `lightpfn/model/layers.py:129`), reached on the fold models' first
    OOF predict.
  - A debug job on a one-worker pool (`CUDA_LAUNCH_BLOCKING=1` for the trace) settled the cause. Per failing split,
    fp16 on torch 2.15.0+cu132 failed every time (10 of 10), and `precision="fp32"` passed. Torch 2.14.1+cu130, the
    torch of the 1.0.0 run, passed fp16 on the same splits (10 of 10). The workers' driver is 580.178 (CUDA 13.0).
  - The maintainer chose a full rerun on torch 2.14.1 under a new benchmark name. The rerun keeps one environment
    for every result and leaves nothing that a failed cuBLAS call could have corrupted.
  - Rerun: workers READY by 14:04 UTC, last item 14:16. 816 of 816 items, no failures, no recoveries.
    `audit_warmup --results` reports warm-up ok on all 816 items and no packages imported inside the timed fit or
    predict.
  - The first launch's 803 results stay in its own bucket prefix and are not hosted.
  - Side finding: `sky_worker` runs `python -m ray stop --force` after a failed item. On a SkyPilot worker that can
    also stop the Ray that SkyPilot runs the job on: three of the first launch's 32 worker jobs were recovered once,
    and a debug script that did the same restarted on every failure.
- **Review:** Three-lens review before the launch (leakage, protocol, data path) found no blocker. Findings for the
  PR:
  - the fold inputs stay on the wrapper (host RAM during the refit);
  - `LightPFNRegressor.to()` does not update `fit_device_`;
  - a silent fallback to the root 1.1 classifier;
  - the paper's use of TabArena split 0 in development.
  On split 0, LightPFN 1.5's percentile rank differs from its other splits by +0.003 overall and +0.011 on
  regression, inside the spread of the controls (-0.013 to +0.014), so there is no selection effect.
  `audit_pickle` and `audit_warmup` were clean for all three problem types.
- **Result:**
  - Full: #36 of 117, Elo 1426 (+49/-56), nothing imputed. The hosted 1.0.0 entry is #59 (1329, 25.5% imputed).
  - Binary: #35 of 115, Elo 1443 (1.0.0: 1415).
  - Multiclass: #29 of 115, Elo 1550 (1.0.0: 1541).
  - Regression: #53 of 112, Elo 1417.
  - Median 0.29 s train and 0.019 s inference per 1K rows. LightPFN 1.5 is on both full-set Pareto fronts and on
    the regression Elo-against-inference front.
- **Upload:** processed and uploaded as suite `tabarena-2026-11-10` and marked verified on 2026-11-10. On 2026-11-11
  the author released lightpfn 1.5.1 with the review fixes, which changes the fp16 predictions and the timings, so the
  suite was deleted from r2 and its registration removed; the 1.5.1 rerun replaces it. The collection keeps the 1.0.0
  run (`lightpfn_1p0_method_metadata`, suite `tabarena-2026-10-09`) until then.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lightpfn15t214_10112026",
    model_jobs=[
        ModelJob(
            models=("LightPFN", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lightpfn15_t214_10112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="lightpfn15b-1011"),
).setup_jobs()
```

---

## 2026-11-09 — beyondarena_seldon_09112026

- **Model(s):** Seldon and Seldon-Mini (default config only), the 2,000 splits of the BeyondArena `core2k` protocol at
  every table size, 2,000 items each, 4,000 in total
- **Git SHA:** `f2564fad` (main after #714 and #705), clean; AutoGluon 1.6.4b20261109 from PyPI
- **Validation protocol:** BeyondArena `8x1+tiny5x5<=500+task-specific+adapt-classes`
- **Purpose:** First BeyondArena run of Seldon and Seldon-Mini (`neuralk-oss==0.3.0`, gated weights
  `Neuralk-AI/seldon@290b8e3e` and `Neuralk-AI/seldon-mini@67d1672f`), with the context cache in AutoGluon's
  `model_tensors.pt` (#705).
- **Notes:** SkyPilot pool `seldon-beyond-0911` (32 spot RTX PRO 6000 workers), one item per bundle,
  `fake_memory_for_estimates=96`, `sequential_local` fold fitting from the wrapper, env manifest `env/a31aee083ae4`.
  Two launches on the pool: `..._gpu_16h-20261109-103745-6188` (medium and large tables, 368 items, 16 h limit) and
  `..._gpu-20261109-103950-7e9a` (tiny and small tables, 3,632 items, BeyondArena's 4 h default), the time-limit split
  of the TFM and Kumo-Tabular runs. No dataset caps: the library reads a random 200k-row context subset per member on
  larger tables, cuts to 500 features and handles classes past its head with ECOC. Run venv
  `~/.venvs/tabarena_seldon_beyond_09112026` (torch 2.13.0 from PyPI, its CUDA 13.0 build; build script in
  `tmp_scripts/logs/`). The first pool apply failed on all 32 workers: the venv had torch from the PyTorch cu130
  index, the frozen requirements pinned `torch==2.13.0+cu130`, and the workers' `uv pip install -r` resolves from
  PyPI only. Reinstalling PyPI's `torch==2.13.0` (the same build) and running setup again fixed it; nothing had
  launched. Before the launch: a CPU smoke fit of both models, the model's tests (4 passed), `audit_pickle` (no
  per-row state in `model.pkl`) and `audit_warmup` (clean). The 4,000 items ran from 10:49 to 13:16 UTC with 0
  failed and 0 recoveries; the last three were Seldon on `delivery_eta_1m`, `home_credit_default_stability_1m` and
  `electric_motor_temperature_prediction`, about 1 h each, while 29 workers idled (a resize was not possible, see
  CLU-162). `audit_warmup --results`: warm-up `ok` on all 4,000, no package imported and no CUDA initialized inside
  the timed sections. Eval (`BeyondArenaContext(only_valid_tasks=True)`, 42 methods, 0% imputed for both): on
  `core2k` Seldon #4, Elo 1358 (+39/-44), behind Kumo-Tabular (1430), Kumo-Tabular-Medium (1376) and TabPFN-3.5
  (1372); Seldon-Mini #8, Elo 1301 (+28/-33). On `!large` Seldon is #3 (1450), on `iid` #2 (1518); on `temporal`
  (#17) and `grouped` (#18) and on `large` (#16 of 36) it falls back. Median per 1K rows on `core2k`: Seldon 3.88 s
  train and 0.44 s inference, Seldon-Mini 1.24 s and 0.12 s (the fastest point on the Elo vs inference-time front).
  Figures for 16 slices under `tmp_scripts/eval_output/beyondarena_seldon_09112026/`. Processed and uploaded as
  suite `beyondarena-2026-11-09` (`beyond_seldon_metadata` and `beyond_seldon_mini_metadata` in
  `contexts/beyondarena/methods.py`, 2,000 splits each, raw included, `verified=True`).

```python
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_seldon_09112026",
    model_jobs=[
        ModelJob(
            models=[("Seldon", 0), ("Seldon-Mini", 0)],
            name="gpu_16h",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "medium|large"]),
        ),
        ModelJob(
            models=[("Seldon", 0), ("Seldon-Mini", 0)],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_seldon_beyond_09112026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="seldon-beyond-0911"),
).setup_jobs()
```

---

## 2026-11-08 — beyondarena_tabpack_core2k_08112026

- **Model(s):** TabPack (default config only, no search space), every BeyondArena `core2k` split (142 datasets,
  2,000 items)
- **Git SHA:** `e2113666` (PR #698: `time_limit` through `training_loop_time_budget` of
  `tabpackage[sklearn]==0.0.2.dev0`), clean, for the first launch; `bb4eaba9` and `77731742` for the two reruns
  below. AutoGluon from the editable `../autogluon` checkout (`88d33ba6`).
- **Validation protocol:** `8x1+tiny5x5<=500+task-specific+adapt-classes` (BeyondArena's official protocol)
- **Purpose:** BeyondArena run of the PR #698 integration, in parallel with tabpack_08112026 below.
- **Notes:** SkyPilot pool `tabpackba-0811` (64 spot RTX PRO 6000 workers), venv `~/.venvs/tabarena_10082026`, one
  item per bundle, `fake_memory_for_estimates=96`, BeyondArena's default 4 h fit time limit, launched 10:49 UTC.
  Every split of 7 datasets ran out of GPU memory: three with ID-like categoricals (`ieee_fraud_detection`,
  `consumer_complaints_1m`, `cooking_time_1m`), where the library one-hot encodes every training category, and four
  gene-expression tables with 6.8k to 22k features (`lung_cancer`, `prostate_cancer_detection`,
  `lung_cancer_epithelial_genexp`, `pancreatic_cancer_mouse_detection`), where the first layers of the 64 models
  exceed the card. The wrapper got a category budget (`4e764d13`) and a pack-size cap (`430fb16b`, plus the 2**31
  bound of `bb4eaba9` after a CUDA illegal memory access); the 28 items of these datasets ran on pool
  `tabpackba-0811r` (28 workers) at `bb4eaba9`. `maps_router_eta_1m` then stopped on the bag's time limit: an epoch
  takes about 10 minutes there, the library checks the budget only after an epoch, and each fold ran slightly over
  its share. With one probed epoch reserved from the budget on tables from 100,000 training rows (`77731742`), all
  32 splits of the 20 datasets that reach that size ran again on pool `tabpackba-0811p` (33 workers), and
  `maps_router_eta_1m` finished in 13,321 s. Their earlier results are under the run's
  `set_aside_epochprobe_08112026/` and were not uploaded. Final: 2,000 of 2,000, 0 failed; each later fix only
  engages on the tables that were rerun, so the final code reproduces every result. Eval with
  `BeyondArenaContext(extra_methods=...)` on `core2k` (41 methods): #18, Elo 1157 (+28/-23); grouped #3, high-dim #8,
  large, temporal and text #10, regression #13. Processed and uploaded as suite `beyondarena-2026-11-08`
  (`beyond_tabpack_metadata` in `contexts/beyondarena/methods.py`), `verified=False`.

```python
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_tabpack_core2k_08112026",
    model_jobs=[
        ModelJob(
            models=("TabPack", 0),
            name="gpu",  # reruns: "gpu_rerun", "gpu_rerun_large"
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
            # reruns: tasks=TaskSubset(subset=["core2k"], dataset_names=[<the 7, then the 20 datasets above>]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=64,  # reruns: 28, 33
        use_pool=True,
        pool_name="tabpackba-0811",  # reruns: tabpackba-0811r, tabpackba-0811p
        api_server_endpoint="http://skypilot-api:46580",
    ),
).setup_jobs()
```

---

## 2026-11-08 — tabpack_08112026

- **Model(s):** TabPack (default config only, no search space), every TabArena-v0.1 split, 816 items
- **Git SHA:** `e2113666` (PR #698: `time_limit` through `training_loop_time_budget` of
  `tabpackage[sklearn]==0.0.2.dev0`), clean; AutoGluon from the editable `../autogluon` checkout (`88d33ba6`)
- **Validation protocol:** `8x1`
- **Purpose:** Maintainer run of the PR #698 integration (TabPack, Yandex Research), not an author submission.
- **Notes:** SkyPilot pool `tabpack-0811` (32 spot RTX PRO 6000 workers), venv `~/.venvs/tabarena_10082026`, one
  item per bundle, `fake_memory_for_estimates=96`, `sequential_local` fold fitting from the wrapper, launched 10:36
  UTC. 816 of 816, 0 failed. The wrapper changes made for the BeyondArena run above engage on no TabArena table: the
  most categories per fold are about 25k (`kddcup09_appetency`, below the 32,768 budget), the widest table stays
  below the pack cap, and the largest training fold has 87,500 rows (below the 100,000 of the epoch probe). Eval on
  116 methods: #49, Elo 1356 (+43/-38); binary #59 (1344), multiclass #61 (1346), regression #39 (1530). Processed
  and uploaded as suite `tabarena-2026-11-08` (`tabpack_method_metadata` in `models/tabpack/info.py`),
  `verified=False`.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabpack_08112026",
    model_jobs=[
        ModelJob(
            models=("TabPack", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="tabpack-0811"),
).setup_jobs()
```

---

## 2026-11-08 — seldonreg_08112026

- **Model(s):** Seldon and Seldon-Mini (default config only), every split of the 13 TabArena-v0.1 regression datasets,
  222 items each, 444 in total
- **Git SHA:** `e8e91b08` (PR #714 head `b3e39124` plus a note in `models/seldon/info.py`), clean; AutoGluon from the
  editable `../autogluon` checkout (`88d33ba6`, untracked files only)
- **Validation protocol:** `8x1`
- **Purpose:** Stage-2 maintainer run of PR #714, which adds regression to Seldon and Seldon-Mini (`neuralk-oss==0.3.0`,
  gated weights `Neuralk-AI/seldon@290b8e3e` and `Neuralk-AI/seldon-mini@67d1672f`). Regression only: the
  classification results stay those of seldonfix_03112026 / seldonminifix_03112026 below and are merged with these
  at upload.
- **Notes:** SkyPilot pool `seldonreg-0811` (32 spot RTX PRO 6000 workers), one item per bundle,
  `fake_memory_for_estimates=96`, `sequential_local` fold fitting from the wrapper, env manifest `env/cf405643a5d7`,
  launch `seldonreg_08112026_gpu-20261108-103845-03a9`. Run venv `~/.venvs/tabarena_rerun_16092026` (torch
  2.13.0+cu130) with `neuralk-oss==0.3.0` and `structured-data-models==0.2.1` added. Before the launch, three reviewer
  agents (leakage, protocol, data path) found no blocker. The classifier weights at the new revisions are
  byte-identical to the old pins and the classifier configs are unchanged; 0.3.0's new `max_cache_gb=8.0` only moves
  time from fit to predict on the largest classification tables, which the `info.py` note records. The setup reused
  the bucket's `weights/Seldon*.json` manifests from 11-03, so the new revisions were not seeded while the jobs were
  set to run offline; they were seeded by hand into the same `snapshots/` and `trees/` prefixes and loaded offline
  from a bucket copy before the launch (setup fix in #715). The 444 items finished in about 11 minutes with 0
  failed; `audit_warmup --results` shows warm-up `ok` on all 444 and no package imported inside the timed sections.
  Eval on the regression subset (110 methods, 0% imputed): Seldon #6, Elo 2207 (+168/-87), the PR expected about 2160;
  Seldon-Mini #8, Elo 2147 (+164/-69), the PR expected about 2115. Median per 1K rows: Seldon 1.14 s train and
  0.077 s inference, Seldon-Mini 0.39 s and 0.035 s. Processed together with the hosted raw results of the
  2026-11-03 classification runs (594 per model; the merged classification rows equal the hosted ones exactly) and
  uploaded as suite `tabarena-2026-11-08` (`seldon_method_metadata`, `seldon_mini_method_metadata`, 816 splits each,
  `verified=True`); the classification-only 2026-11-03 entries moved to
  `methods_superseded`.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="seldonreg_08112026",
    model_jobs=[
        ModelJob(
            models=[("Seldon", 0), ("Seldon-Mini", 0)],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="regression"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_rerun_16092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="seldonreg-0811"),
).setup_jobs()
```

---

## 2026-11-08 — tabh2o_t214_08112026, tabh2o_08112026

- **Model(s):** TabH2O (default config only, no search space), every split of the 51 TabArena-v0.1 tasks, 816 items
- **Git SHA:** `a60a75d4` (PR #716 head: the contributor's `4443f6c0` plus the Python 3.12 CI commits), clean;
  `tabh2o_08112026` ran on `de33c2ec`, which has the same model code
- **Validation protocol:** `8x1`
- **Purpose:** Maintainer re-run of the TabH2O submission (PR #716, H2O.ai, `h2ofm==0.43.1`, checkpoint
  `h2oai/tabh2o-v1.1` at `7542639f`).
- **Notes:** SkyPilot pool `tabh2o-t214-0811` (32 spot RTX PRO 6000 workers, `g4-standard-48`), one item per
  bundle, `fake_memory_for_estimates=96`, venv `~/.venvs/tabarena_tabh2o_t214_08112026` (torch 2.14.1+cu130,
  AutoGluon 1.6.4b20261108, env manifest `39b376f122bf`). 816 items in about 20 minutes, 0 failed. Elo 1556
  (+46/-50), 24th of 116 on all tasks, 0% imputed. The first run, `tabh2o_08112026` (pool `tabh2o-0811`, venv
  `~/.venvs/tabarena_tabh2o_08112026`, torch 2.15.0+cu132, env manifest `cba3cacf33be`), failed 27 of 816 items:
  every split of Amazon_employee_access, in_vehicle_coupon_recommendation and online_shoppers_intention raised
  `CUDA error: an illegal memory access` in `F.scaled_dot_product_attention` of h2ofm's column embedder during the
  out-of-fold predict. torch 2.14.1, the PR author's version, ran all 27. On the other 789 splits the two runs
  agree within fp16 noise (median relative error difference 2.5e-5, largest 1.8% on one hazelnut split) and in
  time (median train and predict time ratio 1.02). The weights are gated (auto-approved licence): the head node's
  HF account needs it accepted, `setup` seeded the checkpoint into the bucket and the workers ran offline. The
  three-lens agent review before the launch found no blocker; its notes are on #716.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabh2o_t214_08112026",  # "tabh2o_08112026" with the torch 2.15 venv and pool "tabh2o-0811"
    model_jobs=[
        ModelJob(
            models=("TabH2O", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabh2o_t214_08112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabh2o-t214-0811",
    ),
).setup_jobs()
```

---

## 2026-11-03 — seldonfix_03112026, seldonminifix_03112026

- **Model(s):** Seldon and Seldon-Mini (default config only), one run per model, every split of the 38 TabArena-v0.1
  classification datasets, 594 items each
- **Git SHA:** `ac212a3b` (PR #701: the wrapper saves its context cache with `torch.save` beside `model.pkl`),
  clean; AutoGluon from the editable `../autogluon` checkout (`88d33ba6`)
- **Validation protocol:** `8x1`
- **Purpose:** Rerun of seldon_03112026 / seldonmini_03112026 below with the cache fix on every item. In those runs
  AutoGluon's pickled-size estimate and the refit model's save copied the cache inside the timed fit, so their
  training times were too high on every dataset, not only on GiveMeSomeCredit where it ran out of RAM.
- **Notes:** SkyPilot pools `seldonfix-0311` and `seldonminifix-0311` (32 spot RTX PRO 6000 workers each), venv
  `~/.venvs/tabarena_seldon_t213_03112026` (torch 2.13.0+cu130, where APSFailure passes), one item per bundle,
  `fake_memory_for_estimates=96`. Both finished in about 25 minutes with 0 failed items. Against the runs below
  (same splits): Seldon training time median ratio 0.58 (total 20400 s to 15006 s), inference 0.84; Seldon-Mini
  0.85 and 0.83. Errors unchanged up to fp16 noise (max absolute difference 7.9e-4). Two controls separate the
  causes: GiveMeSomeCredit (fix in both runs, torch 2.15 to 2.13) moved neither time (1.00, 1.00); APSFailure
  (torch 2.13 in both, fix added) trained 0.81 and predicted 0.94 of the old time, so the gain is the fix.
  Re-processed and re-uploaded over suite `tabarena-2026-11-03` (same `info.py` metadata, `verified=True`),
  replacing the results of the runs below.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="seldonfix_03112026",  # "seldonminifix_03112026" with ("Seldon-Mini", 0)
    model_jobs=[
        ModelJob(
            models=("Seldon", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_seldon_t213_03112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="seldonfix-0311"),
).setup_jobs()
```

---

## 2026-11-03 — seldon_03112026, seldonmini_03112026

- **Model(s):** Seldon and Seldon-Mini (default config only, no search space), one run per model, on every split of
  the 38 TabArena-v0.1 classification datasets (`TaskSubset(subset="classification")`), 594 items each
- **Git SHA:** `167b5d61` (PR #701 head `58350eb3` merged with main `dc3a340f`, checked out as `pr-701-seldon`) for
  the launches, and `dbcff7d3` (one commit on top: the Seldon context cache saved with `torch.save` beside
  `model.pkl`) for the last 9 Seldon items. AutoGluon from the editable `../autogluon` checkout (`88d33ba6`,
  untracked files only).
- **Validation protocol:** `8x1`
- **Purpose:** Stage-2 maintainer run of the PR #701 submission (`neuralk-oss==0.2.1`, gated weights
  `Neuralk-AI/seldon@b113e1ce` and `Neuralk-AI/seldon-mini@28507308`).
- **Notes:** SkyPilot pools of spot RTX PRO 6000 workers (`g4-standard-48`, 96 GB VRAM, 177 GB RAM), one item per
  bundle, `fake_memory_for_estimates=96`, `sequential_local` fold fitting from the wrapper. Weights seeded into the
  bucket from the head node's HF login, workers offline, no `secrets`. Run venv `~/.venvs/tabarena_seldon_03112026`
  (torch 2.15.0+cu132), its own because `neuralk-oss` pins `structured-data-models==0.2.1` against the
  `kumo_tabular` extra. Before the launch, three reviewer agents (leakage, protocol, data path) found no blocker;
  the device-move and GPU-memory points went to the PR as API recommendations for neuralk-oss.
  Seldon-Mini: pool `seldonmini-0311`, 32 workers, 594 of 594 in about 15 minutes, 0 failed.
  Seldon: pool `seldon-0311`, 32 workers, 576 of 594. All 9 APSFailure splits crashed with a CUDA illegal memory
  access in a row-attention block (cuBLAS fp16 GEMM, in the fit or the test predict) under torch 2.15.0+cu132; they
  passed on pool `seldon-t213-0311` with `~/.venvs/tabarena_seldon_t213_03112026` (identical except torch
  2.13.0+cu130). All 9 GiveMeSomeCredit splits ran the node out of RAM on both torch versions (Ray OOM kills, retried
  forever): the wrapper pickled the context cache (every member's key/value projections of about 100k training rows)
  inside `model.pkl`, and AutoGluon's save and pickled-size estimate copied it. With the cache written through
  `torch.save` (`dbcff7d3`, as in the Kumo-Tabular wrapper) the 9 items finished in about 6 minutes on pool
  `seldon-fix-0311` (9 workers, torch 2.15). Final mix for Seldon: 576 items on torch 2.15 at `167b5d61`, 9
  APSFailure on torch 2.13 at `167b5d61`, 9 GiveMeSomeCredit on torch 2.15 at `dbcff7d3`. The shared SkyPilot API
  server ran out of disk during the rerun; after an admin cleared it, `sky check gcp` re-enabled GCP.
  Eval on the classification subset (106 methods, 0% imputed): Seldon #3, Elo 1889 (+150/-105), the PR expected
  1884; Seldon-Mini #9, Elo 1790 (+88/-62), the PR expected 1788. Binary #3 (1902) and #10 (1780), multiclass #8
  (1878) and #8 (1865). Median per 1K rows: Seldon 3.5 s train and 0.17 s inference, Seldon-Mini 0.75 s and 0.045 s.
  Processed and uploaded as suite `tabarena-2026-11-03` (`seldon_method_metadata`, `seldon_mini_method_metadata` in
  `models/seldon/info.py`), `verified=True` on the maintainer's sign-off. Replaced by the rerun above.

```python
TabArenaV0pt1BenchmarkPlan(
    benchmark_name="seldon_03112026",  # "seldonmini_03112026" with ("Seldon-Mini", 0)
    model_jobs=[
        ModelJob(
            models=("Seldon", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_seldon_03112026/bin/python",
        # the APSFailure rerun: /home/lennart_priorlabs_ai/.venvs/tabarena_seldon_t213_03112026/bin/python
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,  # 9 for the reruns
        use_pool=True,
        pool_name="seldon-0311",  # seldonmini-0311; reruns seldon-t213-0311, seldon-gmsc-0311 (cancelled), seldon-fix-0311
    ),
).setup_jobs()
```

---

## 2026-11-02 — tababax_02112026

- **Model(s):** TabAbax (default config only, no search space) on every split of the 51 TabArena-v0.1 datasets,
  816 items
- **Git SHA:** `f47f00a0`: the PR #700 head `16f3c6fb` (`tababax-research:tababax-corrected`, checked out as
  `pr-700-add-tababax`) plus one commit that only touches `.claude/skills/benchmark-model/` and `CLAUDE.md`; archive
  `tabarena-edit-copy-f47f00a0-b2b9f032.tar.gz`, clean. AutoGluon from PyPI, `1.6.4b20261102`.
- **Validation protocol:** `8x1`
- **Purpose:** Stage-2 maintainer run of the PR #700 submission (`tababax @ git+...TabAbax.git@b7c9ba7`, a TabICLv2
  derivative, weights `tababax-ai/TabAbax@039e4f2`, public).
- **Notes:** SkyPilot pool `tababax-0211` (32 spot RTX PRO 6000 workers, `g4-standard-48`, env `77eeea3e00b4`); new
  venv `~/.venvs/tabarena_tababax_02112026` (torch 2.15.0+cu132, the first run on a CUDA 13.2 build; the workers'
  driver ran it). One item per bundle, `fake_memory_for_estimates=96`; the wrapper fits folds with
  `sequential_local`. Weights seeded into the bucket, workers offline. Before the launch, three reviewer agents
  (leakage, protocol, data path; add-model `references/model_review.md`) found no blocker; the points for the
  authors were the short git pin, `HF_HUB_DISABLE_XET` set at import, the AMP choice after a device change, and the
  submitter's own numbers coming from `outer_experiments=True` (no bagging). Smoke fit 58 s on the head node's
  CPU; `audit_warmup --model` clean. Pool applied 15:05 UTC, jobs launched 15:15 with 24 of 32 workers READY, the
  last item finished by 15:42; 9 jobs were preempted and recovered (one twice, its `hiva_agnostic` item restarted
  from scratch), 0 items failed. Slowest fit APSFailure (174 s train). Result: 816 of 816; `audit_warmup --results`
  reports warm-up ok on all 816 and no packages imported inside the timed fit or predict. Eval: full #16 of 107,
  Elo 1671 (+67/-56), 0% imputed; binary #17 (1654), multiclass #21 (1604), regression #11 (2031); median 1.69 s
  train and 0.35 s inference per 1K rows. TabICLv2 (default), its parent, sits at #22 with 1562. Processed and
  uploaded as suite `tabarena-2026-11-02` (`tababax_method_metadata` in `models/tababax/info.py`), `verified=True`
  after the maintainer signed off on 2026-11-03. After the run the library pin moved to the full SHA of the same commit
  (`0b9cfc61`) and then to `125d2685`, whose only change scopes the `HF_HUB_DISABLE_XET` workaround to Windows; the
  wrapper gained a docstring note on `time_limit` and an AMP re-resolve after a device move (`641925b0`), neither of
  which changes predictions made on the fit device. The hosted results stay those of `b7c9ba70`; no re-run.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tababax_02112026",
    model_jobs=[
        ModelJob(
            models=("TabAbax", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tababax_02112026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="tababax-0211"),
).setup_jobs()
```

---

## 2026-10-28 — beyondarena_tabmfix_28102026

- **Model(s):** TabM (`TA-TabM`), default config plus the hosted suite's 25 random configs (26 per split, the same
  hyperparameters as `TA-TabM_c1` and `_r1` to `_r25` of `beyond_iid_benchmark_2026`), on every split of 14
  BeyondArena datasets: 512 splits, 13,312 items
- **Git SHA:** `22c4bcc3` (branch `beyondarena-paper-reproducibility`, includes the constant-column fix `38b66ba9`)
  for the main launch; `6dd0319f` (adds TabM's input clipping) for the 16 refit items; AutoGluon `88d33ba6`
- **Validation protocol:** BeyondArena's official protocol, asserted by `BeyondArenaContext`
- **Purpose:** Replace the hosted TabM results that a failure corrupted. The hosted suite (the vendored TabM before #438)
  produced predictions in the 1e3 to 1e5 range on a few splits. A scan of every config on every split of the hosted
  results flagged 14 datasets: a regression config at least 5x worse than the median config of its split (test or
  validation error) or than the other methods' defaults, or a binary config more than 0.1 AUC worse than both
  (5g_energy_consumption, cirrhosis_patient_survival_prediction, concrete_compressive_strength,
  early_learning_predictors, garments_worker_productivity, heart_disease_va_long_beach, hepatitis_survival_prediction,
  musk, pancreatic_cancer_mouse_detection, parkinsons_biomedical_voice_measurements,
  sberbank_housing_market_forecasting, thyroid_discordant, video_game_fps_prediction, wine_world_cost). Every split of
  each was rerun with the current TabM. Processed as suite `beyondarena-2026-10-28-tabmfix`
  (`beyond_tabm_2026_10_rerun_metadata`) and merged with the hosted suite into `beyondarena-2026-10-28`
  (`beyond_tabm_2026_10_metadata`, `tmp_scripts/merge_tabm_beyondarena_fix.py`).
- **Notes:** SkyPilot pool `tabmfix-2810` of 64 spot RTX PRO 6000 workers (`fake_memory_for_estimates=96`, bundle size
  1, raised from 32 workers before the launch), launch `beyondarena_tabmfix_28102026_gpu-20261028-105416-c8c7`,
  12:05 to 18:08 CET, 0 failed items. The rerun removed the constant-column failures (garments default test RMSE mean
  73.8 to 0.135, early_learning_predictors 13,415 to 12.8, 5g_energy_consumption 370 to 3.9) but showed a second bug:
  the piecewise-linear embedding extrapolated rows outside the training range (concrete: two test rows with Age=1
  below a training minimum of 3 gave predictions near -1e5 for configs r3 and r21; wine_world_cost and cirrhosis showed
  the same in the out-of-fold predictions). After the clipping fix (`6dd0319f`, reproduced and verified on CPU) the
  16 affected items (concrete r3/r21 on splits 2, 6, 11, 29; wine_world_cost r3/r21 on 17; cirrhosis r23 on 3, 17,
  56, 57 and r16 on 19; garments r16 on 19) were refit on pool `tabmfix-2810c` (8 workers, launch
  `beyondarena_tabmfix_28102026_gpu_clip-20261028-182651-e188`, 6 minutes) after their earlier results were moved
  out of the run's output, so the cache check approved exactly them. On the 14 datasets the fixed TabM gains Elo in every variant (default +34, tuned
  +13, tuned + ensemble +12). The fit times come from RTX PRO 6000 cards, the hosted suite's from A100s. The hosted
  suite has no raw tier on R2 (it was never uploaded), so the merge uses its processed tier.

```python
from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import BeyondArenaContext
from tabflow_slurm import BeyondArenaResourcesSetup, ModelJob, PathSetup, SkyPilotSetup, TabArenaBenchmarkPlan

DATASETS = [
    "5g_energy_consumption", "cirrhosis_patient_survival_prediction", "concrete_compressive_strength",
    "early_learning_predictors", "garments_worker_productivity", "heart_disease_va_long_beach",
    "hepatitis_survival_prediction", "musk", "pancreatic_cancer_mouse_detection",
    "parkinsons_biomedical_voice_measurements", "sberbank_housing_market_forecasting", "thyroid_discordant",
    "video_game_fps_prediction", "wine_world_cost",
]
common = dict(
    benchmark_name="beyondarena_tabmfix_28102026",
    task_subset=TaskSubset(dataset_names=DATASETS),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
)
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}
# setup: every split of the 14 datasets (pool YAML edited to 64 workers before `sky jobs pool apply`)
TabArenaBenchmarkPlan(
    model_jobs=[ModelJob(models=[("TabM", 25)], name="gpu", resources=gpu)],
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=32, use_pool=True, pool_name="tabmfix-2810", api_server_endpoint="http://skypilot-api:46580"
    ),
    **common,
).setup_jobs()
# setup-clip: the 16 items whose results were moved out of the run's output, refit with the input clipping
TabArenaBenchmarkPlan(
    model_jobs=[
        ModelJob(
            models=[("TabM", 25)],
            name="gpu_clip",
            resources=gpu,
            tasks=TaskSubset(
                dataset_names=[
                    "concrete_compressive_strength", "wine_world_cost", "cirrhosis_patient_survival_prediction",
                    "garments_worker_productivity",
                ]
            ),
        )
    ],
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=8, use_pool=True, pool_name="tabmfix-2810c", api_server_endpoint="http://skypilot-api:46580"
    ),
    **common,
).setup_jobs()
```

---

## 2026-10-21 — ftfmrerun_21102026

- **Model(s):** FTFM (default config only, `NUM_CONFIGS=0`, the 594 classification splits; classification-only model)
- **Git SHA:** `c3af7576` (PR #679, branch `add-ftfm`; HEAD from `git reflog` at the 09:49 UTC setup)
- **Validation protocol:** `8x1`
- **Purpose:** first TabArena-v0.1 run of FTFM-1 (machinelearningnuremberg/ftfm-official @ 7e5e237, Hugging Face
  `josifgrabocka/ftfm` @ a8362b12). Hosted as suite `tabarena-2026-10-21`,
  `tabarena.models.ftfm.info:ftfm_method_metadata`, `verified=False` until the author signs off.
- **Notes:** SkyPilot pool `ftfmrerun-2110`, 32 spot RTX PRO 6000 (96 GB) workers on g4-standard-48 (176 GB RAM,
  128 GB disk), bundle size 1, `fake_memory_for_estimates=96`, env manifest `env/dc45e35fd55b`, venv
  `tabarena_10082026` with the `ftfm` extra. 594/594 items, 0 failures, about 1.5 h (10:00 to 11:33 UTC).
  Supersedes `ftfm_21102026` (head 92680c8b), stopped at 424/594 with 11 failures: on CUDA the library keeps each
  ensemble member's context as a slice of a view-batched tensor, so every pickle wrote all members' contexts (8x the
  size). That filled the worker disk while saving the refit model and, through AutoGluon's pickle-based model
  sizing, the RAM (160 GB on Amazon_employee_access). Fixed in 477b736c (`cache_context`: contexts only in the
  refit model) and c3af7576 (each member's context in its own storage); a one-VM diagnosis (`ftfmdiag_21102026`,
  the six failed tables, first split) passed before this relaunch. GiveMeSomeCredit peaked there at 151 GB RSS of
  176 GB and 51 GB scratch, so the largest tables have little RAM headroom. Positions: classification #16/104
  (Elo 1706 +72/-88), full #26/106 with regression imputed (25.5%). Per-dataset errors reproduce the paper's
  Table 5 (arXiv 2610.25558) to its four decimals on all 38 datasets.

```python
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="ftfmrerun_21102026",
    model_jobs=[
        ModelJob(
            models=("FTFM", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="ftfmrerun-2110"),
)
plan.setup_jobs()
```

## 2026-10-19 — tabstarv1p1_19102026

- **Model(s):** TabSTAR-v1.1 (default config only, `NUM_CONFIGS=0`, all 816 splits)
- **Git SHA:** `cfb14018` (PR #674, `alanarazi7:tabstar-v1p1`, with the maintainer fix that prefetches the e5-small-v2
  encoder weights) in the detached worktree `../tabarena-run-tabstarv1p1_19102026`; editable AutoGluon worktree
  `../autogluon-run-tabstarv1p1_19102026` at `82550be9`
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** Stage-2 maintainer run of the PR #674 submission (`tabstar==1.2.0`, `TabSTARv1p1Classifier` /
  `TabSTARv1p1Regressor`, checkpoints `alana89/TabSTAR-v1.1-cls-20261011` and `alana89/TabSTAR-v1.1-reg-20261009`),
  which replaces TabSTAR (v1) on the leaderboard.
- **Notes:** SkyPilot job pool `tabstarv11-1910` (`--scheduler skypilot-pool`), 32 spot `g4-standard-48` workers
  (RTX PRO 6000, 96 GB; `fake_memory_for_estimates=96`), bundle size 1, env manifest `26b731bec5e0`, run venv
  `~/.venvs/tabarena_tabstarv1p1_19102026` (Python 3.12, torch 2.13.0+cu130, transformers 4.57.6). A first launch on
  SLURM (`gpurtxpro6000flex`, array 1288882) was cancelled before any node booted. 17 weight files (506 MB, both
  checkpoints and the e5-small-v2 encoder) seeded into the bucket cache and loaded offline. Launch
  `tabstarv1p1_19102026_gpu-20261019-095305-e375` (managed jobs 17795-17826) ran from 12:00 to 14:30 CEST, 0 failed
  items, 0 recoveries; pool taken down 14:30 CEST. Default 1 h time limit per config: no fit reached it (longest bagged
  fit 2,586 s, median 58 s). `audit_warmup --results`: warm-up ok on all 816 items (mean 4.3 s), no packages imported
  and no CUDA initialisation inside the timed fit or predict.
  Result (full task set, 108 entrants): TabSTAR-v1.1 #77, Elo 1181 (+68/-84), between LightGBM default (1182) and
  PrismBoost tuned (1180); binary #73/106 (1226), multiclass #85/106 (1140), regression #78/104 (1136); median per 1K
  rows: train 40.4 s, inference 2.98 s. TabSTAR (v1) tuned #88 (1093), tuned + ensemble #89 (1092), default #101
  (994); v1.1 has the lower error on 43/51 datasets against v1 default and 36/51 against v1 tuned. The submitters'
  TabArena-Lite run (own A6000 / Quadro RTX 6000 boxes) reported #73/97 at Elo 1148. Processed and hosted on r2 as suite
  `tabarena-2026-10-19` (`tabstar_v1p1_method_metadata` in `models/tabstar_v1p1/info.py`, `validation_protocol="8x1"`),
  `verified=True` (maintainer sign-off 2026-10-19); it takes the slot of TabSTAR (v1), whose suite `tabarena-2026-03-18` stays
  reachable through `methods_superseded`.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import ModelJob, PathSetup, SkyPilotSetup, TabArenaV0pt1BenchmarkPlan, TabArenaV0pt1ResourcesSetup

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabstarv1p1_19102026",
    model_jobs=[
        ModelJob(
            models=("TabSTAR-v1.1", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabstarv1p1_19102026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="tabstarv11-1910"),
)
plan.setup_jobs()
```

## 2026-10-13 — tabldmplus_13102026

- **Model(s):** Xiaomi-TabLDM+ (system, its one manual config `Xiaomi-TabLDM+_c1_default`) on every split of the
  full TabArena-v0.1 task set, 816 items
- **Git SHA:** `c07fada3` in the detached worktree `../tabarena-run-tabldmplus_13102026`: PR #658 head `876d439a`
  plus the SkyPilot fix `b1215ec1` (PR #664, cherry-picked); AutoGluon worktree
  `../autogluon-run-tabldmplus_13102026` at master `8e375c1e`
- **Validation protocol:** `system` (the system owns its validation: one hold-out carved from the training data)
- **Purpose:** Stage-2 maintainer run of the PR #658 submission (TabLDM `d3fc3b7a` on upstream main, tree identical
  to `d9f4ef73`; HF weights `occams/Xiaomi-TabLDM@b8364615`).
- **Notes:** SkyPilot pool `tabldmplus-1310` (32 spot RTX PRO 6000 workers, `g4-standard-48`, env `a24b68675221`);
  venv `~/.venvs/tabarena_tabldmplus_13102026` (torch 2.13.0+cu130). One item per bundle,
  `fake_memory_for_estimates=96`, default 1 h per item, no Ray (system). The first setup wrote
  `offline_weights=True` into the queue's cache manifest although it seeded no weights (a system-only bundle has no
  registry models), which would have run every fit with `HF_HUB_OFFLINE=1` and failed the checkpoint download; that
  queue was deleted unlaunched and setup re-run with the fix. Launched 11:47 CEST, all 816 items done by 12:04;
  6 worker jobs recovered once from spot preemptions, no failures. Result: 816 of 816; `audit_warmup --results`
  reports warm-up ok on all 816; 62 fits imported the Hub's HTTP stack inside the timed fit (the first fit per
  worker and checkpoint downloads it, about 3.7 s each, 235 s of 8,330 s total train time). Eval: full #17 of 107
  (Elo 1635, +54/-40), binary #18 (1606), multiclass #16 (1696), regression #16 (1855); median 1.71 s train and
  1.56 s inference per 1K rows. The hosted Xiaomi-TabLDM entry is #19 (1582). Processed and hosted as suite
  `tabarena-2026-10-13` (`tabarena.systems.tabldm_plus.info:tabldm_plus_method_metadata`, `compute="gpu"` set by
  hand since the raw results record `num_gpus=0`). The figures come from an eval with the fix of PR #665, without
  which the eval colored the fresh system as a Foundation Model.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.systems.tabldm_plus import gen_tabldm_plus
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabldmplus_13102026",
    model_jobs=[
        ModelJob(
            models=(gen_tabldm_plus, 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabldmplus_13102026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2, system_experiments=True),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="tabldmplus-1310"),
    prefetch_model_weights=False,
).setup_jobs()
```

---

## 2026-10-09 — chakratab_08102026

- **Model(s):** Chakra-Tab (YHat Labs' hosted tabular API, the first `closed-source-api` system), 2 configs:
  `preset=medium` (c1, 3-fold bagging) and `preset=full` (c2, 8-fold bagging), 1,632 items (2 x 816 splits)
- **Git SHA:** `98daa8ab` (`add-chakra-tab-system`, PR #654) for job 1262613; `94c192af` (the client keeps the HTTP
  status of a reply that is not JSON) for job 1263717
- **Validation protocol:** `system` (the API runs its own validation; recorded as flavour `system`, protocol `None`)
- **Purpose:** First benchmark of a hosted-API system, from one on-demand CPU node querying the API.
- **Notes:** SLURM job 1262613, `SlurmSingleNodeSetup` on `cpuhighmem16` (c4-highmem-16, on-demand), `run_local
  --num_workers 4` (the provider allows 4 requests in flight; each request runs on one A100 80 GB on their side),
  venv `~/.venvs/tabarena_rerun_16092026`. API version `chakra-tab-2026-10`, seed = the split index, `time_limit`
  3600 s forwarded as the fit budget. One `fit_predict` call per item at predict time, so `time_train_s` is near
  zero and the whole fit lands in `time_infer_s`; the server-side `api_fit_s` / `api_predict_s` are in
  `method_metadata`. The key was exported only in the submitting shell (`--export=ALL`). Before the launch:
  offline audit clean (one POST to api.yhatlabs.com, no target in the test table, no task identifiers); live
  audit `tmp_scripts/eval_output/chakratab_08102026/audit_live.json` 17 PASS / 11 INFO after YHat fixed an
  integer-column casting error that made the first audit's decoy and jitter calls return 503 (that run also led
  to the type-keeping decoys, the shuffled-probe recalibration and the jitter split by training copies in
  `audit_system`); smoke 6/6 matching the submitted TabArena-Lite errors (`compare_reproduced_results`, PASS).
  Provider estimate: about 10 h for both presets.
  Outcome: job 1262613 (10:42 UTC) was cancelled after 33 min with 198 items done and 4 APSFailure items failed: a
  proxy in front of the API cut every request longer than about 100 s with HTTP 503 and an HTML page (every
  request under 80 s passed). YHat raised the limit; one APSFailure request then passed in 283 s, and job 1263717
  (13:52 UTC, same command) ran the 1,434 missing items in 6 h 08 min without a failure: 1,632 of 1,632. Two calls
  were retried inside the timed predict, which put the retries into their `time_infer_s`: APSFailure c2 split 7
  (three dropped responses, 1,987 s against 628 s on the server) and HR_Analytics_Job_Change_of_Data_Scientists c2
  split 7 (one 503, 71 s against 39 s). Both were rerun alone (job 1263841, a two-item job file, 2 in flight; the
  old results are kept in `retry_inflated_backup/` next to `data/`): the same errors, 622 s and 40 s, one attempt
  each. Elsewhere the client's wall time exceeds the server's total by a median 0.9 s.
  Every result records version `chakra-tab-2026-10`; none exceeded the 3,600 s limit. Eval: full leaderboard #3
  (full, Elo 1911) and #4 (medium, Elo 1900) of 102; the reproduction check against the submitted TabArena-Lite
  errors passed for both presets (47 and 50 of 51 splits within 1e-4, the rest within 0.12%). Processed and
  uploaded as suite `tabarena-2026-10-09`, one method per preset: `Chakra-Tab_medium` (the `Chakra-Tab_c1_default`
  results, `chakra_tab_medium_metadata`) and `Chakra-Tab_full` (`Chakra-Tab_c2_default`, `chakra_tab_full_metadata`),
  `verified=True`, registered in `contexts/tabarena/methods.py`.

```python
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="chakratab_08102026",
    model_jobs=[
        ModelJob(models=(gen_chakra_tab, 0), name="api", resources={"time_limit": 3600}),
    ],
    task_subset=TaskSubset(),  # the full task set (all splits)
    path_setup=PathSetup(workspace=WORKSPACE, python_path=PYTHON_PATH),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2, system_experiments=True),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SlurmSingleNodeSetup(partition="cpuhighmem16", num_workers=4),
    prefetch_model_weights=False,  # nothing local to prefetch for an API
)
plan.setup_jobs()
```

## 2026-10-09 — lightpfn_09102026

- **Model(s):** LightPFN (default config only) on every split of the 38 TabArena-v0.1 classification datasets,
  594 items
- **Git SHA:** `3d8217c0` (`add-lightpfn`, PR #655) checked out as `pr-655-lightpfn` in `../tabarena-edit-copy-two`,
  with two uncommitted edits off the fit path (the `[New] ` prefix strip dropped from `website/website_format.py`,
  `models/lightpfn/tests/` added); archive `tabarena-edit-copy-two-3d8217c0-17ad0eee.tar.gz`. AutoGluon from PyPI,
  `1.6.4b20261009`.
- **Validation protocol:** `8x1`
- **Purpose:** Stage-2 maintainer run of the PR #655 submission (`lightpfn==1.0.0`, weights
  `ueuegio/LightPFN@bd389ab5`, four estimators, the context cache only in the refit model).
- **Notes:** SkyPilot pool `lightpfn-0910` (32 spot RTX PRO 6000 workers, `g4-standard-48`, env `4db29623027f`); venv
  `~/.venvs/tabarena_lightpfn_09102026` (torch 2.14.1+cu130). One item per bundle, `fake_memory_for_estimates=96`.
  `TaskSubset(subset="classification")` because LightPFN has no regression head and is not in the bundle's
  `DEFAULT_MODEL_CONSTRAINTS`, so the full task set would schedule the 13 regression datasets. A first launch on
  SLURM (`gpurtxpro6000flex`, array 1262559) was cancelled before any result landed and replaced by the pool. Workers
  READY by 10:12 CEST, the last item finished 10:18; no failures or preemptions. Result: 594 of 594; `audit_warmup
  --results` reports warm-up ok on all 594 and no packages imported inside the timed fit or predict. Eval: Elo 1434
  (+63/-80), #26 of 99 on the classification subset, on both classification Pareto fronts (median 0.26 s train and
  0.029 s inference per 1K rows); binary #28 (1411), multiclass #21 (1560); full #46 of 101 (1325, 25.5% imputed, the
  regression tasks). Processed and uploaded as suite `tabarena-2026-10-09` (`lightpfn_method_metadata` in
  `models/lightpfn/info.py`), `verified=True`.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

TabArenaV0pt1BenchmarkPlan(
    benchmark_name="lightpfn_09102026",
    model_jobs=[
        ModelJob(
            models=("LightPFN", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(subset="classification"),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_lightpfn_09102026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(bundle_size=1, workers=32, use_pool=True, pool_name="lightpfn-0910"),
).setup_jobs()
```

---

## 2026-10-08 — prismboost_08102026

- **Model(s):** PrismBoost, default config plus 200 random configs (201 per split) on all 816 TabArena splits, 164,016
  items
- **Git SHA:** `212fdf2c` (PR #629 head, contains main `10b1ecb9`) in the detached worktree
  `../tabarena-run-prismboost-08102026`; AutoGluon worktree `../autogluon-run-prismboost-08102026` at master `8e375c1e`
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** Maintainer re-run of PR #629 (PrismBoost, gradient boosting with SEFR oblique splits) on the full
  TabArena-v0.1 task set, from scratch on prismboost 0.5.0 (`fit(time_limit=...)`). Supersedes the unlogged
  `prismboost_05102026` attempt (prismboost 0.4.1). Processed and uploaded as suite `tabarena-2026-10-08`
  (`prismboost_method_metadata`).
- **Notes:** Run venv `~/.venvs/tabarena_prismboost_08102026` (new, both worktrees editable, prismboost 0.5.0), bundle
  size 10, no extra deps. Split across two schedulers by dataset, all on spot `n4-standard-16` (16 vCPU, 64 GB):
  SLURM array 1254851 on `cpun416mtspotinteractive` (300 concurrent, launched 15:24 CEST) kept array tasks 0-5848; its
  pending tail was cancelled before it started in two steps and run on the SkyPilot pool `prismboost-cpu` (300 workers
  requested, 200-260 obtained, $0.10/h each, env manifest `a7d0035711b8`): launch
  `prismboost_08102026_cpu_sky-20261008-144756-4411` (21 datasets, 63,315 items, done 03:05 CEST) and launch
  `prismboost_08102026_cpu_sky2-20261008-164802-1c43` (14 datasets, 42,210 items, done 02:16 CEST), both with zero
  failed items. SLURM finished its share at 21:52 CEST; 10 tasks were killed by spot preemption (exit 15, no
  traceback, not requeued by SLURM) and 5 never-started tasks were cancelled, so 113 items were relaunched on
  2026-10-09 (array 1262592, 12 tasks, all OK). `slurmctld` socket timeouts around 17:50 CEST made `squeue` return
  empty, so `slurm_progress.sh` reported a false DONE. The pool idled about 8.5 h after the last launch drained because
  the head node died overnight. Result: 164,016 of 164,016 items, nothing imputed, no time-limit hits in the SLURM
  logs. Full leaderboard (103 methods): tuned + ensemble #65 Elo 1212 (+48/-49), tuned #73 Elo 1180, default #82 Elo
  1124; regression tuned + ensemble #52/100 Elo 1291. Median train time per 1K rows: default 5.2 s, tuned 1193 s.

```python
# SLURM part (tmp_scripts/run_prismboost.py setup); the relaunch on 2026-10-09 re-ran the same call.
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="prismboost_08102026",
    model_jobs=[ModelJob(models=("PrismBoost", "all"), name="cpu")],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_prismboost_08102026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(cpu_partition="cpun416mtspotinteractive", bundle_size=10, array_job_limit=300),
)
plan.setup_jobs()

# SkyPilot parts (setup --scheduler skypilot-pool --sky-job cpu_sky / cpu_sky2): same plan with
#   model_jobs=[ModelJob(models=("PrismBoost", "all"), name=<sky_job>)],
#   task_subset=TaskSubset(dataset_names=list(SKY_LAUNCHES[<sky_job>])),
#   scheduler_setup=SkyPilotSetup(bundle_size=10, workers=300, use_pool=True, pool_name="prismboost-cpu",
#                                 api_server_endpoint="http://skypilot-api:46580"),
# cpu_sky:  kddcup09_appetency, Marketing_Campaign, maternal_health_risk, miami_housing, MIC, NATICUSdroid,
#           online_shoppers_intention, physiochemical_protein, polish_companies_bankruptcy, qsar-biodeg, QSAR-TID-11,
#           QSAR_fish_toxicity, SDSS17, seismic-bumps, splice, students_dropout_and_academic_success,
#           superconductivity, taiwanese_bankruptcy_prediction, website_phishing, wine_quality, jm1
# cpu_sky2: Diabetes130US, diamonds, E-CommereShippingData, Fitness_Club, Food_Delivery_Time, GiveMeSomeCredit,
#           hazelnut-spread-contaminant-detection, healthcare_insurance_expenses, heloc, hiva_agnostic, houses,
#           HR_Analytics_Job_Change_of_Data_Scientists, in_vehicle_coupon_recommendation, Is-this-a-good-customer
```

---

## 2026-10-06 — beyondarena_kumotabular_core2k_06102026

- **Model(s):** Kumo-Tabular, Kumo-Tabular-Medium, Kumo-Tabular-Small (default config only) on the 2,000 BeyondArena
  `core2k` splits, 6,000 items
- **Git SHA:** `a98c3381` (`kumo-tabular`, PR #625) in the detached worktree `../tabarena-run-kumotabular-05102026`;
  AutoGluon worktree `../autogluon-run-kumotabular-05102026` at master `88d33ba6`
- **Validation protocol:** BeyondArena's official protocol (`8x1+tiny5x5<=500+task-specific+adapt-classes`), asserted by
  `BeyondArenaContext`
- **Purpose:** Rerun of the three sizes from scratch on the final wrapper: SDM's cached fit and predict (#636), the
  KV cache only for the refit model (#641), the cache saved beside `model.pkl` without pinned-block rounding (#644),
  sdm `98f61289` and Hub tag `v1.0.1` (`b2f5a9d6`, the `v1.0.0` checkpoints).
- **Notes:** SkyPilot pool `kumotab-0610` (64 spot RTX PRO 6000 workers, `g4-standard-48`, env `0e4a8ff6988e`),
  shared with the TabArena run `kumotabular_06102026` and queued behind it; venv `~/.venvs/tabarena_kumotabular_05102026`
  (torch 2.13.0+cu130). Two launches from one `setup`: the 552 items on tables above 10k training rows with a 16 h fit
  limit (`gpu_16h`, a recorded deviation from the 4 h default) and the 5,448 others with the 4 h default (`gpu`); one
  item per bundle, `fake_memory_for_estimates=96`. Wall time 10:09 to 14:54 CEST; the last items were Large on
  `maps_router_eta_1m` and `home_credit_default_stability_1m` (about 4 h each) while the rest of the pool sat idle.
  One spot preemption restarted Large on `ieee_fraud_detection` r0f0. `micro_mass` Large r0f0 and r0f1 failed twice
  with a full worker disk while saving the refit model's KV cache (`kv_cache.pt`, about 100 GB, nearly all of it
  column-block caches: 500 processed columns x 16 members x 8 ECOC tasks for 20 classes). The first time the workers
  had cached other tables (92.9 GiB free); the second time, on fresh workers (`setup-retry`, pool `kumotab-0610b`), the
  bucket's weight cache still held the superseded `bd7fa122` snapshot next to `b2f5a9d6` and the workers pulled both
  (2.44 GB each). With the old snapshot deleted, a third launch on a fresh pool (`kumotab-0610c`) passed with 95.2 to
  95.5 GiB free, about 1 GiB of headroom. Result: 6,000 of 6,000. Processed and uploaded as suite
  `beyondarena-2026-10-06` (`beyond_kumo_tabular_metadata`, `beyond_kumo_tabular_medium_metadata`,
  `beyond_kumo_tabular_small_metadata` in `contexts/beyondarena/methods.py`), `verified=True`. On `core2k` (40
  methods): Kumo-Tabular #1 Elo 1427, Kumo-Tabular-Medium #3 1376, Kumo-Tabular-Small #5 1320.

```python
from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import BeyondArenaContext
from tabflow_slurm import BeyondArenaResourcesSetup, ModelJob, PathSetup, SkyPilotSetup, TabArenaBenchmarkPlan

MODELS = ("Kumo-Tabular", "Kumo-Tabular-Medium", "Kumo-Tabular-Small")
path_setup = PathSetup(
    workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
    python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_kumotabular_05102026/bin/python",
)


def job(name, tasks, time_limit):
    return ModelJob(
        models=[(model, 0) for model in MODELS],
        name=name,
        resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": time_limit},
        tasks=TaskSubset(subset=tasks),
    )


# setup: two launches on the TabArena run's pool
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_kumotabular_core2k_06102026",
    model_jobs=[
        job("gpu_16h", ["core2k", "medium|large"], 16 * 3600),
        job("gpu", ["core2k", "!medium", "!large"], 4 * 3600),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=path_setup,
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=64, use_pool=True, pool_name="kumotab-0610",
        api_server_endpoint="http://skypilot-api:46580",
    ),
).setup_jobs()
# setup-retry: the missing micro_mass items on a fresh pool (run twice, pools kumotab-0610b and kumotab-0610c)
TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_kumotabular_core2k_06102026",
    model_jobs=[
        ModelJob(
            models=[(model, 0) for model in MODELS],
            name="gpu_retry",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 4 * 3600},
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"], dataset_names=["micro_mass"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=path_setup,
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1, workers=2, use_pool=True, pool_name="kumotab-0610c",
        api_server_endpoint="http://skypilot-api:46580",
    ),
).setup_jobs()
```

## 2026-10-06 — kumotabular_06102026

- **Model(s):** Kumo-Tabular, Kumo-Tabular-Medium, Kumo-Tabular-Small (default config only) on the full TabArena-v0.1
  task set, 2,448 items
- **Git SHA:** `a98c3381` (`kumo-tabular`, PR #625) in the detached worktree `../tabarena-run-kumotabular-05102026`;
  AutoGluon worktree `../autogluon-run-kumotabular-05102026` at master `88d33ba6`
- **Validation protocol:** `8x1`
- **Purpose:** Rerun of the three sizes from scratch on the final wrapper (#636, #641, #644, sdm `98f61289`, Hub tag
  `v1.0.1`), for the upload; replaces the unhosted runs `kumotabular_28092026` and `kumotabular_01102026`.
- **Notes:** SkyPilot pool `kumotab-0610` (64 spot RTX PRO 6000 workers, `g4-standard-48`, env `0e4a8ff6988e`); venv
  `~/.venvs/tabarena_kumotabular_05102026` (torch 2.13.0+cu130), its sdm reinstalled at `98f61289` and the bucket's
  Kumo weight manifests re-seeded at `b2f5a9d6` before this setup. One item per bundle, `fake_memory_for_estimates=96`.
  A TabArena-Lite trial (`kumotabular_lite_05102026`, 153 items, 2026-10-05) passed first. Launched 10:04 CEST;
  2,446 items were done by 10:50. Two Large items lost their spot workers and sat in RECOVERING while the BeyondArena
  launches held every worker; both jobs were cancelled. `credit-g` r7f1 had already uploaded its result, and
  `kddcup09_appetency` r2f2 ran on a separate 2-worker pool (`setup-retry`, `kumotab-0610r`) and finished at 11:24.
  Result: 2,448 of 2,448. Processed and uploaded as suite `tabarena-2026-10-06` (`kumo_tabular_method_metadata`,
  `kumo_tabular_medium_method_metadata`, `kumo_tabular_small_method_metadata` in `models/kumo_tabular/info.py`),
  `verified=True`. Full leaderboard (100 methods): Kumo-Tabular #1 Elo 1957, Kumo-Tabular-Medium #3 1898,
  Kumo-Tabular-Small #6 1795.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)


def plan(pool_name, workers):
    return TabArenaV0pt1BenchmarkPlan(
        benchmark_name="kumotabular_06102026",
        model_jobs=[
            ModelJob(
                models=[(model, 0) for model in ("Kumo-Tabular", "Kumo-Tabular-Medium", "Kumo-Tabular-Small")],
                name="gpu",
                resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
            ),
        ],
        task_subset=TaskSubset(),
        path_setup=PathSetup(
            workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
            python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_kumotabular_05102026/bin/python",
        ),
        experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
        resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
        scheduler_setup=SkyPilotSetup(
            bundle_size=1, workers=workers, use_pool=True, pool_name=pool_name,
            api_server_endpoint="http://skypilot-api:46580",
        ),
    )


plan("kumotab-0610", 64).setup_jobs()  # setup
plan("kumotab-0610r", 2).setup_jobs()  # setup-retry: the one missing item after the two preempted jobs were cancelled
```

## 2026-09-28 — beyondarena_linear_24092026 (core2k extension)

- **Model(s):** Linear (`LinearModel`), default config plus 200 random configs (201 per split) on the 1,503 BeyondArena
  `core2k` splits outside `core`, 302,103 items, plus a retry of the 8 `home_credit_default_stability_1m` core configs
- **Git SHA:** `47755216` (main, for the `core2k` subset from #615) in the detached worktree
  `../tabarena-run-linear-core2k-28092026`; AutoGluon worktree `../autogluon-run-linear-24092026` at master `ebae7ae9`
  (includes the L1 fix, autogluon #5933), the same AutoGluon as the `core` run
- **Validation protocol:** BeyondArena's official protocol, asserted by `BeyondArenaContext`
- **Purpose:** Extend the Linear rerun for issue #598 from `core` to `core2k`, reusing the `core` run's benchmark name
  so its 101,899 results are skipped by the cache check.
- **Notes:** SLURM partition `cpun416mtspotinteractive` (n4-standard-16 spot, 16 vCPU, 64 GB), run venv
  `~/.venvs/tabarena_linear_core2k_28092026` built from the `core` run's frozen requirements with both worktrees
  editable. The commits between the `core` run (`a37a5ca7` + `7e0960bc`) and `47755216` do not touch Linear fits: #612
  does nothing with `use_pca=False` and #611 only renames the recorded rmse metric. Two arrays from one `setup`:
  2,420 single-item tasks for the slowest tables (`ieee_fraud_detection`, `sdss_17`, `kdd_cup_09_appetency`,
  `anes_voting_2026`, `home_credit_default_stability_1m`; 24 h SLURM limit) at 100 concurrent (1219104) and
  14,985 bundles of 20 at 200 concurrent (1219105), raised to 290 once the first array drained. Failures: 21
  tasks killed by SIGTERM (spot nodes lost, often within seconds of the start), two items hit Ray's "node timed out
  during startup", and many tasks sat in `launch failed requeued held` until `scontrol release` (once leaving the
  single-item array at 9 running tasks). slurmctld socket timeouts made `slurm_progress.sh` report DONE on an empty
  `squeue`. The last 9 `kick` bundles (about 28 min per item) were cancelled and their items, with every other
  missing one, relaunched as 384 single-item tasks (`setup-relaunch`, `ModelJob` name `cpu_relaunch`, 1237619) that
  excluded `home_credit_default_stability_1m` while its 8 configs still ran. Eval post-processing ran the 122 GB
  head node out of memory with 16 Ray workers; `num_cpus=6` fixed it. About 5,100 node-hours in total (estimate
  before launch: 3,400 to 4,200). The 8 `home_credit_default_stability_1m` configs need 20 to 24 h each on
  these nodes, so spot preemptions restarted several from scratch: 4 finished in the first array, r41 hit the 24 h
  limit and was rerun alone with a 48 h limit (`setup-home-credit-48h`, 1239171, 18.9 h), r120 finished after a
  restart, r138 finished at 20 h, and r5 hit the 24 h limit and finished on an on-demand copy on `cpuhigh32` (c4,
  16 CPUs, 1239864; 8.6 h, so its fit time is from a faster machine type than every other item). Result: 404,010 of
  404,010 items (`core` + `core2k`), including the 8 configs missing from the `core` upload. Reprocessed and
  re-uploaded as the existing suite `beyondarena-2026-09-24` (`beyond_linear_2026_09_metadata`), processed on an
  on-demand `cpuhigh32` node with 6 Ray workers; its HPO-trajectory step ran separately on `cpuhighmem96mt` with 40
  workers (57 min), since 6 workers would have run past the 12 h job limit. 5 `Not close TEST` warnings
  (`sat11_hand_algo_runtime` 4, `early_learning_predictors` 1; at most 0.102 percent of a split's test rows).
  On `core2k` (40 methods): Linear [Rerun] tuned + ensemble #33 Elo 905, tuned #37 Elo 866, default #40 Elo 793.

```python
from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import BeyondArenaContext
from tabflow_slurm import BeyondArenaResourcesSetup, GCPSlurmSetup, ModelJob, PathSetup, TabArenaBenchmarkPlan

path_setup = PathSetup(
    workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
    python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_linear_core2k_28092026/bin/python",
)
common = dict(
    benchmark_name="beyondarena_linear_24092026",
    task_subset=TaskSubset(subset=["core2k"]),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=path_setup,
    resources_setup=BeyondArenaResourcesSetup(),
)
SLOW_DATASETS = [
    "ieee_fraud_detection-5e0af5cbbb73",
    "sdss_17-3d9b16fdea21",
    "kdd_cup_09_appetency-72d0143e7c3d",
    "anes_voting_2026-58a0e941922e",
    "home_credit_default_stability_1m-e56e2cf55fa2",
]
# setup: the main launch (two arrays: size-1 and size-20 bundles)
TabArenaBenchmarkPlan(
    model_jobs=[ModelJob(models=("LinearModel", 200), name="cpu")],
    context=BeyondArenaContext(),
    scheduler_setup=GCPSlurmSetup(
        cpu_partition="cpun416mtspotinteractive", bundle_size=20,
        bundle_size_per_dataset=dict.fromkeys(SLOW_DATASETS, 1), array_job_limit=300, time_limit_overhead=20,
        large_dataset_n_samples=None, large_dataset_n_features=None,
    ),
    **common,
).setup_jobs()
# setup-relaunch: every missing item except the still-running home_credit configs, one item per task
context = BeyondArenaContext()
datasets = sorted({t.dataset_name for t in context.task_metadata_collection._tasks} - {"home_credit_default_stability_1m"})
TabArenaBenchmarkPlan(
    model_jobs=[
        ModelJob(
            models=("LinearModel", 200), name="cpu_relaunch",
            tasks=TaskSubset(subset=["core2k"], dataset_names=datasets),
        )
    ],
    context=context,
    scheduler_setup=GCPSlurmSetup(
        cpu_partition="cpun416mtspotinteractive", bundle_size=1, array_job_limit=300, time_limit_overhead=20,
        large_dataset_n_samples=None, large_dataset_n_features=None,
    ),
    **common,
).setup_jobs()
# setup-home-credit-48h: the home_credit configs still missing, 48 h SLURM limit; only the index of r41 was submitted
# (the others were still running), and later r5 and r138 as on-demand copies on --partition=cpuhigh32
TabArenaBenchmarkPlan(
    model_jobs=[
        ModelJob(
            models=("LinearModel", 200), name="cpu_home_credit_48h",
            tasks=TaskSubset(subset=["core2k"], dataset_names=["home_credit_default_stability_1m"]),
        )
    ],
    context=BeyondArenaContext(),
    scheduler_setup=GCPSlurmSetup(
        cpu_partition="cpun416mtspotinteractive", bundle_size=1, array_job_limit=300, time_limit_overhead=44,
        large_dataset_n_samples=None, large_dataset_n_features=None,
    ),
    **common,
).setup_jobs()
```

---

## 2026-09-24 — beyondarena_linear_24092026

- **Model(s):** Linear (`LinearModel`), default config plus 200 random configs (201 per split) on the BeyondArena
  `core` protocol, 101,907 items
- **Git SHA:** `a37a5ca7` (main) plus the runner thread fix `7e0960bc` (PR #614, merged), in the detached worktree
  `../tabarena-run-linear-24092026`; AutoGluon worktree `../autogluon-run-linear-24092026` at master `ebae7ae9`
  (includes the L1 fix, autogluon #5933)
- **Validation protocol:** BeyondArena's official protocol, asserted by `BeyondArenaContext`
- **Purpose:** Rerun Linear for issue #598: AutoGluon's `LinearModel` fit every L1 classification config with L2.
  Replaces the hosted `beyond_iid_benchmark_2026` Linear (26 configs on every split) with 201 configs on `core`.
  Processed and uploaded as suite `beyondarena-2026-09-24` (`beyond_linear_2026_09_metadata`).
- **Notes:** SLURM partition `cpun416mtspotinteractive` (n4-standard-16 spot, 16 vCPU, 64 GB), run venv
  `~/.venvs/tabarena_linear_24092026` with both worktrees editable (another session switched the shared
  `../autogluon` checkout mid-run on the first launch, so the run was moved to pinned worktrees). Bundle size 10 with
  the large-dataset rule off (one array), 150 concurrent tasks next to the TabArena run, raised to 300 once that
  finished. Relaunches: after the thread fix (all earlier results discarded), `setup-bigmem` for
  `maps_router_eta_1m` (AutoGluon estimated 59.5 GB per fit against 48.7 GB usable, so its 201 items ran with
  `fake_memory_for_estimates=96`; the folds then fit one at a time on 16 CPUs), and `setup-tail` (the last 385 items
  as single-item tasks with a 24 h SLURM limit). 8 `home_credit_default_stability_1m` configs are missing: they ran
  for up to 24 h against the 4 h config limit, which AutoGluon's LinearModel does not enforce, and were stopped as
  time-limit failures. Slowest tables: `home_credit_default_stability_1m` (about 3.2 h per item, as in the hosted
  suite), `ieee_fraud_detection` (median 3.1 h), `pva_revenue_prediction_kddcup98` L1 (about 3.4 h). Result:
  101,899 of 101,907 items. Joint leaderboard against the hosted Linear on `core`: default Elo 789 vs 791, tuned 874
  vs 847, tuned + ensemble 912 vs 883; the tuned gain mixes the L1 fix with the larger search (201 vs 26 configs).

```python
from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import BeyondArenaContext
from tabflow_slurm import BeyondArenaResourcesSetup, GCPSlurmSetup, ModelJob, PathSetup, TabArenaBenchmarkPlan

path_setup = PathSetup(
    workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
    python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_linear_24092026/bin/python",
)
common = dict(
    benchmark_name="beyondarena_linear_24092026",
    task_subset=TaskSubset(subset=["core"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=path_setup,
    resources_setup=BeyondArenaResourcesSetup(),
)
# setup: the main launch
TabArenaBenchmarkPlan(
    model_jobs=[ModelJob(models=("LinearModel", 200), name="cpu")],
    scheduler_setup=GCPSlurmSetup(
        cpu_partition="cpun416mtspotinteractive", bundle_size=10, array_job_limit=150,
        large_dataset_n_samples=None, large_dataset_n_features=None,
    ),
    **common,
).setup_jobs()
# setup-bigmem: maps_router_eta_1m with a 96 GB memory budget reported to AutoGluon
TabArenaBenchmarkPlan(
    model_jobs=[
        ModelJob(
            models=("LinearModel", 200), name="cpu_bigmem", resources={"fake_memory_for_estimates": 96},
            tasks=TaskSubset(subset=["core"], dataset_names=["maps_router_eta_1m"]),
        )
    ],
    scheduler_setup=GCPSlurmSetup(
        cpu_partition="cpun416mtspotinteractive", bundle_size=10, array_job_limit=150,
        large_dataset_n_samples=None, large_dataset_n_features=None,
    ),
    **common,
).setup_jobs()
# setup-tail: every missing item as its own task
TabArenaBenchmarkPlan(
    model_jobs=[ModelJob(models=("LinearModel", 200), name="cpu")],
    scheduler_setup=GCPSlurmSetup(
        cpu_partition="cpun416mtspotinteractive", bundle_size=1, array_job_limit=300, time_limit_overhead=20,
        large_dataset_n_samples=None, large_dataset_n_features=None,
    ),
    **common,
).setup_jobs()
```

---

## 2026-09-24 — linear_24092026

- **Model(s):** Linear (`LinearModel`), default config plus 200 random configs (201 per split) on all 816 TabArena
  splits, 164,016 items
- **Git SHA:** `a37a5ca7` (main) plus the runner thread fix `7e0960bc` (PR #614, merged), in the detached worktree
  `../tabarena-run-linear-24092026`; AutoGluon worktree `../autogluon-run-linear-24092026` at master `ebae7ae9`
  (includes the L1 fix, autogluon #5933)
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** Rerun Linear for issue #598: AutoGluon's `LinearModel` fit every L1 classification config with L2.
  Replaces the hosted suite `tabarena-2025-10-20`. Processed and uploaded as suite `tabarena-2026-09-24`
  (`lr_2026_09_method_metadata`).
- **Notes:** SLURM partition `cpun416mtspotinteractive` (n4-standard-16 spot, 16 vCPU, 64 GB), run venv
  `~/.venvs/tabarena_linear_24092026` with both worktrees editable, bundle size 10, 150 concurrent tasks next to the
  BeyondArena run. Two false starts, both discarded: the first launch imported the shared `../autogluon`, which another
  session switched to a work-in-progress branch mid-run; the second ran under the runner's exported
  `OMP/MKL/OPENBLAS_NUM_THREADS=16`, which every Ray fold worker inherited (8 folds x 16 BLAS threads on 16 cores), so
  L1 fits took up to 4,400 s instead of seconds. Fixed in #614 and relaunched (array 1189859, relaunch of 185
  preempted items 1217901). No item failed; `launch failed requeued held` tasks needed `scontrol release`. Result:
  164,016 of 164,016 items, processed with 11 `Not close TEST` warnings (diamonds, physiochemical_protein,
  superconductivity; at most 0.014 percent of a split's test rows). Joint leaderboard against the hosted suite (all
  subsets): default Elo 852 vs 852, tuned 947 vs 930, tuned + ensemble 990 vs 958; binary tuned + ensemble 1085 vs
  1051, multiclass 1043 vs 980, regression 487 vs 488. Median train time per 1K rows: default 2.6 s vs 1.2 s, tuned
  1175 s vs 238 s (L1 classification now runs `saga`, single-threaded and slow on wide tables).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="linear_24092026",
    model_jobs=[ModelJob(models=("LinearModel", 200), name="cpu")],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_linear_24092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(cpu_partition="cpun416mtspotinteractive", bundle_size=10, array_job_limit=150),
)
plan.setup_jobs()
```

---

## 2026-09-25 — beyondarena_tfms_22092026 (core2k extension)

- **Model(s):** the nine models of the 2026-09-22 entry below (default config only, `NUM_CONFIGS=0`), same size scopes
  (TabPFN-3.5, TabPFN-3.5-Fast and Causilo on every dataset; LimiX-2, TabFM, EXAONE-Tabular, RealTabPFN-v2.5,
  TabDPT-1.3 and TabSwift on `!large`) and time limits (16 h on medium and large datasets, 4 h on tiny and small ones)
- **Git SHA:** main `290bc251` (after #611, #612, #614 and #615) for launch 1; branch `fix/exaone-expandable-segments`
  at `5d6e8e12` for the tail relaunch and at `f7eb3020` for the EXAONE-Tabular rerun; editable AutoGluon
  `../autogluon` at `62f92309`
- **Validation protocol:** BeyondArena's official protocol, asserted by `BeyondArenaContext`
- **Purpose:** Extend the 2026-09-22 run from the `core` protocol (507 splits) to `core2k`, the 2,000-split cost-weighted
  allocation of #615 (497 of the core splits plus 1,503 new ones over the same 142 datasets). Same `benchmark_name`,
  so the cache check re-approved only the missing items; the core results of 2026-09-22 are reused.
- **Notes:** 13,491 new items (`gpu_16h` 318, `gpu_16h_le100k` 600, `gpu` 12,573), 17,862 results in total (2,010 per
  all-size model, 1,972 per `!large` model; the 10 core splits outside core2k are kept). The reused core results predate
  #612 (text-embedding preprocessing) and #614 (thread variables, fit timing); the new ones ran after both. Run venv
  `~/.venvs/tabarena_beyondarena_core2k_25092026`: the shared `tabarena_10082026` had drifted after the 2026-09-22 run
  (tabpfn 9.0.0 to 8.4.0, tabdpt 1.3.1 to 1.2.0, editable AutoGluon re-pointed to another checkout), so the new venv
  installs the frozen pins of that run's last launch (bucket env `fa539d8f9f83`, `--no-deps` because LimiX pins
  torch 2.9.1) plus editable `../tabarena` and `../autogluon`. SkyPilot pools (`--scheduler skypilot-pool`, spot
  `g4-standard-48`, RTX PRO 6000 96 GB, `fake_memory_for_estimates=96`, bundle size 1): launch 1 on
  `tabarena-beyondarena-tfms-core2k-25092026` (64 workers, env `655f1fd83658`), the `gpu` group also on a second
  64-worker pool `...-b` added at 10:50 UTC on the same claim queue (resizing the first pool would have replaced its
  workers and restarted the running fits); pool 1 was taken down with 5 LimiX-2 fits running (about 57 idle workers)
  and pool `-b` with 1, and those 6 were rerun on `...-tail` (7 workers, env `83dfe0a77076`) together with the EXAONE
  fits below. Launch 1 ran 07:05 to 13:30 UTC; the tail ended 21:08 UTC (one santander LimiX-2 fit preempted and
  restarted, 4.6 h). Failures: EXAONE-Tabular on `california_house_prices_2020` r1 and r2 ran out of CUDA memory (33 to
  43 GiB reserved but unallocated). With expandable segments (`5d6e8e12`, Mitra-v2's `configure_cuda_allocator` moved to
  `tabarena.models.warmup`) r1 passed (3,740 s) and r2 crawled on its first fold until `TimeLimitExceeded`: the temporal
  split grows the training set per repeat (10,382 / 20,764 / 31,146 rows x 657 regression columns), and r2's 20.5M
  in-context cells are the only split up to 100k rows above 10M (classification keeps at most 100 columns). `f7eb3020`
  caps the support set at `max_support_cells=14M` (seeded `support_row_limit` subsample); r2 passed with it (5,600 s,
  pool `...-exaone`, env `3589be1526ea`), and no other result is affected. Uploaded 2026-09-25 to the existing suite
  `beyondarena-2026-09-22` (all nine methods re-processed and re-uploaded; registration unchanged). Eval on core2k
  (37 methods, Elo anchored at XGBoost default): TabPFN-3.5 1385, Causilo 1339, TabPFN-3.5-Fast 1330, LimiX-2 1285,
  TabFM 1278, EXAONE-Tabular 1255, RealTabPFN-v2.5 1150, TabDPT-1.3 1129, TabSwift 1052; on `!large` (120 datasets,
  1,962 tasks, no imputation) TabPFN-3.5 1452, Causilo 1422, LimiX-2 1418, TabFM 1408, TabPFN-3.5-Fast 1406,
  EXAONE-Tabular 1375, RealTabPFN-v2.5 1236, TabDPT-1.3 1209, TabSwift 1115. The core leaderboard reproduces the
  2026-09-24 eval exactly.

```python
plan = TabArenaBenchmarkPlan(
    benchmark_name="beyondarena_tfms_22092026",
    model_jobs=[
        ModelJob(
            models=[(m, 0) for m in ("TabPFN-3.5", "TabPFN-3.5-Fast", "Causilo")],
            name="gpu_16h",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "medium|large"]),
        ),
        ModelJob(
            models=[(m, 0) for m in ("LimiX-2", "TabFM", "EXAONE-Tabular", "RealTabPFN-v2.5", "TabDPT-1.3", "TabSwift")],
            name="gpu_16h_le100k",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 16 * 3600},
            tasks=TaskSubset(subset=["core2k", "medium"]),
        ),
        ModelJob(
            models=[(m, 0) for m in ("TabPFN-3.5", "TabPFN-3.5-Fast", "Causilo", "LimiX-2", "TabFM",
                                     "EXAONE-Tabular", "RealTabPFN-v2.5", "TabDPT-1.3", "TabSwift")],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 4 * 3600},
            tasks=TaskSubset(subset=["core2k", "!medium", "!large"]),
        ),
    ],
    task_subset=TaskSubset(subset=["core2k"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_beyondarena_core2k_25092026/bin/python",
    ),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=64,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabarena-beyondarena-tfms-core2k-25092026",
        api_server_endpoint="http://skypilot-api:46580",
    ),
)
plan.setup_jobs()
```

## 2026-09-22 — beyondarena_tfms_22092026

- **Model(s):** TabPFN-3.5, TabPFN-3.5-Fast, Causilo, LimiX-2, TabFM, EXAONE-Tabular, RealTabPFN-v2.5, TabDPT-1.3,
  TabSwift (default config only, `NUM_CONFIGS=0`)
- **Git SHA:** `1bbb525a` (branch `beyondarena-tfms-22092026`, PR #610, on main `277a14a7`); editable AutoGluon
  `../autogluon` at `eeab9f95`
- **Validation protocol:** BeyondArena's official protocol (8x1, 5x5 at or below 500 training groups, task-specific
  inner splits), asserted by `BeyondArenaContext`
- **Purpose:** First BeyondArena-Core run of the current tabular foundation models in one shared environment, to find
  where each one fails on the larger and wider tables (VRAM, wrapper caps, time limits) and to add the sub-sampling
  guards the wrappers need.
- **Notes:** SkyPilot job pool `tabarena-beyondarena-tfms-22092026` (`--scheduler skypilot-pool`), 64 spot
  `g4-standard-48` workers (RTX PRO 6000, 96 GB; `fake_memory_for_estimates=96`), bundle size 1, shared API server
  `http://skypilot-api:46580`, bucket prefix `gs://p2or-sky-cache-eu-dev/lennart_priorlabs_ai/tabarena`, run venv
  `~/.venvs/tabarena_10082026` (Python 3.12, torch 2.13.0+cu130, tabpfn 9.0.0, tabpfn-extensions 0.6.3, causilo 1.0.2,
  tabdpt 1.3.1, LimiX 774aa3e1 with `--no-deps` plus nvtx, tabfm fbb66556, exaonetabular 8638e07d). Scope: the `core`
  protocol (507 items over 142 datasets); TabPFN-3.5, TabPFN-3.5-Fast and Causilo on every dataset, the other six on
  `["core", "!large"]` (at most 100k training rows, 475 items); 4371 items in total, all with a result.
  **Protocol deviation:** fit time limits of 16 h on the medium and large datasets (more than 10k training rows) and
  the BeyondArena default of 4 h on the tiny and small ones, following the LimiX-2 TabArena precedent
  (`limix2_17092026`). Three launches on one pool: `gpu_16h` (234 items), `gpu_16h_le100k` (276), `gpu` (3861);
  launch ids `beyondarena_tfms_22092026_gpu_16h-20260922-201401-b6d6`, `..._gpu_16h_le100k-20260922-201521-8e61`,
  `..._gpu-20260922-201628-548b`. TabFM and EXAONE-Tabular run at their upstream heads (same checkpoints; TabFM 1.0.1
  computes in bfloat16 by default and exposes `max_num_rows`; EXAONE's regression preset gained `feature_limit=1024`).
  Xiaomi-TabLDM was dropped before launch (a new release is expected). Fixes and relaunches during the run, each on
  a pool of its own because a pool's workers keep the environment they were built with: `setup-fix` (2026-09-23,
  pool `-fix`, 42 items: frame-based memory estimates for TabDPT-1.3 and RealTabPFN-v2.5, RealTabPFN's 2000-feature
  cap lifted, TabSwift float32 clip, LimiX-2 ARPACK fallback), `setup-fix2` (pool `-fix2`, 11 items: TabFM
  `max_num_rows` cell budget, LimiX-2 row-only cell budget; LimiX-2 still lost `wids` and `pva` to the 16 h limit),
  `setup-fix3` (pool `-fix3`, 7 items: LimiX-2 size caps, a table above 10M training cells cut to 500 columns, 30k
  rows and the cell cap, fixed 4096-row query batches; all passed, labour 5.1 h, wids 7.8 h, pva 9.1 h). Two pool
  re-applies with a smaller `workers:` count replaced every worker and restarted the running items from scratch
  (TabPFN-3.5 on maps_router and amex, RealTabPFN-v2.5 on pva). TabPFN-3.5 on the 1M-row tables took 6.7 to 9.6 h,
  3.1x to 4.6x the Fast checkpoint in every phase. Failures per model and dataset, cell counts and the guard analysis
  are in the PR body and in `tmp_scripts/beyondarena_tfms_22092026_failures.md` (not committed). Final eval (2026-09-24 05:20 CEST, `eval --scheduler skypilot-pool`, `BeyondArenaContext(only_valid_tasks=True)`, results imputed for the six models that skipped the large tables): on `core` TabPFN-3.5 Elo 1391 (rank 1 of 37), Causilo 1335 (2), TabPFN-3.5-Fast 1333 (3), LimiX-2 1278 (4), TabFM 1274 (5), EXAONE-Tabular 1253 (6), ahead of the hosted TabPFN-3 (1247); RealTabPFN-v2.5 1148 (17), TabDPT-1.3 1130 (18), TabSwift 1048 (24). On the `!large` slice every model ran (120 datasets, 475 tasks, no imputation): TabPFN-3.5 1457, Causilo 1416, LimiX-2 1408, TabPFN-3.5-Fast 1407, TabFM 1402, EXAONE-Tabular 1372, RealTabPFN-v2.5 1233, TabDPT-1.3 1211, TabSwift 1109. Elo is anchored at XGBoost (default) = 1000; imputation uses RandomForest (default). Uploaded as suite `beyondarena-2026-09-22` (`tabarena.contexts.beyondarena.methods`, `beyond_<model>_metadata`, unverified; TabPFN-3.5 and TabPFN-3.5-Fast verified on 2026-11-09, #718). Figures and per-split results for 16 subsets under `tmp_scripts/eval_output/beyondarena_tfms_22092026/subsets/`.

```python
BENCHMARK_NAME = "beyondarena_tfms_22092026"
WORKSPACE = "/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace"
PYTHON_PATH = "/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python"
POOL_NAME = "tabarena-beyondarena-tfms-22092026"
WORKERS = 64
API_SERVER_ENDPOINT = "http://skypilot-api:46580"

MODELS_ALL_SIZES = ("TabPFN-3.5", "TabPFN-3.5-Fast", "Causilo")
MODELS_UP_TO_100K = ("LimiX-2", "TabFM", "EXAONE-Tabular", "RealTabPFN-v2.5", "TabDPT-1.3", "TabSwift")
MODELS = MODELS_ALL_SIZES + MODELS_UP_TO_100K
NUM_CONFIGS = 0

TIME_LIMIT_DEFAULT = 4 * 3600  # BeyondArena's default, for the tiny and small datasets
TIME_LIMIT_LONG = 16 * 3600  # medium and large datasets

SMALL_DATA = ["core", "!medium", "!large"]  # 90 datasets, 429 splits
MEDIUM_DATA = ["core", "medium"]  # 30 datasets, 46 splits
MEDIUM_AND_LARGE_DATA = ["core", "medium|large"]  # 52 datasets, 78 splits

scheduler_setup = SkyPilotSetup(
    bundle_size=1,
    workers=WORKERS,
    secrets=("HF_TOKEN",),
    use_pool=True,
    pool_name=POOL_NAME,
    api_server_endpoint=API_SERVER_ENDPOINT,
)
gpu = {"num_gpus": 1, "fake_memory_for_estimates": 96}


def job(models: tuple[str, ...], name: str, tasks: list[str], time_limit: int) -> ModelJob:
    return ModelJob(
        models=[(model, NUM_CONFIGS) for model in models],
        name=name,
        resources={**gpu, "time_limit": time_limit},
        tasks=TaskSubset(subset=tasks),
    )


plan = TabArenaBenchmarkPlan(
    benchmark_name=BENCHMARK_NAME,
    model_jobs=[
        job(MODELS_ALL_SIZES, "gpu_16h", MEDIUM_AND_LARGE_DATA, TIME_LIMIT_LONG),
        job(MODELS_UP_TO_100K, "gpu_16h_le100k", MEDIUM_DATA, TIME_LIMIT_LONG),
        job(MODELS, "gpu", SMALL_DATA, TIME_LIMIT_DEFAULT),
    ],
    task_subset=TaskSubset(subset=["core"]),
    context=BeyondArenaContext(),
    experiment_bundle=BeyondArenaExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(workspace=WORKSPACE, python_path=PYTHON_PATH),
    resources_setup=BeyondArenaResourcesSetup(),
    scheduler_setup=scheduler_setup,
)
plan.setup_jobs()

# Relaunches (setup-fix / -fix2 / -fix3): the same plan restricted to the affected (model, dataset) pairs via
# ModelJob(tasks=TaskSubset(subset=["core"], dataset_names=[...]), ignore_cache=True for the guarded reruns),
# each on a fresh pool (POOL_NAME + "-fix", "-fix2", "-fix3").
```

## 2026-09-21 — tabdpt13_21092026

- **Model(s):** TabDPT-1.3 (default config only, `NUM_CONFIGS=0`, all 816 splits)
- **Git SHA:** `003f2a4d` (branch `add-tabdpt-1.3`, PR #576, rebased on main `83036084`); editable AutoGluon
  `../autogluon` at `eeab9f95`
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** First TabArena-v0.1 benchmark of TabDPT v1.3 (Layer6, `TabDPTv13Model`, a subclass of
  `TabDPTTurboModel` that pins `tabdpt1_3.safetensors` at `Layer6/TabDPT` revision `a5ca6e01`), the release that
  replaces TabDPT-Turbo as the installable TabDPT entry.
- **Notes:** SkyPilot job pool `tabarena-tabdpt13-21092026` (`--scheduler skypilot-pool`), 8 spot `g4-standard-48`
  workers (RTX PRO 6000, 96 GB; `fake_memory_for_estimates=96`), bundle size 1, shared API server, bucket prefix
  `gs://p2or-sky-cache-eu-dev/lennart_priorlabs_ai/tabarena`, env manifest `d80639a72f41`, run venv
  `~/.venvs/tabarena_10082026` (Python 3.12, torch 2.13.0+cu130). Extra dep: `tabdpt @ git+https://github.com/
  layer6ai-labs/TabDPT-inference.git@336ed08f`, the 1.3.0 release plus the separable `TabDPTEstimator._load_model`
  (layer6ai-labs/TabDPT-inference#79, merged 2026-09-21, no release yet) that the wrapper declares as its
  shared-weights loader; the install replaces tabdpt 1.2.0 (TabDPT-Turbo, superseded). The checkpoint (252 MB, public)
  was seeded into the bucket cache and loaded offline. Default 1 h time limit per config,
  `context_reduction="subsample"`, `clip_sigma=8`, `compile=False` (as Turbo). Launch `tabdpt13_21092026_gpu-20260921-154715-c613` (816 bundles,
  managed jobs 4800-4807) submitted 15:53 UTC once the first workers were READY; the 816 items ran from 15:54 to
  16:22 UTC (28 min on 8 workers), all eight jobs SUCCEEDED, 0 failed items, 0 recoveries; pool taken down 16:25 UTC.
  Warm-up audit `ok` for all 816 items (mean warm-up 1.8 s), no cold imports and no CUDA initialisation inside the
  timed fit or predict. The leaderboard labels the run by its config type (`TA-TABDPT-1.3 (default)`) until the
  method is hosted.
  Result (full task set, 97 entrants): TabDPT-1.3 #18, Elo 1517 (+55/-39), normalized score 0.409, improvability
  14.2%, between RealTabPFN-v2.5 (tuned, 1526) and RealTabPFN-v2.5 (default, 1499); subsets: binary #17/95 (1526,
  +71/-57), multiclass #21/95 (1505, +199/-107), regression #21/94 (1643, +192/-121); median time per 1K rows: train
  0.57 s, inference 0.176 s. TabDPT-Turbo (v1.2) sits at #22 (Elo 1431; 2.07 s / 0.182 s per 1K) and TabDPT v1.1
  tuned + ensembled at #23 (1430); in regression alone v1.1 tuned + ensembled (1706) and tuned (1655) stay ahead of
  1.3 (1643). Processed and hosted on r2 as suite `tabarena-2026-09-21` (`tabdpt_v13_method_metadata` in
  `models/tabdpt/info.py`, `validation_protocol="8x1"`, `config_default="TabDPT-1.3_c1_default_BAG_L1"`).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabdpt13_21092026",
    model_jobs=[
        ModelJob(
            models=("TabDPT-1.3", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),  # the full task set, all splits
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=8,
        use_pool=True,
        pool_name="tabarena-tabdpt13-21092026",
    ),
)
plan.setup_jobs()
```

---

## 2026-09-16 — rerun_ebm_catboost_16092026

- **Model(s):** ExplainableBM (EBM) and CatBoost, default plus 200 random configs (`NUM_CONFIGS="all"`, 201 configs
  per split, 164,016 items per model, 328,032 in total) on all 816 splits
- **Git SHA:** `f87f22d3` (main) plus the fixes of PR #584 on `benchmark/rerun-new-pipeline-16092026` (merged as
  `e53cc52c`); editable AutoGluon `../autogluon` master `957883c9`
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** Re-run the two hosted CPU tree boosters under the timing and warm-up pipeline (PR stack #539 to #546,
  AutoGluon #5919 to #5921) so their hosted train and inference times come from the same measurement as the
  foundation models re-run in `rerun_tfms_16092026`.
- **Notes:** Hardware `n4-standard-16` spot (16 vCPU, 64 GB) throughout, as SLURM partition `cpun416mtspotinteractive`
  and as SkyPilot pool workers (`cpus=16, memory=64, use_spot`; the shared API server's admin policy rejects a pinned
  instance type and spread the pool over `europe-west4` and `asia-northeast1`). `num_cpus=None` resolves to the node's
  16 vCPUs. The run alternated between the two schedulers as spot capacity moved: SLURM array 1156150 (bundle 12,
  stopped by the maintainer, slow), SkyPilot pools `tabarena-rerun-16092026-cpu` and `-cpu2` (600 workers each; both
  died of control-plane overload: SQLite locks and zombie `CANCELLING` jobs on the jobs controller, replica-manager
  assertion errors on the pool controller; the VMs had to be deleted with `gcloud`), pool `-cpu3` (250 workers, about
  160 to 215 alive under spot reclaims; CatBoost launch `cpu-20260917-073825-896d`, remainder
  `cpu_catboost_rest-20260918-004301-ef34`, EBM tail `cpu_ebm_tail_sky-20260918-033957-17c3`) and SLURM arrays
  1159855, 1162259, 1162810 (EBM, superseded by a clean restart), 1166154 (EBM, all remaining items, bundle 12) and
  1169391 (EBM, the last 2,808 items, bundle 4). Every hand-over between schedulers was a cache-aware `setup` after
  cancelling the other side, so no item was fitted twice on purpose (a handful straddling a dataset boundary may
  have been). Infrastructure lessons went into the `benchmark-model` skill and PR #584: one array per run,
  `scontrol release` for tasks parked as `launch failed requeued held`, no pulls into a checkout that SLURM imports
  live, a SLURM `setup` does not sync the bucket (sync before mixing schedulers), stuck `RECOVERING` pool jobs hold
  their claims until cancelled, a worker's per-item scratch must stay under a short path (Unix socket limit hit by
  EBM's multiprocessing and Ray). Spot preemption was heavy (about 510 SLURM requeues); 5 items failed for reasons
  other than preemption (a registry import during a branch update) and were refit by the follow-up setup. Result:
  CatBoost 164,016 results, no failed item; processed and uploaded as suite `tabarena-2026-09-16` in PR #584 with
  Elo identical to the July suite (default 1378, tuned 1407, tuned + ensembled 1419), but the median train time per
  1K rows rose from 5.88 to 8.68 s (default) and 1346 to 2081 s (tuned). NOT HOSTED in the end: the maintainer
  reverted the collection to the July suite `tabarena-2026-07-13` and the r2 artifacts were deleted again (follow-up
  PR), because the two runs' fit times are not comparable until it is settled which CPU count the tree boosters
  should be timed with (the 16 vCPUs of an n4-standard-16 are 8 physical cores) and on which hardware the July
  suite ran. EBM: 164,016 results, no failed item, finished 2026-09-18 17:20 UTC; processed with 17 `Not close TEST` warnings (superconductivity and physiochemical_protein, 0.007 to 0.028 percent of the test rows of one bagged config each, float rounding in the re-aggregated bag predictions). Joint leaderboard of the run's eval: default Elo 1188, tuned 1219, tuned + ensembled 1256; median train time per 1K rows 10.70 s (default) and 2674 s (tuned) against 6.67 s and 1711 s in the July suite, the same 1.5 to 1.6 times slowdown as CatBoost; median predict time unchanged. Also not hosted, for the same reason; its upload was stopped and removed. The raw results of both models stay in the workspace (`output/rerun_ebm_catboost_16092026/data`) for the timing investigation. About 3,900 node-hours of n4-standard-16 across both models.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

MODELS = ("ExplainableBM", "CatBoost")
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="rerun_ebm_catboost_16092026",
    model_jobs=[
        ModelJob(models=[(model, "all") for model in MODELS], name="cpu"),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_rerun_16092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    # SLURM launches (the EBM arrays; bundle_size=4 for the final 2,808 heavy items):
    scheduler_setup=GCPSlurmSetup(cpu_partition="cpun416mtspotinteractive", bundle_size=12, array_job_limit=300),
    # SkyPilot launches (CatBoost and the EBM tail) used instead:
    # scheduler_setup=SkyPilotSetup(bundle_size=20, workers=250, cpu_cpus="16", cpu_memory="64", use_pool=True,
    #                               pool_name="tabarena-rerun-16092026-cpu3", api_server_endpoint="http://skypilot-api:46580"),
)
plan.setup_jobs()
# Relaunches under the same benchmark name scoped with ModelJob(models=[(model, "all")], tasks=TaskSubset(dataset_names=[...]))
# when a dataset group moved between the schedulers.
```

---

## 2026-09-17 — rerun_tabpfn35_17092026

- **Model(s):** TabPFN-3.5 and TabPFN-3.5-Fast (default config only, `NUM_CONFIGS=0`, all 816 splits each)
- **Git SHA:** `4f6dc780` (branch `benchmark/rerun-new-pipeline-16092026`, PR #584), editable AutoGluon
  `../autogluon` master `957883c9`
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** Re-time the fits of run `tabpfn35_17092026` (suite `tabarena-2026-09-17`, entry below) after dropping
  `n_preprocessing_jobs=num_cpus` from the wrapper. Starting tabpfn's preprocessing worker pool cost a fixed 15 to
  20 s per fit, so the hosted fit times carried that constant (no TabPFN-3.5 fit under 16.0 s per split, no Fast
  fit under 20.2 s, against 2.2 s for TabPFN-3 whose wrapper passes `n_jobs`, which tabpfn ignores). Inference
  and the predictions were never affected.
- **Notes:** SkyPilot job pool `tabarena-tabpfn35-fix-17092026` (`--scheduler skypilot-pool`), 32 spot
  `g4-standard-48` workers (RTX PRO 6000, 96 GB; `fake_memory_for_estimates=96`), bundle size 1, both models in one
  `ModelJob` (1632 items), shared API server `http://skypilot-api:46580`, run venv
  `~/.venvs/tabarena_tabpfn35_17092026` (Python 3.12, torch 2.14.0+cu130, tabpfn 9.0.0, editable AutoGluon).
  Launch `rerun_tabpfn35_17092026_gpu-20260917-203001-791c` (managed jobs 4218-4249); pool created 20:34 UTC, jobs
  launched 20:46 after a head-node restart, all 1632 items done by 21:14 (no failed item); pool taken down 21:20.
  Both checkpoints seeded from the head node's `~/.cache/tabpfn` (`offline_weights=True`). Per split against the
  flawed run: median fit 17.0 s to 2.2 s (TabPFN-3.5) and 21.2 s to 0.9 s (Fast), identical `metric_error` on every
  split (same seeds), inference within 0.01 s. Result (full task set, joint leaderboard with the hosted rows): Elo
  and normalized error identical to the hosted entries (TabPFN-3.5 1868, 0.161; Fast 1774, 0.252); median train
  time per 1K rows 5.67 to 1.84 s and 5.80 to 0.72 s, median predict time unchanged (0.47 s and 0.15 s). Processed
  and uploaded as suite `tabarena-2026-09-17-fix` (`tabpfn_3_5_method_metadata`, `tabpfn_3_5_fast_method_metadata`
  switched in place; r2 `cache/artifacts/tabarena-2026-09-17-fix/methods/<Method>/`); the `tabarena-2026-09-17`
  artifacts were deleted from r2.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

MODELS = ("TabPFN-3.5", "TabPFN-3.5-Fast")
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="rerun_tabpfn35_17092026",
    model_jobs=[
        ModelJob(
            models=[(model, 0) for model in MODELS],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_tabpfn35_17092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabarena-tabpfn35-fix-17092026",
        api_server_endpoint="http://skypilot-api:46580",
    ),
)
plan.setup_jobs()
```

---

## 2026-09-17 — limix2_17092026

- **Model(s):** LimiX-2 (default config only, `NUM_CONFIGS=0`, all 816 splits)
- **Git SHA:** `952dfdf0` (branch `limix_2`, PR #575, stacked on PR #584's `benchmark/rerun-new-pipeline-16092026` at
  `3040a65d`); editable AutoGluon `../autogluon` at `4db475bf` (master `957883c9` plus the `get_info` fix of
  autogluon/autogluon#5925, merged upstream 2026-09-17)
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** Maintainer re-run of the LimiX-2 submission (Stable AI, 400M-parameter in-context foundation model,
  PR #575, LimiX inference commit `774aa3e1`, checkpoint `stable-ai/LimiX-2` revision `20c07a07`) on the full TabArena task set.
- **Notes:** SkyPilot job pool `tabarena-limix2-17092026` (`--scheduler skypilot-pool`), 64 spot `g4-standard-48`
  workers (RTX PRO 6000, 96 GB; `fake_memory_for_estimates=96`), bundle size 1, shared API server
  `http://skypilot-api:46580`, bucket prefix `gs://p2or-sky-cache-eu-dev/lennart_priorlabs_ai/tabarena`, run venv
  `~/.venvs/tabarena_10082026` (Python 3.12, torch 2.13.0+cu130, `LimiX @ git+...@774aa3e1` installed with `--no-deps`
  plus `nvtx`, since the package pins torch 2.9.1). **Protocol deviation:** two `ModelJob`s with longer time limits than
  the 1 h default, `time_limit=2h` for 42 datasets (`gpu`, 735 items) and `time_limit=8h` for the nine large or wide
  datasets the authors named (`gpu_8h`, 81 items: APSFailure, Bioresponse, customer_satisfaction_in_airline,
  Diabetes130US, GiveMeSomeCredit, hiva_agnostic, kddcup09_appetency, QSAR-TID-11, SDSS17), following the TabFM
  precedent of `rerun_tfms_16092026`; an in-context model has no early stopping, so the budgets only decide whether an
  item completes. Three launches were needed. Launch 1 (13:25 UTC, env `54b9527da02c`, tabarena `441b9980`): every
  finished item failed in `post_evaluate` because the refit child's pickle raised `Can't get local object
  'RebalanceFeatureDistribution._set.<locals>.<lambda>'` (LimiX built its `power` preprocessing members from lambdas
  at their first transform, inside predict) and `BaggedEnsembleModel.get_info` summed the resulting `None` memory size
  (`TypeError`); fixed upstream in AutoGluon (autogluon/autogluon#5925) and in LimiX (`774aa3e1`, static methods with
  identical bodies, predictions unchanged). Launch 2 (14:50 UTC, env `92fb22b79e87`) ran on a rolled pool whose 30
  leftover version-1 workers still failed; the 183 items that finished on version-2 workers were kept. Launch 3
  (15:27 UTC, env `b136cf77d8a7`, pool recreated after `pool down`): `limix2_17092026_gpu-20260917-151555-b699`
  (552 bundles, managed jobs 4007-4070, done 16:45 UTC) and `limix2_17092026_gpu_8h-20260917-151805-d1cb` (81 bundles,
  jobs 3943-4006 plus 4217; the last item, an APSFailure split, finished 23:40 UTC; APSFailure takes about 3.25 h per split, so the whole 8h group ran about 8 h on the 64-worker pool). Two APSFailure claims were orphaned when
  SkyPilot "recovered" their jobs after controller status-check timeouts and the recovered worker did not recognise
  its own claims (fixed in #587); the claim objects were deleted and one more job launched. Warm-up audit `ok` for
  every item (mean warm-up 4.1 s), no cold imports or CUDA initialisation in the timed sections. Result (full task
  set, 96 entrants): LimiX-2 #1, Elo 1943 (+118/-80), normalized score 0.922, improvability 3.4%; #1 in the
  binary (1912, +142/-88), multiclass (1988, +396/-195) and regression (2200, +341/-175) subsets, ahead of TabPFN-3.5
  (1861) and TabFM+ (1821) overall; median time per 1K rows: train 30.94 s, inference 9.028 s
  (TabPFN-3.5: 5.7 s / 0.5 s). Its predecessor LimiX (v1) sits at #35 (Elo 1344).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

MODEL = "LimiX-2"
LONG_JOB_DATASETS = (
    "APSFailure",
    "Bioresponse",
    "customer_satisfaction_in_airline",
    "Diabetes130US",
    "GiveMeSomeCredit",
    "hiva_agnostic",
    "kddcup09_appetency",
    "QSAR-TID-11",
    "SDSS17",
)
gpu_resources = {"num_gpus": 1, "fake_memory_for_estimates": 96}
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="limix2_17092026",
    model_jobs=[
        ModelJob(
            models=[(MODEL, 0)],
            name="gpu",
            resources={**gpu_resources, "time_limit": 2 * 60 * 60},
            tasks=TaskSubset(dataset_names=default_budget_datasets),  # every TabArena dataset not in LONG_JOB_DATASETS
        ),
        ModelJob(
            models=[(MODEL, 0)],
            name="gpu_8h",
            resources={**gpu_resources, "time_limit": 8 * 60 * 60},
            tasks=TaskSubset(dataset_names=list(LONG_JOB_DATASETS)),
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=64,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabarena-limix2-17092026",
        api_server_endpoint="http://skypilot-api:46580",
    ),
)
plan.setup_jobs()
```

---

## 2026-09-17 — tabpfn35_17092026

- **Model(s):** TabPFN-3.5 and TabPFN-3.5-Fast (default config only, `NUM_CONFIGS=0`, all 816 splits each)
- **Git SHA:** `33d2d4f4` (branch `add-tabpfn-3.5`, PR #577, stacked on PR #584's `benchmark/rerun-new-pipeline-16092026`
  at `c3182f62`; the same commits are `56c66736..b2cfc16c` after the rebase onto `f185c68a`), editable AutoGluon
  `../autogluon` master `957883c9`
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** First TabArena run of the September 2026 TabPFN release (tabpfn 9.0.0): the flagship TabPFN-3.5 and
  the smaller TabPFN-3.5-Fast, one multitask checkpoint each (`tabpfn-v3.5-20260909.safetensors`,
  `tabpfn-v3.5-fast-20260909.safetensors`, HF repo `Prior-Labs/tabpfn_3_5`).
- **Notes:** SkyPilot job pool `tabarena-tabpfn35-17092026` (`--scheduler skypilot-pool`), 32 spot `g4-standard-48`
  workers (RTX PRO 6000, 96 GB; `fake_memory_for_estimates=96`), bundle size 1, both models in one `ModelJob`
  (1632 items), shared API server `http://skypilot-api:46580`, bucket prefix
  `gs://p2or-sky-cache-eu-dev/lennart_priorlabs_ai/tabarena`, run venv `~/.venvs/tabarena_10082026` (Python 3.12,
  torch 2.13.0+cu130, tabpfn 9.0.0). Env manifest `env/48d8015a2f74`, launch `tabpfn35_17092026_gpu-20260917-073728-6334`
  (managed jobs 3323-3354). Pool applied 07:42 UTC, jobs launched 07:49, all 1632 bundles done 08:42 UTC (about
  52 min, no failed item, no relaunch, no imputation); pool taken down after the eval. Weights: tabpfn 9.0.0's own
  downloader needs a Prior Labs token (`TABPFN_TOKEN`) in a headless session, so both checkpoints were placed in
  `~/.cache/tabpfn` from the HF repo beforehand; the prefetchers returned them and `setup` seeded them
  (`offline_weights=True`). Two fixes landed on the branch during the run: `TABPFN_CHECKPOINT_SUFFIXES` gains
  `.safetensors` (without it the seeding classified the files as unstaged and would have re-downloaded), and the
  eval's `name_prefix_raw` now selects the exact method folder (`TA-TabPFN-3.5` is a prefix of
  `TA-TabPFN-3.5-Fast`, so the first eval collected both methods and refused). Warm-up audit `ok` for all 1632
  items (mean warm-up 5.8 s / 5.2 s), no cold imports or CUDA initialisation in the timed sections. Result (full
  task set, 95 entrants): TabPFN-3.5 #1, Elo 1864 (+94/-67), normalized error 0.158, ahead of TabFM+ (1821) and
  Causilo (1788); TabPFN-3.5-Fast #5, Elo 1778 (+84/-62), between AutoGluon 1.6 (noncommercial, 4h) and TabFM.
  Median time per 1K rows: train 5.67 s / 5.80 s, inference 0.48 s / 0.16 s. Subsets: TabPFN-3.5 #1 binary
  (1845), #3 multiclass (1877), #1 regression (2103); TabPFN-3.5-Fast #4 binary (1785), #5 multiclass (1810),
  #8 regression (1911). TabPFN-3 (rerun row) sits at #11 with Elo 1629. Processed and uploaded as suite
  `tabarena-2026-09-17` (`tabpfn_3_5_method_metadata`, `tabpfn_3_5_fast_method_metadata` in
  `models/tabpfn_3_5/info.py`; r2 `cache/artifacts/tabarena-2026-09-17/methods/<Method>/`), registered in the
  arena collection as verified (maintainer sign-off 2026-09-17). Superseded the same day: the wrapper passed
  `n_preprocessing_jobs=num_cpus`, and starting that worker pool added a fixed 15 to 20 s to every timed fit
  (no TabPFN-3.5 fit under 16.0 s per split, no Fast fit under 20.2 s, against 2.2 s for TabPFN-3). The
  results were re-run as `rerun_tabpfn35_17092026` (entry above) and the suite's r2 artifacts were deleted.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

MODELS = ("TabPFN-3.5", "TabPFN-3.5-Fast")
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="tabpfn35_17092026",
    model_jobs=[
        ModelJob(
            models=[(model, 0) for model in MODELS],
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabarena-tabpfn35-17092026",
        api_server_endpoint="http://skypilot-api:46580",
    ),
)
plan.setup_jobs()
```

---

## 2026-09-16 — rerun_tfms_16092026

- **Model(s):** Causilo, Mitra-v2, Xiaomi-TabLDM, TabFM, TabSwift, TabICLv2, EXAONE-Tabular, TabPFN-3 (default
  config only, all 816 splits each) and Nori-30M (default config, the 222 regression splits)
- **Git SHA:** `f87f22d3` (main) plus the fixes of the rerun PR on branch `benchmark/rerun-new-pipeline-16092026`
  (listed in the notes); editable AutoGluon `../autogluon` master `957883c9`
- **Validation protocol:** `8x1` (TabArena default, asserted by the context)
- **Purpose:** Re-run every hosted foundation model under the timing and warm-up pipeline (PR stack #539 to #546,
  AutoGluon #5919 to #5921) to refresh the hosted train and inference times; first campaign run on SkyPilot
  (`--scheduler skypilot-pool`, PR #573).
- **Notes:** SkyPilot job pool `tabarena-rerun-16092026`, 32 spot `g4-standard-48` workers (RTX PRO 6000, 96 GB;
  `fake_memory_for_estimates=96`), bundle size 1, shared API server `http://skypilot-api:46580`, bucket prefix
  `gs://p2or-sky-cache-eu-dev/lennart_priorlabs_ai/tabarena`, run venv `~/.venvs/tabarena_rerun_16092026`
  (Python 3.12, torch 2.13.0+cu130, tabpfn 8.4.0, synthefy-nori 0.14.0). Env manifest `env/1b7b185f5888`
  (main and Nori-30M launches), `env/ffbec55b27d0` (fix launches). Launches: `gpu-20260916-164300-11c9` (6528
  bundles, 32 jobs, 17:29 to 01:30 UTC), `gpu_regression-20260916-165215-4f05` (Nori-30M, 222 bundles, 8 jobs,
  done 18:21), `gpu_fix-20260916-175055-954e` (Causilo, 816 bundles, done 19:47), `gpu_fix_regression-20260916-175343-576b`
  (TabICLv2 regression, 222 bundles, done 18:46) and `gpu_tabfm_8h-20260917-014736-77f0` (the 27 TabFM splits
  of APSFailure, GiveMeSomeCredit and customer_satisfaction_in_airline that hit AutoGluon's fold budget under the
  one-hour limit; redone with `time_limit=8h` like the hosted run `tabfm_07072026`, a documented protocol
  deviation for this model). Infrastructure fixes made during the run (the rerun PR): `GcsStorage.upload_dir`
  follows symlinks (HF snapshots never reached the bucket), `seed_model_weights` re-seeds an empty remote
  manifest and mirrors the head node's cached weights (`collect_weight_paths`) into the scratch root before the
  prefetch, HF `trees/` listings are seeded (tabpfn-style `snapshot_download` of a pinned commit needs them
  offline; every Causilo item failed without them), the TabICLv2 prefetcher fetches the regressor checkpoint and
  returns paths, the TabPFN-3 prefetcher downloads the v3 checkpoints only and returns paths, the worker builds
  its venv with `--no-deps` (a re-resolved freeze failed on `mlxtend` vs `matplotlib`), the printed `pool apply`
  drops `--workers`, and the worker keeps its per-item scratch under a short `/tmp` path (Ray plasma and
  multiprocessing sockets exceed 107 bytes under the launch directory). Smoke fits of all nine models passed on
  the head-node CPU. Result: 6750 result files; warm-up audit `ok` for every item, no cold imports or CUDA
  initialisation in the timed sections. Rerun rows match the hosted Elo within noise (Causilo 1785, Mitra-v2
  1764, EXAONE-Tabular 1737, TabPFN-3 1625, Xiaomi-TabLDM 1581, TabICLv2 1558, TabSwift 1327, Nori-30M
  regression 1733) while median train time per 1K rows drops 2 to 4 times (Causilo 2.01 to 0.68 s, EXAONE
  5.79 to 2.00 s, TabPFN-3 3.66 to 1.29 s, Xiaomi-TabLDM 4.85 to 1.12 s, TabICLv2 2.05 to 0.75 s, TabSwift
  1.18 to 0.57 s, Mitra-v2 66.4 to 57.1 s, TabFM 38.8 to 16.1 s); TabFM 1777 (hosted 1779) after the 8 h relaunch
  of its 27 large-table splits. About 300 GPU hours; the run finished 2026-09-17 04:27 UTC. Processed and
  uploaded as suite `tabarena-2026-09-16` (`causilo_new_method_metadata`, `mitra_v2_new_method_metadata`,
  `tabldm_new_method_metadata`, `tabfm_2026_09_method_metadata`, `tabswift_2026_09_method_metadata`,
  `tabiclv2_2026_09_method_metadata`, `exaone_tabular_new_method_metadata`, `tabpfn_3_2026_09_method_metadata`,
  `nori30m_new_method_metadata`), which now hold the nine slots in the arena collection while the replaced
  entries moved to `methods_superseded`.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    ModelJob,
    PathSetup,
    SkyPilotSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

ALL_TASK_MODELS = ("Causilo", "Mitra-v2", "Xiaomi-TabLDM", "TabFM", "TabSwift", "TabICLv2", "EXAONE-Tabular", "TabPFN-3")
gpu_resources = {"num_gpus": 1, "fake_memory_for_estimates": 96}
plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="rerun_tfms_16092026",
    model_jobs=[
        ModelJob(models=[(model, 0) for model in ALL_TASK_MODELS], name="gpu", resources=gpu_resources),
        ModelJob(
            models=[("Nori-30M", 0)],
            name="gpu_regression",
            resources=gpu_resources,
            tasks=TaskSubset(subset="regression"),
        ),
    ],
    task_subset=TaskSubset(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_rerun_16092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=SkyPilotSetup(
        bundle_size=1,
        workers=32,
        secrets=("HF_TOKEN",),
        use_pool=True,
        pool_name="tabarena-rerun-16092026",
        api_server_endpoint="http://skypilot-api:46580",
    ),
)
plan.setup_jobs()
# Relaunches under the same benchmark name: Causilo (all tasks) and TabICLv2 (regression tasks) after the
# seeding fixes, and TabFM with resources={"num_gpus": 1, "fake_memory_for_estimates": 96, "time_limit": 8 * 60 * 60}.
```

---

## 2026-09-13 — causilo_13092026

- **Model(s):** Causilo (default config only, `NUM_CONFIGS=0`)
- **Git SHA:** `d5f45677` (PR #536 head, branch `pr-536-add-causilo`)
- **Purpose:** Maintainer re-run of the Causilo 1.0.0 submission (Nums AI pretrained ICL foundation
  model, https://github.com/nums-ai/causilo, PR https://github.com/autogluon/tabarena/pull/536) on the
  full TabArena-v0.1 task set to verify the self-reported leaderboard numbers.
- **Notes:** GPU model on `gpurtxpro6000flex` (RTX PRO 6000, 96 GB) with
  `fake_memory_for_estimates=96`; the wrapper fits folds `sequential_local` with `refit_folds=True`, so
  folds never share the card. Fixed recipe `n_estimators=8`, `random_state=42`, no search space. Extra dep
  in the run venv (`~/.venvs/tabarena_mitra_v2_10092026`): `causilo==1.0.0`; torch 2.13.0+cu130 was
  already present. Weights pinned to HF commit `94f2bd91` and prefetched on the head node. Launched first
  as job 1153347 with `bundle_size=1` (816 tasks, `--time=2:00:00`); per-task Ray/venv setup (~20 s)
  dwarfed the second-long fits, so the maintainer cancelled its pending tasks after ~40 had started and
  the remaining 791 items were relaunched as job 1153391 with `bundle_size=10` (80 tasks,
  `--time=11:00:00`), cache-aware. Wall time 2026-09-13 11:15 to 11:54 UTC; 816 result files, no failed
  task, no imputation. Longest single fit about 130 s (GiveMeSomeCredit, customer_satisfaction_in_airline
  about 100 s). PyTorch allocator OOM warnings on the wide datasets (Bioresponse, hiva_agnostic,
  kddcup09_appetency, QSAR-TID-11) are the library's own chunk-shrinking retry loop; all of them recovered.
  Result: #3/88 overall (Elo 1794 +90/-58) behind the systems TabFM+ and AutoGluon 1.6 (noncommercial),
  #1/86 multiclass, #3/85 regression, #5/86 binary; matches the PR's self-reported Elo of 1792.9.
  Processed and uploaded as suite `tabarena-2026-09-13` (`causilo_method_metadata`), registered in the
  arena collection as a verified model.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="causilo_13092026",
    model_jobs=[
        ModelJob(
            models=("Causilo", 0),
            name="gpu",
            resources={"num_gpus": 1, "fake_memory_for_estimates": 96},
        ),
    ],
    task_subset=TaskSubset(),  # the full task set, all splits
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_mitra_v2_10092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    # First launch (job 1153347) used bundle_size=1; relaunched as job 1153391 with bundle_size=10.
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000flex", bundle_size=10),
)
plan.setup_jobs()
```

---

## 2026-09-13 — aplr_10092026 (time-limit rerun)

- **Model(s):** APLR (all configs; the 1255 items still missing)
- **Git SHA:** `346c1508` (PR #515 head) plus uncommitted local edits in `models/aplr/`: `info.py`
  `verified=True`, `model.py` with `_estimate_memory_usage_static` and, new here, forwarding of the
  AutoGluon fit budget to aplr's `time_limit` (see notes).
- **Purpose:** Finish the run with the 3600 s per-config budget actually enforced, after the two
  earlier arrays let APLR boost past it.
- **Notes:** Investigation of the SDSS17 timeouts: the budget is only a hint below SLURM. TabArena
  injects `ag.max_time_limit=3600`, AutoGluon's bagged model hands each fold a share (about 360 s
  when SDSS17 fits one fold at a time), but its Ray fold strategy never checks the clock after a
  fold and `AbstractModel.fit` never compares fit time against the limit; the wrapper then dropped
  `time_limit` on the floor and aplr 10.26.0 has no budget knob at all (runtime is set by `m=3000`
  and early stopping). 41 % of the 1161 stored SDSS17 results exceeded 1 h (median 0.90 h, p90
  7.2 h, max 15.3 h); the driver is `min_observations_in_split`: values up to 0.3 take 7 to 9 h,
  values above 0.4 about 0.8 h. Fix in two parts. (1) aplr fork
  `LennartPurucker/aplr`, branch `time-limit` (commit `3eba5db`, upstream PR
  https://github.com/ottenbreit-data-science/aplr/pull/18): a `time_limit` constructor parameter
  (seconds, NaN = off) that is split evenly across the inner cv folds and the one-vs-rest logit
  models, with boosting aborting after the step that exhausts a fold's share; installed into the run
  venv `tabarena_10082026` from the local clone (`uv pip install --python <venv> <clone>`, version
  string still 10.26.0). (2) The wrapper passes 95 % of the time left after preprocessing as
  `time_limit` and warns when the installed aplr lacks the parameter. Before relaunching, every
  stored result with `time_train_s > 3600` (552: 480 SDSS17, 72 kddcup09_appetency, found by
  reading all 163313 `results.pkl`) was moved, not deleted, to
  `output/aplr_10092026_over_time_limit/data/` with `manifest.csv` next to it. The earlier cleanup
  array `1149802` had ended with 2148 completed / 226 SIGTERM / 477 cancelled. `setup` then
  enumerated 1255 items (SDSS17 1128, kddcup09_appetency 84, superconductivity 20, a 5-dataset
  tail) into 126 ten-item tasks and the array was launched 2026-09-13 as job `1153217`
  (`--array=0-125%200`, `--time=16:00:00`), back on `bundle_size=10` with `time_limit_overhead=6`
  since a bundle can no longer exceed 10 h of fitting. Partition `cpun416mtspotinteractive`. Its
  first SDSS17 configs finished in 2161 s and 2194 s (one fold at a time), no fit over 3600 s in
  any log. After 926 items the maintainer asked to use the full 300-slot allowance, so job
  `1153217` was cancelled (one task had been preempted) and the 329 leftover items relaunched the
  same day as job `1153519` with `bundle_size=1, time_limit_overhead=2, array_job_limit=300`
  (`--array=0-328%300`, `--time=3:00:00`); the code block below shows that final call. It ended
  319 completed / 10 preempted; the ten leftovers ran as job `1154056` (all completed), after
  which `setup` approved 0 items and `data/` held 164016 `results.pkl` (201 configs x 816 splits).
  No fit in any log of the three time-limited arrays exceeded 3600 s. Processed and uploaded as
  suite `tabarena-2026-09-13` via `tabarena.models.aplr.info:aplr_method_metadata`
  (`config_default="aplr_c1_default_BAG_L1"`, r2 bucket `tabarena`, prefix `cache`).

```python
def setup() -> None:
    """Generate the job JSON and emit the ``sbatch`` command(s) for the run."""
    plan = TabArenaV0pt1BenchmarkPlan(
        benchmark_name=BENCHMARK_NAME,
        model_jobs=[
            ModelJob(models=(MODEL, NUM_CONFIGS), name="cpu"),
        ],
        task_subset=TaskSubset(),  # all splits of every task
        path_setup=_path_setup(),
        experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
        resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
        # Same CPU partition as the ChimeraBoost / CTBoost runs (16 vCPUs, 64 GB RAM) for comparable
        # timings; 200 array tasks at once instead of the default 100.
        scheduler_setup=GCPSlurmSetup(
            # Restart of the time-limit rerun (job 1153217, ten-item bundles, %200) with the whole
            # 300-slot allowance: about 330 items were left, so one item per task fills every slot
            # and a spot preemption loses a single item. APLR now honors the 3600 s budget through
            # aplr's `time_limit` (fork branch time-limit, upstream PR #18), so 1 h + 2 h overhead
            # covers an SDSS17 config with its 8 sequential folds.
            bundle_size=1,
            time_limit_overhead=2,
            cpu_partition="cpun416mtspotinteractive",
            array_job_limit=300,
        ),
    )
    plan.setup_jobs()
```

---

## 2026-09-12 — mitrav2_12092026

- **Model(s):** Mitra-v2 (0 — single default config, no HPO: the frozen fine-tuning recipe is the method)
- **Git SHA:** `c71945a3`
- **Purpose:** Second TabArena-v0.1 benchmark of Mitra-v2 on the revised wrapper (cheaper fine-tuning loop,
  16,384-row prediction chunks, and the fine-tuning context of the first bag child reused by the other
  children; commits `2d0b267a`, `4a2dc589`, `c71945a3` on PR #520). Same task set and resources as
  `mitrav2_10092026`, written to a fresh output folder so the two runs can be compared split by split.
- **Notes:** GPU partition `gpurtxpro6000flex` (RTX PRO 6000, 96 GB VRAM), 1 GPU, exclusive node,
  `fake_memory_for_estimates=96`, 1 h fit budget per config, full task set (816 splits). This time
  `bundle_size=5`: 164 array tasks (163 of five splits, one of a single split) with `--time=6:00:00`
  (5 x 1 h plus the 1 h overhead) instead of the first run's 816 single-split tasks at 2 h. The
  scheduler's large-dataset rule caught no TabArena-v0.1 dataset, so the bundles are contiguous runs of
  the same dataset. Flagged at launch: on the first run's code APSFailure took about 80 min per
  split (fit plus inference) and kddcup09_appetency about 73 min, so the all-same-dataset bundles
  20 (5 x APSFailure) and 101 (5 x kddcup09_appetency) would have exceeded 6 h. The revised wrapper
  halved both (APSFailure 41 min, kddcup09_appetency 43 min per split at most), so bundle 20 ran
  3 h 47 min and bundle 101, the longest array task, 4 h 04 min. Outcome: SLURM array 1150009
  (submitted 2026-09-12 17:55) completed 164/164 tasks with 816/816 results and no failures, first
  task start 18:00, last task end 05:40 the next day (about 11.7 h wall); 108 GPU-hours of measured
  fit plus inference against 139 for the first run. Each split is its own python process writing its
  own `results.pkl`, so a timed-out bundle would only have lost its remaining splits;
  `bundle_size_per_dataset` is the escape hatch for slower models. Launched from
  `tmp_scripts/run_mitra_v2.py setup` in the tabarena-edit-copy clone; venv
  `tabarena_mitra_v2_10092026` imports the `add-mitra-v2` checkout. Eval on
  `[[], ["binary"], ["multiclass"], ["regression"]]` (2026-09-13): Elo 1770 (position 3) on the full
  leaderboard against 1766 for the first run, normalized error 0.214 against 0.224; binary 1746,
  multiclass 1826, regression 1985. Mean train time 762 s and test inference 20 s per task against
  930 s and 92 s. Result processing printed one bag-consistency warning (hiva_agnostic split 1:
  stored bagged test predictions and the mean of the per-child predictions differ beyond rtol 5e-4
  on 64% of rows). Benign: the absolute gap is at most 7e-4 (mean 1e-4), the log loss agrees to four
  decimals, and the first run showed the same warning on five of the nine hiva_agnostic splits;
  near-zero probabilities fail a relative tolerance on GPU-level noise. The leaderboard uses the
  child-averaged predictions. Extra dep in the run venv: `autogluon.tabular[mitra]>=1.6,<1.7`;
  `flash-attn` not installed. Processed and uploaded 2026-09-13 as suite `tabarena-2026-09-12`
  (`mitra_v2_method_metadata`, r2://tabarena/cache/artifacts/tabarena-2026-09-12/methods/Mitra-v2) and
  registered in the arena collection next to Mitra v1 as a verified model.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="mitrav2_12092026",
    model_jobs=[
        ModelJob(
            models=("Mitra-v2", 0),
            name="gpu",
            resources={
                "num_gpus": 1,
                # The gpu_partition's VRAM in GB (gpurtxpro6000flex -> RTX PRO 6000 -> 96).
                "fake_memory_for_estimates": 96,
            },
        ),
    ],
    task_subset=TaskSubset(),  # full task set (all splits)
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_mitra_v2_10092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000flex", bundle_size=5),
)
plan.setup_jobs()
```

---

## 2026-09-11 — xiaomitabldm_11092026

- **Model(s):** Xiaomi-TabLDM (default config only, no HPO configs)
- **Git SHA:** `fbfc63f0`
- **Purpose:** First full TabArena-v0.1 run of Xiaomi-TabLDM (tabular foundation model with a
  dual-stream column embedder and MoE backbone, https://huggingface.co/occams/Xiaomi-TabLDM) for its
  integration on branch `feature/add-TabLDM`, pinned to commit `6773a30d` of
  https://github.com/xiaomi-research/xiaomi-tabldm (not on PyPI, installed through the `tabldm` extra).
- **Notes:** Full task set (all splits), default config only: `gen_tabldm` has an empty search space,
  so the frozen in-context-learning recipe is the method (`n_estimators=8` forward passes per fold).
  GPU partition `gpurtxpro6000flex` (RTX PRO 6000, 96 GB), `fake_memory_for_estimates=96`,
  `memory_limit`/`num_cpus` left `None` so node values are picked up, bundle size 10 (82 array tasks,
  11 h wall each, 100 concurrent). A first bundle-size-1 array (1142547, 816 tasks) was cancelled
  minutes after launch at the maintainer's request before any result was written; the run is array
  1142639. Run venv `tabarena_mitra_v2_10092026` (this clone's venv). Both checkpoints
  (`clf_default.ckpt`, `reg_default.ckpt`) were prefetched on the head node by `setup`. The wrapper pins
  `fold_fitting_strategy="sequential_local"` and `refit_folds=True`, has no static memory estimate, and
  ignores `X_val`/`time_limit` (no training loop), so the 1 h per-config budget was never approached:
  the slowest split took 97 s for fit plus prediction and the longest task 30 min. All 816 splits
  completed without a failure. Wall span 16:52 to 19:41; the last hour was spent waiting for flex
  nodes to boot (partition-wide `NOT_RESPONDING+POWERING_UP` limbo affecting every user's new tasks):
  six tasks sat in CONFIGURING on nodes that never came up and were requeued by hand with
  `scontrol requeue`, one of them twice. The CPU smoke fit on the head node passed in 100 s.
  Eval: #8/88 overall (Elo 1588 +69/-61), #9/86 binary, #10/86 multiclass, #8/85 regression.
  Processed and uploaded 2026-09-14 as suite `tabarena-2026-09-11` (`tabldm_method_metadata`,
  r2://tabarena/cache/artifacts/tabarena-2026-09-11/methods/Xiaomi-TabLDM) and registered in the
  arena collection as a verified model.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="xiaomitabldm_11092026",
    model_jobs=[
        ModelJob(
            models=("Xiaomi-TabLDM", 0),
            name="gpu",
            resources={
                "num_gpus": 1,
                # The gpu_partition's VRAM in GB (gpurtxpro6000flex -> RTX PRO 6000 -> 96).
                # AutoGluon budgets parallel bagging folds against this figure instead of the
                # node RAM, so the check reflects the card the tensors actually live on.
                "fake_memory_for_estimates": 96,
            },
        ),
    ],
    task_subset=TaskSubset(),  # the full task set (all splits)
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_mitra_v2_10092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),  # override: log model fits
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),  # override: auto-detect on node
    # bundle_size=10: ten fits per SLURM array task (maintainer's choice on 2026-09-11, replacing the
    # bundle_size=1 array 1142547 cancelled minutes after launch); fewer, longer tasks amortize node
    # provisioning on the flex partition.
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000flex", bundle_size=10),
)
plan.setup_jobs()
```

---

## 2026-09-10 — mitrav2_10092026

- **Model(s):** Mitra-v2 (0 — single default config, no HPO: the frozen fine-tuning recipe is the method)
- **Git SHA:** `52fb5e2f` for 807 of the 816 splits; the 9 `hiva_agnostic` splits ran on `f795c3cc` plus
  the `configure_cuda_allocator` change of the same PR (#520), see notes.
- **Purpose:** First TabArena-v0.1 benchmark of Mitra-v2 (arXiv:2609.04540), Amazon's second-generation
  Mitra tabular foundation model, fine-tuned per bag child under the reference recipe. Supports binary,
  multiclass and regression, so all problem types are included.
- **Notes:** GPU partition `gpurtxpro6000flex` (RTX PRO 6000, 96 GB VRAM, 24 vCPUs per node), 1 GPU,
  `bundle_size=1`, full task set (`TaskSubset()`, all splits: 816 array tasks). `fake_memory_for_estimates=96`
  so the wrapper's static memory estimate is read against VRAM; the wrapper itself pins
  `fold_fitting_strategy="sequential_local"`, so the 8 bag children run one after another on the card.
  The v0.1 default fit budget of 1 h per config was kept: the recipe's 250 s per-child fine-tuning budget
  was designed for it. A first submission on `gpurtxpro6000spotinteractive` was cancelled minutes after
  launch in favour of the flex partition. Main array 16:23 to 02:50 (about 10.5 h wall); throughput was
  bounded by flex node provisioning at about 32 concurrent tasks, with node boots regularly stalling for
  20 to 50 min. APSFailure (50,666 rows, 170 features) is the slowest task: about 3270 s fit (every
  child's fine-tune hits the 250 s budget, two out-of-memory support halvings per child from 16384 to
  4096 rows) plus about 1500 s of test inference, finishing 14 min under the 2 h SLURM wall time.
  `hiva_agnostic` (1413 mostly binary columns, kept in full by the recipe's continuous-fraction gate)
  failed at prediction on all 9 splits, on two attempts: a 13.9 GiB feed-forward activation could not
  be allocated with 59.5 GiB live and 32.8 GiB reserved but fragmented. Fixed without touching the
  recipe by enabling `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` from the wrapper's warm-up
  (`configure_cuda_allocator` in `mitra_v2/model.py`); the 9 splits were resubmitted through the same
  `setup()` (the cache check re-approved exactly those) and completed in 49 to 51 min each (log loss
  0.174 to 0.176, about 2470 s fit). 127 GPU-hours of measured training time in total. Eval on
  `[[], ["binary"], ["multiclass"], ["regression"]]`: Elo 1766 (position 3) on the full leaderboard
  against 1314 for Mitra (v1). Extra dep in the run venv: `autogluon.tabular[mitra]>=1.6,<1.7`;
  `flash-attn` not installed (the reference numbers were calibrated without it). Venv
  `tabarena_mitra_v2_10092026` imports the `add-mitra-v2` checkout of this clone.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="mitrav2_10092026",
    model_jobs=[
        ModelJob(
            models=("Mitra-v2", 0),
            name="gpu",
            resources={
                "num_gpus": 1,
                # The gpu_partition's VRAM in GB (gpurtxpro6000flex -> RTX PRO 6000 -> 96).
                "fake_memory_for_estimates": 96,
            },
        ),
    ],
    task_subset=TaskSubset(),  # full task set (all splits)
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_mitra_v2_10092026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    # bundle_size=1: one fit per SLURM array task (each is ~8 fine-tunes).
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000flex", bundle_size=1),
)
plan.setup_jobs()
```

---

## 2026-09-10 — aplr_10092026 (full run)

- **Model(s):** APLR (all configs)
- **Git SHA:** `346c1508` (PR #515 head) plus two uncommitted local edits in `models/aplr/`: `info.py`
  `verified=True`, and `model.py` gains `_estimate_memory_usage_static` (see notes).
- **Purpose:** Full TabArena run of APLR after the Lite pass below (same key; `setup` skipped the 1246
  cached Lite items and enumerated the remaining 162770).
- **Notes:** The Lite pass OOM-killed every config of Amazon_employee_access, kddcup09_appetency and
  SDSS17: APLR one-hot encodes categoricals into a dense float64 matrix inside its C++ core (about
  7 copies of `n_rows x one_hot_width` for binary/regression, `4.5 + 3.6 * n_classes` copies for
  multiclass; measured 7.9 GB, 26.4 GB and 28.6 GB per fold on those three), and without a memory
  estimate AutoGluon fitted 8 folds in parallel on the 62 GB nodes. The new estimate makes AutoGluon
  fit Amazon with 4 folds in parallel and kddcup09 / SDSS17 one fold at a time; all other tasks stay
  at 8. First launch 2026-09-10 23:06 as two arrays (SDSS17 one item per task, job `1129137`;
  the rest in bundles of 10, job `1129138`); both stopped overnight with about 69k items done.
  Relaunched 2026-09-11 11:48 as ONE array, job `1138562` (93505 remaining items in 9351 ten-item
  tasks, `--array=0-9350%200`, `--time=16:00:00`): the maintainer wants a single array per run, and
  `time_limit_overhead=6` gives a ten-item SDSS17 bundle (8 sequential folds per config, a single
  fold took 16 min on 2 threads, APLR ignores the per-config time limit) room to finish. Partition
  `cpun416mtspotinteractive` (16 vCPUs, 64 GB RAM), run venv `tabarena_10082026` with
  `aplr==10.26.0`. Job `1138562` drained on 2026-09-12 with 8912 completed / 309 failed (spot
  SIGTERMs, plus 9 Marketing_Campaign tasks that hit a stale NFS handle on the OpenML cache file) /
  130 timed out (all SDSS17: its configs take ~4 h at the median with sequential folds and the slow
  tail exceeds 16 h). No OOM in any of the 9351 logs. Cleanup pass for the 2851 missing items
  (1104 SDSS17, 341 kddcup09_appetency, the rest a preemption tail over 20 datasets) launched
  2026-09-12 as job `1149802`: same plan with `bundle_size=1, time_limit_overhead=23`
  (`--array=0-2850%200`, `--time=24:00:00`), so a preemption loses one item and SDSS17 configs get
  a day each.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="aplr_10092026",
    model_jobs=[
        ModelJob(models=("APLR", "all"), name="cpu"),
    ],
    task_subset=TaskSubset(),  # all splits of every task
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(
        bundle_size=10,
        time_limit_overhead=6,
        cpu_partition="cpun416mtspotinteractive",
        array_job_limit=200,
    ),
)
plan.setup_jobs()
```

---

## 2026-09-10 — aplr_10092026

- **Model(s):** APLR (default + 25 configs)
- **Git SHA:** `346c1508` (PR #515 head, fork branch `mathias-von-ottenbreit/tabarena:main` merged with `main`)
- **Purpose:** First TabArena-Lite pass of APLR (Automatic Piecewise Linear Regression,
  https://github.com/ottenbreit-data-science/aplr), integrated in
  https://github.com/autogluon/tabarena/pull/515, to gauge accuracy and runtime before a full run.
- **Notes:** Lite subset (first split of every task), default config + the first 25 configs of the
  frozen HPO portfolio. Same CPU partition as the ChimeraBoost / Perpetual / CTBoost runs,
  `cpun416mtspotinteractive` (16 vCPUs, 64 GB RAM), `memory_limit`/`num_cpus` left `None` so node
  values are picked up, bundle size 2. A later full run can reuse this key and skip the cached items.
  `array_job_limit=200` (default 100) so up to 200 array tasks run at once. Extra dep in the run
  venv: `aplr==10.26.0` (`tabarena_10082026`). No `fake_memory_for_estimates` (CPU model).
  `APLRModel` implements no `_estimate_memory_usage_static` and no `warmup`, and its `_fit` discards
  `time_limit`, so a slow config runs until it finishes or SLURM's `--time` kills the array task
  (both bundled items are then lost; a `setup` rerun re-enumerates them under the same key). The
  registry's `MethodMetadata` (`suite="tabarena-2026-09-04"`) predates the run; fix the date when
  uploading. Launched 2026-09-10 19:33 as SLURM array `1127887` (1326 items in 663 tasks,
  `--array=0-662%200`, `--time=3:00:00`).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="aplr_10092026",
    model_jobs=[
        ModelJob(models=("APLR", 25), name="cpu"),
    ],
    task_subset=TaskSubset(subset="lite"),  # first split of every task
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    # Same CPU partition as the ChimeraBoost / CTBoost runs (16 vCPUs, 64 GB RAM) for comparable
    # timings; 200 array tasks at once instead of the default 100.
    scheduler_setup=GCPSlurmSetup(
        bundle_size=2,
        cpu_partition="cpun416mtspotinteractive",
        array_job_limit=200,
    ),
)
plan.setup_jobs()
```

---

## 2026-09-09 — ctboost_09092026

- **Model(s):** CTBoost (all configs)
- **Git SHA:** `682365c1`
- **Purpose:** First full TabArena-v0.1 run of CTBoost (conditional-inference-tree gradient
  booster, https://github.com/captnmarkus/ctboost) for its integration in
  https://github.com/autogluon/tabarena/pull/479, pinned to `ctboost==0.1.61`. Processed and
  uploaded as suite `tabarena-2026-09-09` (`ctboost_method_metadata`), registered in the arena
  collection as a verified model.
- **Notes:** Same shape as the CPU tree boosters (ChimeraBoost, Perpetual): full task set (all
  splits), default config + the full 200-config HPO space, CPU partition `cpun416mtspotinteractive`
  (16 vCPUs, 64 GB RAM), `memory_limit`/`num_cpus` left `None` so node values are picked up, bundle
  size 2. Extra dep in the run venv: `ctboost==0.1.61`. CPU model, so no `fake_memory_for_estimates`;
  `CTBoostModel._estimate_memory_usage_static` is compared against node RAM to budget the parallel
  bagging folds. No untimed warm-up hook (`CTBoostModel` has no `warmup` classmethod), so any
  first-call cost of the library lands inside the first timed fit of each worker. The wrapper caps
  the native histogram threads through `CTBOOST_HIST_THREADS`, which the `.so` reads per fit, so the
  cap holds in Ray fold workers. Supersedes the lite / 25-config run `ctboost_08092026` on 0.1.60
  (2026-09-08, job 1100344), which was never uploaded. About 26 h of cluster time (2026-09-09 13:42
  to 2026-09-10 16:01); 164,016 result files (816 splits x 201 configs).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="ctboost_09092026",
    model_jobs=[
        ModelJob(models=("CTBoost", "all"), name="cpu"),
    ],
    task_subset=TaskSubset(),  # all splits of every task
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    # Same CPU partition as the ChimeraBoost runs (16 vCPUs, 64 GB RAM) for comparable timings.
    scheduler_setup=GCPSlurmSetup(bundle_size=2, cpu_partition="cpun416mtspotinteractive"),
)
plan.setup_jobs()
```

---

## 2026-08-10 — chimeraboost_10082026

- **Model(s):** ChimeraBoost (all configs)
- **Git SHA:** `c305ab69`
- **Purpose:** Full rerun on ChimeraBoost 0.30.0 (requested in
  https://github.com/autogluon/tabarena/issues/463), which reworks the algorithm for better
  regression and small-data accuracy and better speed on large data. The registered baseline
  (suite `tabarena-2026-07-13`) is 0.14.1, so this repeats that run's shape to keep accuracy and
  timings comparable. Processed and uploaded as suite `tabarena-2026-08-10`
  (`chimeraboost_v030_method_metadata`), which replaces 0.14.1 in the arena collection.
- **Notes:** Same shape as both 0.14.1 runs: full task set (all splits), default config + the full
  200-config HPO space, CPU partition `cpun416mtspotinteractive` (16 vCPUs, 64 GB RAM, 0 GB VRAM),
  `memory_limit`/`num_cpus` left `None` so node values are picked up, bundle size 10. Extra dep in
  the run venv: `chimeraboost>=0.30.0`. Warm-up stays untimed (`ChimeraBoostModel.warmup`
  pre-compiles the numba kernels outside the fit and numba's disk cache carries them into the fold
  workers). 0.30.0's `refit_full="replay"` default is inert by design here: it only fires for fits
  that use ChimeraBoost's own internal split, and the wrapper passes AutoGluon's bagging validation
  fold as an explicit `eval_set` — refitting on that fold would train on the rows whose predictions
  become the out-of-fold predictions used for scoring and ensembling. About 10 h of cluster time
  (09:34 to 19:45).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaV0pt1BenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaV0pt1BenchmarkPlan(
    benchmark_name="chimeraboost_10082026",
    model_jobs=[
        ModelJob(models=("ChimeraBoost", "all"), name="cpu"),
    ],
    task_subset=TaskSubset(),  # all splits of every task, as in the 0.14.1 runs
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_10082026/bin/python",
    ),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    # Same CPU partition as the 0.14.1 runs (16 vCPUs, 64 GB RAM) for comparable timings.
    scheduler_setup=GCPSlurmSetup(bundle_size=10, cpu_partition="cpun416mtspotinteractive"),
)
plan.setup_jobs()
```

---

## 2026-07-10 — tabdptturbo_10072026

- **Model(s):** TabDPT-Turbo (0 — single default config, no HPO)
- **Git SHA:** `bb2df761`
- **Purpose:** First TabArena-v0.1 benchmark of TabDPT-Turbo (TabDPT v1.2), added as a
  `TabDPTTurboModel` subclass alongside the v1.1 `TabDPTModel` (shared `TabDPTModelBase`).
  Foundation model (in-context learning), single-node GCP GPU run. Supports binary / multiclass /
  regression, so all problem types are included.
- **Notes:** GPU partition `gpurtxpro6000spotinteractive`, 1 GPU, `bundle_size=1`, full task set
  (`TaskSubset()` — all splits). `NUM_CONFIGS=0`: one in-context-learning default config per task,
  no HPO search space (`can_hpo=False`). No `fake_memory_for_estimates`: the wrapper cannot estimate
  memory statically (`can_estimate_memory_usage_static=False`), so there is no VRAM estimate to
  correct. Extra dep in the run venv: `tabdpt>=1.2.0` (this also upgrades the shared v1.1 install;
  each wrapper pins its own checkpoint via `model_weight_path`, so v1.1 still loads
  `tabdpt1_1.safetensors` and Turbo loads `tabdpt1_2.safetensors` from `Layer6/TabDPT`). Turbo
  defaults: `context_reduction="subsample"`, `clip_sigma=8`, `compile=False` (torch.compile is off
  for pickling/refit robustness across many small bagged fits — the speedup comes from subsample
  context + the v1.2 weights). Eval scored on `[[], ["binary"], ["multiclass"], ["regression"]]`.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaBenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

benchmark_plan = TabArenaBenchmarkPlan(
    benchmark_name="tabdptturbo_10072026",
    model_jobs=[
        ModelJob(
            models=("TabDPT-Turbo", 0),
            name="gpu",
            resources={"num_gpus": 1},
        ),
    ],
    context=TabArenaContext(),
    task_subset=TaskSubset(),  # full task set (all splits)
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_18062026/bin/python",
    ),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000spotinteractive", bundle_size=1),
)
benchmark_plan.setup_jobs()
```

---

## 2026-07-13 — chimeraboost_13072026

- **Model(s):** ChimeraBoost (all configs)
- **Git SHA:** `99d494d3` (+ the `add_chimera_fast` metadata split: rerun recorded under
  `chimeraboost_new_method_metadata`, suite `tabarena-2026-07-13`)
- **Purpose:** Rerun of `benchmark_chimeraboost_16062026` with the untimed environment warm-up
  API (#441): the original run's fit times include ChimeraBoost's numba JIT compilation (~10s per
  cold environment). `ChimeraBoostModel.warmup` now pre-compiles the kernels untimed (warm-up is
  on by default in the experiment runner) and numba's disk cache carries them into fold workers.
- **Notes:** Mirrors the original run's shape for comparable timings: full task set (all splits),
  default config + full 200-config HPO space, CPU partition `cpun416mtspotinteractive`
  (16 vCPUs, 64 GB RAM, 0 GB VRAM), `memory_limit`/`num_cpus` left `None` so node values are
  picked up, bundle size 10. Extra dep in the run venv: `chimeraboost>=0.14.1` (adds
  `chimeraboost.warmup()`). New `(method, suite)` key keeps results separate from the superseded
  suite `tabarena-2026-06-30`, which stays registered in the arena collection until the rerun is
  processed/uploaded (the upload step swaps the registration).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaBenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaBenchmarkPlan(
    benchmark_name="chimeraboost_13072026",
    model_jobs=[
        ModelJob(models=("ChimeraBoost", "all"), name="cpu"),
    ],
    context=TabArenaContext(),
    task_subset=TaskSubset(),  # all splits of every task (full rerun, like the original)
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_18062026/bin/python",
    ),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    # Same CPU partition as the original run (16 vCPUs, 64 GB RAM) for comparable timings.
    scheduler_setup=GCPSlurmSetup(bundle_size=10, cpu_partition="cpun416mtspotinteractive"),
)
plan.setup_jobs()
```

---

## 2026-07-07 — tabfmplus_07072026

- **Model(s):** TabFM+ (system — single default config, 0 random)
- **Git SHA:** `f6815255`
- **Purpose:** TabFM+ — TabFM run through its heavier `ensemble` interface, wrapped as an
  `ExternalSystemModel` (`TabFMPlusSystemModel`) and benchmarked *as a system* (not an
  AutoGluon registry model) — on TabArena-v0.1, single-node GCP GPU run. Supports binary /
  multiclass / regression, so all problem types are included.
- **Notes:** GPU partition `gpurtxpro6000spotinteractive`, 1 GPU, `bundle_size=1`,
  `time_limit=4h`. **System run**, not a model name: `experiment_bundle` is built with
  `system_experiments=True` and the job entry is the `gen_tabfm_plus` `SystemConfigGenerator`
  (a `(generator, n_configs)` tuple). That gives one direct fit on all training data — no
  bagging / weighted-ensemble — with the per-split seed threaded into the fit as `random_state`
  by the runner. `setup_ray_for_slurm_shared_resources_environment=False`: a single in-process
  system fit never uses Ray, and dropping the Ray setup removes one variable from the OpenBLAS
  thread-init deadlock hit on GPU nodes (the real fix is the BLAS-thread cap in
  `TabFMPlusSystemModel`; SHA `f6815255` = "fix for deadlock"; this is defense-in-depth).
  `prefetch_model_weights=False`: a system has no registry name to key weight prefetch off, and
  TabFM+ reuses TabFM's cached `google/tabfm-1.0.0-pytorch` HF checkpoint. Extra dep in the run
  venv: `tabfm[pytorch] @ git+https://github.com/google-research/tabfm.git@633cd265f498e1d20c9625be0639f6305d8e2541`.
  The `ensemble` interface (32 members + feature-cross / SVD schedules + CV calibration / NNLS
  blending) is much heavier than default TabFM — raise `time_limit` if large tasks time out.
  Eval matches the raw results by name prefix (system output lives under `TabFM+_c1_default`):
  `EvalMethod("TabFM+", ag_name_override="TabFM+", only_load_cache=True)` with `only_valid_tasks=True`
  so the leaderboard is scoped to the tasks TabFM+ actually ran. The script carries a `TEST_DATASET`
  single-dataset debug toggle (scoped to `Is-this-a-good-customer` at a short walltime to probe the
  GPU stall); it is `None` here → full TabArena-v0.1 suite.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext
from tabarena.systems.tabfm_plus import gen_tabfm_plus
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaBenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

benchmark_plan = TabArenaBenchmarkPlan(
    benchmark_name="tabfmplus_07072026",
    model_jobs=[
        ModelJob(
            # System entry: a `(SystemConfigGenerator, n_configs)` tuple (not a model name).
            models=(gen_tabfm_plus, 0),
            name="gpu",
            resources={"num_gpus": 1, "time_limit": 4 * 60 * 60},
        ),
    ],
    context=TabArenaContext(),
    task_subset=TaskSubset(dataset_names=None),  # full suite (TEST_DATASET debug toggle = None)
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2, system_experiments=True),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_18062026/bin/python",
    ),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(
        gpu_partition="gpurtxpro6000spotinteractive",
        bundle_size=1,
        setup_ray_for_slurm_shared_resources_environment=False,
    ),
    prefetch_model_weights=False,
)

benchmark_plan.setup_jobs()
```

---

## 2026-07-07 — tabfm_07072026

- **Model(s):** TabFM (0 — default config only)
- **Git SHA:** `f6815255`
- **Purpose:** TabFM (in-context tabular foundation model, GPU) on TabArena-v0.1, single-node
  GCP GPU run over the full suite. Supports binary / multiclass / regression, so all problem
  types are included (unlike the regression-only Nori plan). Re-run of the earlier
  `tabfm_30062026` against the current build.
- **Notes:** GPU partition `gpurtxpro6000spotinteractive`, 1 GPU, `bundle_size=1`,
  `time_limit=8h`. Empty search space (`can_hpo=False`), so it runs its single default config
  (0 random configs). No `fake_memory_for_estimates`: TabFM reports
  `can_estimate_memory_usage_static = False` (no static estimate to compare against a budget),
  unlike the VRAM-faking DenseLight. Its `google/tabfm-1.0.0-pytorch` checkpoint is prefetched
  from Hugging Face by the registry's `prefetch_weights` before the parallel fits. Requires the
  `tabfm[pytorch]` dependency in the run venv. This snapshot runs the whole suite (`TaskSubset()`)
  at a flat 8h walltime, folding in the earlier run's per-dataset time-limit bumps
  (`customer_satisfaction_in_airline` / `APSFailure` / `GiveMeSomeCredit`).

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaBenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

benchmark_plan = TabArenaBenchmarkPlan(
    benchmark_name="tabfm_07072026",
    model_jobs=[
        ModelJob(
            models=("TabFM", 0),
            name="gpu",
            resources={"num_gpus": 1, "time_limit": 8 * 60 * 60},
        ),
    ],
    context=TabArenaContext(),
    task_subset=TaskSubset(),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_18062026/bin/python",
    ),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000spotinteractive", bundle_size=1),
)

benchmark_plan.setup_jobs()
```

---

## 2026-07-06 — tabswift_06072026

- **Model(s):** TabSwift (0 — default config only)
- **Git SHA:** `d2286d92`
- **Purpose:** First TabArena-v0.1 benchmark of TabSwift, a newly-integrated torch in-context-learning
  tabular foundation model (LAMDA-Tabular, ICML 2026), single-node GCP GPU run.
- **Notes:** GPU partition `gpurtxpro6000spotinteractive`, 1 GPU. **Full** benchmark —
  `task_subset=TaskSubset()` (every task + all splits/folds, not the `lite` first-split), all
  problem types (binary/multiclass/regression). Empty search space ⇒ single default config
  (0 random configs). TabSwift is **vendored** (`tabarena/models/tabswift/_vendor/`) so there is no
  pip extra to install; the `LAMDA-Tabular/TabSwift` `swift.ckpt` checkpoint is prefetched from
  Hugging Face by the registry before the fits. Wrapper uses `fold_fitting_strategy="sequential_local"`
  + `refit_folds=True` (shared HF cache; refit one model on all data at TFM parity). No
  `fake_memory_for_estimates` — TabSwift reports `can_estimate_memory_usage_static=False`;
  `num_cpus`/`memory_limit` left `None` so the node's values are picked up.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaBenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

plan = TabArenaBenchmarkPlan(
    benchmark_name="tabswift_06072026",
    model_jobs=[
        ModelJob(
            models=("TabSwift", 0),
            name="gpu",
            resources={"num_gpus": 1},
        ),
    ],
    context=TabArenaContext(),
    task_subset=TaskSubset(),  # full benchmark — every task/split (not just "lite")
    experiment_bundle=TabArenaV0pt1ExperimentBundle(model_verbosity=2),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_18062026/bin/python",
    ),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000spotinteractive"),
)
plan.setup_jobs()
```

## 2026-06-18 — nori_regression_18062026

- **Model(s):** Nori (0 — default config only)
- **Git SHA:** `f2eca5c3`
- **Purpose:** Nori (regression-only GPU foundation model) on the TabArena-v0.1 regression subset, single-node GCP GPU run.
- **Notes:** GPU partition `gpurtxpro6000spotinteractive`, 1 GPU. Scoped to the `regression`
  task subset via `task_subset=TaskSubset(subset="regression")` — every regression task/split.
  Empty search space, so it runs its single default config (0 random configs).
  `num_cpus`/`memory_limit` left `None` so the node's values are picked up.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.contexts.tabarena.context import TabArenaContext
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaBenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

benchmark_plan = TabArenaBenchmarkPlan(
    benchmark_name="nori_regression_18062026",
    model_jobs=[
        # Nori is a regression-only GPU foundation model with an empty search space,
        # so it runs its single default config (0 random configs) on a GPU node.
        ModelJob(models=("Nori", 0), name="gpu", resources={"num_gpus": 1}),
    ],
    # The TabArena-v0.1 context owns the task metadata + subset predicates; `task_subset`
    # scopes `context.build_jobs`. `subset="regression"` keeps every regression task/split.
    context=TabArenaContext(),
    task_subset=TaskSubset(subset="regression"),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/tabarena_18062026/bin/python",
    ),
    resources_setup=TabArenaV0pt1ResourcesSetup(num_cpus=None, memory_limit=None),
    scheduler_setup=GCPSlurmSetup(gpu_partition="gpurtxpro6000spotinteractive"),
)

benchmark_plan.setup_jobs()
```

---

## 2026-06-16 — benchmark_chimeraboost_16062026

- **Model(s):** ChimeraBoost (all configs)
- **Git SHA:** `68c1919d`
- **Purpose:** ChimeraBoost on TabArena-v0.1 tasks, single-node GCP CPU run.
- **Notes:** CPU partition `cpun416mtspotinteractive` (16 vCPUs, 64 GB RAM, 0 GB VRAM);
  `memory_limit`/`num_cpus` left `None` so the node's values are picked up. Bundle size 10.

```python
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection
from tabflow_slurm import (
    GCPSlurmSetup,
    ModelJob,
    PathSetup,
    TabArenaBenchmarkPlan,
    TabArenaV0pt1ResourcesSetup,
)

benchmark_plan = TabArenaBenchmarkPlan(
    benchmark_name="benchmark_chimeraboost_16062026",
    model_jobs=[
        ModelJob(models=("ChimeraBoost", "all")),
    ],
    tasks=TaskMetadataCollection.from_preset("TabArena-v0.1"),
    experiment_bundle=TabArenaV0pt1ExperimentBundle(),
    path_setup=PathSetup(
        workspace="/home/lennart_priorlabs_ai/workspace/benchmarking/tabarena_workspace",
        python_path="/home/lennart_priorlabs_ai/.venvs/beyondarena_27052026/bin/python",
    ),
    # Run on GCP
    # -> None for these two values so node values are picked up
    # -> CPU partition: 16 vCPUs, 64 GB RAM, 0 GB VRAM
    resources_setup=TabArenaV0pt1ResourcesSetup(memory_limit=None, num_cpus=None),
    scheduler_setup=GCPSlurmSetup(bundle_size=10, cpu_partition="cpun416mtspotinteractive"),
)

benchmark_plan.setup_jobs()
```

---

## 2026-05-22 — benchmark_tabpfn_wide_22052026

- **Model(s):** TabPFN-Wide (0 — default config only)
- **Git SHA:** _pre-refactor (`BenchmarkSetup2026` API)_
- **Purpose:** TabPFN-Wide on TabArena-v0.1 tasks, single-node GCP.
- **Notes:** Constrained to ≤10k train samples / ≤10 classes, classification only.
  GPU partition `gpua100highmemoryspotmt`, exclusive node, array job limit 100.

```python
from tabflow_slurm.setup_slurm_base_v2 import BenchmarkSetup2026, PathSetup, SlurmSetup

@dataclass
class ExtraPathSetup(PathSetup):
    base_path: str = "/path/to/workspace/"
    tabarena_repo_name: str = "XXX"
    venv_name: str = "XXXX"
    openml_cache_from_base_path: str | Literal["auto"] = "auto"


@dataclass
class TabArenaV0pt1SingleNodeBenchmarkSetup(BenchmarkSetup2026):
    shuffle_features: bool = False
    n_random_configs: int = 200
    dynamic_tabarena_validation_protocol: bool = False
    preprocessing_pipelines: list[str] = field(default_factory=lambda: ["default"])
    memory_limit: None = None
    num_cpus: None = None


TabArenaV0pt1SingleNodeBenchmarkSetup(
    benchmark_name="benchmark_tabpfn_wide_22052026",
    task_metadata="tabarena-v0.1",
    num_gpus=1,
    models=[
        ("TabPFN-Wide", 0),
    ],
    custom_model_constraints={
        "TA-TABPFN-WIDE": {
            "max_n_samples_train_per_fold": 10_000,
            "max_n_classes": 10,
            "regression_support": False,
        },
    },
    path_setup=ExtraPathSetup(),
    slurm_setup=SlurmSetup(
        gpu_partition="gpua100highmemoryspotmt",
        cpu_partition="cpuhighmem16mtspot",
        extra_gres=None,
        exclusive_node=True,
    ),
).setup_jobs(array_job_limit=100)
```

---

## 2026-05-14 — benchmark_iltm_14052026

- **Model(s):** iLTM (25 configs)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** iLTM foundation model.
- **Notes:** Only 25 configs due to compute constraints, similar treatment to TabSTAR. 1 GPU, 1h limit.

```python
from tabflow_slurm.setup_slurm_base import BenchmarkSetup

BenchmarkSetup(
    benchmark_name="benchmark_iltm_14052026",
    models=[
        ("iLTM", 25),
    ],
    num_gpus=1,
    configs_per_job=1,
    time_limit=60 * 60 * 1,
).setup_jobs()
```

---

## 2026-05-14 — benchmark_orionmsp_14052026

- **Model(s):** OrionMSP-1.5 (0 — default config only)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** OrionMSP foundation model.
- **Notes:** H200 partition, 140 GB fake VRAM for estimates, 2h limit. Classification
  only (like TabICLv1).

```python
BenchmarkSetup(
    benchmark_name="benchmark_orionmsp_14052026",
    models=[
        ("OrionMSP", 0),
    ],
    num_gpus=1,
    configs_per_job=1,
    slurm_gpu_partition="alldlc2_gpu-h200",
    fake_memory_for_estimates=140,
    time_limit=60 * 60 * 2,
    problem_types_to_run=["binary", "multiclass"],
).setup_jobs()
```

---

## 2026-05-11 — benchmark_tabpfn_3_11052026

- **Model(s):** TabPFN-3 (0 — default config only)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** TabPFN-3 foundation model.
- **Notes:** H200 partition, 140 GB fake VRAM, 2h limit.

```python
BenchmarkSetup(
    benchmark_name="benchmark_tabpfn_3_11052026",
    models=[
        ("TabPFN-3", 0),
    ],
    num_gpus=1,
    configs_per_job=1,
    slurm_gpu_partition="alldlc2_gpu-h200",
    fake_memory_for_estimates=140,
    time_limit=60 * 60 * 2,
).setup_jobs()
```

---

## 2026-05-11 — limix_11052026

- **Model(s):** LimiX (0 — default config only)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** LimiX foundation model.
- **Notes:** H200 partition, 140 GB fake VRAM, **4h limit** — predict on large data is very slow.

```python
BenchmarkSetup(
    benchmark_name="limix_11052026",
    models=[
        ("LimiX", 0),
    ],
    num_gpus=1,
    configs_per_job=1,
    slurm_gpu_partition="alldlc2_gpu-h200",
    fake_memory_for_estimates=140,
    time_limit=60 * 60 * 4,
).setup_jobs()
```

---

## 2026-03-25 — 250326_tabpfnv26

- **Model(s):** TabPFN-2.6 (0 — default config only)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** TabPFN-v2.6 foundation model.
- **Notes:** H200 partition, 140 GB fake VRAM, 2h limit.

```python
BenchmarkSetup(
    benchmark_name="250326_tabpfnv26",
    models=[
        ("TabPFN-2.6", 0),
    ],
    num_gpus=1,
    configs_per_job=1,
    slurm_gpu_partition="alldlc2_gpu-h200",
    fake_memory_for_estimates=140,
    time_limit=60 * 60 * 2,
).setup_jobs()
```

---

## 2026-02-25 — perpetual_booster_25022026

- **Model(s):** PerpetualBooster (5 configs)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** Perpetual gradient booster.
- **Notes:** CPU run. 4h limit initially — can take a while to run.

```python
BenchmarkSetup(
    benchmark_name="perpetual_booster_25022026",
    models=[
        ("PerpetualBooster", 5),
    ],
    configs_per_job=1,
    time_limit=60 * 60 * 4,
).setup_jobs()
```

---

## 2026-02-14 — tabpicl_v2_14022026

- **Model(s):** TabICLv2 (0 — default config only)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** TabICLv2 foundation model.
- **Notes:** H200 partition, 140 GB fake VRAM (so TabICL sees 140 GB VRAM).

```python
BenchmarkSetup(
    benchmark_name="tabpicl_v2_14022026",
    models=[
        ("TabICLv2", 0),
    ],
    num_gpus=1,
    configs_per_job=1,
    slurm_gpu_partition="alldlc2_gpu-h200",
    fake_memory_for_estimates=140,
).setup_jobs()
```

---

## 2026-01-31 — tabstar_31012026

- **Model(s):** TabSTAR (25 configs)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** TabSTAR foundation model.
- **Notes:** 5 configs per job, model-agnostic preprocessing disabled.

```python
BenchmarkSetup(
    benchmark_name="tabstar_31012026",
    models=[
        ("TabSTAR", 25),
    ],
    num_gpus=1,
    configs_per_job=5,
    model_agnostic_preprocessing=False,
).setup_jobs()
```

---

## 2025-12-19 — ag_experiment_191225

- **Model(s):** AutoGluon `extreme_v150_4h`, AutoGluon `extreme_noncommercial_v150_4h`
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** AutoGluon new-presets benchmark (4h presets).
- **Notes:** `tabarena_lite=True`, 4h time limit, presets loaded from S3 URLs.

```python
BenchmarkSetup(
    benchmark_name="ag_experiment_191225",
    models=[
        (
            "AutoGluon_extreme_v150_4h",
            dict(
                fit_kwargs=dict(
                    presets="https://ag-presets.s3.us-west-2.amazonaws.com/presets/extreme_v150.yaml",
                ),
            ),
        ),
        (
            "AutoGluon_extreme_noncommercial_v150_4h",
            dict(
                fit_kwargs=dict(
                    presets="https://ag-presets.s3.us-west-2.amazonaws.com/presets/extreme_noncommercial_v150.yaml",
                ),
            ),
        ),
    ],
    num_gpus=1,
    time_limit=14400,
    configs_per_job=1,
    tabarena_lite=True,
).setup_jobs()
```

---

## 2025-11-24 — sap_rpt_oss_new_2411

- **Model(s):** SAP-RPT-OSS (0 — default config only)
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** ConTexTab / SAP RPT OSS benchmark.
- **Notes:** H200 partition for a large dataset (230 features, 33k train samples),
  140 GB fake VRAM, model-agnostic preprocessing disabled, 5h limit.

```python
BenchmarkSetup(
    benchmark_name="sap_rpt_oss_new_2411",
    models=[
        ("SAP-RPT-OSS", 0),
    ],
    num_gpus=1,
    configs_per_job=1,
    slurm_gpu_partition="alldlc2_gpu-h200",
    fake_memory_for_estimates=140,
    model_agnostic_preprocessing=False,
    time_limit=5 * 60 * 60,
).setup_jobs()
```

---

## 2025-11-14 — tabpfnv25_hpo_14112025

- **Model(s):** RealTabPFN-v2.5 — two complementary runs: all configs on small data, 25 configs on large data
- **Git SHA:** _pre-refactor (`BenchmarkSetup` API)_
- **Purpose:** TabPFN-v2.5 with HPO search space.
- **Notes:** Split into two jobs sharing one `benchmark_name`. **Run 1** (small data,
  ≤50k train): all configs, 10 per job. **Run 2** (large data, 50k–100k train): only
  25 configs (GPU memory + runtime limits, scarce large GPUs), H200 partition, 140 GB
  fake VRAM, `parallel_benchmark_fix="_large_vram"` so job scripts don't crash.

```python
# Run 1 — small data (<= 50k train), all configs
BenchmarkSetup(
    benchmark_name="tabpfnv25_hpo_14112025",
    models=[
        ("RealTabPFN-v2.5", "all"),
    ],
    num_gpus=1,
    configs_per_job=10,
    custom_model_constraints={
        "REALTABPFN-V2.5": {
            "max_n_samples_train_per_fold": 50_000,
            "max_n_features": 2000,
            "max_n_classes": 10,
        }
    },
).setup_jobs()

# Run 2 — large data (50k-100k train), 25 configs, big GPUs
BenchmarkSetup(
    benchmark_name="tabpfnv25_hpo_14112025",
    models=[
        ("RealTabPFN-v2.5", 25),
    ],
    num_gpus=1,
    configs_per_job=1,
    custom_model_constraints={
        "REALTABPFN-V2.5": {
            "max_n_samples_train_per_fold": 100_000,
            "max_n_features": 2000,
            "max_n_classes": 10,
            "min_n_samples_train_per_fold": 50_001,
        }
    },
    slurm_gpu_partition="alldlc2_gpu-h200",
    fake_memory_for_estimates=140,
    parallel_benchmark_fix="_large_vram",
).setup_jobs()
```
