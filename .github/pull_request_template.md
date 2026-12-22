<!-- Keep the body short. Reviewers read the summary and open Details only when they need to. -->

## Summary

<!-- Two to four sentences: what changed and why. -->

<details>
<summary>Details</summary>

<!-- The longer description for reviewers: design decisions, alternatives considered, how to verify the change. Delete this block if the summary says it all. -->

</details>

## Tests

<!-- The commands you ran, e.g. `ruff check . && ruff format --check .` and `pytest tests/tabarena/<area> -q`. -->

## Model or system submission

<!-- Delete this section if the PR is not a model or system submission. -->

TabArena is not a benchmarking service. We accept methods their authors have already evaluated with the official pipeline and confirm the results by re-running them. See [Contributing a Model or System](https://github.com/autogluon/tabarena#contributing-a-model-or-system).

The leaderboard tracks the state of the art in tabular prediction, so a new method needs promising TabArena-Lite results, as the [TabArena paper](https://arxiv.org/abs/2506.16791) asks of new models (Appendix E.2). It has to compete with the established tuned baselines (gradient-boosted trees, random forests, MLPs); beating only KNN and linear models is not enough, and a method at the level of the default random forest or below adds no information to the leaderboard. A method that builds on an entrant already on the leaderboard (a fine-tune of its checkpoint, a new head or readout on its backbone, a fixed configuration of it) also has to improve on that entrant in your own Lite results. A second entry built on the same base model, such as a faster or lighter variant, needs an architecture of its own, for example a smaller network with fewer parameters; a variant that differs only in its inference settings (fewer ensemble members, a smaller context) or in a light extra training of the same weights is a configuration of that model and gets no entry of its own. As a rule we close a pull request that misses one of these bars. Maintainers can make exceptions case by case, and the call is theirs; if you think your method warrants one, say why in the description. A method accepted at a peer-reviewed venue is welcome to submit or resubmit, since readers want to know where published methods stand.

A submission reaches the leaderboard in five stages. This pull request is stage 1; maintainers drive the other four and post in the PR as each one completes, so this thread is the record of the submission.

1. Pull request with the method. You integrate the model or system, run the quick start and the TabArena-Lite evaluation, and open this PR with the checklists below filled in. Reviewers check the wrapper against the protocol (the validation split TabArena passes, time limits, resources, seeds), the validation protocol the results record (the official one unless the PR declares otherwise), the dependency pin and license, and the Lite results, and help fix what the review finds.
2. Benchmark run. Once the review is through, a maintainer runs the method on the full TabArena task set on the benchmark hardware: all splits of every dataset, and for a model the default configuration plus the full search space. Every entrant is measured this way, so your run from stage 1 is never the final entry. The run is recorded in `packages/tabflow/BENCHMARK_LOG.md` and the maintainer posts the resulting leaderboard position here.
3. Verification and sign-off. Maintainers compare the run with the Lite results from stage 1 and look into failed splits and time-limit hits; a mismatch goes back to stage 1 or 2 with a fix. Then the person named under "Results" below confirms in the PR that the run reflects the method as intended (the right version, checkpoint and hyperparameters). That confirmation marks the entry as verified on the leaderboard. Without it the entry is still listed, but as unverified.
4. Upload and merge. The maintainer processes the raw results, hosts the artifacts (results, processed predictions and raw predictions), records the hosted locations and the verification status in the method's `info.py`, registers the method in the arena's method collection, and merges the PR. A merged method therefore always has hosted results behind it.
5. Leaderboard update. After the merge, the website artifacts are regenerated from the hosted results and the leaderboard is refreshed with a new version entry that names the method. This happens in batches with other new entries, usually within days of the merge.

A method benchmarked before its public launch (a pre-launch run, see "Submission process" in the README) went through stages 2 and 3 privately; its pull request opens on the launch date with the results, and stages 4 and 5 follow.

Kind: <!-- model or system, and local or API (an API model runs under TabArena's protocol with its fit and predict calling a remote service; an API system gets the data and the constraints and does its own search); if it replaces or builds on an entrant already on the leaderboard, name it -->

**Files**

- [ ] Model: `models/<key>/{__init__,model,hpo,info}.py`, a lazy entry in `models/__init__.py`, the extra in `packages/tabarena/pyproject.toml` (also listed in `extended`), the family in `website/website_format.py`. A `tests/tabarena/models/smoke_configs.py` override only if the toy fit needs it; tests specific to the model in `models/<key>/tests/` (outside CI), never in `tests/`, and no edits to shared test infrastructure.
- [ ] System: `systems/<key>/{__init__,system,hpo,info}.py` with `MethodMetadata.system(...)` and `tags` chosen from `with-llm` / `closed-source-api`, plus the extra in `packages/tabarena/pyproject.toml`.
- [ ] Logo: when the leaderboard shows no logo yet for the `organization` in `info.py`, attach one to this PR description (square SVG or PNG of at least 128 px, transparent background, readable on a dark background). Maintainers add it to the leaderboard Space, so it is not a file in this repository.

**Implementation**

- [ ] Model: `_fit` uses the `X_val` / `y_val` that TabArena passes (no internal cross-validation, hold-out split or tuning on the training data), and the search space in `hpo.py` supports about 200 configurations. Variants are search-space parameters, not separate models.
- [ ] Predictions are inductive: a test row's prediction depends only on the training data and that row, so it does not change with the other test rows, their order or the batch size. No test rows attending to each other, no statistics or transforms fit on the rows being predicted, no test-time training on the test rows; a library with a transductive mode runs in its inductive one (see "Inductive predictions only" in the README).
- [ ] `time_limit`, `num_cpus` / `num_gpus` and the seed are wired through, and a system stops inside `time_limit` (and forwards `memory_limit` where its library has a setting for it); nothing is monkey-patched globally; optional imports stay inside the wrapper; the model pickles for parallel bagging.
- [ ] The dependency is pip-installable with an exact pin (PyPI version or git commit, no vendored code) and the extra matches `pip_extra` in `info.py`; Hugging Face checkpoints pin a revision. Gated weights are fine (TabPFN's are gated) when maintainers can get access with their own Hugging Face account; the PR names the gated repository, and the token comes from the maintainer's Hugging Face login (`HF_TOKEN` or `hf auth login`), never from the code. The license, the paper and documentation links, and the supported problem types are stated.
- [ ] API model or API system (`tags=("closed-source-api",)`): the key is read from an environment variable at call time and never pickled; requests never carry the dataset name or split. An API model's requests carry only the fold's training rows, the rows to predict, the problem type and its hyperparameters (no time limit, no metric), and `python -P -m tabarena.tools.audit_model --model <Name> --offline` ran. An API system's requests carry only the training table, the test features and the task's problem type, metric, time limit and config, and `python -P -m tabarena.tools.audit_system --system <Name> --offline` ran. Paste the request outline below. State the concurrency the API allows, the hardware and the models behind it, the API version the wrapper records, and how maintainers get an evaluation key.
- [ ] `ruff check` and `ruff format --check` pass. Model: `pytest -m models -k <Key>` passes. System: `pytest tests/tabarena/systems/` passes and the system quick start ran.

**Results** (we need these before we re-run the method)

- [ ] TabArena-Lite (`subset="lite"`) with the official pipeline: the default plus about 25 random HPO configurations where the method has a search space; or the BeyondArena `core2k` subset. The run used the arena's official validation protocol (the default); a run made with `official_validation_protocol=False` says so here and why.
- [ ] The Lite leaderboard below shows the method competing with the tuned tree ensembles and MLPs and, when it builds on an entrant, includes that entrant with the method ahead of it. Otherwise the description names the peer-reviewed venue or says why the method should be an exception.
- [ ] The hardware (CPU, GPU, RAM) and the entry-point script are stated below.
- [ ] Optional: a link to the run's output directory (the `expname` folder with the `results.pkl` files, zipped or as a GitHub / Hugging Face release) so we can verify and integrate the results directly.
- [ ] Who signs off on the maintainer re-run on behalf of the authors: <!-- GitHub handle -->

<!-- Paste the leaderboard table printed by the quick start, the hardware, and the command you ran. -->

---

By submitting this pull request, I confirm that you can use, modify, copy, and redistribute this contribution, under the terms of your choice.
