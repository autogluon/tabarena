
<div align="center">

<div id="user-content-toc">
  <ul align="center" style="list-style: none;">
    <summary>
      <img src="https://avatars.githubusercontent.com/u/210855230" width="175" alt="TabArena Logo"/>
    </summary>
  </ul>
</div>

## A Living Benchmark for Machine Learning on Tabular Data 💫

---

| 🚀 [Leaderboard](https://tabarena.ai/) | 📂 [Example Scripts]( https://tabarena.ai/code-examples) | 📊 [Dataset Curation](https://tabarena.github.io/data-foundry/) | 📄 Papers: [TabArena-v0.1](https://arxiv.org/abs/2506.16791) · [BeyondArena](https://arxiv.org/abs/2606.30410) |
|:--------------------------------------:|:----------------------------------------------------------------------------------------:|:----------------------------------------------------------------------------------------:|:--------------------------------------------------------------------------------------------------------------:|

---
</div>

TabArena is a living benchmarking system that makes benchmarking tabular machine learning models a reliable experience. TabArena implements best practices to ensure methods are represented at their peak potential, including cross-validated ensembles, strong hyperparameter search spaces contributed by the method authors, early stopping, model refitting, parallel bagging, memory usage estimation, and more. Explore the latest results on the [live leaderboard](https://huggingface.co/spaces/TabArena/leaderboard).

This single codebase powers **two complementary benchmarks** that share the same fitting, runner, and
evaluation code:

- 🏟️ **TabArena-v0.1** — the living benchmark on **curated, IID** tabular datasets.
- 🌍 **BeyondArena** — a holistic, ***beyond-IID*** benchmark spanning **IID, temporal, and grouped**
  tasks across a wide range of dataset sizes and feature dimensionalities. 
  **BeyondArena will superseed TabArena-v0.1 in the future.**

> [!TIP]
> **New here? Start with TabArena, then graduate to BeyondArena.** Get your model working and
> competitive on TabArena's curated IID datasets first; once it holds up there, run the *same* code
> on BeyondArena to stress-test how well it generalizes beyond IID.

**TabArena** covers 51 curated datasets (9–30 splits each) and 27+ methods, including 10+ tabular
foundation models — over 50M trained models, with all validation and test predictions cached for
tuning and post-hoc ensembling. **BeyondArena** extends this to **[142 datasets](https://huggingface.co/datasets/TabArena/BeyondArena)** across IID,
temporal, and grouped task types, spanning tiny to 1M-row datasets and low- to high-dimensional
features.


## ⚡ Quickstart

> [!TIP]
> The fastest way to try TabArena end-to-end:

```bash
pip install uv
git clone https://github.com/autogluon/tabarena.git && cd tabarena
uv venv --seed --python 3.12 && source .venv/bin/activate
uv pip install --prerelease=allow -e "./packages/tabarena[benchmark]"
python examples/benchmarking/run_quickstart_tabarena_model.py   # benchmark a model that TabArena tunes
python examples/benchmarking/run_quickstart_tabarena_system.py  # benchmark a system that tunes itself
```

TabArena ranks **models** (one method, tuned by TabArena under a shared protocol) and **systems**
(a pipeline that does its own tuning and ensembling, like AutoGluon); see
[Contributing a Model or System](#contributing-a-model-or-system) for the difference and how to submit yours.
For other install paths (eval-only, editable AutoGluon, dependency), see [Installation](#-installation) below.
To try **BeyondArena** instead, run `python examples/beyondarena/run_quickstart_beyondarena_model.py`
(or `run_quickstart_beyondarena_system.py`) with the same install.

## 🕹️ Use Cases

We share more details on various use cases of TabArena in our [examples](examples):

* 🌍 **Benchmarking Beyond IID (BeyondArena)**: please refer to [examples/beyondarena](examples/beyondarena).
* 📊 **Benchmarking Predictive Machine Learning Models and Systems**: please refer to [examples/benchmarking](examples/benchmarking); to get yours onto the leaderboard, see [Contributing a Model or System](#contributing-a-model-or-system).
* 🧪 **Advanced and Specialized Usage** (incl. using a TabArena model directly on your own data): please refer to [examples/advanced](examples/advanced).
* 🗃️ **Analysing Metadata and Meta-Learning**: please refer to [examples/meta](examples/meta).
* 📈 **Generating Plots and Leaderboards**: please refer to [examples/plots](examples/plots).
* 🔢 **Per-dataset and per-split results**: not hosted. Every leaderboard script in [examples/plots](examples/plots) writes them as `results_per_split.csv` (one row per dataset, split and method) next to its figures; [`run_export_results_per_split.py`](examples/plots/run_export_results_per_split.py) writes the CSVs without the figures.
* 🔁 **Reproducibility**: we share instructions for reproducibility in [examples](examples).

### Datasets

Please refer to [Data Foundry](https://github.com/TabArena/data-foundry) ([documentation](https://tabarena.github.io/data-foundry/)) to learn more about the datasets or to contribute data.

### Contributing a Model or System

TabArena accepts two kinds of entrant: a **model** (one method that TabArena tunes under its shared
protocol) and a **system** (a pipeline that owns its own preprocessing, validation, tuning and
ensembling inside the budget TabArena hands it). TabArena is not a benchmarking service: evaluate your
method on TabArena-Lite first, open a pull request with the template, and a maintainer verifies and
re-runs it for the final entry. The details:

<details>
<summary><b>🧭 Model or system?</b> — the difference, and where each lives in the code</summary>

A **model** is one method that TabArena tunes under its shared protocol: shared preprocessing, a
validation split provided by TabArena, a search space of up to 200 configurations, bagging under the
arena's official validation protocol (TabArena: 8 folds x 1 set, asserted by the context), and the
default / tuned / tuned + ensembled variants on the leaderboard. A **system** owns its whole pipeline
(preprocessing, validation, tuning, ensembling) inside the budget TabArena hands it: AutoML frameworks
such as AutoGluon, TabFM+, LLM agents, hosted pipelines. If you would have to invent a search space for
your method, it is a model. If that makes no sense because the method searches for itself, it is a
system.

Either kind can run locally or behind a closed-source API; that is how a method is implemented, not
what it is. An **API model** keeps everything a model gets (preprocessing, validation split, bagging
with out-of-fold predictions, search space) and only its fit and predict call a remote service, so its
results match how a later local release of the same model will be used. An **API system** hands the
service the data and the constraints (time limit, metric) and does its own search behind it, as
TabPFN-3.5-Thinking does. An endpoint that fits one model on the rows it is sent is an API model.
(Chakra-Tab is an API model that we ran as a system, a mistake we will fix.) Both carry the 🔒
closed-source API tag, and the leaderboard lists them only when "🔒 Closed-source APIs" is selected
under who is competing.

| | Model | System |
|---|---|---|
| Code | `packages/tabarena/src/tabarena/models/<key>/` | `packages/tabarena/src/tabarena/systems/<key>/` |
| Quick start | [`run_quickstart_tabarena_model.py`](examples/benchmarking/run_quickstart_tabarena_model.py), [`run_quickstart_beyondarena_model.py`](examples/beyondarena/run_quickstart_beyondarena_model.py) | [`run_quickstart_tabarena_system.py`](examples/benchmarking/run_quickstart_tabarena_system.py), [`run_quickstart_beyondarena_system.py`](examples/beyondarena/run_quickstart_beyondarena_system.py) |
| Step-by-step guide | [`add-model` skill](.claude/skills/add-model/SKILL.md) | [`add-system` skill](.claude/skills/add-system/SKILL.md) |
| Test | `pytest -m models -k <Key>` | `pytest tests/tabarena/systems/` |
| Behind an API | `tags=("closed-source-api",)`, audited with `tabarena.tools.audit_model` | `tags=("closed-source-api",)`, audited with `tabarena.tools.audit_system` |
</details>

<details>
<summary><b>🔒 Inductive predictions only</b> — why a test row may not see the other test rows</summary>

TabArena evaluates inductive learning. A test row's prediction may use the training data and that
row, and nothing else: the same row predicted alone, inside the full test set or in batches of any
size gets the same prediction, up to floating-point rounding. Test rows that attend to each other,
statistics or transforms fit on the rows being predicted, and test-time training on the unlabeled
test rows are transductive and not accepted. A library with a transductive mode is integrated in its
inductive one; the [`add-model` guide](.claude/skills/add-model/references/model_patterns.md) ("The
`_fit` contract") lists what to look for. Why we require it:

- **Fairness across methods.** A method that uses the test data at prediction time gains an advantage
  over the methods and baselines that predict purely inductively, and the comparison no longer
  reflects the models' quality.
- **Representativeness.** A transductive setup here gives the model the *entire* test set at once
  rather than a batch. Outside of Kaggle-style competitions this rarely matches real-world inference,
  where predictions are made on smaller batches as the data arrives. Benchmarking transductive
  learning properly needs a dedicated benchmark and a study of which test-time batch sizes are
  realistic; in our past investigations, many of the gains vanished once batches were cut to a
  realistic size (for example 1,000 rows).

Transductive learning is an interesting direction, and we would like to support it in a separate
benchmark in the future. TabArena-v0.2 will include tests that check for this behavior, so model
developers can spot it early.
</details>

<details>
<summary><b>📬 Submission process</b> — evaluate, open a PR, verification, leaderboard update</summary>

We accept methods their authors have already evaluated with the official pipeline and confirm the
results by re-running them.

1. Say how your method differs from the entrants already on the leaderboard. A new version of an
   existing method goes into the existing folder and supersedes the old entry rather than becoming a
   new one. The leaderboard tracks the state of the art, so a new method needs promising Lite
   results, as the [TabArena paper](https://arxiv.org/abs/2506.16791) asks of new models (Appendix
   E.2): it has to compete with the established tuned baselines (gradient-boosted trees, random
   forests, MLPs), and beating only KNN and linear models is not enough. A method that builds on an
   entrant (a fine-tune of its checkpoint, a new head or readout on its backbone, a fixed
   configuration of it) also has to improve on that entrant. A second entry built on the same base
   model, such as a faster or lighter variant, needs an architecture of its own, for example a
   smaller network with fewer parameters. A variant that differs only in its inference settings
   (fewer ensemble members, a smaller context) or in a light extra training of the same weights is a
   configuration of that model and gets no entry of its own (#754, #798). As a rule we close a
   submission that misses one of these bars. Maintainers can make exceptions case by case, and the call is theirs. A method
   accepted at a peer-reviewed venue is welcome to submit or resubmit.
2. Integrate it following the guide above and run the quick start.
3. Evaluate it yourself on TabArena-Lite (`subset="lite"`, the first split of every dataset) with HPO
   where applicable (the default plus about 25 random configurations), or on the BeyondArena `core2k`
   subset. The quick starts run the official validation protocol by default; every result records
   the protocol it ran under, and a run made with `official_validation_protocol=False` is declared in
   the pull request.
4. Open a pull request; the template asks for the expected files, the results, the hardware and the
   entry-point script. You can also share the run's output directory (the `expname` folder with the
   `results.pkl` files) so we can verify and integrate the results directly.
5. A maintainer reviews the pull request, then runs the method on the full task set on the
   benchmark hardware for the final entry. We are happy to help with the integration and the run.
6. Maintainers verify that run against your Lite results, and the person you name in the template
   signs off on it, which marks the entry as verified. An API model or API system is also audited
   before the run: maintainers read what its client sends and probe the API for transduction and
   label lookup (`tabarena.tools.audit_model` / `tabarena.tools.audit_system`). Its submission
   provides an evaluation key with quota for the full run (an API model needs about nine fits per
   split and configuration), the concurrency the API allows, the hardware behind it, and what runs
   behind it.
7. The results are processed, hosted and registered, and the pull request is merged.
8. The leaderboard is regenerated from the hosted results after the merge, usually within days.

A provider can also have a method benchmarked shortly before its public launch: a new version of a
hosted API, or a model whose code and weights are published on the launch date. The launch has to be
set and no more than two weeks after our run. A pre-launch run is for a release that is ready, so we
do not hold results for a paper decision, a conference or any other event that may come later; if
the launch slips past the two weeks, we drop the run and the method can be submitted the usual way
once it is public. We run the exact version that launches (the API version already served in
production but not announced yet, or the release the pull request will pin), and the evaluation is
fixed when the run starts (configuration, time limit, client or package version), as for any
submission. A change before the launch is a new submission, not a rerun of the old one. Maintainers
keep the run and its results private. On the launch date, the pull request with the method and the
results opens and the leaderboard update follows. If the launched version differs from the one we
ran, nothing is published and the run is repeated on the launched version. Ask for a pre-launch run
by mail (mail@tabarena.ai), not in a public issue.

Questions go through the [issue forms](.github/ISSUE_TEMPLATE): one for model and system
submissions, one for leaderboard or dataset questions that touch this code base. Pure leaderboard
questions belong in the [leaderboard's Community tab](https://huggingface.co/spaces/TabArena/leaderboard/discussions),
dataset questions in [Data Foundry](https://github.com/TabArena/data-foundry). Anything else: mail@tabarena.ai.
</details>

### More Documentation

There is no separate documentation site yet; the detailed reference lives in the repo and is written
for humans and coding agents alike. [`AGENTS.md`](AGENTS.md) covers the architecture, the core data
flow, models vs systems, entrant pools, caching, and the maintainer flows (processing and uploading
results, releasing to PyPI). The skills in [`.claude/skills/`](.claude/skills) are step-by-step guides:
[`add-model`](.claude/skills/add-model/SKILL.md) and [`add-system`](.claude/skills/add-system/SKILL.md)
for integrating a new entrant, [`benchmark-model`](.claude/skills/benchmark-model/SKILL.md) for running
it on the benchmark cluster, [`upload-method`](.claude/skills/upload-method/SKILL.md) and
[`update-leaderboard`](.claude/skills/update-leaderboard/SKILL.md) for publishing results, and
[`adapt-tabarena`](.claude/skills/adapt-tabarena/SKILL.md) for building your own domain benchmark on
top of TabArena. The [examples](examples) are the runnable tour.

# 🪄 Installation

> [!IMPORTANT]
> Requires Python **3.11–3.13** and [uv](https://docs.astral.sh/uv/getting-started/installation/).

TabArena is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/); its installable
packages live under `packages/` (`tabarena`, `bencheval`, `tabflow`). Install the `tabarena`
package directly from `packages/tabarena` with the extras you need. The `--prerelease=allow` flag is
required so uv resolves the pre-release dependency.

First clone the repo and create a virtual environment (one time):

```bash
git clone https://github.com/autogluon/tabarena.git
cd tabarena
uv venv --seed --python 3.12
source .venv/bin/activate
```

Then pick the install path that matches what you want to do:

<details>
<summary><b>📊 Evaluation only</b> — leaderboards, metrics & plots, no model fitting</summary>

Loads cached results and computes/plots leaderboards & metrics (ELO, win-rates, ranks). Depends on `autogluon.tabular` (not the full AutoGluon meta-package) — no model-fitting libraries and no torch.

```bash
uv pip install --prerelease=allow -e "./packages/tabarena[plot]"
```
</details>

<details>
<summary><b>🚀 Benchmark</b> — core set of models for benchmarking</summary>

Installs the core models used for standard benchmarking: `tabpfn`, `tabicl`, `ebm`, `search_spaces`, `realmlp`, `tabdpt`, `tabm`.

```bash
uv pip install --prerelease=allow -e "./packages/tabarena[benchmark]"
```
</details>

<details>
<summary><b>➕ Benchmark + Extended</b> — core models plus the extended model set</summary>

> The `extended` extra is **experimental** and may fail to resolve or install due to incompatible version requirements 
> across model dependencies. Use it only if you specifically need every model in a single environment; 
> otherwise prefer `benchmark` or `benchmark` plus one specific model.

Layers the extended model set (`modernnca`, `xrfm`, `sap-rpt-oss`, ...) on top of the core benchmark set.

```bash
uv pip install --prerelease=allow -e "./packages/tabarena[benchmark,extended]"
```

To install only one extended model on top of `benchmark` (recommended over `extended` when you only need a single extra model), pass its extra by name — for example, just `xrfm`:

```bash
uv pip install --prerelease=allow -e "./packages/tabarena[benchmark,xrfm]"
```
</details>

<details>
<summary><b>🛠️ Developer</b> — editable AutoGluon + editable TabArena</summary>

Create a virtual environment in your workspace directory (it spans both repos cloned below, so `.venv` lives at the workspace root rather than inside either repo):

```bash
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
```

Install editable AutoGluon and TabArena:

```bash
git clone https://github.com/autogluon/autogluon.git
./autogluon/full_install.sh

git clone https://github.com/autogluon/tabarena.git
uv pip install --prerelease=allow -e "./tabarena/packages/tabarena[benchmark]"
```

> In PyCharm, mark `packages/tabarena/src/` and each `autogluon/src/` subdirectory as **Sources Root** so imports resolve.

</details>

<details>
<summary><b>🧪 PyPI</b> — experimental pre-releases, no clone needed</summary>

`tabarena` and `bencheval` are published to PyPI as pre-releases for projects that cannot depend on git URLs, so pass `--pre` (pip) or `--prerelease=allow` (uv). The core package and `[plot]` are complete. Model extras whose upstream package is only available from git (`tabfm`, `sap-rpt-oss`, `exaone_tabular`) are empty on PyPI; the model's install hint tells you what to install by hand. The git checkout above stays the recommended install.

```bash
uv pip install --prerelease=allow "tabarena[plot]"   # or: pip install --pre "tabarena[plot]"
uv pip install --prerelease=allow bencheval          # leaderboard engine only
```
</details>

<details>
<summary><b>📦 Use TabArena as a dependency</b></summary>

Add one of the following to your project's dependencies:

```toml
# TabArena depends on a pre-release of AutoGluon, so allow pre-releases when installing
# (e.g. `uv pip install --prerelease=allow ...` or `pip install --pre ...`).
# Alternatively, pin AutoGluon to a specific pre-release (an exact `==` pin resolves a
# pre-release without the flag), e.g. add `"autogluon.tabular==1.5.1b20260626"`.

# From PyPI (experimental pre-releases; each tabarena release pins its matching bencheval):
"tabarena>=0.1.0a1"
# From git (tip of main; publishable to PyPI only as a source-only extra, see issue #495):
"tabarena @ git+https://github.com/autogluon/tabarena.git#subdirectory=packages/tabarena"
```

</details>

# 📦 TabArena Artifacts

TabArena caches predictions, results, and leaderboards as downloadable artifacts so you can reproduce or extend any analysis without re-running the benchmark.

<details>
<summary><b>Artifact tiers, sizes, and examples</b></summary>

> Artifacts download to `~/.cache/tabarena/` by default. Override the location with the `TABARENA_CACHE` environment variable.
> 
> Raw data is **~100 GB per method type**. Point `TABARENA_CACHE` at a large disk before downloading it.

| Tier | Contents | Size / method | Example |
|---|---|---|---|
| **Raw data** | Per-child test predictions, full metadata, system info | ~100 GB | [`inspect_raw_data_and_verify_splits.py`](examples/meta/inspect_raw_data_and_verify_splits.py) |
| **Processed data** | Minimal data for HPO simulation, portfolios, leaderboards | ~10 GB | [`inspect_processed_data.py`](examples/meta/inspect_processed_data.py) |
| **Results** | Per-config / HPO DataFrames (test error, val error, train time, inference time) | <1 MB | [`run_generate_main_leaderboard.py`](examples/plots/run_generate_main_leaderboard.py) |
| **Leaderboards** | Aggregated ELO, win-rate, average rank, improvability | <1 MB | — |
| **Per-split results** | One row per dataset, split and method: test and validation error, train and inference time, imputed flag. Generated locally from the results tier, not hosted | — | [`run_export_results_per_split.py`](examples/plots/run_export_results_per_split.py) |
| **Figures & Plots** | Generated from results and leaderboards | — | — |

</details>


# 📄 Citation

> If you use this code in a scientific publication, please cite the relevant paper(s): **TabArena**
> for the living IID benchmark, and **BeyondArena** for the beyond-IID benchmark.

### TabArena

**TabArena: A Living Benchmark for Machine Learning on Tabular Data**
Nick Erickson, Lennart Purucker, Andrej Tschalzev, David Holzmüller, Prateek Mutalik Desai, David Salinas, Frank Hutter
*NeurIPS 2025, Datasets and Benchmarks Track*

📄 [arXiv](https://arxiv.org/abs/2506.16791) · 🎤 [NeurIPS poster & video](https://neurips.cc/virtual/2025/loc/san-diego/poster/121499)

<details>
<summary><b>BibTeX</b></summary>

> The entry uses `year=2026` because NeurIPS'25 proceedings are published in 2026.

```bibtex
@article{erickson2026tabarena,
  title   = {TabArena: A Living Benchmark for Machine Learning on Tabular Data},
  author  = {Erickson, Nick and Purucker, Lennart and Tschalzev, Andrej and Holzm{\"u}ller, David and Desai, Prateek and Salinas, David and Hutter, Frank},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {38},
  year    = {2026}
}
```

</details>

### BeyondArena

**Beyond IID: How General Are Tabular Foundation Models, Really?**
Lennart Purucker, Andrej Tschalzev, Nick Erickson, Gioia Blayer, David Holzmüller, Alan Arazi, Alexander Pfefferle, Mustafa Tajjar, Gaël Varoquaux, Frank Hutter

📄 [arXiv](https://arxiv.org/abs/2606.30410)

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@misc{purucker2026beyondiid,
  title         = {Beyond IID: How General Are Tabular Foundation Models, Really?},
  author        = {Purucker, Lennart and Tschalzev, Andrej and Erickson, Nick and Blayer, Gioia and Holzm{\"u}ller, David and Arazi, Alan and Pfefferle, Alexander and Tajjar, Mustafa and Varoquaux, Ga{\"e}l and Hutter, Frank},
  year          = {2026},
  eprint        = {2606.30410},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.30410}
}
```

</details>


--- 
## Relation to TabRepo 

TabArena was built upon and now replaces [TabRepo](https://arxiv.org/pdf/2311.02971). To see details about TabRepo, the portfolio simulation repository, refer to [tabrepo.md](tabrepo.md).

## Research code
This repository contains research code intended for academic research and experimentation. It is not production-ready and should be reviewed, tested, and secured before use in production.
