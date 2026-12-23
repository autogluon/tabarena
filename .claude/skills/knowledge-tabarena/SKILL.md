---
name: knowledge-tabarena
description: The TabArena-v0.2 protocol as numbered rules with the code that holds each, the procedures for a new model, dataset, pipeline step, open question or protocol change, a glossary and the decision log. Use this skill whenever a question is about what the v0.2 benchmark requires or allows, e.g. "may a method use the test rows together", "what runs on the fit clock", "when is a method complete", "what does certify check", "why was X decided", and whenever a v0.2 model, dataset or better encoder is added, rerun or decided on, e.g. "should the other models get TILE", "who reruns with the new step", "put this entrant on the leaderboard", "which experiments are open". Only for TabArena-v0.2, not for TabArena-v0.1 or BeyondArena.
user-invocable: true
---

# TabArena-v0.2: the protocol

This is only for TabArena-v0.2. TabArena-v0.1 and BeyondArena were run differently; see their papers
([TabArena-v0.1](https://arxiv.org/abs/2506.16791), [BeyondArena](https://arxiv.org/abs/2606.30410)) and AGENTS.md.

People start with [README.md](README.md). This page is for agents: how to answer, the principles, the procedures and
an index of the rules.

## How to use it

1. Open the one reference file that holds the topic (index below) and cite the rule by its id, for example `R-ACCESS-2`.
2. Open the code pointer in the "Held by" column before you rely on a detail. `tabarena/...` lives under
   `packages/tabarena/src/`, `tabflow/...` under `packages/tabflow/src/`.
3. Read a value from the config, `packages/tabarena/src/tabarena/contexts/tabarena_v0pt2/arena/config.py`. It states
   the values of the protocol; those no config changes are defaults in `run_config.py` next to that folder. A rule names the field and never repeats the number.
4. A rule whose "Held by" says "planned" is decided and has no code yet. Say so when you cite it.

`arena/` below is that folder, and `ledger <command>` is
`python -P -m tabarena.contexts.tabarena_v0pt2.ledger <command>`.

## Principles

- One function, `run_item`, runs one config of one method on one outer split. A model and a system run through it and write the same record.
- Every stage has a default that a method can replace by naming another element, and the record names what ran.
- A model has declared fallback steps, and each one used is recorded. Anything beyond them is a failure with a record, and a person decides what it means.
- A method cannot tell which dataset it runs on, and no rule depends on a dataset's identity.
- Whatever a method names runs on its own clock.
- Results are written once. A correction is a new upload.
- The agent measures, proposes and states the cost. A maintainer decides what is run and what is on the leaderboard.

## Procedures

### Add a model or a system

1. Integrate it with the add-model or the add-system skill, and freeze its settings
   (`python -P -m tabarena.method.history freeze <Method> --note "..."`).
2. State `training_data` in the `info.py` of a pretrained model: trained on real data or not, with the source
   (R-ARENA-26).
3. Ask the submitter or the maintainer for a pick on every step with several accepted options (R-ARENA-24). Propose
   one per step: say whether either option could reach the Pareto front, and what each costs. A proposed new step
   takes the third procedure.
4. Certify it: `tabflow certify --store <run store> --method <Method>`, for a pretrained model also
   `--tier contamination --release <name@version>` (R-ACCESS-8), and `ledger certify <entrant>` for an entrant that
   replaces a feature step.
5. Write an `Entrant` with its picks and a `Run` with its question into `arena/ledger.py`.
6. `ledger plan <run> --store <run store> --results <result store>` prints the plan command. Launch and watch it with
   the benchmark-model skill, after the maintainer agreed to the cost.
7. Pack, upload and check the results (upload-method skill, section "TabArena-v0.2"). `ledger status --store <folder>`
   says whether the entrant is complete with no imputed cell.
8. `ledger compare <entrant> --store <folder>` gives the evidence. Show it, and write the maintainer's call as a
   `Decision` that names the run, the run's `Answer` and then `ledger write` and `ledger report`.

A new version of a model is a new entrant with its parent, and it starts at the fallback steps of the earlier run
(R-ARENA-23). It does not join the core roster (R-ARENA-12).

### Add a dataset

1. Build it in Data Foundry and make a release that holds it.
2. Add a `datasets` run of the core roster, on `full`, for the new datasets (R-ARENA-14).
3. `python -P -m tabarena.contexts.tabarena_v0pt2.core --store <store> --write` adds its core count, and
   `python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --measure` its facts, which put it into its subsets.
4. Run every admitted entrant on its core splits. Move `config.release` once every chosen entrant is complete there.
5. A release is a refresh: propose every step accepted since the last one for the models that waited (R-UPDATE-6),
   and go through the open questions (`ledger questions`).

### Test and adopt a better step

The rules are in [references/updates.md](references/updates.md). Whenever you see an idea for a step that could help
more than one model, propose this path.

1. Write the element with the subset it `acts_on` and a test that it changes nothing elsewhere (R-METHOD-15).
2. Pilot it on one strong model: an entrant with its parent, one run, `ledger compare`. No gain: write the answer, stop.
3. Check the price, the flag and the leaks (R-UPDATE-2).
4. Compute round one from the current leaderboard: the front and the top models, on the affected subset and on all
   data (`config.updates`). State models, cost and the recommendation of the config, and ask before you launch.
5. Per model, show the paired gain with its interval, the Elo on the subset and overall, and the cost. Recommend, and
   let the maintainer decide.
6. Where neither version beats the other on error and cost, propose the cheaper one as the second row (R-UPDATE-5).
7. Leave the other models for the refresh, and keep the open part as a `Question`.

### Answer or reopen a question

1. `ledger questions` lists them by state and marks a parked one whose trigger is met.
2. A new question is an entry with what holds now, its subset and what would reopen it. The maintainer sets the state.
   A general idea without a test is not a question.
3. A run answers it: name the question in the run, write the `Answer`, and change the config if the answer changes a value.
4. Someone who disputes a decided choice shows evidence that can be repeated on our splits (R-UPDATE-8).

### Change the protocol

1. Find the rule and its code pointer. Propose the change and wait for the maintainer's yes.
2. Change the config or the code, the rule and [references/decisions.md](references/decisions.md) in one pull request.
   Never reuse or renumber a rule id.
3. A change to the default pipeline is a new version of every method that uses it (R-METHOD-13), and results that ran
   under the old value need a rerun or a stated reason why not.
4. Run `pytest tests/tabarena/test_knowledge_skill.py`. It fails for a cited id that does not exist, for an id used
   twice, and for a pointer to code that is gone.

## Reference files

| File | Rules | Open it for |
|---|---|---|
| [references/access.md](references/access.md) | `R-ACCESS`, `R-TASK` | What a method may see, leak checks, releases, the feature cache |
| [references/time.md](references/time.md) | `R-TIME` | Clocks, limits, reported times, costs |
| [references/failures.md](references/failures.md) | `R-FAIL` | Failed items, reruns, imputation, the fallback ladder |
| [references/validation.md](references/validation.md) | `R-SEED`, `R-VAL` | Seeds and inner folds |
| [references/scoring.md](references/scoring.md) | `R-SCORE`, `R-TUNE` | Metrics, temperature, threshold, tuned and ensembled entries |
| [references/methods.md](references/methods.md) | `R-METHOD` | Settings, elements, weights, versions |
| [references/certify.md](references/certify.md) | `R-CERT` | Certificates and gates |
| [references/storage.md](references/storage.md) | `R-STORE` | Uploads, studies, mirrors, data checks |
| [references/arena.md](references/arena.md) | `R-ARENA` | Splits, subsets, the ledger, submissions, disclosure |
| [references/updates.md](references/updates.md) | `R-UPDATE` | Rerunning models with a better step |
| [references/glossary.md](references/glossary.md) | | What a term means |
| [references/decisions.md](references/decisions.md) | | What was decided, and what is still open |
