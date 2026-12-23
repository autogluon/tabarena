# TabArena-v0.2: start here

This is only for TabArena-v0.2. TabArena-v0.1 and BeyondArena were run differently; see their papers
([TabArena-v0.1](https://arxiv.org/abs/2506.16791), [BeyondArena](https://arxiv.org/abs/2606.30410)).

This page is for people. It shows how the benchmark works, what to do in which situation, and what a maintainer signs.
Agents read [SKILL.md](SKILL.md), and the numbered rules are in [references/](references/).

## The benchmark in one picture

```mermaid
flowchart LR
    DF["Data Foundry release<br/>datasets, outer splits, metrics, seeds"] --> P[Plan]
    CFG["config.py<br/>limits, machines, pipeline, rating"] --> P
    L["ledger.py<br/>entrants, runs, decisions, questions"] --> P
    M["Method<br/>model or system, one frozen version"] --> C[Certify: rules, leaks] --> P
    P --> R["Run<br/>one item per method, config and split"]
    R --> S["Result store<br/>records and predictions"]
    S --> E["Evaluate<br/>threshold, temperature, ensemble, Elo, cost"]
    E --> B[Leaderboard]
    E --> D{Maintainer decides} --> L
```

Five ideas are enough to follow the rest:

* The config states every value of the protocol. If you want to know a number, look there.
* The ledger states every decision. An entrant is a model at one version with its pipeline, and a line is a model with
  everything made from it. The leaderboard shows one entrant per line.
* Every model runs on the same splits of the same datasets: the `core` splits, more for a dataset whose ranking is noisy.
* A subset is a group of datasets by a rule, such as all datasets with a text column. It has an Elo of its own.
* A model that does not fit in memory or time takes the next fallback step it declared, and the record says so.

## What do you want to do?

```mermaid
flowchart TD
    Q{I have ...} --> M[a new model or system]
    Q --> V[a new version of a model]
    Q --> D[a new dataset]
    Q --> S[a better step, such as an encoder]
    Q --> O[an open question]
    Q --> P[a change to the protocol]
    M --> M1["/add-model or /add-system,<br/>pick the steps, /benchmark-model"] --> X
    V --> V1["Freeze the version, new entrant<br/>with its parent, /benchmark-model"] --> X
    D --> D1["Data Foundry release, core roster on all splits,<br/>then every admitted entrant on core"] --> D2[Maintainer moves the release: a refresh]
    S --> S1[The seven steps below]
    O --> O1{Is there evidence<br/>or a met trigger?}
    O1 -- yes --> O2[Run it and write the answer]
    O1 -- no --> O3[Park it in the ledger]
    P --> P1["Config or code, rule and decision log<br/>in one pull request"]
    X["Compare it with the leaderboard"] --> Y[Maintainer decides: admit, choose or keep as candidate]
```

You can say it in your own words, for example "benchmark this model on v0.2", "should LightGBM get the new text
encoder?", or "which experiments are open?". Claude finds the procedure in [SKILL.md](SKILL.md).

## A better step, from idea to leaderboard

A new model brings its own choices. The models already on the board do not improve by themselves, so when a better
encoder, feature step or calibration appears, this is how they get it without paying for everybody at once. The example
is TILE, a text encoder that costs more than TF-IDF.

```mermaid
flowchart TD
    A["Step 1: Which datasets can the step change?<br/>The subset it acts on"] --> B{"Step 2: Pilot on one strong model:<br/>higher Elo on that subset?"}
    B -- no --> X[Write the answer, stop]
    B -- yes --> C{"Step 3: Priced, flagged,<br/>checked for leaks?"}
    C -- no --> C1[Do that first] --> C
    C -- yes --> D["Step 4: Round one: front and top models,<br/>on the subset and on all data"]
    D --> E{"Step 5: Per model: higher Elo,<br/>not just noise?"}
    E -- no --> K[Keeps its old step]
    E -- yes --> F{"Step 6: Is the old version<br/>still the cheaper choice?"}
    F -- yes --> G[Old version stays as a marked second row]
    F -- no --> H[New version replaces it]
    G --> I[Step 7: Refresh: every other model gets all accepted steps]
    H --> I
    K --> I
```

A maintainer signs steps 4 (the cost), 5, 6 and 7. The same steps with their question, and where TILE stands:

| Step | Question | If not | TILE on 2026-12-23 |
|---|---|---|---|
| 1 | Which datasets can the step change? | | The text subset: 22 datasets, 140 core splits |
| 2 | Does one strong model get a higher Elo there? | Write the answer and stop | Causilo-1.5: +82 Elo, better on 13 of 22 datasets |
| 3 | Is it priced, flagged and checked for leaks? | Do that first | Flag: yes, it reads text with Llama 3.1 8B. Memory test: 10 datasets clear, 12 with cells too short for a verdict |
| 4 | Round one: the front and the top models, on the subset and on all data | A maintainer says no to the cost | 8 models have run, Causilo-1.5 as the pilot |
| 5 | Per model: a higher Elo, and more than noise? | The model keeps its old step | Yes for 7 of the 8. No for TabPFN-3.5, whose Elo does not rise |
| 6 | Is the old version still the cheaper choice? | It goes | Yes for all 7, so TF-IDF stays as their marked second row |
| 7 | Has the refresh come? | The other models wait | 14 models wait |

A refresh is a new dataset release, or the moment a maintainer calls it. Every waiting model then gets all steps
accepted since the last one, so it is rerun once and not per step. The second row is outside the rating: it changes
nobody's Elo and is there for readers who prefer speed.

The rules are in [references/updates.md](references/updates.md).

## What a maintainer signs

Claude runs, measures and recommends. These are never decided by an agent or a program:

| Call | You get |
|---|---|
| The cost of a launch | The estimate next to the recommended amount in the config |
| What is on the leaderboard: admit, choose, second row, retire | The comparison: Elo with interval, errors per dataset, cost |
| Whether a gain is noise | The paired gain with its interval |
| What a leak finding means for a model | The finding and the training-data flag |
| A failed item as unfixable, or a rerun at a lower fallback step | What was tried, and why it might pass now |
| The state of an open question | The evidence, or the trigger that was met |
| A change of the protocol, the core roster or the release | The rule, the change and what has to run again |

Whoever submits a model picks its steps: text encoder, inner validation, threshold, temperature, ensemble. Leaving one
out to be faster is fair. One submission is accepted at a time, so the submitter finds out which version to send.

## Where things live

| You look for | Open |
|---|---|
| A value: limit, machine, price, folds, configs | [`arena/config.py`](../../../packages/tabarena/src/tabarena/contexts/tabarena_v0pt2/arena/config.py) |
| Attempts and memory guards of a failed item, the recommended cost of a round | `FailurePolicy` and `UpdatePolicy` in [`run_config.py`](../../../packages/tabarena/src/tabarena/contexts/tabarena_v0pt2/run_config.py) |
| Who is on the leaderboard and why | `arena/ledger.py`, and its summary `arena/ROSTER.md` |
| What to know before you quote a result: fallbacks used, training data, what the times leave out | `arena/REPORT.md` |
| Which datasets are in a subset | `arena/dataset_subsets.py`, or `python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets` |
| Which experiments are open or parked | `python -P -m tabarena.contexts.tabarena_v0pt2.ledger questions` |
| How far a run is | `python -P -m tabarena.contexts.tabarena_v0pt2.ledger status --store <folder>` |
| A rule, by topic | The index in [SKILL.md](SKILL.md#reference-files) |
| A word | [references/glossary.md](references/glossary.md) |
| Why something was decided, and what is open | [references/decisions.md](references/decisions.md) |
