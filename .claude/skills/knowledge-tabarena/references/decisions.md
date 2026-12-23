# Decisions and status

## Status until the freeze

As of 2026-12-23. When a row changes, change its date with it.

| Topic | Status | Where |
|---|---|---|
| Budgets, machines, GPU | Settled | Fields of the config (R-TIME-5) |
| Reference entry and allowed failures | Settled | `config.rating`, no bound on imputed cells, and the board has none (R-FAIL-5) |
| Configs per tuned model | Settled for now | `config.tuning`; the run itself needs a maintainer's go (R-TUNE-1) |
| Rare classes | Settled | Dropped below two rows or groups, and disclosed (R-VAL-3) |
| Dependence on other test rows | Settled | A gate (R-ACCESS-4) |
| Updating models with a better step | Settled | [updates.md](updates.md) |
| Subsets and scopes | Settled | One catalog; a scope follows from the step (R-ARENA-17, R-ARENA-20) |
| Training-data flag | Settled | Stated for every pretrained model on the board and for TILE; `arena/REPORT.md` lists them (R-ARENA-26) |
| Leak checks | Models: built, not run | The `contamination` tier has no result for a model on the board (R-ACCESS-8). TILE's Llama 3.1 8B had its memory test on 2026-12-23 (R-ACCESS-9): 10 text datasets clear, 12 without a verdict because their cells are too short. The first pass flagged `phreshphish_phishing_pages` (5.1% of 196 titles recited): the page's address, read before the title, spells it out. Without such cells 1.6% of 1,085 titles are recited, mostly Bible verses, and the pages were collected after the model's training data ends |
| Line view on the website | Open | The table exists (`ledger line`), and no page shows it |
| Scope of a changed fallback step | Open | Such an entrant runs on every dataset |
| Final dataset release | Later | The config names a development release |
| Where the results live | Later | R2 with its lock (R-STORE-4) |

## Protocol review of 2026-12-23

| Topic | Decided |
|---|---|
| Round one | The front and the top models, on the affected subset and on all data together. |
| Evidence | A higher Elo on the subset, and a maintainer decides whether it is noise. |
| Two versions of a model | The cheaper one stays as a marked second row outside the rating. |
| Other models | They follow at the refresh, not after round one. |
| Costs | Never a cap in numbers. The config recommends, and a maintainer decides. |
| Default step | There is no real default. A submitter picks each step with several accepted options and may propose a new one; TF-IDF is a fallback for a model that cannot use another encoder. |
| Several versions of a submission | One submission at a time with picked steps, the rest case by case. |
| Training data | A yes or no flag for models and encoders, and yes without a source. |
| Leak checks | Column order for pretrained models, and a memory test for text encoders. |
| Words | "Splits" for full, core and lite. "Subset" only for datasets. |
| Config | It states every value of the protocol, and planning fails when the code disagrees. |
| Reported time | It includes fitting the ensemble, the threshold and the temperature. Failed attempts are left out. |
| Systems | Their budget and their own validation are fair and need no disclosure. |
| "Verified" | It is called "data checked", because it says nothing about a reproduction. |
| Open questions | Entries of the ledger. General ideas, such as better text or spectra encoding, are not listed. |
| Threshold | A holdout for models without validation. Cross-validation is parked. |

## Design board

| Id | Decided |
|---|---|
| D1, D40, D41, D44 | Budgets are a policy with settable values. The values are in the config. |
| D3 | 20 configs per tuned model for every task, for now. |
| D4 | Early stopping on the validation fold. The types carry a third row set per fold for the ablation. |
| D5 | Custom samplers are allowed and tagged. Every element is seeded and general. |
| D6 | One fixed fallback encoder per kind for SMILES and spectra, ported into TabArena. |
| D7 | The task metric is available inside every fit. A deviance metric names its objective. |
| D8 | A metric without an optimum gets a reference value where one exists, and the negated score otherwise. |
| D9, D32 | Outer splits ship in the container. Inner splits are TabArena code (5 folds on the leaderboard), and every method builds and reports its own validation. |
| D11 | The sandbox seam stays in `run_item`. The sandbox is built when an agent benchmark needs it. |
| D13 | Further views of the leaderboard are the dataset subsets (R-ARENA-20). |
| D14 | Licences are not managed in v0.2. |
| D18 | Imputation uses the XGBoost default. |
| D19, D21 | A maintainer signs off "unfixable" and decides per fix what is rerun. |
| D24 | A remote call that fits and predicts at once is allowed and tagged. |
| D25 | The interactive explorers stay in the website code. |
| D30, D49 | One settings object on the model or system class. |
| D31, Q10 | Temporal validation: blocked folds without the gap. Forward windows, keeping the gap and the entity rule are ablations. |
| D33 | A cached feature step is charged its stored seconds, at the price of the machine that built it. |
| D34 | The feature cache is its own Hugging Face dataset repo. |
| D35, D42 | A certificate is required for the gates, with a recorded override. It checks validity only; time and memory are enforced by the run. |
| D36 | R2: bucket lock, two tokens, conditional writes, a delete alert, and a second copy of the small tiers. |
| D37, D38, D39 | A hash of labels and rows in every record and the arrays once per split. Each repeat's own out-of-fold predictions. |
| D43, D48 | One root seed per dataset, stored by Data Foundry. The refit has its own seed when the bag children vary theirs. |
| D45, D47 | Rare classes: the data stays as it is, and the rows of a class with one row or one group are dropped. |
| D46 | Ray starts in every item that fits folds in parallel. |
| Q3 | Every system gets the task scorer as an option, and results are not marked for using it. |
| Q4 | Certify runs when a certificate is missing or stale, and before a release. |
| Q5 | Weights are pinned by declaration, and items run with the Hub offline. |
| Q6 | The warm-up gets the problem type and runs the registry's dummy fit. |
