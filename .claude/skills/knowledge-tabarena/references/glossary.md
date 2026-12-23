# Glossary

| Term | Meaning |
|---|---|
| Work item | One config of one method on one outer split, with its budget. |
| Outer split | A train and test side that the release ships, named by repeat and fold. |
| Inner split | The folds a method validates on inside the train side. TabArena builds them. |
| Splits: full, core, lite | Which outer splits of every dataset run (`config.splits`, `--splits`): all of them, the counted first ones of the leaderboard, or the first one. |
| Subset | A part of the datasets, by a rule over their facts, such as `modality-text`. Never used for splits. |
| Scope | The subset an entrant differs from its parent on. It follows from what the replaced elements act on (R-ARENA-17). |
| Element, step | A replaceable stage of the pipeline: sampler, inner splits, final model, feature steps, weighting, calibration, decision rule. A feature step is one part of the features element. |
| Fallback step | A reduction a model declares for a fit that ran out of memory or time (R-FAIL-13). |
| Record | What a finished item writes: its key, seeds, times, scores, hashes and what the method reported. |
| Failure record | What a failed item leaves: the stage, the exit cause and the evidence. |
| `fit_key` | The fingerprint of everything a fit sees. Records and prediction files are keyed by it. |
| `task_fp` | `fit_key` plus what only the scorer reads. It keys a leaderboard cell. |
| Release | An immutable manifest of datasets with their fingerprints and file hashes. |
| Mirror | A local copy of the tasks and the feature cache entries of a batch, from which every item reads. |
| Certificate | The result of certify for one method version, looked up by a key over everything it covers. |
| Gate, property | A check that fails a certificate, and a check that is only recorded. |
| Study | A plan that departs from the leaderboard's protocol. Its results carry its name. A ledger run of the kind `study` is a run of several models that share a question. |
| Entrant | A method as it enters the arena: a registry method at one version, with its validation and the other elements it replaces. |
| Line | The entrants that share a root through their parents. |
| Candidate | An entrant that no decision is on. |
| Admitted | An entrant a decision put into the view of its line. |
| Chosen | The one admitted entrant that is the row of its line on the leaderboard. |
| Second row | A cheaper version of a line that is shown and marked, outside the rating (R-UPDATE-5). |
| View | A tuning view of a method's records: a config count or a time budget. The view of a line is its table of admitted entrants. |
| Ledger | The entrants, runs, decisions and open questions of the arena, in `arena/ledger.py`. |
| Core roster | The entrants the core split counts are computed from. |
| Round one, refresh | The first models that rerun with a better step, and the moment at which all others follow. |
| Pick | What an entrant states for a step with several accepted options. |
| Post-hoc elements | The calibration and the decision rule fitted on stored validation predictions, in place of the run. |
| `metric-decision`, `can-threshold` | Datasets whose score depends on a cut-off, and the fewer ones on which tuning a threshold can change the error today. |
| Data checked | An upload matches its records. It is not a reproduction by somebody else. |
| Triage | Grouping failure records by signature and deciding, per group, a class and a fix. |
| Bridge panel | The comparison of how a legacy arena and v0.2 order the same methods on shared datasets. |
