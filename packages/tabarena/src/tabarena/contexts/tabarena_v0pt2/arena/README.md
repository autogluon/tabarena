# TabArena-v0.2: what the arena is

The files in this folder state the arena. Everything next to this folder is the code that reads them.

| File | What it holds | How it changes |
|---|---|---|
| `config.py` | The whole protocol in one config: time limits, machines, the default pipeline, the splits, the evaluation and tuning. Values the code holds are stated too and compared. The handling of failed items and the rounds of a better step are defaults of `RunConfig` in `run_config.py`. | Edited by hand. |
| `ledger.py` | The entrants (a method at one version with its pipeline), the runs under the protocol, the decisions that put an entrant on the leaderboard, and the open questions. | Edited by hand; a decision is a maintainer's call. |
| `dataset_subsets.py` | The dataset subsets a leaderboard is also read on (binary tasks, temporal splits with a gap, small data, ...), each a rule over the facts of a dataset with its threshold. A pipeline step names the subset it acts on, which decides where an entrant that changes it runs. | Edited by hand. |
| `prices.py` | The spot price of each machine type behind the cost of an entry, a dated snapshot. | Edited by hand, with a new snapshot date. |
| `ROSTER.md` | The summary of the ledger and of the methods' histories: who is on the leaderboard, with which version, validation and configs. | Written by `python -P -m tabarena.contexts.tabarena_v0pt2.ledger write`. |
| `REPORT.md` | What a reader has to know about the results: fallback steps used, training on real data, leak checks, time and cost facts. | Written by `python -P -m tabarena.contexts.tabarena_v0pt2.ledger report --store <bucket folder>`. |
| `core_counts.json` | How many outer splits each dataset keeps in `core`. | Written by `python -P -m tabarena.contexts.tabarena_v0pt2.core --store <bucket> --write`. |
| `dataset_facts.json` | The facts of every dataset of the release that the subset rules read: declared by the release, or measured from its rows. | Written by `python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --measure` (`--write` when the rows did not change, `--check` to compare it with the release). |

To see where every entrant stands in a result store: `python -P -m tabarena.contexts.tabarena_v0pt2.ledger status --store <bucket folder>`. To list the dataset subsets with their counts: `python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets`.

The rules behind these files are in `.claude/skills/knowledge-tabarena/SKILL.md` (R-ARENA and R-UPDATE).
