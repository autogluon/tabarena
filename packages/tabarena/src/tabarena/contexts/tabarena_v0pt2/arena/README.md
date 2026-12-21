# TabArena-v0.2: what the arena is

The files in this folder state the arena. Everything next to this folder is the code that reads them.

| File | What it holds | How it changes |
|---|---|---|
| `config.py` | The leaderboard's config: time limits, machines, the default pipeline, the subset, the evaluation settings. | Edited by hand. |
| `ledger.py` | The entrants (a method at one version with its pipeline), the runs under the protocol, and the decisions that put an entrant on the leaderboard. | Edited by hand; a decision is a maintainer's call. |
| `scopes.py` | The parts of the datasets an entrant can differ from its parent on (text, SMILES, temporal, ...), each a rule over tasks. | Edited by hand. |
| `dataset_subsets.py` | The dataset subsets a leaderboard is also read on (binary tasks, temporal splits with a gap, small data, ...), each a rule over the facts of a dataset with its threshold. | Edited by hand. |
| `prices.py` | The spot price of each machine type behind the cost of an entry, a dated snapshot. | Edited by hand, with a new snapshot date. |
| `ROSTER.md` | The summary of the ledger and of the methods' histories: who is on the leaderboard, with which version, validation and configs. | Written by `python -P -m tabarena.contexts.tabarena_v0pt2.ledger write`. |
| `core_counts.json` | The outer splits each dataset keeps in the `core` subset. | Written by `python -P -m tabarena.contexts.tabarena_v0pt2.core --store <bucket> --write`. |
| `dataset_facts.json` | The facts of every dataset of the release that the subset rules read: declared by the release, or measured from its rows. | Written by `python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --measure` (`--write` when the rows did not change, `--check` to compare it with the release). |

To see where every entrant stands in a result store: `python -P -m tabarena.contexts.tabarena_v0pt2.ledger status --store <bucket folder>`. To list the dataset subsets with their counts: `python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets`.

The rules behind these files are in `.claude/skills/knowledge-tabarena/SKILL.md` (R-ARENA-10 to R-ARENA-20).
