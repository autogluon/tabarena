🤖 Generated with [Claude Code](https://claude.com/claude-code)

## <Model> on <Arena> `<scope>`: results

Hi @<author>, the run is done and hosted. <Where it lands on the main slice, best variant first: rank N of M, Elo,
and the two methods it sits between.> <The one or two slices where it stands out, better or worse, with their
ranks.> <For a tuned model, what tuning adds: the default config's rank and Elo.>

**Where it lands** (Elo with its 95% interval; rank among the methods on that slice)

| Slice | Tuned + ensemble | Tuned | Default |
|:--|--:|--:|--:|
| All `<scope>` (M methods) | **rank N**, Elo (+a/−b) | rank N, Elo | rank N, Elo |
| Binary | ... | ... | ... |
| Multiclass | ... | ... | ... |
| Regression | ... | ... | ... |
| <context slice> (M methods) | ... | ... | ... |

<One line on time: median train and predict time per 1K rows against the nearest neighbors on the leaderboard.>

**All `<scope>` tasks**

<img src="<raw>/figures/<main>/tuning-impact-elo.png" width="49%"> <img src="<raw>/figures/<main>/pareto_front_elo_vs_time_train.png" width="49%">

**<Context slice>, <why it is shown, in a few words>**

<img src="<raw>/figures/<slice>/tuning-impact-elo.png" width="49%"> <img src="<raw>/figures/<slice>/pareto_front_elo_vs_time_train.png" width="49%">

<details><summary>More figures: <what is inside></summary>

<img src="<raw>/figures/<main>/pareto_front_elo_vs_time_infer.png" width="49%"> <img src="<raw>/figures/<main>/winrate_matrix.png" width="49%">

<the other context slices, two per row; the per-slice overview at width="98%">

</details>

**The run**

- <Configs times splits (items), protocol and time limit, the library version and any recipe changes agreed in the PR.>
- <Failures and their fixes, with links to the comments that explained them; imputation, or "no imputation".>
- <Hardware and wall time.>

**Hosted**

<Suite, method name, raw included, registered in which roster, verified or not.> The figures and every
slice's leaderboard as CSV are in [this folder](<folder URL>).
