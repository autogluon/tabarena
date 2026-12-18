"""Run the AutoPrognosis system on TabArena-v0.1 using the official validation protocol.

Start with --scope smoke. Use --scope lite for the supported classification tasks.
A new method version or a changed environment requires a fresh --output directory.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from tabarena.contexts import TabArenaContext
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.legacy.benchmark.task.metadata import TaskSubset
from tabarena.systems.autoprognosis import gen_autoprognosis
from tabarena.utils.thread_utils import usable_cpu_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["smoke", "lite"], default="smoke")
    parser.add_argument("--compare", action="store_true", help="Also obtain TabArena baselines and score the Lite run.")
    parser.add_argument("--plan", action="store_true", help="List jobs without fitting or downloading data.")
    parser.add_argument("--output", type=Path, required=False, help="Run directory. Reuse only to resume the same run.")
    parser.add_argument("--cpus", type=int, default=usable_cpu_count(), help="Allocated CPU count per fit.")
    parser.add_argument("--seconds", type=int, default=None, help="Override the TabArena-v0.1 fit budget per split.")
    args = parser.parse_args()
    if args.compare and (args.plan or args.scope != "lite"):
        parser.error("--compare applies only to a Lite evaluation.")
    if args.cpus < 1 or (args.seconds is not None and args.seconds < 1):
        parser.error("Resource limits must be positive.")
    if not args.plan and not args.output:
        parser.error("Provide --output for a real run.")

    bundle = TabArenaV0pt1ExperimentBundle(
        models=[(gen_autoprognosis, 0)],
        system_experiments=True,
    )
    seconds = args.seconds or bundle.default_time_limit
    experiments = bundle.build_experiments(time_limit=seconds, num_cpus=args.cpus, num_gpus=0)
    context = TabArenaContext()
    smoke = ["blood-transfusion-service-center", "website_phishing"]
    scope = TaskSubset(subset="lite", dataset_names=smoke if args.scope == "smoke" else None)
    jobs = context.build_jobs(experiments, task_subset=scope)
    if not jobs or any(j.task.repeat or j.task.fold for j in jobs):
        raise RuntimeError("Unexpected Lite selection. Check the TabArena version.")
    print(f"{len(jobs)} classification jobs, {seconds} s/fit, {args.cpus} CPU(s), 0 GPUs")
    for job in jobs:
        print(job.task.dataset, job.task.repeat, job.task.fold)
    if args.plan:
        return

    run_dir = args.output.resolve() / f"{args.scope}-{args.cpus}cpu-{seconds}s"
    run_dir.mkdir(exist_ok=True, parents=True)
    results = context.run_jobs(jobs, expname=str(run_dir / "experiments"), debug_mode=True)
    print(f"{len(results)} results for {len(jobs)} jobs. Inspect any errors and timeouts before reporting.")
    if len(results) != len(jobs):
        raise RuntimeError("Incomplete coverage. Keep the cache and inspect failed jobs before comparison.")
    expected = {(job.task.dataset, job.task.repeat, job.task.fold) for job in jobs}
    observed = set()
    rows = []
    for result in results:
        task = result["task_metadata"]
        observed.add((task["name"], task["repeat"], task["fold"]))
        error = float(result["metric_error"])
        if not math.isfinite(error) or result["validation_protocol"]["key"] != "system":
            raise RuntimeError(f"Check the metric and protocol for {task['name']}.")
        rows.append(
            {
                "dataset": task["name"],
                "task_id": task["tid"],
                "repeat": task["repeat"],
                "fold": task["fold"],
                "metric": result["metric"],
                "metric_error": error,
                "time_train_s": result["time_train_s"],
                "time_infer_s": result["time_infer_s"],
                "protocol": result["validation_protocol"]["key"],
            }
        )
    if observed != expected:
        raise RuntimeError("Result splits differ from the job plan.")
    with (run_dir / "observed.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Raw artifacts:", run_dir / "experiments")
    print("Observed split errors:", run_dir / "observed.csv")
    if not args.compare:
        return
    leaderboard = context.compare(output_dir=run_dir / "eval", plot=False)
    website = context.leaderboard_to_website_format(leaderboard=leaderboard)
    print(website.to_markdown(index=False))
    print("Results:", run_dir)


if __name__ == "__main__":
    main()
