"""The command line of certify.

Usage::

    python -P -m tabarena.certify METHOD [--tier fast|large] [--config N] [--only NAME ...] [--out DIR]
        [--work DIR] [--inner-folds N] [--task NAME --release RELEASE | --task-path DIR]
        [--fit-budget SECONDS] [--short-budget SECONDS] [--limit-configs N ...] [--json PATH]
    python -P -m tabarena.certify METHOD --status [--out DIR]

The first form runs the checks of a tier and writes the certificate. The exit code is 0 when no gate of the tier
is failing, and 2 otherwise. ``--status`` runs nothing: it prints the stored certificates of the method and
whether each still holds, and exits with 0 when one holds for the fast tier.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from tabarena.certify.certificate import TIERS, read_certificates
from tabarena.certify.run import certify
from tabarena.run.environment import THREAD_ENV

if TYPE_CHECKING:
    from tabarena.certify.certificate import Certificate
    from tabarena.certify.checks import Result

EXIT_OK, EXIT_GATE = 0, 2


def _line(result: Result) -> str:
    value = "" if result.value is None else f" = {json.dumps(result.value, default=str)}"
    note = f"  ({result.note})" if result.note else ""
    return f"  {result.status:<8} {result.kind:<8} {result.name}{value}  [{result.seconds:,.0f} s]{note}"


def summary(certificate: Certificate) -> str:
    """A certificate in a few lines: its key, the gates that are failing and the recorded properties."""
    lines = [f"{certificate.method}: certificate {certificate.key}, made {certificate.created}"]
    for tier in certificate.tiers():
        failing, missing = certificate.failing(tier), certificate.missing(tier)
        if failing:
            lines.append(f"  {tier} tier: failing gates: {', '.join(failing)}")
        elif missing:
            lines.append(f"  {tier} tier: the gates that ran pass; not run: {', '.join(missing)}")
        else:
            lines.append(f"  {tier} tier: gates pass")
    properties = certificate.properties()
    if properties:
        lines.append("  properties: " + ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in properties.items()))
    return "\n".join(lines)


def restart_without_thread_limits() -> None:
    """Start the command again without the thread-pool variables of the shell, when it carries any.

    The launcher drops them for an item, and what certify measures has to be what an item does. The libraries read
    the variables when they are loaded, so this process is replaced by one with the same command line.
    """
    held = {name: os.environ[name] for name in THREAD_ENV if name in os.environ}
    if not held:
        return
    print(f"certify: started again without {held}, as an item runs.", flush=True)
    env = {name: value for name, value in os.environ.items() if name not in THREAD_ENV}
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)  # noqa: S606


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tabarena.certify", description=__doc__.split("\n", 1)[0])
    parser.add_argument("method", help="The registered method.")
    parser.add_argument("--tier", choices=TIERS, default="fast")
    parser.add_argument("--config", type=int, default=0, help="The config the checks run.")
    parser.add_argument("--only", nargs="+", help="Names of the checks to run.")
    parser.add_argument("--out", type=Path, help="The folder certificates are kept in.")
    parser.add_argument("--work", type=Path, help="A folder for tasks, results and logs.")
    parser.add_argument("--inner-folds", type=int, default=3, help="Inner folds of a run; 0 keeps the method's own.")
    parser.add_argument("--task", help="Large tier: a dataset of --release.")
    parser.add_argument("--release", help="The release of --task (large tier) or of the contamination tier.")
    parser.add_argument("--datasets", nargs="+", help="Contamination tier: the tasks of --release to probe.")
    parser.add_argument("--task-path", type=Path, help="Large tier: a local task folder.")
    parser.add_argument(
        "--fit-budget",
        type=float,
        help="Seconds of fit budget of a run; an hour for a model and two minutes for a system when absent.",
    )
    parser.add_argument("--short-budget", type=float, default=30.0, help="The fit budget of the time-limit check.")
    parser.add_argument("--limit-configs", type=int, nargs="+", default=[], help="More configs for the time limit.")
    parser.add_argument("--json", type=Path, help="Also write the certificate to this file.")
    parser.add_argument("--status", action="store_true", help="Print the stored certificates and run nothing.")
    return parser


def _status(method: str, out: Path | None) -> int:
    held = False
    certificates = read_certificates(method, out)
    if not certificates:
        print(f"{method}: no certificate.")
    for certificate in certificates:
        stale = certificate.stale()
        print(summary(certificate))
        print("  holds for the installed code." if not stale else f"  stale: {', '.join(stale[:8])}")
        held = held or (not stale and certificate.complete("fast"))
    return EXIT_OK if held else EXIT_GATE


def main(argv: list[str] | None = None) -> int:
    """Run certify from the command line."""
    args = _parser().parse_args(argv)
    if args.status:
        return _status(args.method, args.out)
    large = None
    if args.task or args.task_path:
        from data_foundry.task import Task, TaskRef

        if args.task_path:
            large = Task.open(TaskRef(name=args.task_path.name, path=str(args.task_path)))
        else:
            large = Task.load(args.task, release=args.release)
    print(f"certify {args.method} c{args.config}, {args.tier} tier")
    certificate = certify(
        args.method,
        tier=args.tier,
        config=args.config,
        only=args.only,
        work=args.work,
        out=args.out,
        inner_folds=args.inner_folds or None,
        large_task=large,
        fit_budget_s=args.fit_budget,
        short_budget_s=args.short_budget,
        limit_configs=args.limit_configs,
        release=args.release,
        datasets=args.datasets,
        progress=lambda result: print(_line(result), flush=True),
    )
    print(summary(certificate))
    if args.json:
        args.json.write_text(certificate.model_dump_json(indent=1))
    return EXIT_OK if certificate.passed(args.tier) else EXIT_GATE
