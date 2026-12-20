"""The commands of the ledger: ``status``, ``write`` and ``plan`` (:mod:`tabarena.contexts.tabarena_v0pt2.ledger`)."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

CONFIG = "tabarena.contexts.tabarena_v0pt2.config:TabArenaV0pt2Alpha"


def _config(stated: str):
    module, name = stated.split(":")
    config = getattr(importlib.import_module(module), name)
    if config.ledger is None:
        raise SystemExit(f"{name} has no ledger.")
    return config


def _status(args: argparse.Namespace) -> int:
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.ledger.report import entrant_status, history_faults, run_status
    from tabarena.store.result_store import ResultStore

    config = _config(args.config)
    store = ResultStore(Path(args.store), args.arena)
    with pd.option_context("display.max_rows", None, "display.width", 220, "display.max_colwidth", 60):
        if not args.run:
            print(entrant_status(config, store).to_string(index=False))
            print()
        print(run_status(config, store, args.run or None).to_string(index=False))
    for fault in history_faults(config.ledger):
        print(fault, file=sys.stderr)
    return 0


def _write(args: argparse.Namespace) -> int:
    from tabarena.contexts.tabarena_v0pt2.ledger.report import ROSTER_PAGE, history_faults, roster_page

    config = _config(args.config)
    faults = history_faults(config.ledger)
    if faults:
        print("\n".join(faults), file=sys.stderr)
        return 1
    path, page = Path(args.path or ROSTER_PAGE), roster_page(config)
    if args.check:
        if path.is_file() and path.read_text() == page:
            return 0
        print(f"{path} is not what the ledger and the histories give: write it again.", file=sys.stderr)
        return 1
    path.write_text(page)
    print(f"wrote {path}")
    return 0


def _plan(args: argparse.Namespace) -> int:
    from tabarena.contexts.tabarena_v0pt2.ledger.report import plan_command

    config = _config(args.config)
    try:
        print(plan_command(config, args.run, args.store))
    except (KeyError, ValueError) as error:
        print(error.args[0], file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run a command of the ledger."""
    parser = argparse.ArgumentParser(prog="ledger", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("--config", default=CONFIG, help="the config with the ledger, as module:Class")
        sub.set_defaults(run_command=run)
        return sub

    sub = command("status", _status, "Every entrant against the leaderboard's subset, and every run against its plan.")
    sub.add_argument("--store", required=True, help="a result store folder (a packed bucket)")
    sub.add_argument("--arena", default="TabArena-v0.2")
    sub.add_argument("--run", action="append", help="a run of the ledger; repeat for more. Leaves the entrants out")

    sub = command("write", _write, "Write ROSTER.md, the summary of the ledger and of its methods' histories.")
    sub.add_argument("--check", action="store_true", help="write nothing; fail when the file is not up to date")
    sub.add_argument("--path", help="another file than ROSTER.md next to the config")

    sub = command("plan", _plan, "Print the tabflow plan command of a run of the ledger.")
    sub.add_argument("run", help="a run of the ledger")
    sub.add_argument("--store", default="<run store>", help="the run store the command writes")

    args = parser.parse_args(argv)
    return args.run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
