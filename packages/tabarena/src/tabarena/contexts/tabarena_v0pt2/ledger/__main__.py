"""The commands of the ledger: ``status``, ``leaderboard``, ``compare``, ``line``, ``write``, ``plan``, ``certify``,
``questions`` and ``report`` (:mod:`tabarena.contexts.tabarena_v0pt2.ledger`).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from datetime import UTC
from pathlib import Path

CONFIG = "tabarena.contexts.tabarena_v0pt2.arena.config:TabArenaV0pt2Alpha"


def _config(stated: str):
    module, name = stated.split(":")
    config = getattr(importlib.import_module(module), name)
    if config.ledger is None:
        raise SystemExit(f"{name} has no ledger.")
    return config


def _status(args: argparse.Namespace) -> int:
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.ledger.report import (
        certificate_notes,
        entrant_status,
        history_faults,
        run_status,
        version_notes,
    )
    from tabarena.store.result_store import ResultStore

    config = _config(args.config)
    store = ResultStore(Path(args.store), args.arena)
    with pd.option_context("display.max_rows", None, "display.width", 220, "display.max_colwidth", 60):
        if not args.run:
            print(entrant_status(config, store).to_string(index=False))
            print()
        print(run_status(config, store, args.run or None).to_string(index=False))
    if not args.run:
        print()
        print("\n".join(version_notes(config, store)) or "Every record states the version of its entrant.")
        for note in certificate_notes(config.ledger, args.certificates):
            print(note)
    for fault in history_faults(config.ledger):
        print(fault, file=sys.stderr)
    return 0


def _reader(args: argparse.Namespace):
    from tabarena.contexts.tabarena_v0pt2.ledger.read import Reader
    from tabarena.store.result_store import ResultStore

    store = ResultStore(Path(args.store), args.arena)
    return Reader(_config(args.config), store, splits=args.splits, workers=args.workers)


def _leaderboard(args: argparse.Namespace) -> int:
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.dataset_subsets import SubsetError, dataset_facts

    reader = _reader(args)
    evaluation = reader.evaluate()
    board = evaluation.leaderboard("headline")
    wanted = ("elo", "elo+", "elo-", "rank", "winrate", "n_datasets", "imputed")
    tables = {"leaderboard.csv": board}
    with pd.option_context("display.max_rows", None, "display.width", 220, "display.float_format", "{:.2f}".format):
        datasets, anchor = evaluation.results.dataset.nunique(), board.attrs.get("elo_anchor")
        print(f"{reader.splits_name} splits, {datasets} datasets, anchored at {anchor}:")
        print(board[[column for column in wanted if column in board]].to_string())
        left_out = sorted(name for name, state in evaluation.states.items() if state.state == "incomplete")
        if left_out:
            print(f"incomplete on the splits and in no view: {', '.join(left_out)}")
        second = reader.second_rows()
        if len(second):
            print("\nsecond rows, the cheaper version of a line, outside the rating:")
            print(second.to_string(index=False))
            tables["second_rows.csv"] = second.set_index("entry")
        if args.subsets is not None:
            try:
                facts = dataset_facts(args.facts, release=reader.config.release) if args.facts else None
                boards = reader.context().subset_leaderboards(
                    evaluation, keys=args.subsets or None, facts=facts, workers=args.workers
                )
            except (KeyError, SubsetError) as error:
                print(error.args[0], file=sys.stderr)
                return 2
            # the first three entries of every subset; the whole table goes to --out
            first = boards.sort_values("elo", ascending=False).groupby("subset", sort=False).head(3)
            first = first.assign(place=first.groupby("subset").cumcount() + 1)
            first["entry"] = first.method + " " + first.elo.round().astype(int).astype(str)
            top = first.pivot(index="subset", columns="place", values="entry").rename(columns="place {}".format)
            top.insert(0, "datasets", boards.groupby("subset").datasets.first())
            print()
            print(top.loc[list(boards.subset.unique())].to_string())
            tables["dataset_subsets.csv"] = boards.set_index("subset")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(out / name)
        print(f"wrote {' and '.join(str(out / name) for name in tables)}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    try:
        print(_reader(args).compare(args.entrant).text())
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    return 0


def _line(args: argparse.Namespace) -> int:
    import pandas as pd

    try:
        view = _reader(args).line_view(args.line)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    with pd.option_context("display.max_rows", None, "display.width", 240, "display.max_colwidth", 80):
        print(view.to_string(index=False))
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
        print(plan_command(config, args.run, args.store, args.results))
    except (KeyError, ValueError) as error:
        print(error.args[0], file=sys.stderr)
        return 2
    return 0


def _certify(args: argparse.Namespace) -> int:
    from tabarena.certify import certify
    from tabarena.certify.cli import summary
    from tabarena.contexts.tabarena_v0pt2.ledger.report import entrant_pipeline

    config = _config(args.config)
    try:
        entrant = config.ledger.entrant(args.entrant)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    pipeline = entrant_pipeline(entrant)
    if args.show:
        from tabarena.run.plan import stored_study

        print(json.dumps(stored_study(pipeline)))
        return 0
    print(f"certify {entrant.id}: {entrant.method} with the pipeline {sorted(pipeline) or 'of the method'}")
    certificate = certify(
        entrant.method,
        tier=args.tier,
        only=args.only,
        out=args.certificates,
        work=args.work,
        pipeline=pipeline or None,
        progress=lambda result: print(f"  {result.name}: {result.status} {result.note}".rstrip(), flush=True),
    )
    print(summary(certificate))
    return 0 if certificate.passed(args.tier) else 1


def _questions(args: argparse.Namespace) -> int:
    from tabarena.contexts.tabarena_v0pt2.dataset_subsets import dataset_facts

    config = _config(args.config)
    facts = dataset_facts(release=config.release)
    for question in config.ledger.questions:
        print(f"{question.name} ({question.state}): {question.asks}")
        print(f"  now: {question.holds}")
        if question.reopen:
            print(f"  taken up again by: {question.reopen}")
        if question.datasets is not None:
            key, needed = question.datasets
            held = int(config.ledger.subset(key).keeps(facts).sum())
            met = "MET, take it up" if config.ledger.met(question, facts) else "not met"
            print(f"  {key} holds {held} of the {needed} datasets it needs: {met}")
        if question.run is not None:
            print(f"  answered by the run: {question.run}")
    return 0


def _report(args: argparse.Namespace) -> int:
    from datetime import datetime

    from tabarena.contexts.tabarena_v0pt2.ledger.disclosure import REPORT_PAGE, report_page

    day = datetime.now(UTC).date().isoformat()
    page = report_page(_reader(args), on=day, certificates=args.certificates)
    path = Path(args.path or REPORT_PAGE)
    path.write_text(page)
    print(f"wrote {path}")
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

    sub = command("status", _status, "Every entrant against the leaderboard's splits, and every run against its plan.")
    sub.add_argument("--store", required=True, help="a result store folder (a packed bucket)")
    sub.add_argument("--arena", default="TabArena-v0.2")
    sub.add_argument("--run", action="append", help="a run of the ledger; repeat for more. Leaves the entrants out")
    sub.add_argument("--certificates", help="the folder certificates are kept in; certify's default when left out")

    sub = command("leaderboard", _leaderboard, "The leaderboard of the chosen entrants, and its dataset subsets.")
    sub.add_argument("--store", required=True, help="a result store folder (a packed bucket, or what `pull` wrote)")
    sub.add_argument("--arena", default="TabArena-v0.2")
    sub.add_argument("--splits", help="a split set of the arena; the config's when left out")
    sub.add_argument("--workers", type=int, default=1, help="the processes that compute entries and leaderboards")
    sub.add_argument(
        "--subsets",
        nargs="*",
        metavar="KEY",
        help="also the leaderboard of each dataset subset; of the named ones, or of every official one without a name",
    )
    sub.add_argument("--facts", help="the file of the dataset facts; the committed one of the release when left out")
    sub.add_argument("--out", help="a folder for leaderboard.csv and dataset_subsets.csv")

    for name, run, text, what in (
        (
            "compare",
            _compare,
            "An entrant against the chosen entrant of its line: the leaderboard with each.",
            "entrant",
        ),
        ("line", _line, "Every entrant of a line, each with its Elo in place of the line's chosen entrant.", "line"),
    ):
        sub = command(name, run, text)
        sub.add_argument(what, help=f"the {what}, as the ledger names it")
        sub.add_argument("--store", required=True, help="a result store folder (a packed bucket)")
        sub.add_argument("--arena", default="TabArena-v0.2")
        sub.add_argument("--splits", help="a split set of the arena; the config's when left out")
        sub.add_argument("--workers", type=int, default=1, help="the datasets whose entries are computed at one time")

    sub = command("write", _write, "Write ROSTER.md, the summary of the ledger and of its methods' histories.")
    sub.add_argument("--check", action="store_true", help="write nothing; fail when the file is not up to date")
    sub.add_argument("--path", help="another file than ROSTER.md next to the config")

    command("questions", _questions, "What the protocol leaves open, and which of it has to be taken up again.")

    sub = command("report", _report, "Write REPORT.md: what to know before quoting a result of the leaderboard.")
    sub.add_argument("--store", required=True, help="a result store folder (a packed bucket, or what `pull` wrote)")
    sub.add_argument("--arena", default="TabArena-v0.2")
    sub.add_argument("--splits", help="a split set of the arena; the config's when left out")
    sub.add_argument("--workers", type=int, default=1, help="the entrants that are read at one time, each in a process")
    sub.add_argument("--certificates", help="the folder certificates are kept in; certify's default when left out")
    sub.add_argument("--path", help="another file than REPORT.md next to the config")

    sub = command("plan", _plan, "Print the tabflow plan command of a run of the ledger.")
    sub.add_argument("run", help="a run of the ledger")
    sub.add_argument("--store", default="<run store>", help="the run store the command writes")
    sub.add_argument(
        "--results",
        default="<result store>",
        help="the store of the methods' earlier results, which sets each dataset's first fallback step",
    )

    sub = command(
        "certify",
        _certify,
        "Certify an entrant's method with the entrant's pipeline, kept apart from the method's own certificate.",
    )
    sub.add_argument("entrant", help="the entrant, as the ledger names it")
    sub.add_argument("--tier", default="fast", help="the tier of the checks")
    sub.add_argument("--only", nargs="+", help="names of the checks to run, such as respects_groups")
    sub.add_argument("--certificates", help="the folder certificates are kept in; certify's default when left out")
    sub.add_argument("--work", help="a folder for tasks, results and logs; a temporary one when left out")
    sub.add_argument(
        "--show",
        action="store_true",
        help="print the entrant's pipeline for `tabflow certify --pipeline`, which runs the checks on a GPU machine",
    )

    args = parser.parse_args(argv)
    return args.run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
