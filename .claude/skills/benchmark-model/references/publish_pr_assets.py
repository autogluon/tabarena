r"""Publish a run's report figures for the PR results comment, and back up its logs privately.

GitHub has no API for the image uploads its comment editor makes, so the figures of a PR results comment are hosted
on a branch of the maintainer's public fork (default ``<login>/tabarena``, branch ``pr-assets``) and embedded by
``raw.githubusercontent.com`` URLs pinned to the commit, which keep rendering when the branch moves on.

Files go to one of two places, by whether they may be public:

- The public fork gets only the figures picked with ``--figure`` (PNG) and every slice's ``tabarena_leaderboard.csv``,
  under ``runs/<benchmark_name>/``. The text files are scanned before anything is pushed, and the run stops on a
  bucket or storage URI, a home path, an email address, an IP address other than localhost, a host-only URL
  (``http://name:port``), the value of a secret-like environment variable, or a leaderboard method that neither
  ``--public-method`` nor ``--public-roster`` covers. The leaderboards list every method the run was compared
  against, so a method that is not public yet would leak through them. ``--public-roster`` imports the arena's
  roster module from ``origin/main`` (extracted with ``git archive``) with ``--python``, a venv that has the
  ``tabarena`` dependencies, and allows every name a method there can appear under on a leaderboard
  (``method``, ``config_type``, ``model_key``, ``ag_key``, the display name).
- ``--backup-uri`` (a ``gs://`` prefix in the team's sky-cache bucket) gets the logs, the launch script and the notes
  (``--log``, ``--note``), copied unchanged with ``gcloud storage cp``. Logs name buckets, hosts, user names and
  paths, so they never go to GitHub; the script refuses ``--log`` / ``--note`` without a ``gs://`` backup URI.

Without ``--push`` the script stages both sides and prints what it would publish (the public file list and the
methods in the leaderboards) for the maintainer to look over. ``--push`` publishes. A later push replaces the run's
public folder, but the earlier commit stays reachable by its SHA (GitHub keeps unreferenced commits), so whatever
was public once stays public.

Usage (python3, no dependencies besides the ``--python`` venv; ``gh`` and ``gcloud`` logged in)::

    python3 publish_pr_assets.py --benchmark-name beyondarena_iltm_full_30112026 \
        --eval-dir tmp_scripts/eval_output/beyondarena_iltm_full_30112026 \
        --figure core2k:tuning-impact-elo --figure core2k_large:tuning-impact-elo \
        --public-method TA-ILTM --public-roster beyondarena --python ~/.venvs/<run venv>/bin/python \
        --backup-uri gs://p2or-sky-cache-eu-dev/<user>/tabarena/run_records/beyondarena_iltm_full_30112026 \
        --log tmp_scripts/logs/<benchmark_name>_eval.log --note tmp_scripts/pr<n>/results_comment.md \
        --title "iLTM on BeyondArena core2k (PR 687)" [--push]

It prints the commit, the folder's URL and one ``<img>`` line per figure, ready for the comment.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_FILE_MB = 20
SECRET_ENV = re.compile(r"(TOKEN|SECRET|PASSWORD|KEY|^R2_|^AWS_)", re.IGNORECASE)
DENY = {
    "bucket or storage URI": re.compile(r"\b(?:gs|s3|r2|az|abfss?)://\S+"),
    "home path": re.compile(r"(?:/home/|/Users/|/root/)\S+"),
    "email address": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "IP address": re.compile(r"\b(?!127\.0\.0\.1\b)(?:\d{1,3}\.){3}\d{1,3}\b"),
    "host-only URL": re.compile(r"\bhttps?://[A-Za-z0-9_-]+(?::\d+)?(?=[/\s\"'),]|$)"),
}
# The arena's roster module on origin/main. Its entries are built from each model's info.py (descriptors, imported
# metadata, computed model keys), so the names are read by importing it, not by scanning the file for literals.
ROSTER_MODULES = {
    "beyondarena": "tabarena.contexts.beyondarena.methods",
    "tabarena": "tabarena.contexts.tabarena.methods",
}
# Run by --python in the extracted origin/main tree: prints every leaderboard name of every MethodMetadata the roster
# module holds (single entries, lists, collections), registered and superseded alike, since hosted results of both
# appear in the leaderboards.
ROSTER_PRINTER = """
import importlib, sys
from tabarena.models._method_metadata import MethodMetadata
mod = importlib.import_module(sys.argv[1])
seen = []
for value in vars(mod).values():
    items = getattr(value, "method_metadata_lst", value)
    for m in items if isinstance(items, (list, tuple)) else [items]:
        if isinstance(m, MethodMetadata):
            seen.append(m)
names = set()
for m in seen:
    for attr in ("method", "config_type", "model_key", "ag_key", "name", "display_name"):
        value = getattr(m, attr, None)
        if isinstance(value, str):
            names.add(value)
print(mod.__file__)
print("\\n".join(sorted(names)))
"""


def run(cmd: list[str], cwd: Path | None = None) -> str:
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)  # noqa: S603 (fixed argv lists)
    if out.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{out.stderr.strip()}")
    return out.stdout.strip()


def roster_keys(arena: str, python: str, tmp: Path) -> set[str]:
    run(["git", "fetch", "-q", "origin", "main"])
    tree = tmp / "main"
    tree.mkdir()
    archive = tmp / "main.tar"
    run(["git", "archive", "-o", str(archive), "origin/main", "packages/tabarena/src"])
    run(["tar", "-xf", str(archive), "-C", str(tree)])
    src = tree / "packages" / "tabarena" / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    out = subprocess.run(  # noqa: S603 (fixed argv)
        [python, "-P", "-c", ROSTER_PRINTER, ROSTER_MODULES[arena]],
        cwd=tmp,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        sys.exit(f"could not import main's {arena} roster with {python}:\n{out.stderr.strip()[-2000:]}")
    module_file, *names = out.stdout.strip().splitlines()
    if not Path(module_file).resolve().is_relative_to(src.resolve()):
        sys.exit(f"{python} imported {module_file}, not main's roster: its tabarena install shadows PYTHONPATH")
    if not names:
        sys.exit(f"main's {arena} roster has no methods")
    return {n.upper() for n in names}


def scan_text(path: Path, secret_values: list[str]) -> list[str]:
    text = path.read_text(errors="replace")
    problems = [f"{path.name}: {what} ({m.group(0)[:60]})" for what, rx in DENY.items() if (m := rx.search(text))]
    problems += [f"{path.name}: the value of a secret environment variable" for v in secret_values if v in text]
    return problems


def leaderboard_methods(path: Path) -> set[str]:
    with path.open() as f:
        return {re.sub(r"\s*\([^)]*\)$", "", row["method"]).strip().upper() for row in csv.DictReader(f)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--benchmark-name", required=True)
    p.add_argument("--eval-dir", required=True, type=Path, help="tmp_scripts/eval_output/<benchmark_name>")
    p.add_argument("--figure", action="append", default=[], help="<slice>:<figure name without .png>; repeatable")
    p.add_argument("--public-method", action="append", default=[], help="a leaderboard method that may be public")
    p.add_argument("--public-roster", choices=sorted(ROSTER_MODULES), help="allow every method on main's roster")
    p.add_argument("--python", default=None, help="a venv python with tabarena's dependencies, for --public-roster")
    p.add_argument("--backup-uri", default=None, help="private gs:// prefix for the --log and --note files")
    p.add_argument("--log", action="append", default=[], type=Path, help="a log or script to back up privately")
    p.add_argument("--note", action="append", default=[], type=Path, help="a note to back up privately")
    p.add_argument("--title", default=None, help="heading of the folder's README")
    p.add_argument("--repo", default=None, help="owner/name of the fork (default: <gh login>/tabarena)")
    p.add_argument("--branch", default="pr-assets")
    p.add_argument("--push", action="store_true", help="publish; without it the script only stages and prints")
    args = p.parse_args()

    private = [*args.log, *args.note]
    if private and not (args.backup_uri or "").startswith("gs://"):
        sys.exit("--log / --note need --backup-uri gs://...: logs are backed up privately, never on GitHub")
    for f in private:
        if not f.is_file():
            sys.exit(f"missing file: {f}")

    secret_values = [v for k, v in os.environ.items() if SECRET_ENV.search(k) and len(v) >= 8]
    allowed = {m.upper() for m in args.public_method}
    if args.public_roster and not args.python:
        sys.exit("--public-roster needs --python <venv python>: the roster is read by importing it")

    with tempfile.TemporaryDirectory() as tmp:
        if args.public_roster:
            allowed |= roster_keys(args.public_roster, args.python, Path(tmp))
        stage = Path(tmp) / "stage"
        figures: list[str] = []
        for spec in args.figure:
            slice_, _, name = spec.partition(":")
            src = args.eval_dir / "subsets" / slice_ / f"{name}.png"
            if not src.is_file():
                src = args.eval_dir / slice_ / f"{name}.png"  # e.g. result_plots:per_model_elo
            if not src.is_file():
                sys.exit(f"missing figure: {spec}")
            rel = f"figures/{slice_.replace('!', 'not-')}/{name}.png"
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, stage / rel)
            figures.append(rel)

        problems: list[str] = []
        methods: set[str] = set()
        for lb in sorted((args.eval_dir / "subsets").glob("*/tabarena_leaderboard.csv")):
            dst = stage / "leaderboards" / f"{lb.parent.name.replace('!', 'not-')}.csv"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(lb, dst)
            problems += scan_text(dst, secret_values)
            methods |= leaderboard_methods(dst)
        unknown = sorted(methods - allowed)
        if unknown:
            problems.append(f"methods not covered by --public-method / --public-roster: {', '.join(unknown)}")

        files = sorted(str(x.relative_to(stage)) for x in stage.rglob("*") if x.is_file())
        index = [f"# {args.title or args.benchmark_name}", "", f"Run `{args.benchmark_name}`.", ""]
        (stage / "README.md").write_text("\n".join(index + [f"- [{f}]({f})" for f in files]) + "\n")
        problems += scan_text(stage / "README.md", secret_values)
        problems += [
            f"{f.name} is larger than {MAX_FILE_MB} MB"
            for f in stage.rglob("*")
            if f.is_file() and f.stat().st_size > MAX_FILE_MB * 1e6
        ]

        print(f"public files ({len(files)}):", *files, sep="\n  ")
        print(f"methods in the public leaderboards ({len(methods)}): {', '.join(sorted(methods))}")
        print(f"private backup ({len(private)} files) to {args.backup_uri}:", *[str(f) for f in private], sep="\n  ")
        if problems:
            sys.exit("not publishing:\n  " + "\n  ".join(problems))
        if not args.push:
            print("dry run, nothing published; add --push")
            return

        for f in private:
            run(["gcloud", "storage", "cp", str(f), f"{args.backup_uri.rstrip('/')}/{f.name}"])

        repo = args.repo or f"{run(['gh', 'api', 'user', '-q', '.login'])}/tabarena"
        url = f"https://github.com/{repo}.git"
        git = ["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential"]
        work = Path(tmp) / "assets"
        if run(["git", "ls-remote", "--heads", url, args.branch]):
            run([*git, "clone", "-q", "--depth", "1", "--single-branch", "--branch", args.branch, url, str(work)])
        else:
            work.mkdir()
            run(["git", "init", "-q"], cwd=work)
            run(["git", "checkout", "-q", "--orphan", args.branch], cwd=work)
            (work / "README.md").write_text(
                "# PR assets\n\nFigures and leaderboards of TabArena benchmark runs, one folder per run under "
                "`runs/`, embedded in PR comments by commit-pinned URLs. Pushed by the `benchmark-model` skill's "
                "`publish_pr_assets.py`.\n"
            )
        base = work / "runs" / args.benchmark_name
        if base.exists():
            shutil.rmtree(base)
        shutil.copytree(stage, base)
        run(["git", "add", "-A"], cwd=work)
        if run(["git", "status", "--porcelain"], cwd=work):
            run(["git", "commit", "-q", "-m", f"Assets for {args.benchmark_name}"], cwd=work)
            run([*git, "push", "-q", url, f"HEAD:{args.branch}"], cwd=work)
        else:
            print("public folder unchanged")
        sha = run(["git", "rev-parse", "HEAD"], cwd=work)

    raw = f"https://raw.githubusercontent.com/{repo}/{sha}/runs/{args.benchmark_name}"
    print(f"commit  {sha}")
    print(f"folder  https://github.com/{repo}/tree/{sha}/runs/{args.benchmark_name}")
    for rel in figures:
        print(f'<img src="{raw}/{rel}" width="49%">')


if __name__ == "__main__":
    main()
