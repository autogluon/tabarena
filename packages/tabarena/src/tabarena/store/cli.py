"""The command line of the result store: pack a run, upload it, and check what a store holds.

```text
python -m tabarena.store pack        --items RUN/items/LightGBM --out packed/
python -m tabarena.store pack        --items RUN/items/RandomForest --out packed/
                                     --post-hoc calibration=temperature --post-hoc decision=threshold
python -m tabarena.store references  --release NAME@VERSION --out bucket-mirror/
python -m tabarena.store upload      --run packed/ --arena TabArena-v0.2 --method LightGBM --bucket NAME
python -m tabarena.store upload      --run packed/ --arena TabArena-v0.2 --method LightGBM --root bucket-mirror/
python -m tabarena.store verify      --root bucket-mirror/ --arena TabArena-v0.2 --method LightGBM
python -m tabarena.store verify      --hub NAMESPACE/NAME --arena TabArena-v0.2 --method LightGBM --mark-checked
python -m tabarena.store upload-references --references refs/reference --root bucket-mirror/
python -m tabarena.store rescore     --root bucket-mirror/ --arena TabArena-v0.2 --method LightGBM
                                     --release NAME@VERSION --out rescored-out/
python -m tabarena.store upload-rescored   --rescored rescored-out/rescored --root bucket-mirror/
python -m tabarena.store upload      --run packed/ --arena TabArena-v0.2 --method LightGBM --hub NAMESPACE/NAME
python -m tabarena.store pull        --hub NAMESPACE/NAME --arena TabArena-v0.2 --out bucket-mirror/
```

``upload`` prints what it would write and stops; ``--no-dry-run`` writes. A key of an upload is written once
and cannot be changed afterwards, so the dry run is the default. ``--references`` uploads the reference files
of a release next to the results; a reference that the bucket holds with the same bytes is kept. ``--root``
uploads into a folder that stands for the bucket, under the same rules: it is how a run is checked and
evaluated before anything is written to R2. ``--hub`` names a storage bucket on the Hugging Face Hub in place of
the R2 bucket, under the same rules (:mod:`tabarena.store.hub`); it is reached with the saved token of the Hub.
``pull`` copies the live uploads of an arena from such a bucket into a folder, which every command and a
:class:`~tabarena.store.ResultStore` then read with ``--root``: by default the tiers the state of a method and
its default entry need, with ``--tier core --references`` what the tuned and ensembled entries read too.

An upload starts as not data checked. ``verify --mark-checked`` records in the method's pointer that every record of
it held against the rows of its split, only for the live upload; the leaderboard reads the flag from there. It says
that the upload is what the run gave, not that somebody reproduced the results.

``--post-hoc`` fits the calibration and the decision rule a leaderboard applies when it reads the results on every
finished record and stores their scores with the upload (:mod:`tabarena.store.post_hoc`), so no read fits them.
For TabArena-v0.2 these are the elements ``TabArenaV0pt2Alpha.post_hoc_of(method)`` names.

``rescore`` is for a release that changed what only the scorer reads. It scores the stored predictions of a
method again under the release's scorer, from the release's reference files in the store, and writes one score
file per dataset. ``upload-references`` puts the reference files of a release into the store without a run, and
``upload-rescored`` the score files; both have the dry run of ``upload``, and both keep a key that the store
holds with the same bytes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tabarena.store import layout
from tabarena.store.folder import folder_bucket
from tabarena.store.hub import PULL_TIERS, HubBucket, hub_bucket
from tabarena.store.pack import pack, read_manifest, write_references
from tabarena.store.r2 import Bucket, upload, upload_references, upload_rescored, write_pointer
from tabarena.store.rescore import rescore_upload
from tabarena.store.result_store import ResultStore, VerificationError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


Buckets = tuple["Callable[[str], Bucket]", "Callable[[str], HubBucket]"]
"""How the name of an R2 bucket and the id of a Hub bucket become a bucket."""


def _target(args: argparse.Namespace) -> str:
    return args.root or args.bucket or args.hub


def _bucket(args: argparse.Namespace, buckets: Buckets) -> Bucket:
    """The bucket a command writes to: the folder of ``--root``, the R2 bucket of ``--bucket`` or ``--hub``'s."""
    bucket_of, hub_of = buckets
    if args.root:
        return folder_bucket(args.root)
    return hub_of(args.hub) if args.hub else bucket_of(args.bucket)


def _root(args: argparse.Namespace, buckets: Buckets) -> Bucket | str:
    """What a store reads from: the folder or URL of ``--root``, or a bucket."""
    return args.root if args.root else _bucket(args, buckets)


def _post_hoc(stated: list[str]) -> dict[str, Any]:
    """The elements of ``--post-hoc PLACE=ELEMENT`` options, each at its newest version with default parameters."""
    import tabarena.pipeline  # noqa: F401  (registers the elements)
    from tabarena.pipeline.element import newest

    elements = {}
    for text in stated:
        place, _, element = text.partition("=")
        if place not in ("calibration", "decision") or not element:
            raise SystemExit(f"--post-hoc takes calibration=<element> or decision=<element>, not {text!r}.")
        elements[place] = newest(element)
    return elements


def _pack(args: argparse.Namespace) -> int:
    manifest = pack(
        args.items,
        args.out,
        method=args.method,
        study=args.study,
        certificate=args.certificate,
        triage=args.triage,
        post=_post_hoc(args.post_hoc),
    )
    size = sum(file["bytes"] for file in manifest["files"].values())
    of = f" in the study {manifest['study']}" if manifest["study"] else ""
    print(
        f"{manifest['method']}{of}: {manifest['records']:,} records of {manifest['items']:,} items "
        f"({manifest['ok']:,} ok) packed into {len(manifest['files']):,} files, {size:,} bytes, in {args.out}."
    )
    print(f"certificate: {manifest['certificate'] or 'none'}")
    decided = "none" if manifest["triage"] is None else f"{manifest['triage']:,} entries"
    print(f"triage worklist: {decided}")
    return 0


def _references(args: argparse.Namespace) -> int:
    written = write_references(args.release, args.out, datasets=args.dataset or None)
    print(f"{written:,} reference files of {args.release} written below {args.out}/{layout.REFERENCE}/.")
    return 0


def _upload(args: argparse.Namespace, buckets: Buckets) -> int:
    manifest = read_manifest(args.run)
    if manifest["method"] != args.method:
        print(f"{args.run} holds results of {manifest['method']}, not of {args.method}.", file=sys.stderr)
        return 1
    if args.root and args.backup:
        print("--backup names a second bucket; an upload into a folder has no second copy.", file=sys.stderr)
        return 2
    target = _target(args)
    study = manifest.get("study") or ""
    arena = layout.study_arena(args.arena, study)
    whose = f"the study {study} of {args.method}" if study else args.method
    resume = None if args.resume is None else layout.UploadRef(arena, args.method, args.resume)
    if args.dry_run:
        by_tier: dict[str, list[int]] = {}
        for name, file in manifest["files"].items():
            by_tier.setdefault(name.split("/")[0], []).append(file["bytes"])
        where = f"{layout.ARTIFACTS}/{arena}/{args.method}/" + ("<new upload id>" if resume is None else resume.upload)
        print(f"dry run: {len(manifest['files']) + 1:,} keys would be written once under {target}/{where}/")
        for tier, sizes in sorted(by_tier.items()):
            copy = " (second copy in the backup bucket)" if args.backup and tier in layout.SMALL_TIERS else ""
            print(f"  {tier:<9} {len(sizes):>6,} files {sum(sizes):>15,} bytes{copy}")
        if args.references:
            print(f"the reference files below {args.references} would be written where the bucket has none.")
        print(f"then {layout.current_key(arena, args.method)} would name the upload. Pass --no-dry-run to write.")
        return 0
    bucket = _bucket(args, buckets)
    backup = None if args.backup is None else buckets[0](args.backup)
    if args.references:
        count = upload_references(bucket, args.references, backup=backup)
        print(f"{count:,} reference files are in {target}.")
    ref = upload(args.run, arena=args.arena, method=args.method, bucket=bucket, backup=backup, resume=resume)
    print(f"uploaded and checked: {target}/{ref.prefix}/ is the live upload of {whose} (data not checked yet).")
    return 0


def _verify(args: argparse.Namespace, buckets: Buckets) -> int:
    store = ResultStore(_root(args, buckets), args.arena, cache=args.cache, study=args.study)
    upload = args.upload or store.live(args.method).upload  # the pointer is read once, not once per record
    if args.mark_checked and args.upload and upload != (live := store.live(args.method).upload):
        print(f"{upload} is not the live upload of {args.method} ({live}); nothing to mark.", file=sys.stderr)
        return 1
    where = {"governs": True, "status": "ok"}
    store.prefetch(args.method, upload=upload, references=args.against == "reference", **where)
    rows = store.records(args.method, upload=upload, **where)
    failed = 0
    for row in rows.itertuples():
        record = store.record(
            method=args.method,
            config=int(row.config),
            dataset=row.dataset,
            repeat=int(row.repeat),
            fold=int(row.fold),
            seed_replicate=int(row.seed_replicate),
            upload=upload,
        )
        try:
            store.verify(record, against=args.against)
        except VerificationError as error:
            failed += 1
            print(error, file=sys.stderr)
    print(f"{len(rows) - failed:,} of {len(rows):,} records of {args.method} hold against the {args.against}.")
    if failed:
        return 1
    if args.mark_checked:
        return _mark_checked(args, buckets, store, upload)
    return 0


def _mark_checked(args: argparse.Namespace, buckets: Buckets, store: ResultStore, upload: str) -> int:
    """Record in the pointer that the data of the live upload was checked, after every record held."""
    if args.root and "://" in args.root:
        print("--mark-checked writes the pointer: name a folder, --bucket or --hub, not a URL.", file=sys.stderr)
        return 2
    live = store.live(args.method)
    if live.upload != upload:  # another upload went live while the records were held
        print(f"{upload} is not the live upload of {args.method} ({live.upload}); nothing marked.", file=sys.stderr)
        return 1
    pointer = write_pointer(_bucket(args, buckets), live, data_checked=True)
    print(f"{_target(args)}: the live upload {upload} of {args.method} is marked data checked at {pointer['at']}.")
    return 0


def _rescore(args: argparse.Namespace, buckets: Buckets) -> int:
    from data_foundry.release import get_release

    store = ResultStore(_root(args, buckets), args.arena, cache=args.cache, study=args.study)
    specs = {spec.name: spec for spec in get_release(args.release).tasks()}
    try:
        done = rescore_upload(store, args.method, specs, args.release, args.out, upload=args.upload)
    except FileNotFoundError as error:
        print(f"{error} Upload the reference files of {args.release} first (references).", file=sys.stderr)
        return 1
    print(
        f"{done.records:,} records of {args.method} scored again under {args.release}: "
        f"{len(done.files):,} files below {args.out}/{layout.RESCORED}/."
    )
    if done.needs_refit:
        print(f"{len(done.needs_refit):,} records read the task scorer in their fit and need a refit.")
    if done.other_build:
        print(f"of another build than {args.release} holds, so a rerun: {', '.join(done.other_build)}.")
    return 0


def _upload_beside(args: argparse.Namespace, buckets: Buckets) -> int:
    """``upload-references`` and ``upload-rescored``: the files that are written once next to the uploads."""
    if args.root and args.backup:
        print("--backup names a second bucket; an upload into a folder has no second copy.", file=sys.stderr)
        return 2
    scores = args.command == "upload-rescored"
    folder, prefix, what = (
        (args.rescored, layout.RESCORED, "score") if scores else (args.references, layout.REFERENCE, "reference")
    )
    target = _target(args)
    files = sorted(path for path in Path(folder).rglob("*.parquet") if path.is_file())
    if args.dry_run:
        print(
            f"dry run: {len(files):,} {what} files would be written under {target}/{prefix}/ where it has none. "
            "Pass --no-dry-run to write."
        )
        return 0
    bucket = _bucket(args, buckets)
    backup = None if args.backup is None else buckets[0](args.backup)
    count = (upload_rescored if scores else upload_references)(bucket, folder, backup=backup)
    print(f"{count:,} {what} files are in {target}/{prefix}/.")
    return 0


def _pull(args: argparse.Namespace, buckets: Buckets) -> int:
    bucket = buckets[1](args.hub)
    arena = layout.study_arena(args.arena, args.study)
    tiers = tuple(args.tier or PULL_TIERS)
    count = bucket.pull(args.out, arena=arena, methods=args.method or None, tiers=tiers, references=args.references)
    with_references = " and the reference files" if args.references else ""
    print(
        f"{count:,} files of {arena} copied from {args.hub} into {args.out}: the pointers, the manifests and the "
        f"tiers {', '.join(tiers)}{with_references}. Read it with --root {args.out}."
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tabarena.store", description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)

    cmd = commands.add_parser("pack", help="Merge the item folders of one method into the files of one upload.")
    cmd.add_argument(
        "--items",
        required=True,
        action="append",
        help="The folder that holds the item folders of the method; repeat for the reruns of the run.",
    )
    cmd.add_argument("--out", required=True, help="An empty folder for the upload's files.")
    cmd.add_argument("--method", help="The method, when the folder holds several.")
    cmd.add_argument(
        "--study", help="The study, when the folder holds the leaderboard results and a study; '' is the leaderboard."
    )
    cmd.add_argument("--certificate", help="The certificate file the method ran under; stored with the results.")
    cmd.add_argument("--triage", help="The triage worklist of the run for this method; stored with the results.")
    cmd.add_argument(
        "--post-hoc",
        action="append",
        default=[],
        metavar="PLACE=ELEMENT",
        help="An element a leaderboard applies when it reads the results, such as decision=threshold or "
        "calibration=temperature; fitted once here and stored with the results. Repeat for both places.",
    )

    cmd = commands.add_parser("references", help="Write the reference file of every outer split of a release.")
    cmd.add_argument("--release", required=True, help="The release, as <line>@<version>.")
    cmd.add_argument("--out", required=True, help="The folder that stands for the bucket.")
    cmd.add_argument("--dataset", action="append", help="A dataset to write; every dataset by default.")

    cmd = commands.add_parser("upload", help="Write a packed run under a new prefix of the results bucket.")
    cmd.add_argument("--run", required=True, help="The folder pack wrote.")
    cmd.add_argument("--arena", required=True)
    cmd.add_argument("--method", required=True)
    where = cmd.add_mutually_exclusive_group(required=True)
    where.add_argument("--bucket", help="The results bucket, reached with the R2 variables of the environment.")
    where.add_argument("--root", help="A folder that stands for the bucket; nothing leaves this machine.")
    where.add_argument("--hub", help="A storage bucket on the Hugging Face Hub, as NAMESPACE/NAME.")
    cmd.add_argument("--backup", help="The bucket of the second copy of the small tiers.")
    cmd.add_argument("--resume", help="The id of an upload that broke off.")
    cmd.add_argument("--references", help="The reference/ folder of the release, to upload next to the results.")
    cmd.add_argument("--no-dry-run", dest="dry_run", action="store_false", help="Write; the default only prints.")

    cmd = commands.add_parser("verify", help="Hold every record of a method against the rows of its split.")
    where = cmd.add_mutually_exclusive_group(required=True)
    where.add_argument("--root", help="A folder or a URL that mirrors the bucket.")
    where.add_argument("--bucket", help="The results bucket, reached with the R2 variables of the environment.")
    where.add_argument("--hub", help="A storage bucket on the Hugging Face Hub, as NAMESPACE/NAME.")
    cmd.add_argument("--arena", required=True)
    cmd.add_argument("--method", required=True)
    cmd.add_argument("--study", default="", help="A study of the arena; the leaderboard by default.")
    cmd.add_argument("--upload", help="An upload id; the live upload by default.")
    cmd.add_argument("--against", choices=("reference", "container"), default="reference")
    cmd.add_argument("--cache", help="Where files of a remote store are kept.")
    cmd.add_argument(
        "--mark-checked",
        action="store_true",
        help="When every record holds and the upload is the live one, record in its pointer that its data was checked.",
    )
    cmd.add_argument("--mark-verified", dest="mark_checked", action="store_true", help=argparse.SUPPRESS)

    cmd = commands.add_parser("rescore", help="Score a method's stored predictions again under a release's scorer.")
    where = cmd.add_mutually_exclusive_group(required=True)
    where.add_argument("--root", help="A folder or a URL that mirrors the bucket.")
    where.add_argument("--bucket", help="The results bucket, reached with the R2 variables of the environment.")
    where.add_argument("--hub", help="A storage bucket on the Hugging Face Hub, as NAMESPACE/NAME.")
    cmd.add_argument("--arena", required=True)
    cmd.add_argument("--method", required=True)
    cmd.add_argument("--release", required=True, help="The release whose scorer is used, as <line>@<version>.")
    cmd.add_argument("--out", required=True, help="A folder for the score files; they go below rescored/ in it.")
    cmd.add_argument("--study", default="", help="A study of the arena; the leaderboard by default.")
    cmd.add_argument("--upload", help="An upload id; the live upload by default.")
    cmd.add_argument("--cache", help="Where files of a remote store are kept.")

    beside = (
        ("upload-references", "--references", "Write the reference files of a release once.", "reference/"),
        ("upload-rescored", "--rescored", "Write the score files of a rescore once.", "rescored/"),
    )
    for command, flag, text, folder in beside:
        cmd = commands.add_parser(command, help=text)
        cmd.add_argument(flag, required=True, help=f"The {folder} folder that the command before it wrote.")
        where = cmd.add_mutually_exclusive_group(required=True)
        where.add_argument("--bucket", help="The results bucket, reached with the R2 variables of the environment.")
        where.add_argument("--root", help="A folder that stands for the bucket; nothing leaves this machine.")
        where.add_argument("--hub", help="A storage bucket on the Hugging Face Hub, as NAMESPACE/NAME.")
        cmd.add_argument("--backup", help="The bucket of the second copy.")
        cmd.add_argument("--no-dry-run", dest="dry_run", action="store_false", help="Write; the default only prints.")

    cmd = commands.add_parser("pull", help="Copy the live uploads of an arena from a Hub bucket into a folder.")
    cmd.add_argument("--hub", required=True, help="The storage bucket on the Hugging Face Hub, as NAMESPACE/NAME.")
    cmd.add_argument("--arena", required=True)
    cmd.add_argument("--out", required=True, help="The folder that then stands for the bucket.")
    cmd.add_argument("--method", action="append", help="A method to copy; every method of the arena by default.")
    cmd.add_argument("--study", default="", help="A study of the arena; the leaderboard by default.")
    cmd.add_argument(
        "--tier",
        action="append",
        choices=(layout.RECORDS, layout.FAILURES, layout.CORE, layout.CHILDREN, layout.INFO),
        help=f"A tier to copy; repeat for several. Default: {', '.join(PULL_TIERS)}.",
    )
    cmd.add_argument("--references", action="store_true", help="Copy the reference files of the releases too.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    bucket_of: Callable[[str], Bucket] = Bucket.from_env,
    hub_of: Callable[[str], HubBucket] = hub_bucket,
) -> int:
    """Run one command; returns the exit code.

    Args:
        argv: The arguments; the command line when ``None``.
        bucket_of: How a bucket name becomes a bucket; the R2 variables of the environment by default.
        hub_of: How the id of a storage bucket on the Hub becomes a bucket; the saved token by default.
    """
    args = _parser().parse_args(argv)
    buckets = (bucket_of, hub_of)
    if args.command == "pack":
        return _pack(args)
    if args.command == "references":
        return _references(args)
    on_a_bucket = {
        "upload": _upload,
        "rescore": _rescore,
        "upload-references": _upload_beside,
        "upload-rescored": _upload_beside,
        "pull": _pull,
        "verify": _verify,
    }
    return on_a_bucket[args.command](args, buckets)
