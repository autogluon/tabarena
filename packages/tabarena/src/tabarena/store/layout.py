"""Where hosted results live: the keys of one bucket.

```text
artifacts/<arena>/<method>/<upload id>/     one upload, written once (:func:`tabarena.store.pack` makes its files)
  manifest.json                             every file with its sha256 and size
  certificate.json                          the certificate the method ran under, when the run had one
  triage.json                               what a maintainer decided about the run's failures, by signature
  records/<dataset>/<fit_key>.parquet       one row per record: every config, split and attempt
  core/<dataset>/<fit_key>/r<r>_f<f>.test.parquet     the raw test prediction of every config
  core/<dataset>/<fit_key>/r<r>_f<f>.fit.parquet      the validation layers of every config
  children/<dataset>/<fit_key>/r<r>_f<f>.parquet      each child's test prediction
  info/<dataset>/<fit_key>/r<r>_f<f>.json.zst         the method's raw per-child info
  failures/<dataset>/<fit_key>.parquet                the end of the log of every failed attempt
  posthoc/<post key>/<dataset>/<fit_key>.parquet      every finished record with post-processing elements added
rescored/<score_fp>/<arena>/<method>/<upload id>/<dataset>/<fit_key>.parquet   scores of a rescore
pointers/<arena>/<method>/<stamp>.json      the history of what was live
reference/<release>/<dataset>/<fit_key>/r<r>_f<f>.parquet           labels and role columns of a split
current/<arena>/<method>.json               the one key that is overwritten: which upload is live
```

The results of a study are stored like those of an arena of its own: every ``<arena>`` above is
``<arena>.study/<study>`` for them (:func:`study_arena`). No key of a study is a key of the leaderboard.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass

ARTIFACTS, RESCORED, POINTERS, REFERENCE, CURRENT = "artifacts", "rescored", "pointers", "reference", "current"
WRITE_ONCE = (ARTIFACTS, RESCORED, POINTERS, REFERENCE)
"""The prefixes whose keys are written once and never changed; a bucket lock covers them."""
STUDY_MARK = ".study"
"""What follows the name of an arena in the keys of its studies."""
MANIFEST_FILE = "manifest.json"
CERTIFICATE_FILE = "certificate.json"
TRIAGE_FILE = "triage.json"
RECORDS, CORE, CHILDREN, INFO, FAILURES, POST_HOC = "records", "core", "children", "info", "failures", "posthoc"
SMALL_TIERS = (RECORDS, CORE, FAILURES)
"""The tiers of an upload that get a second copy; the per-child tier can be restored by a rerun."""
SMALL_FILES = (CERTIFICATE_FILE, TRIAGE_FILE)
"""The files at the top of an upload that are read back after an upload and get a second copy too."""


def stamp(now: float | None = None) -> str:
    """A UTC time as ``20261205T123000Z``; keys that carry it sort by time."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(time.time() if now is None else now))


def split_name(repeat: int, fold: int) -> str:
    """How a file names an outer split."""
    return f"r{repeat}_f{fold}"


def records_file(dataset: str, fit_key: str) -> str:
    """The file of every record of one dataset build."""
    return f"{RECORDS}/{dataset}/{fit_key}.parquet"


def failures_file(dataset: str, fit_key: str) -> str:
    """The file of the logs of the failed attempts of one dataset build."""
    return f"{FAILURES}/{dataset}/{fit_key}.parquet"


def test_file(dataset: str, fit_key: str, repeat: int, fold: int) -> str:
    """The file of the test predictions of every config on one split."""
    return f"{CORE}/{dataset}/{fit_key}/{split_name(repeat, fold)}.test.parquet"


def fit_file(dataset: str, fit_key: str, repeat: int, fold: int, group: int = 0) -> str:
    """The file of the validation arrays of the configs on one split that share a row axis.

    ``group`` counts the row axes of a split. It is 0 for every config under the default sampler.
    """
    tail = "" if group == 0 else f".{group}"
    return f"{CORE}/{dataset}/{fit_key}/{split_name(repeat, fold)}.fit{tail}.parquet"


def children_file(dataset: str, fit_key: str, repeat: int, fold: int) -> str:
    """The file of the per-child test predictions of every config on one split."""
    return f"{CHILDREN}/{dataset}/{fit_key}/{split_name(repeat, fold)}.parquet"


def info_file(dataset: str, fit_key: str, repeat: int, fold: int) -> str:
    """The file of the raw per-child info of every config on one split."""
    return f"{INFO}/{dataset}/{fit_key}/{split_name(repeat, fold)}.json.zst"


def post_hoc_file(key: str, dataset: str, fit_key: str) -> str:
    """The file of the scores of one dataset build's records with the post-processing elements of ``key`` added
    (:func:`tabarena.store.post_hoc.post_key`).
    """
    return f"{POST_HOC}/{key}/{dataset}/{fit_key}.parquet"


def reference_key(release: str, dataset: str, fit_key: str, repeat: int, fold: int) -> str:
    """The key of the labels and role columns of one split of a release."""
    return f"{REFERENCE}/{release}/{dataset}/{fit_key}/{split_name(repeat, fold)}.parquet"


def study_arena(arena: str, study: str = "") -> str:
    """The arena part of the keys of a study's results; the arena itself for the leaderboard.

    A study is a plan that departs from the arena: other settings of a method, another budget policy, other
    seeds. Its uploads, pointers and score files are kept under ``<arena>.study/<study>``, so an upload of a
    study is never the live upload of the method on the leaderboard.

    Raises:
        ValueError: ``arena`` is such a key already.
    """
    if arena.endswith(STUDY_MARK) or f"{STUDY_MARK}/" in arena:
        raise ValueError(f"{arena!r} is the key of a study; name the arena and the study apart.")
    return f"{arena}{STUDY_MARK}/{study}" if study else arena


def current_key(arena: str, method: str) -> str:
    """The key that names the live upload of a method."""
    return f"{CURRENT}/{arena}/{method}.json"


def pointer_key(arena: str, method: str, at: str) -> str:
    """The key of one entry of the history of live uploads."""
    return f"{POINTERS}/{arena}/{method}/{at}.json"


def rescored_key(score_fp: str, ref: UploadRef, dataset: str, fit_key: str) -> str:
    """The key of the scores a rescore wrote for one dataset build of an upload, under a score fingerprint.

    The upload is part of the key: a later upload of the method holds other predictions, and a key is written
    once.
    """
    return f"{RESCORED}/{score_fp}/{ref.arena}/{ref.method}/{ref.upload}/{dataset}/{fit_key}.parquet"


@dataclass(frozen=True)
class UploadRef:
    """One upload of one method's results to one arena."""

    arena: str
    method: str
    upload: str
    """The upload id: its UTC time and six random characters."""

    @classmethod
    def new(cls, arena: str, method: str, *, now: float | None = None) -> UploadRef:
        """A reference with a fresh upload id."""
        return cls(arena, method, f"{stamp(now)}-{secrets.token_hex(3)}")

    @property
    def prefix(self) -> str:
        """The key prefix of the upload's files."""
        return f"{ARTIFACTS}/{self.arena}/{self.method}/{self.upload}"

    def key(self, file: str) -> str:
        """The key of a file of the upload."""
        return f"{self.prefix}/{file}"
