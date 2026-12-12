"""Certify a method version before it is scheduled: gates it has to pass, and properties that are recorded.

``python -m tabarena.certify <Method>`` runs the fast tier on toy tasks in minutes; ``--tier large`` runs one fit
at the row budget and one at each declared size limit; ``--tier contamination --release R`` asks whether a model
knows the test tables of a release. The result is a certificate whose key holds until the
method, its settings or the code a fit loads change.
"""

from __future__ import annotations

from tabarena.certify.certificate import (
    CERTIFY_VERSION,
    Certificate,
    CheckResult,
    certificates_folder,
    new_certificate,
    read_certificates,
    valid_certificate,
    why_no_certificate,
    write_certificate,
)
from tabarena.certify.checks import CHECKS, Check, Result, Session, Verdict, run_check
from tabarena.certify.probe import Direct, Outcome, Probe, RunFailedError, distance, moved
from tabarena.certify.run import certify

__all__ = [
    "CERTIFY_VERSION",
    "CHECKS",
    "Certificate",
    "Check",
    "CheckResult",
    "Direct",
    "Outcome",
    "Probe",
    "Result",
    "RunFailedError",
    "Session",
    "Verdict",
    "certificates_folder",
    "certify",
    "distance",
    "moved",
    "new_certificate",
    "read_certificates",
    "run_check",
    "valid_certificate",
    "why_no_certificate",
    "write_certificate",
]
