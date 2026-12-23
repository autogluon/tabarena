# Certify

A certificate says that a method follows the rules, not that it is good. The checks and their constants are in
`tabarena/certify/`.

| Id | Rule | Held by |
|---|---|---|
| R-CERT-1 | A method is checked once per version before it runs. The benchmark itself runs only assertions that cost nothing. | `tabarena/certify/run.py::certify` |
| R-CERT-2 | A plan refuses a method without a certificate that holds, unless a reason is given, and the batch records that reason. | `tabarena/contexts/tabarena_v0pt2/context.py::CertificateError` |
| R-CERT-3 | The key of a certificate changes when anything it covers changes: the method's code and settings, the pinned files it fetches, the version of certify. | `tabarena/certify/certificate.py::key_of` |
| R-CERT-4 | Gates fail a certificate. Properties are recorded and never block. | `tabarena/certify/checks.py::CHECKS` |
| R-CERT-5 | Comparisons are held against the method's own run-to-run noise, never against a hash of a fitted model. | `tabarena/certify/probe.py::moved` |
| R-CERT-6 | The `pinned_files` gate fails a method that reads a Hub file it does not declare, or reads one through a branch name of an undeclared repository. | `tabarena/certify/checks.py::pinned_files` |
| R-CERT-7 | A certificate lets a method be scheduled only when it holds every gate of the tier and none is failing. A run of some checks (`--only`) passes no tier. | `tabarena/certify/certificate.py::valid_certificate` |
| R-CERT-8 | Certify runs on no schedule. `tabflow certify` runs it here or on a machine of a backend, and `--collect` copies the certificates to where a plan reads them. | `tabflow/cli.py::_certify` |
| R-CERT-9 | A machine that certifies reads the datasets of a release from a mirror that is sent along. | `tabflow/cli.py::_mirrored_datasets` |
| R-CERT-10 | A probe run of a system has a short fit budget, because a system searches for as long as its budget lasts; one of a model has a cap. `--fit-budget` gives a system more. | `tabarena/certify/probe.py::SYSTEM_FIT_S` |
| R-CERT-11 | A model may read a group as a feature through the `GroupKey` step, which hands it a hash of the group's name. In `respects_groups` every part except the names is then a gate. | `tabarena/certify/checks.py::hands_group_key` |
| R-CERT-12 | An entrant that replaces a feature step is certified with its own pipeline (`ledger certify <entrant>`, or on a GPU machine `tabflow certify --only respects_groups --pipeline "$(ledger certify <entrant> --show)"`), apart from the method's certificate. A plan of the entrant refuses to go on without it, as in R-CERT-2. | `tabarena/contexts/tabarena_v0pt2/context.py::CertificateError` |
