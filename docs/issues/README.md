# BOOST behavioral — issue backlog (drafts)

Local drafts of GitHub issues for finalizing the BOOST behavioral data and
building analysis-ready outputs. Each file is one issue; the front matter
holds labels and dependencies. Nothing here has been posted to GitHub yet.

| # | Issue | Phase | Labels | Depends on |
|---|-------|-------|--------|------------|
| 000 | Move JATOS token out of source and rotate it | Maintainer | security | — |
| 001 | Write a data dictionary for every output CSV | 1 · Learn | good-first-issue, docs | — |
| 002 | Add tests for CC, PS, MEM QC and META_RECREATE | 1 · Learn | good-first-issue, tests | — |
| 003 | Normalize session values across all masters | 2 · Integrity | data-integrity | 002 |
| 004 | Exclude test and pilot subjects explicitly | 2 · Integrity | data-integrity | 003 |
| 005 | Carry the QC category into every master | 2 · Integrity | data-integrity | 003 |
| 006 | Report unpaired WL / DWL submissions | 2 · Integrity | data-integrity, wl | 003 |
| 007 | Generate or retire orphaned meta outputs | 2 · Integrity | data-integrity | — |
| 008 | One long-format schema for all masters | 3 · Structure | refactor, schema | 003, 005 |
| 009 | Centralize QC thresholds in one config module | 3 · Structure | refactor | 002 |
| 010 | Share one QC loop across constructs | 3 · Structure | refactor | 002, 009 |
| 011 | Build the subject × session analysis dataset | 4 · Analysis | analysis | 008, 004 |
| 012 | Add derived scores per task | 4 · Analysis | analysis | 008 |
| 013 | WL recall-order output | 4 · Analysis | analysis, wl | 003 |
| 014 | Longitudinal and completeness reports in the pipeline | 4 · Analysis | analysis, reporting | 011, 007 |

Conventions for every issue (from `AGENTS.md`): run `pytest` and
`python -m flake8 code` before opening a PR; put tests under `tests/`
mirroring the package tree; keep fixtures in `tests/fixtures/`.
