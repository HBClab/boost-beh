---
title: Move JATOS token out of source and rotate it
labels: [security]
owner: maintainer (not for onboarding)
depends_on: []
---

## Problem
`Handler.pull()` in `code/main_handler.py` passes the JATOS API token and
proxy value as string literals. The README already flags this. Anyone with
repo access can read the token, and it is in git history.

## Tasks
- [ ] Rotate the token in JATOS.
- [ ] Read it from an environment variable (`JATOS_TOKEN`; proxy from `JATOS_PROXY` if still needed).
- [ ] Add the secret to the GitHub Actions workflow (`.github/workflows/main.yml`) via repository secrets.
- [ ] Fail fast with a clear message when the variable is missing.
- [ ] Update the README setup section.

## Acceptance criteria
- No credential literals remain in `code/`.
- The nightly Action still runs green with the secret configured.
