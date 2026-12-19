<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# pr-review

Tooling around the automated first-round pull request review. The rubric lives in
[`.github/copilot-instructions.md`](../../.github/copilot-instructions.md).

| File | Purpose |
|---|---|
| `preflight.py` | Computes the facts that have exact answers (behind-main count, merge simulation, layers touched, CI state) for the facts comment and for human reviewers. |
| `collect_copilot.py` | Reads the Copilot reviewer's inline comments on PRs through `gh` (read-only) and writes them in the format `score.py` reads. Runs no model. |
| `score.py` | Scores collected reviews against human labels in `calibration/labels/` (recall, precision). |
| `tests/` | GPU-free, network-free pytest tests, including guardrails for the workflow's security properties and a check that the Copilot instructions hold the checklist. |

The workflow that runs the facts is `.github/workflows/pr-merge-facts.yml`,
triggered through `workflow_run` by `.github/workflows/pr-event.yml`. The
code review comes from GitHub Copilot code review, configured by
`.github/copilot-instructions.md`. See
[docs/pr_ai_review.md](../../docs/pr_ai_review.md) for triggers, the security
model, and configuration.

The script uses only the Python standard library and only reads. They never
build, check out, or execute pull request content.

## Run the tests

```bash
python -m pytest tools/pr-review/tests -v
```

## Compute merge-state facts locally

```bash
git fetch origin main
python tools/pr-review/preflight.py --base-ref origin/main --head-ref HEAD
```

Optional `--checks-json` and `--main-checks-json` take the `check_runs` array
from `GET /repos/{repo}/commits/{sha}/check-runs`. When omitted, the output says
that CI was not checked rather than implying it passed.

`--ignore-run-id <id>` leaves the check runs of one Actions run out of the CI
summary. The facts workflow passes its own run id so its still-running job is not
listed as a pending check.
