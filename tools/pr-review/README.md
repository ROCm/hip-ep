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
| `transform-review.js` | Reports the `generic-transform-review` commit status for the [generic transform policy](../../COMPILER_PASS_GUIDELINES.md#submitting-a-generic-transform-change). |
| `tests/` | GPU-free, network-free pytest tests, including guardrails for the workflow's security properties and a check that the Copilot instructions hold the checklist. |

The workflow that runs the facts is `.github/workflows/pr-merge-facts.yml`,
triggered through `workflow_run` by `.github/workflows/pr-event.yml`. The
code review comes from GitHub Copilot code review, configured by
`.github/copilot-instructions.md`. See
[docs/pr_ai_review.md](../../docs/pr_ai_review.md) for triggers, the security
model, and configuration.

The Python scripts use only the standard library and are read-only.

## Run the tests

```bash
python -m pytest tools/pr-review/tests -v
node --test tools/pr-review/tests/transform-review.test.js
```

## Enable the generic transform merge check

1. List the same individual `@login` owners on the `/lib/Dialect/Hip/Transforms/`
   and `/include/hip/Dialect/Hip/Transforms/` lines in
   [CODEOWNERS](../../.github/CODEOWNERS). Keep at least two maintainers so
   another can approve a maintainer's PR. The check reads these exact entries
   from the default branch, not the PR. Missing, empty, inconsistent or
   unsupported entries block transform changes only. More specific patterns
   such as `*RocMlir*` affect GitHub's native code-owner review separately;
   they do not add generic maintainers.
2. After the workflows land on `main`, verify the status on a transform PR,
   a frontend-only PR and a merge group. Refresh existing PRs by editing
   their descriptions. Updating an issue or merging a CODEOWNERS change
   does not by itself reevaluate existing PRs.
3. In the default branch ruleset, **add** `generic-transform-review` from
   GitHub Actions to required status checks alongside `gpu_test / test`.
   Keep the one-review and CODEOWNERS requirements. Until this step, the
   status is advisory. Existing ruleset bypass permissions still apply.

`transform-review-event.yml` signals PR edits, pushes, review updates and
merge queue entries without a write token. `transform-review.yml` runs on
the default branch, reads current GitHub metadata and posts the status on
the PR head or the queue commit. It never reads artifacts or runs PR code.
If all open PRs at that head target other branches, it posts no status.
Retargeting a stacked PR to `main` triggers a fresh evaluation, even when
the head commit stays the same.

The queue lookup assumes the current single-PR merge group limit; revisit
it before increasing that limit. If a lookup fails, the status cannot pass.

**Trust boundary:** CODEOWNERS covers both workflows and the policy script.
The ruleset identifies GitHub Actions as the status source, not a specific
workflow. It therefore trusts other workflows with permission to write
commit statuses. If the policy must be independent of those workflows,
require a check from a dedicated GitHub App instead.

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
