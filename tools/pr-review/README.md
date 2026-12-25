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
| `transform-review.js` | Reports the `generic-transform-review` commit status for the [generic compiler pass review policy](../../COMPILER_PASS_GUIDELINES.md#submitting-a-generic-compiler-pass-change). |
| `approval-current.js` | Reports the `approval-current` commit status and dismisses approvals that no longer cover the PR head. See [Keep approvals across merges of main](#keep-approvals-across-merges-of-main). |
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
node --test tools/pr-review/tests/approval-current.test.js
```

## Enable the generic compiler pass merge check

1. List the same individual `@login` owners on the `/lib/Dialect/Hip/Transforms/`
   and `/include/hip/Dialect/Hip/Transforms/` lines in
   [CODEOWNERS](../../.github/CODEOWNERS). Keep at least two maintainers so
   another can approve a maintainer's PR. The check reads these exact entries
   from the default branch, not the PR. Missing, empty, inconsistent or
   unsupported entries block only PRs that touch either directory.
2. After the workflows land on `main`, verify the status on a generic compiler
   pass PR, a frontend-only PR and a merge group. Refresh existing PRs by editing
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
If all open PRs at that head target other branches (and are not part of a
GitHub stack rooted at `main`), it posts no status. PRs in a native GitHub
stack rooted at `main` are evaluated at every layer so approved stacked PRs
can enter the merge queue together. Retargeting an unstacked PR to `main`
triggers a fresh evaluation, even when the head commit stays the same.

The queue lookup assumes the current single-PR merge group limit; revisit
it before increasing that limit. If a lookup fails, the status cannot pass.

**Trust boundary:** CODEOWNERS covers both workflows and the policy script.
The ruleset identifies GitHub Actions as the status source, not a specific
workflow. It therefore trusts other workflows with permission to write
commit statuses. If the policy must be independent of those workflows,
require a check from a dedicated GitHub App instead.

## Keep approvals across merges of main

GitHub's "Dismiss stale pull request approvals" setting dismisses an approval
on any push, including a merge of `main` that only resolves conflicts.
`approval-current.yml` replaces it with a finer rule. On every push and review
it compares each approval's commit with the PR head:

- An approval of the head stays.
- An approval stays when every commit added since then, other than the
  commits already on `main`, is a merge of `main` that either equals git's
  automatic merge of its parents or differs from it only in documentation
  (`docs/`, `site/`, `*.md`) and whole-line comments. Comments are recognized
  by file type; a comment starting with `WORD:` (a lit `CHECK:` line, a lint
  pragma) and a shebang count as code.
- Any other approval is dismissed: a new commit, a merge of another branch,
  rewritten history, or a conflict resolution that changes code. A conflict
  resolution "changes code" when the code lines of the result differ from a
  clean three-way merge of the code lines of both parents.

The workflow then posts `approval-current` on the PR head, or `failure` when it
could not dismiss a stale approval. A merge queue entry always passes: a push
to the PR removes it from the queue. CODEOWNERS and the approval count stay
with the ruleset, which counts only the approvals left in place.

The workflow runs on the default branch, fetches the PR head and `main` into a
bare repository without file contents, and reads them through `merge-tree`,
`merge-file`, `diff` and `cat-file`. It never checks out or runs PR content.

To enable it, after `approval-current.yml` lands on `main` and its status
shows up on PRs:

1. In the default branch ruleset, add `approval-current` from GitHub Actions to
   the required status checks.
2. Turn off **Dismiss stale pull request approvals when new commits are pushed**
   in both the ruleset and the classic branch protection rule for `main`.
   Until then GitHub still dismisses every approval on push, and this check
   changes nothing.

Rebasing a PR rewrites its history, so it always needs a new approval. Use
"Update with merge commit" to keep it.

**Exception for generic compiler passes:** PRs touching
`lib/Dialect/Hip/Transforms/` or `include/hip/Dialect/Hip/Transforms/` are also
checked by `generic-transform-review`, which still requires fresh approvals on
the current PR head even after a clean merge of `main`.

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
