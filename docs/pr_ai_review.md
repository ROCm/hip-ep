<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Automated first-round PR review

Two advisory tools give a pull request a first pass. Neither approves, requests
changes, blocks, or merges, and neither replaces human review. The policy is in
[CONTRIBUTING.md](../CONTRIBUTING.md#automated-first-round-review).

| Tool | Who runs it | What it reports |
|---|---|---|
| GitHub Copilot code review | GitHub, with the repository's Copilot settings | Inline comments on the diff, guided by [`.github/copilot-instructions.md`](../.github/copilot-instructions.md). |
| [`pr-merge-facts.yml`](../.github/workflows/pr-merge-facts.yml) | This repository's workflow | One comment of merge-state facts computed by [`preflight.py`](../tools/pr-review/preflight.py). |

Copilot reads the code. The script answers the questions that have exact answers
and that a model cannot check reliably: how far behind `main` the head is, whether
merging `main` conflicts textually, which layers the diff touches, and CI state on
the head and on `main`.

## Code review with GitHub Copilot

- [`.github/copilot-instructions.md`](../.github/copilot-instructions.md) is the
  only copy of the review checklist, including the repository invariants a reviewer
  must check. Copilot cannot follow links, so the rules are inline.
  [`pr_review_checklist.md`](pr_review_checklist.md) only points there.
- Which branch Copilot reads the instructions from (the pull request's head or its
  base) is not confirmed yet. Until the first review shows it, do not assume that a
  PR editing the instructions is reviewed under the edited version.
- Copilot reviews a pull request once: when it is opened as ready for review or
  marked ready. Drafts are not reviewed. New pushes do not trigger another review
  (the ruleset's "review new pushes" option is off), because a rebase or a `main`
  merge would otherwise re-review the full diff of every PR in a stack, repeat
  comments that were already addressed, and spend tokens on unchanged code.
- To review an updated diff, the author or a reviewer re-requests a review from
  Copilot in the pull request's **Reviewers** list. Do this after a substantive
  change, not after a rebase or a `main` merge that leaves the PR's own diff
  unchanged. In a stack, keep the PRs above the one under review as drafts until
  they are next.
- Copilot is a reviewer for the repository's Copilot settings, not a required
  check. Copilot comments cannot block a merge.
- AI review may comment but must not approve. Only a human reviewer approves a
  pull request, so Copilot's approval must stay off ("Allow Copilot to approve pull
  requests" in the Copilot settings).
- GitHub Copilot is the only model service that reads this repository's code for
  the first-round review. Sending code to any other service needs separate
  maintainer approval (see [CONTRIBUTING.md](../CONTRIBUTING.md#automated-first-round-review)).

## Merge-state facts workflow

[`pr-merge-facts.yml`](../.github/workflows/pr-merge-facts.yml) runs on a
non-draft PR when it opens, is reopened, is marked ready, or receives a new commit.
It posts or updates one comment marked `<!-- hip-ep-merge-facts -->`.

1. Check out the **default branch**. The script comes from here.
2. Read the PR's check runs on its head and on `main`.
3. Fetch the PR head into a ref and read it with `git diff` and `git merge-tree`.
   The PR head is never checked out, built, or executed.
4. [`preflight.py`](../tools/pr-review/preflight.py) computes the facts and writes
   markdown.
5. The comment is posted or updated unless `PR_MERGE_FACTS_POST` is `false`, in
   which case it is written to the job summary (dry run).

### Testing a change to the tooling

The facts workflow runs from the default branch, so a pull request that adds or
edits it (or `tools/pr-review/`) never runs its own copy.
[`pr-review-tools-test.yml`](../.github/workflows/pr-review-tools-test.yml) covers
that. It uses the plain `pull_request` event, so it runs the pull request's own
files, and only when those paths change. It has two jobs:

- `test` runs the `tools/pr-review` unit tests and a dry run of `preflight.py`
  against the pull request. The facts appear in the job summary and nothing is
  posted. Its token is read-only (`contents: read`, `checks: read`).
- `facts-selftest` calls `pr-merge-facts.yml` itself, as it exists in the pull
  request, through `workflow_call`. This runs every real step, including
  posting. The comment carries its own marker, `<!-- hip-ep-merge-facts-selftest -->`,
  and says it is a self-test run, so it never edits the real facts comment. It
  honors `PR_MERGE_FACTS_ENABLED` and `PR_MERGE_FACTS_POST` like the real run.

`facts-selftest` runs the pull request's own scripts with a write-scoped token
(`pull-requests: write`, `issues: write`), so it only runs for pull requests from
this repository. A fork pull request gets the `test` job only. The privileged
triggers (`pull_request_target`, `workflow_dispatch`) never pass `scripts_ref`, so
they still check out the default branch.

The same-repository check is not a defense against a collaborator. The called
workflow file is the pull request's own, so its author can add a step that reads
or sends the job token of that run before the script drops it. The exposure is
accepted because only people with write access can push a branch to this
repository, and they can already add any workflow with the same permissions to
that branch. The token belongs to one run, expires when the job ends, and the job
holds no secrets. If the repository stops treating write access as trusted for
pull request workflows, remove the `facts-selftest` job and keep the read-only
`test` job.

## Security model

The workflow runs from the default branch with a write-scoped job token, so it
must not run pull request code.

- The PR head is read as data through `git diff --name-only`, which never runs an
  external diff or textconv driver, and `git merge-tree`. File and check-run names
  are chosen by the PR author, so `preflight.py` strips backticks and control
  characters before putting them in the comment. Nothing from the PR is checked out, installed, built, or sourced.
- The workflow holds no secrets beyond the job token and calls no model API.
- The job token is used only for the `git fetch` calls. The step unsets it before it
  runs `preflight.py`, so the script (the pull request's own in a self-test) cannot
  read it.
- PR text reaches shell steps only through files, never through `${{ }}`
  interpolation.
- The job token has `contents: read`, `pull-requests: write`, `issues: write`, and
  `checks: read`. The comment is updated only when it carries the marker and was
  authored by a bot.
- `tools/pr-review/tests/test_workflow_security.py` fails if a change checks out the
  PR head, splices untrusted context into a shell step, builds PR content, or adds
  a model or secret dependency.

## Configuration

| Name | Kind | Purpose |
|---|---|---|
| `PR_MERGE_FACTS_ENABLED` | variable | Unset means on. `false` turns the facts workflow off. |
| `PR_MERGE_FACTS_POST` | variable | Unset means post. `false` writes the comment to the job summary only (dry run). |

Copilot code review is requested by the repository ruleset, not by a file in the
repository. See [pr_ai_review_enablement.md](pr_ai_review_enablement.md).

## Running the facts locally

```bash
python -m pytest tools/pr-review/tests -v

git fetch origin main
python tools/pr-review/preflight.py --base-ref origin/main --head-ref HEAD
```

## Enabling it

See [pr_ai_review_enablement.md](pr_ai_review_enablement.md) for the maintainer
runbook: prerequisites, the order of steps, and how to turn it off.

## Changing the review

- Edit [`.github/copilot-instructions.md`](../.github/copilot-instructions.md).
  It is the only copy of the checklist. `test_copilot_instructions.py` checks
  that the required sections are there and that `pr_review_checklist.md` does
  not repeat them.
- To change which facts are reported, edit `tools/pr-review/preflight.py`.

## Measuring the review

See [pr_ai_review_calibration.md](pr_ai_review_calibration.md) for how to record
whether Copilot's comments were correct on real pull requests.
