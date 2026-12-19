<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Enabling the automated PR review

Runbook for maintainers. The merge-state facts workflow is on by default: once
merged, it runs on every pull request that is ready for review and posts one
comment. Design is in [pr_ai_review.md](pr_ai_review.md); how to
measure Copilot's comments is in [pr_ai_review_calibration.md](pr_ai_review_calibration.md).

Copilot code review needs no secret and no endpoint from this repository. Its
comments come from GitHub, and its instructions are already in the repository.

## Before you start

- [ ] The policy in [CONTRIBUTING.md](../CONTRIBUTING.md#automated-first-round-review)
      is accepted: GitHub Copilot is the first-round code reviewer, and sending
      repository code to any other model service needs separate approval.
- [ ] Copilot code review is available for this repository under your Copilot
      license and organization policy.
- [ ] The people in `CODEOWNERS` for `/.github/workflows/pr-merge-facts.yml`,
      `/.github/copilot-instructions.md` and `/tools/pr-review/` are the ones who
      should approve changes to what the review checks.

Copilot has already reviewed pull requests in this repository, for example
[ROCm/hip-ep#1934](https://github.com/ROCm/hip-ep/pull/1934). The `main-branch
protection` ruleset has a Copilot code review rule on the default branch that
reviews non-draft pull requests. Its "review new pushes" option is off, so a
new push does not trigger another review; re-request Copilot to review an
updated diff. The Copilot settings page also
shows that Copilot is not enabled for the organization; ask an organization owner
to confirm what that means for this repository.

## Steps

0. **Check the tooling on the enablement PR.** *PR review tools test* runs on any
   same-repository pull request that changes `tools/pr-review/` or the facts
   workflow, including this one. Its `test` job shows the unit-test result and a dry
   run of the facts in the job summary. Its `facts-selftest` job runs the PR's own
   facts workflow end to end and posts a comment marked
   `hip-ep-merge-facts-selftest`. Check that comment against `git` and the Checks
   tab. Delete it before merge. The privileged `pull_request_target` run cannot start
   until the workflow is on the default branch.
1. **Optional: dry run first.** Before merging, set variable `PR_MERGE_FACTS_POST=false`.
   The facts then appear only in the job summary of the *PR merge-state facts*
   workflow run, not on the PR.
2. **Merge the code.** The facts workflow then runs on every pull request that is
   ready for review, and updates its one comment on each new commit.
3. **Check the Copilot settings.** Copilot comments are advisory and are not a
   required check. Keep "Allow Copilot to approve pull requests" off: Copilot may
   comment, but approval comes only from a human reviewer.
4. **Try it on one PR.** Actions > *PR merge-state facts* > Run workflow, and enter a
   PR number. Check that the facts match `git` and the Checks tab.
5. **Check Copilot on the same PR.** Confirm that Copilot's comments cite real lines
   and that the checklist's instructions are followed. Note any section Copilot
   never addresses.
6. **Calibrate Copilot.** Follow [pr_ai_review_calibration.md](pr_ai_review_calibration.md)
   and record the agreed thresholds there.
7. **If you started with a dry run, turn on posting.** Delete `PR_MERGE_FACTS_POST`
   or set it to anything but `false`. Each non-draft PR then gets one facts comment,
   updated on each new commit.
8. **Announce it.** Tell contributors that Copilot comments are advisory and that the
   facts comment is computed by a script. Disagreeing is done in the thread; humans
   decide.

## Operating it

- **Do not make either tool a required check.** Copilot comments and the facts
  comment must never block the merge queue. The facts workflow intentionally has no
  `merge_group` trigger.
- **Changing what Copilot checks.** Edit `.github/copilot-instructions.md`, the
  only copy of the checklist. Whether Copilot reads it from the pull request's head
  or from its base is not confirmed; the first review on a PR that edits it shows
  which.
- **Disputed comments.** Add each one to the calibration label set as an
  `acceptable` location or a clean-PR case, so it cannot regress silently.
- **Facts workflow cost.** No model is called. It runs `git` and the GitHub API
  only.

## Turning it off

| Goal | Action |
|---|---|
| Stop posting, keep dry-run summaries | Set `PR_MERGE_FACTS_POST` to `false`. |
| Stop the facts workflow | Set `PR_MERGE_FACTS_ENABLED` to `false`. |
| Remove existing facts comments | Delete the comments that contain the hidden marker `hip-ep-merge-facts` (and `hip-ep-merge-facts-selftest` for self-test comments). |
| Review an updated diff | Re-request a review from Copilot in the pull request's **Reviewers** list. |
| Stop Copilot reviews | Remove the Copilot code review rule from the `main-branch protection` ruleset, or disable Copilot code review in the Copilot settings. |

Turning off the facts workflow needs no code change and takes effect on the next
event.

## Hardening options

- Restrict who can edit `.github/copilot-instructions.md` with `CODEOWNERS`, as
  above.
- Enable Settings > Actions > General > *Require approval for all outside
  collaborators* so fork workflows cannot run unattended. The facts workflow never
  executes fork content, but the setting protects the other workflows too.
