<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Enabling the automated PR review

Runbook for maintainers. The merge-state facts workflow ships inert: merging the
code does not turn it on. Design is in [pr_ai_review.md](pr_ai_review.md); how to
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
[ROCm/hip-ep#1934](https://github.com/ROCm/hip-ep/pull/1934), so the reviewer is
available here. This runbook did not verify the settings path for enabling it; check
the current GitHub Copilot settings for the repository.

## Steps

1. **Merge the code.** Land the series in order. The facts workflow stays inert
   until `PR_MERGE_FACTS_ENABLED` is `true`.
2. **Enable Copilot code review** for the repository, and decide whether it runs
   automatically on new pull requests. Confirm in the current GitHub Copilot
   settings. Copilot comments are advisory and are not a required check. Keep
   "Allow Copilot to approve pull requests" off: Copilot may comment, but approval
   comes only from a human reviewer.
3. **Turn on dry run for the facts.** Set variable `PR_MERGE_FACTS_ENABLED=true` and
   leave `PR_MERGE_FACTS_POST` unset. The facts appear only in the job summary of
   the *PR merge-state facts* workflow run.
4. **Try it on one PR.** Actions > *PR merge-state facts* > Run workflow, and enter a
   PR number. Check that the facts match `git` and the Checks tab.
5. **Check Copilot on the same PR.** Confirm that Copilot's comments cite real lines
   and that the checklist's instructions are followed. Note any section Copilot
   never addresses.
6. **Calibrate Copilot.** Follow [pr_ai_review_calibration.md](pr_ai_review_calibration.md)
   and record the agreed thresholds there.
7. **Turn on posting.** Set `PR_MERGE_FACTS_POST=true`. Each non-draft PR then gets
   one facts comment, updated on each new commit.
8. **Announce it.** Tell contributors that Copilot comments are advisory and that the
   facts comment is computed by a script. Disagreeing is done in the thread; humans
   decide.

## Operating it

- **Do not make either tool a required check.** Copilot comments and the facts
  comment must never block the merge queue. The facts workflow intentionally has no
  `merge_group` trigger.
- **Changing what Copilot checks.** Edit `.github/copilot-instructions.md`, the
  only copy of the checklist. Copilot reads it from the pull request's head
  branch, so a PR that edits it is reviewed under the edit.
- **Disputed comments.** Add each one to the calibration label set as an
  `acceptable` location or a clean-PR case, so it cannot regress silently.
- **Facts workflow cost.** No model is called. It runs `git` and the GitHub API
  only.

## Turning it off

| Goal | Action |
|---|---|
| Stop posting, keep dry-run summaries | Unset or set `PR_MERGE_FACTS_POST` to anything but `true`. |
| Stop the facts workflow | Unset or set `PR_MERGE_FACTS_ENABLED` to anything but `true`. |
| Remove existing facts comments | Delete the comments that start with `Facts for head`. They contain the hidden marker `hip-ep-merge-facts`. |
| Stop Copilot reviews | Disable Copilot code review for the repository in the Copilot settings, or stop requesting it on PRs. |

Turning off the facts workflow needs no code change and takes effect on the next
event.

## Hardening options

- Restrict who can edit `.github/copilot-instructions.md` with `CODEOWNERS`, as
  above.
- Enable Settings > Actions > General > *Require approval for all outside
  collaborators* so fork workflows cannot run unattended. The facts workflow never
  executes fork content, but the setting protects the other workflows too.
