<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Enabling the automated PR review

Runbook for maintainers. The workflow ships inert: merging the code does not
turn anything on. Behavior and design are in [pr_ai_review.md](pr_ai_review.md);
how to measure quality is in [pr_ai_review_calibration.md](pr_ai_review_calibration.md).

## Before you start

Confirm each of these. Skipping one is the usual way this goes wrong.

- [ ] The policy in [CONTRIBUTING.md](../CONTRIBUTING.md#ai-assisted-contributions)
      permits a repository-run, labeled, advisory review.
- [ ] The model endpoint you will configure is approved to receive this
      repository's source code. The diff of every reviewed PR is sent to it.
- [ ] You have an API key dedicated to this workflow, with a spend limit, that you
      can revoke without affecting anything else.
- [ ] The people in `CODEOWNERS` for `/.github/workflows/pr-ai-review.yml` and
      `/tools/pr-review/` are the ones who should approve changes to a workflow
      that runs with repository secrets.

## Steps

1. **Merge the code.** Land the series in order. Nothing runs yet because
   `PR_AI_REVIEW_ENABLED` is unset.
2. **Add the secret and variables** (Settings > Secrets and variables > Actions):
   - secret `PR_REVIEW_API_KEY`
   - variable `PR_REVIEW_API_URL` (OpenAI-compatible base URL, for example `https://host/v1`)
   - variable `PR_REVIEW_MODEL`
3. **Turn on dry run.** Set variable `PR_AI_REVIEW_ENABLED=true` and leave
   `PR_AI_REVIEW_POST` unset. Reviews now appear only in the job summary of the
   *PR AI review* workflow run.
4. **Try it on one PR.** Actions > *PR AI review* > Run workflow, enter a PR
   number. Open the run summary and read the review against the PR. Check that:
   - every section is present;
   - cited lines are the lines the finding is about;
   - the merge-state facts match `git` and the Checks tab;
   - nothing in the output approves, requests changes, or gives a verdict.
5. **Calibrate.** Follow [pr_ai_review_calibration.md](pr_ai_review_calibration.md)
   and record the agreed thresholds there.
6. **Turn on posting.** Set `PR_AI_REVIEW_POST=true`. New non-draft PRs from
   `OWNER`, `MEMBER` and `COLLABORATOR` authors now get one comment, and `/review`
   refreshes it.
7. **Announce it.** Tell contributors where the comment comes from, that it is
   advisory, and how to disagree with it (reply in the thread; humans decide).

## Operating it

- **Do not add the workflow as a required check.** It is advisory and must never
  block the merge queue. A required check would also need a `merge_group`
  trigger, which this workflow intentionally does not have.
- **Refreshing.** A review reflects the head commit named in its footer. After
  new commits, comment `/review`. There is no run on every push by design.
- **Cost.** One request per review, bounded by the diff size limit in
  `run_review.py`. Watch the key's spend, not just the workflow minutes.
- **Disputed findings.** Add each one to the calibration label set as either an
  `acceptable` location or a clean-PR case so it cannot regress silently.
- **Changing the model or prompt.** Re-run the calibration first. A new model can
  change the false-positive rate without any code change.

## Turning it off

| Goal | Action |
|---|---|
| Stop posting, keep dry-run summaries | Unset or set `PR_AI_REVIEW_POST` to anything but `true`. |
| Stop all runs | Unset or set `PR_AI_REVIEW_ENABLED` to anything but `true`. |
| Remove existing comments | Delete the comments that start with `Automated first-round review (AI-generated)`. They contain the hidden marker `hip-ep-ai-review`. |
| Suspected key exposure | Revoke the key at the provider, then replace `PR_REVIEW_API_KEY`. |

Turning it off needs no code change and takes effect on the next event.

## Hardening options

These are not required, but each reduces risk further:

- Put `PR_REVIEW_API_KEY` in a GitHub Environment with required reviewers or a
  deployment-branch rule, and reference the environment from the job. Reviews then
  wait for an approval, which is stricter but removes the automatic first pass.
- Restrict the key at the provider to the single model and a low spend ceiling.
- Route the endpoint through a gateway that logs requests, so exposure of source
  code to the model provider is auditable.
- Enable Settings > Actions > General > *Require approval for all outside
  collaborators* so fork workflows cannot run unattended. This workflow already
  never executes fork content, but the setting protects the other workflows too.
