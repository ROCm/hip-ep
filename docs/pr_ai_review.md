<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Automated first-round PR review

An advisory, AI-generated review comment that follows the
[PR review checklist](pr_review_checklist.md). It gives the author and human
reviewers a first pass. It never approves, requests changes, blocks, or merges.
The policy is in [CONTRIBUTING.md](../CONTRIBUTING.md#automated-first-round-review).

## What runs

[`.github/workflows/pr-ai-review.yml`](../.github/workflows/pr-ai-review.yml)
runs these steps for one PR:

1. Check out the **default branch**. All scripts and the prompt come from here.
2. Read the PR through the API and write its title/description to a file.
   Collect check runs for the PR head and for the default branch.
3. Fetch the PR head into a ref and read it with `git diff`. The PR head is never
   checked out, built, or executed.
4. [`preflight.py`](../tools/pr-review/preflight.py) computes the facts that have
   exact answers: commits behind/ahead, a `git merge-tree` simulation with
   conflicted files, layers touched, files that can change the wrapper ABI or
   compiled artifact, and CI state on the head and on the base.
5. [`run_review.py`](../tools/pr-review/run_review.py) sends the checklist, the
   prompt ([`prompt.md`](../tools/pr-review/prompt.md)), the facts, and the
   diff to an OpenAI-compatible chat endpoint, validates the reply, and renders
   one comment.
6. The comment is posted, or updated in place, when posting is enabled.
   Otherwise it is written to the job summary.

## Triggers

| Trigger | Condition |
|---|---|
| PR `opened`, `reopened`, `ready_for_review` | Not a draft, and the PR author is `OWNER`, `MEMBER` or `COLLABORATOR`. |
| `/review` comment on a PR | The commenter is `OWNER`, `MEMBER` or `COLLABORATOR`. Use it to refresh after new commits or to review a PR from an external contributor. |
| `workflow_dispatch` | A user with write access supplies the PR number. |

There is deliberately no run on every push. Use `/review` when you want a fresh
pass.

## Design rules

- **Facts come from a script, not the model.** The model is told the merge-state
  facts and must not contradict them. When CI JSON is missing the output says
  "not checked".
- **Findings must be verifiable.** A finding is kept only if its `file:line` is on
  the new side of the diff. Anything else is shown as a question for the author.
- **Every checklist section is reported**, including "nothing found". A section
  the model omits is marked "not checked".
- **No verdict.** The prompt forbids approval or merge verdicts, and the rendered
  comment is labeled advisory.
- **The model sees only the diff.** It is told not to claim facts about code
  outside the diff and to phrase such points as questions.

## Security model

The workflow runs from the default branch with repository secrets, so it must not
run pull request code.

- The PR head is read as data through `git diff --no-ext-diff --no-textconv`.
  Nothing from the PR is checked out, installed, built, or sourced.
- PR title, description and diff reach the model as delimited `<untrusted_*>`
  blocks with forged delimiters neutralized. The model has no tools, so prompt
  injection can at worst change the comment text. The prompt tells the model to
  ignore instructions in that data.
- Model output is escaped before posting: `@`-mentions are defanged and raw HTML
  is escaped outside code spans.
- PR text reaches shell steps only through files, never through `${{ }}`
  interpolation.
- Automatic runs and `/review` are limited by `author_association`. Fork PRs get
  no special treatment because the workflow never executes their content.
- The job token has `contents: read`, `pull-requests: write`, `issues: write`,
  and `checks: read`. The comment is updated only when it carries the marker and
  was authored by a bot.
- The API key is used by one step and is never printed.
- `tools/pr-review/tests/test_workflow_security.py` fails if a change checks out
  the PR head, splices untrusted context into a shell step, or builds PR content.

Source code in the diff is sent to the configured model endpoint. Configure an
endpoint that is approved for this repository's code.

## Configuration

Repository **variables** and **secrets** (Settings > Secrets and variables > Actions):

| Name | Kind | Purpose |
|---|---|---|
| `PR_AI_REVIEW_ENABLED` | variable | `true` turns the workflow on. Anything else leaves it inert. |
| `PR_AI_REVIEW_POST` | variable | `true` posts the comment. Otherwise the review goes to the job summary only (dry run). |
| `PR_REVIEW_API_URL` | variable | Base URL of an OpenAI-compatible API, for example `https://host/v1`. |
| `PR_REVIEW_MODEL` | variable | Model name sent in the request. |
| `PR_REVIEW_API_KEY` | secret | API key. |

## Running locally

```bash
python -m pytest tools/pr-review/tests -v

git fetch origin main
python tools/pr-review/preflight.py --base-ref origin/main --head-ref HEAD --md-out /tmp/facts.md
git diff origin/main...HEAD > /tmp/pr.diff
echo '{"title": "t", "author": "me", "body": ""}' > /tmp/meta.json

# Offline, with a canned model reply:
python tools/pr-review/run_review.py --diff-file /tmp/pr.diff --facts-md /tmp/facts.md \
    --pr-meta-json /tmp/meta.json --model-response-file reply.json --out-md /tmp/review.md

# Live, with the same variables as CI:
PR_REVIEW_API_URL=... PR_REVIEW_API_KEY=... PR_REVIEW_MODEL=... \
python tools/pr-review/run_review.py --diff-file /tmp/pr.diff --facts-md /tmp/facts.md \
    --pr-meta-json /tmp/meta.json --out-md /tmp/review.md
```

## Enabling it

See [pr_ai_review_enablement.md](pr_ai_review_enablement.md) for the maintainer
runbook: prerequisites, the order of steps, and how to turn it off.

## Measuring the review

See [pr_ai_review_calibration.md](pr_ai_review_calibration.md) for replaying the
reviewer over labeled PRs and scoring recall, precision, and blocking false
positives before enabling posting.

## Changing the review

Edit [pr_review_checklist.md](pr_review_checklist.md) to change what is checked.
It is loaded at run time from the default branch. Edit
[`prompt.md`](../tools/pr-review/prompt.md) to change the output contract. If you
add or rename a section, update `SECTIONS` in `run_review.py` and its tests.
