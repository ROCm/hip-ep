<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# pr-review

Tooling for the automated first-round pull request review. The rubric lives in
[docs/pr_review_checklist.md](../../docs/pr_review_checklist.md).

| File | Purpose |
|---|---|
| `preflight.py` | Computes the facts that have exact answers (behind-main count, merge simulation, layers touched, CI state) so the reviewer is told them instead of guessing. |
| `run_review.py` | Builds the prompt, calls an OpenAI-compatible endpoint, keeps only findings whose `file:line` is in the diff, and renders the comment. |
| `prompt.md` | System prompt: inputs, rules, and the JSON output contract. The checklist is appended at run time. |
| `replay.py` | Runs the review pipeline over existing PRs through the `gh` CLI and writes `pr-<n>.json`. |
| `score.py` | Scores replayed reviews against human labels in `calibration/labels/` (recall, precision, blocking false positives). |
| `tests/` | GPU-free, network-free pytest tests, including guardrails for the workflow's security properties. |

The workflow that runs them is `.github/workflows/pr-ai-review.yml`. See
[docs/pr_ai_review.md](../../docs/pr_ai_review.md) for triggers, the security
model, and configuration, and
[docs/pr_ai_review_calibration.md](../../docs/pr_ai_review_calibration.md) for how
to measure the reviewer before enabling posting.

All scripts use only the Python standard library and only read. They never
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
