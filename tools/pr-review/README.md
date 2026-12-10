<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# pr-review

Tooling around the automated first-round pull request review. The rubric lives in
[docs/pr_review_checklist.md](../../docs/pr_review_checklist.md).

| File | Purpose |
|---|---|
| `preflight.py` | Computes the facts that have exact answers (behind-main count, merge simulation, layers touched, CI state) so the reviewer is told them instead of guessing. |
| `tests/` | GPU-free pytest tests. |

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
