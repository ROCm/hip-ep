<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Calibrating the automated PR review

Before the [automated first-round review](pr_ai_review.md) posts on real PRs,
measure it on PRs whose correct review is already known. Repeat the measurement
whenever the model, `tools/pr-review/prompt.md`, or
[`docs/pr_review_checklist.md`](pr_review_checklist.md) changes.

## What is measured

| Metric | Meaning |
|---|---|
| Recall | Fraction of human-confirmed findings the reviewer reproduced (same file, line inside the labeled range, at least the labeled severity). |
| Precision | Fraction of the reviewer's findings that match an expected or acceptable location. |
| Blocking false positives | `blocking` findings that match nothing in the labels. These cost the most reviewer trust. |
| Clean PRs with a blocking false positive | Of PRs a human found nothing blocking in, how many the reviewer flagged as blocking. |

Findings are matched by location, not wording, so the score does not depend on
how the model phrases a point. The reviewer already guarantees every finding
cites a line that exists in the diff, so precision measures relevance, not
validity.

## Build a label set

Labels live in `tools/pr-review/calibration/labels/<pr-number>.json`. See
`example.schema.json` there for the format.

1. Pick PRs that were reviewed by a human who verified the claims against the
   code. Include three kinds:
   - PRs with a real, confirmed defect (the findings the reviewer must catch);
   - PRs that were clean (`"expect_clean": true`), to measure false positives;
   - a few PRs that are large or touch several layers, to exercise truncation and
     the architecture section.
2. For each confirmed defect, record the file, the line range that a reader would
   cite, and the minimum severity. Record the section only when it matters.
3. Add `acceptable` locations for points that are true but optional, so they are
   not counted as false positives.
4. Only label what was verified. A label taken from an unverified comment
   teaches the calibration the wrong answer.

Do not put an author's name, internal hostnames, or unreleased model names in
label files; they are reviewed like any other file.

## Run it

```bash
export PR_REVIEW_API_URL=... PR_REVIEW_API_KEY=... PR_REVIEW_MODEL=...
python tools/pr-review/replay.py --repo ROCm/hip-ep --prs 1234 1235 1236 --out-dir /tmp/replay
python tools/pr-review/score.py --reviews-dir /tmp/replay
```

`replay.py` needs the `gh` CLI with read access and sends the PR diffs to the
configured model endpoint. It does not compute merge-state facts, because those
describe the present rather than the PR as it was reviewed; the reviewer is told
so and reports that section as not checked.

`score.py` exits non-zero when a threshold is given and missed:

```bash
python tools/pr-review/score.py --reviews-dir /tmp/replay \
    --min-recall 0.6 --min-precision 0.5 --max-blocking-fp 1
```

Run the replay at least three times and compare. The model is called at
temperature 0 but is not guaranteed to be deterministic, so a metric that changes
between identical runs is noise, not signal.

## Suggested gates for enabling posting

These are starting points; agree on them with the maintainers before relying on
them, and record the agreed values here.

1. Run in dry-run mode (`PR_AI_REVIEW_ENABLED=true`, `PR_AI_REVIEW_POST` unset) so
   the review appears only in job summaries. Read a sample.
2. Replay a label set of at least ten PRs, including at least three clean ones.
3. Enable posting only when recall and precision meet the agreed floors and no
   clean PR gets a blocking false positive.
4. After enabling, spot-check posted comments periodically and add every
   disputed finding to the label set as either `acceptable` or a clean-PR case.

## Limits of this measurement

- A small label set measures a few failure modes well and the rest not at all.
  Treat a high score as "no regression on known cases", not as proof of review
  quality.
- Labels encode today's understanding. When the code or the rules change, revisit
  the labels.
- The reviewer sees only the diff. Defects that need code outside the diff can
  surface only as questions, and are not scored as findings.
