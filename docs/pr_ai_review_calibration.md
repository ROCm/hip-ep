<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Calibrating the automated code review

Before relying on GitHub Copilot code review for first-round findings, measure
its comments on pull requests whose correct review is already known. Repeat the
measurement when the instructions in
[`.github/copilot-instructions.md`](../.github/copilot-instructions.md) change.

The measurement reads comments GitHub already posted. It runs no model and sends
nothing to any service. See [pr_ai_review.md](pr_ai_review.md) for the overall
design.

## What is measured

| Metric | Meaning |
|---|---|
| Recall | Fraction of human-confirmed findings that Copilot commented on (same file, line inside the labeled range). |
| Precision | Fraction of Copilot's comments that match an expected or acceptable location. |
| Clean PRs flagged | PRs a human found nothing blocking in, on which Copilot commented at a location that is not acceptable. |

Copilot does not grade severity, so every comment is recorded as `warning`.
**Blocking false positives are therefore not meaningful for Copilot.** Use recall
and precision. The `--max-blocking-fp` gate in `score.py` stays at its default
and should not be used for Copilot.

Findings are matched by location, not wording, so the score does not depend on how
a comment is phrased.

## Build a label set

Labels live in `tools/pr-review/calibration/labels/<pr-number>.json`. See
`example.schema.json` there for the format.

1. Pick PRs that Copilot reviewed. Check the PR's review list for the Copilot
   reviewer first. A PR with no Copilot comments scores as zero findings, which is
   indistinguishable from a clean review, so it must not be used as a clean case
   unless Copilot actually reviewed it.
2. Include three kinds of PR: ones with confirmed defects, clean ones
   (`"expect_clean": true`), and a few large or multi-layer ones.
3. For each confirmed defect, record the file, the line range a reader would cite,
   and the section if it matters.
4. Add `acceptable` locations for true but optional points, so they are not counted
   as false positives.
5. Only label what a human verified against the code. A label taken from an
   unverified comment teaches the measurement the wrong answer.

Do not put an author's name or internal hostnames in label files.

## Run it

```bash
python tools/pr-review/collect_copilot.py --repo ROCm/hip-ep --prs 1234 1235 1236 --out-dir /tmp/copilot
python tools/pr-review/score.py --reviews-dir /tmp/copilot
```

`collect_copilot.py` needs the `gh` CLI with read access. It keeps only comments
from the Copilot reviewer and locates each at its current head-file line. It skips
outdated comments and comments on deleted lines (`side: LEFT`, whose line numbers
refer to the base file), and reports them as `skipped_unlocated` rather than
guessing a location. It files each comment under the section named by its leading
`[Section]` prefix, normalized to the label keys (`[Functional risk]` becomes
`functional_risk`). A comment without a recognized prefix goes under `other`, so a
label with a `section` constraint only matches comments that carry the right prefix.

`score.py` exits non-zero when a threshold is given and missed:

```bash
python tools/pr-review/score.py --reviews-dir /tmp/copilot --min-recall 0.6 --min-precision 0.5
```

## Gates for relying on the review

These are starting points. Agree on them with the maintainers and record the agreed
values here before relying on them.

1. Label at least ten PRs, including at least three clean ones that Copilot reviewed.
2. Require the agreed recall and precision floors.
3. After relying on the review, spot-check its comments periodically and add each
   disputed comment to the label set as `acceptable` or as a clean-PR case.

## Limits

- A small label set measures a few cases well and the rest not at all. A high score
  means no regression on known cases, not proof of review quality.
- Copilot's comments depend on the diff it saw and on the instructions at the time
  it reviewed. Re-measure after changes to either.
- Labels encode today's understanding. Revisit them when the code or the rules
  change.
