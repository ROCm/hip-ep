#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Score automated reviews against human-labeled expectations.

Inputs are the ``pr-<n>.json`` files written by ``collect_copilot.py`` and label files
(``calibration/labels/*.json``) that record what a correct review of that PR
contains. A label file looks like:

    {
      "pr": 1234,
      "expect_clean": false,
      "expected": [
        {"id": "short-name", "file": "lib/Runtime/foo.cpp",
         "line_start": 40, "line_end": 52, "min_severity": "warning",
         "section": "functional_risk"}
      ],
      "acceptable": [
        {"file": "lib/Runtime/foo.cpp", "line_start": 10, "line_end": 12}
      ]
    }

``expected`` findings must be found. ``acceptable`` locations are real but
optional points that must not count as false positives. ``expect_clean`` marks a
PR a human found nothing blocking in, so any ``blocking`` finding there counts
against the reviewer. ``section`` and ``min_severity`` are optional.

A finding matches an expected item when it cites the same file inside the line
range, is at least ``min_severity``, and (if given) is in the same section.
Matching by location rather than wording keeps the score independent of how the
model phrases a point.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SEVERITY_RANK = {"note": 0, "warning": 1, "blocking": 2}


@dataclass
class PrScore:
    pr: int
    expected_total: int = 0
    found: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    findings_total: int = 0
    false_positives: int = 0
    blocking_false_positives: int = 0
    expect_clean: bool = False
    review_missing: bool = False


def _in_range(item: dict[str, Any], finding: dict[str, Any]) -> bool:
    return item["file"] == finding["file"] and int(item["line_start"]) <= int(
        finding["line"]
    ) <= int(item.get("line_end", item["line_start"]))


def _matches_expected(
    item: dict[str, Any], section: str, finding: dict[str, Any]
) -> bool:
    if not _in_range(item, finding):
        return False
    if item.get("section") and item["section"] != section:
        return False
    return SEVERITY_RANK.get(finding["severity"], 0) >= SEVERITY_RANK.get(
        item.get("min_severity", "note"), 0
    )


def score_pr(label: dict[str, Any], review: dict[str, Any] | None) -> PrScore:
    score = PrScore(
        pr=int(label["pr"]),
        expected_total=len(label.get("expected", [])),
        expect_clean=bool(label.get("expect_clean", False)),
    )
    if review is None:
        score.review_missing = True
        score.missed = [item["id"] for item in label.get("expected", [])]
        return score

    findings = [
        (section, finding)
        for section, data in review["sections"].items()
        for finding in data.get("findings", [])
    ]
    score.findings_total = len(findings)
    expected = label.get("expected", [])
    acceptable = label.get("acceptable", [])

    found_ids: set[str] = set()
    for item in expected:
        if any(
            _matches_expected(item, section, finding) for section, finding in findings
        ):
            found_ids.add(item["id"])
    score.found = sorted(found_ids)
    score.missed = sorted(
        item["id"] for item in expected if item["id"] not in found_ids
    )

    for section, finding in findings:
        explained = any(
            _matches_expected({**item, "min_severity": "note"}, section, finding)
            for item in expected
        )
        explained = explained or any(_in_range(item, finding) for item in acceptable)
        if explained:
            continue
        score.false_positives += 1
        if finding["severity"] == "blocking":
            score.blocking_false_positives += 1
    return score


def load_labels(label_dir: Path) -> list[dict[str, Any]]:
    labels = []
    for path in sorted(label_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "pr" not in data:
            continue  # schema example or README-style file
        labels.append(data)
    return labels


def load_review(review_dir: Path, pr: int) -> dict[str, Any] | None:
    path = review_dir / f"pr-{pr}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(scores: list[PrScore]) -> dict[str, Any]:
    expected = sum(s.expected_total for s in scores)
    found = sum(len(s.found) for s in scores)
    findings = sum(s.findings_total for s in scores)
    false_positives = sum(s.false_positives for s in scores)
    clean_prs = [s for s in scores if s.expect_clean]
    return {
        "prs": len(scores),
        "expected": expected,
        "found": found,
        "recall": (found / expected) if expected else None,
        "findings": findings,
        "false_positives": false_positives,
        "precision": ((findings - false_positives) / findings) if findings else None,
        "blocking_false_positives": sum(s.blocking_false_positives for s in scores),
        "clean_prs": len(clean_prs),
        "clean_prs_with_blocking_false_positive": sum(
            1 for s in clean_prs if s.blocking_false_positives
        ),
        "reviews_missing": sum(1 for s in scores if s.review_missing),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def render_markdown(scores: list[PrScore], totals: dict[str, Any]) -> str:
    lines = [
        "| PR | Expected found | Missed | Findings | False positives | Blocking FP |",
        "|---|---|---|---|---|---|",
    ]
    for s in scores:
        found = (
            "review missing"
            if s.review_missing
            else f"{len(s.found)}/{s.expected_total}"
        )
        missed = ", ".join(s.missed) or "-"
        lines.append(
            f"| #{s.pr} | {found} | {missed} | {s.findings_total} | {s.false_positives} | {s.blocking_false_positives} |"
        )
    lines += [
        "",
        f"- Recall of expected findings: {_pct(totals['recall'])} ({totals['found']}/{totals['expected']})",
        f"- Precision of findings: {_pct(totals['precision'])} ({totals['findings'] - totals['false_positives']}/{totals['findings']})",
        f"- Blocking false positives: {totals['blocking_false_positives']}",
        f"- Clean PRs with a blocking false positive: {totals['clean_prs_with_blocking_false_positive']}/{totals['clean_prs']}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--reviews-dir",
        required=True,
        help="directory of pr-<n>.json from collect_copilot.py",
    )
    parser.add_argument("--labels-dir", default=str(here / "calibration" / "labels"))
    parser.add_argument(
        "--min-recall", type=float, help="exit 1 if recall is below this fraction"
    )
    parser.add_argument(
        "--min-precision", type=float, help="exit 1 if precision is below this fraction"
    )
    parser.add_argument(
        "--max-blocking-fp",
        type=int,
        help="exit 1 if blocking false positives exceed this",
    )
    args = parser.parse_args(argv)

    labels = load_labels(Path(args.labels_dir))
    if not labels:
        print(f"no labeled PRs found in {args.labels_dir}", file=sys.stderr)
        return 2
    reviews_dir = Path(args.reviews_dir)
    scores = [
        score_pr(label, load_review(reviews_dir, int(label["pr"]))) for label in labels
    ]
    totals = aggregate(scores)
    sys.stdout.write(render_markdown(scores, totals))

    failed = False
    if args.min_recall is not None and (
        totals["recall"] is None or totals["recall"] < args.min_recall
    ):
        print(f"FAIL: recall below {args.min_recall}", file=sys.stderr)
        failed = True
    if args.min_precision is not None and (
        totals["precision"] is None or totals["precision"] < args.min_precision
    ):
        print(f"FAIL: precision below {args.min_precision}", file=sys.stderr)
        failed = True
    if (
        args.max_blocking_fp is not None
        and totals["blocking_false_positives"] > args.max_blocking_fp
    ):
        print(
            f"FAIL: blocking false positives above {args.max_blocking_fp}",
            file=sys.stderr,
        )
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
