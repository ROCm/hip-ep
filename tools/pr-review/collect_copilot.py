#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Collect GitHub Copilot code review comments for calibration.

Use this before enabling the reviewer more widely: take pull requests whose
correct review is already known (see docs/pr_ai_review_calibration.md), collect
the inline comments GitHub Copilot posted on them, and score those comments with
``score.py``.

The script only reads comments that GitHub already posted, through the ``gh``
CLI. It does not run a model and sends nothing anywhere.

Copilot does not grade severity, so every collected finding is recorded as
``warning``. Blocking false positives are therefore not meaningful for Copilot;
recall and precision are.

Output is ``pr-<n>.json`` in the format ``score.py`` reads. Each comment is filed
under the checklist section named by its leading ``[Section]`` prefix (see
``.github/copilot-instructions.md``), normalized to the keys label files use, for
example ``[Functional risk]`` becomes ``functional_risk``. A comment with no
recognized prefix goes under ``other``, which no label section matches.

Comments that cannot be matched to a head-file location are counted in
``skipped_unlocated`` and not scored: outdated comments (no current line) and
comments on deleted lines (``side: LEFT``), whose line numbers refer to the base
file and would be indistinguishable from head-file lines during scoring.

Offline mode (``--raw-dir``) reads ``pr-<n>.comments.json`` instead of calling
``gh``, which is how the tests run.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# The reviewer's login as it appears in the review-comments API.
COPILOT_LOGINS = frozenset(
    {"copilot-pull-request-reviewer", "copilot-pull-request-reviewer[bot]"}
)
MAX_TEXT_CHARS = 200
OTHER_SECTION = "other"
# Keys match the section names in label files and the bracketed prefixes that
# .github/copilot-instructions.md asks Copilot to start each comment with.
SECTION_KEYS = frozenset(
    {
        "functional_risk",
        "architecture_impact",
        "security",
        "merge_to_latest_main",
        "problem_and_root_cause",
        "repository_invariant",
    }
)
_PREFIX = re.compile(r"^\s*\*{0,2}\[([^\]]+)\]")

GhRunner = Callable[[list[str]], str]


def gh(args: list[str]) -> str:
    """Run a read-only ``gh`` command and return stdout."""
    result = subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return result.stdout


def parse_paginated_json(text: str) -> list[dict[str, Any]]:
    """Parse ``gh api --paginate`` output, which concatenates one JSON array per page."""
    decoder = json.JSONDecoder()
    items: list[dict[str, Any]] = []
    index = 0
    text = text.strip()
    while index < len(text):
        value, index = decoder.raw_decode(text, index)
        if isinstance(value, list):
            items.extend(value)
        else:
            items.append(value)
        while index < len(text) and text[index].isspace():
            index += 1
    return items


def fetch_copilot_comments(
    repo: str, number: int, runner: GhRunner = gh
) -> list[dict[str, Any]]:
    """Return the inline review comments GitHub Copilot posted on a PR."""
    raw = runner(["api", "--paginate", f"repos/{repo}/pulls/{number}/comments"])
    comments = parse_paginated_json(raw)
    return [
        c
        for c in comments
        if ((c.get("user") or {}).get("login") or "") in COPILOT_LOGINS
    ]


def _first_line(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:MAX_TEXT_CHARS]
    return ""


def section_of(body: str) -> str:
    """Map a leading ``[Section]`` prefix to a label-file section key."""
    match = _PREFIX.match(body)
    if not match:
        return OTHER_SECTION
    key = re.sub(r"[^a-z0-9]+", "_", match.group(1).lower()).strip("_")
    return key if key in SECTION_KEYS else OTHER_SECTION


def _count_findings(data: dict[str, Any]) -> int:
    return sum(len(section["findings"]) for section in data["sections"].values())


def to_review(number: int, comments: list[dict[str, Any]]) -> dict[str, Any]:
    """Shape Copilot comments like a reviewer output that score.py can read."""
    sections: dict[str, dict[str, Any]] = {}
    skipped = 0
    for comment in comments:
        line = comment.get("line")
        path = comment.get("path")
        # A LEFT-side comment sits on a deleted line, so its number is a base-file
        # line. Scoring has no way to carry the side, so do not guess.
        if not path or not line or comment.get("side") == "LEFT":
            skipped += 1
            continue
        body = comment.get("body") or ""
        section = sections.setdefault(
            section_of(body),
            {"missing": False, "summary": "", "findings": [], "questions": []},
        )
        section["findings"].append(
            {
                "severity": "warning",
                "file": path,
                "line": int(line),
                "text": _first_line(body),
            }
        )
    return {
        "pr": number,
        "source": "copilot-inline-comments",
        "comments_total": len(comments),
        "skipped_unlocated": skipped,
        "sections": dict(sorted(sections.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", default="ROCm/hip-ep")
    parser.add_argument("--prs", nargs="+", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--raw-dir",
        help="read pr-<n>.comments.json (raw API output) from here instead of calling gh",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for number in args.prs:
        try:
            if args.raw_dir:
                raw = (Path(args.raw_dir) / f"pr-{number}.comments.json").read_text(
                    encoding="utf-8"
                )
                comments = [
                    c
                    for c in parse_paginated_json(raw)
                    if ((c.get("user") or {}).get("login") or "") in COPILOT_LOGINS
                ]
            else:
                comments = fetch_copilot_comments(args.repo, number)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(
                f"PR #{number}: collection failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            failures += 1
            continue
        data = to_review(number, comments)
        target = out_dir / f"pr-{number}.json"
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(
            f"PR #{number}: {_count_findings(data)} finding(s) "
            f"from {data['comments_total']} Copilot comment(s) -> {target}"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
