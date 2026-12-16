#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Tests for tools/pr-review/collect_copilot.py and score.py (no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import collect_copilot  # noqa: E402
import score  # noqa: E402

# The sections score.py reviews are keyed by name, as collect_copilot.py files them.
SECTION_KEYS = [
    "functional_risk",
    "architecture_impact",
    "security",
    "merge_to_latest_main",
    "problem_and_root_cause",
]

DIFF = """\
diff --git a/lib/Runtime/foo.cpp b/lib/Runtime/foo.cpp
--- a/lib/Runtime/foo.cpp
+++ b/lib/Runtime/foo.cpp
@@ -10,2 +10,4 @@ void f() {
 context
+added one
+added two
 tail
"""


def _review(findings_by_section: dict[str, list[dict]]) -> dict:
    sections = {
        key: {"missing": False, "summary": "", "findings": [], "questions": []}
        for key in SECTION_KEYS
    }
    for key, findings in findings_by_section.items():
        sections[key]["findings"] = findings
    return {"sections": sections}


def _finding(
    line: int, severity: str = "warning", file: str = "lib/Runtime/foo.cpp"
) -> dict:
    return {"severity": severity, "file": file, "line": line, "text": "t"}


LABEL = {
    "pr": 7,
    "expected": [
        {
            "id": "race",
            "file": "lib/Runtime/foo.cpp",
            "line_start": 11,
            "line_end": 12,
            "min_severity": "warning",
        },
        {"id": "other", "file": "lib/Runtime/bar.cpp", "line_start": 1, "line_end": 5},
    ],
    "acceptable": [{"file": "lib/Runtime/foo.cpp", "line_start": 10, "line_end": 10}],
}


def test_score_finds_expected_by_location_and_severity():
    review = _review({"functional_risk": [_finding(11, "blocking")]})
    result = score.score_pr(LABEL, review)
    assert result.found == ["race"]
    assert result.missed == ["other"]
    assert result.false_positives == 0


def test_severity_below_minimum_does_not_count_as_found_but_is_not_a_false_positive():
    review = _review({"functional_risk": [_finding(11, "note")]})
    result = score.score_pr(LABEL, review)
    assert result.found == []
    assert result.missed == ["other", "race"]
    assert result.false_positives == 0


def test_section_constraint_is_enforced():
    label = {
        "pr": 1,
        "expected": [
            {"id": "x", "file": "a.cpp", "line_start": 1, "section": "security"}
        ],
    }
    wrong = _review({"functional_risk": [_finding(1, file="a.cpp")]})
    right = _review({"security": [_finding(1, file="a.cpp")]})
    assert score.score_pr(label, wrong).found == []
    assert score.score_pr(label, right).found == ["x"]


def test_unexplained_findings_are_false_positives_and_blocking_ones_are_counted():
    review = _review(
        {
            "functional_risk": [
                _finding(10, "blocking"),
                _finding(13, "blocking"),
                _finding(13, "note"),
            ],
        }
    )
    result = score.score_pr(LABEL, review)
    # Line 10 is acceptable; the two findings at line 13 match nothing.
    assert result.findings_total == 3
    assert result.false_positives == 2
    assert result.blocking_false_positives == 1


def test_missing_review_counts_everything_as_missed():
    result = score.score_pr(LABEL, None)
    assert result.review_missing
    assert result.missed == ["race", "other"]


def test_aggregate_and_render_handle_empty_denominators():
    clean = score.score_pr({"pr": 2, "expect_clean": True}, _review({}))
    totals = score.aggregate([clean])
    assert totals["recall"] is None and totals["precision"] is None
    text = score.render_markdown([clean], totals)
    assert "n/a" in text
    assert "0/1" in text


def test_clean_pr_with_blocking_false_positive_is_flagged():
    clean = score.score_pr(
        {"pr": 2, "expect_clean": True},
        _review({"security": [_finding(1, "blocking")]}),
    )
    totals = score.aggregate([clean])
    assert totals["clean_prs_with_blocking_false_positive"] == 1


def test_load_labels_skips_schema_example(tmp_path: Path):
    (tmp_path / "example.schema.json").write_text(
        json.dumps({"pr_example": 0}), encoding="utf-8"
    )
    (tmp_path / "7.json").write_text(json.dumps(LABEL), encoding="utf-8")
    assert [label["pr"] for label in score.load_labels(tmp_path)] == [7]


def test_shipped_schema_example_is_valid_json_and_ignored():
    labels_dir = Path(__file__).resolve().parents[1] / "calibration" / "labels"
    example = json.loads(
        (labels_dir / "example.schema.json").read_text(encoding="utf-8")
    )
    assert "pr" not in example
    assert all(label["pr"] for label in score.load_labels(labels_dir))


COPILOT = {"login": "copilot-pull-request-reviewer[bot]"}
RAW_PAGE_1 = [
    {
        "user": COPILOT,
        "path": "lib/Runtime/foo.cpp",
        "line": 11,
        "body": "**Race** on the shared slot. More detail below.",
    },
    {
        "user": {"login": "someone"},
        "path": "lib/Runtime/foo.cpp",
        "line": 12,
        "body": "human comment, not Copilot",
    },
]
RAW_PAGE_2 = [
    {
        # Outdated comments have no current line; they must not be guessed.
        "user": COPILOT,
        "path": "lib/Runtime/foo.cpp",
        "line": None,
        "original_line": 3,
        "body": "outdated",
    },
]


def _pages() -> str:
    # gh api --paginate concatenates one JSON array per page.
    return json.dumps(RAW_PAGE_1) + json.dumps(RAW_PAGE_2)


def test_parse_paginated_json_joins_pages():
    assert collect_copilot.parse_paginated_json("[1,2][3]") == [1, 2, 3]


def test_fetch_keeps_only_copilot_comments_across_pages():
    comments = collect_copilot.fetch_copilot_comments(
        "o/r", 7, runner=lambda args: _pages()
    )
    assert [c["body"] for c in comments] == [
        "**Race** on the shared slot. More detail below.",
        "outdated",
    ]


def test_to_review_locates_current_lines_and_skips_outdated():
    comments = collect_copilot.fetch_copilot_comments(
        "o/r", 7, runner=lambda args: _pages()
    )
    data = collect_copilot.to_review(7, comments)
    assert data["comments_total"] == 2
    assert data["skipped_unlocated"] == 1
    findings = data["sections"]["other"]["findings"]
    assert findings == [
        {
            "severity": "warning",
            "file": "lib/Runtime/foo.cpp",
            "line": 11,
            "text": "**Race** on the shared slot. More detail below.",
        }
    ]


def test_to_review_skips_comments_on_deleted_lines():
    comments = [
        {"path": "a.cpp", "line": 5, "side": "LEFT", "body": "[Security] base line"},
        {"path": "a.cpp", "line": 5, "side": "RIGHT", "body": "[Security] head line"},
    ]
    data = collect_copilot.to_review(1, comments)
    assert data["skipped_unlocated"] == 1
    assert [f["text"] for f in data["sections"]["security"]["findings"]] == [
        "[Security] head line"
    ]


@pytest.mark.parametrize(
    ("body", "section"),
    [
        ("[Functional risk] x", "functional_risk"),
        ("[Architecture impact] x", "architecture_impact"),
        ("[Security] x", "security"),
        ("[Merge to latest main] x", "merge_to_latest_main"),
        ("[Problem and root cause] x", "problem_and_root_cause"),
        ("[Repository invariant] x", "repository_invariant"),
        ("**[Functional risk]** bold", "functional_risk"),
        ("[Other] x", "other"),
        ("[Unknown thing] x", "other"),
        ("no prefix", "other"),
        ("mid [Security] text", "other"),
    ],
)
def test_section_of_normalizes_the_bracketed_prefix(body: str, section: str):
    assert collect_copilot.section_of(body) == section


def test_collected_copilot_review_scores_against_a_label():
    comments = [
        {
            "path": "lib/Runtime/foo.cpp",
            "line": 11,
            "side": "RIGHT",
            "body": "[Functional risk] race",
        }
    ]
    result = score.score_pr(LABEL, collect_copilot.to_review(7, comments))
    assert result.found == ["race"]
    assert result.false_positives == 0


def test_collected_section_comment_scores_against_a_section_constrained_label():
    label = {
        "pr": 9,
        "expected": [
            {"id": "x", "file": "a.cpp", "line_start": 1, "section": "functional_risk"}
        ],
    }
    right = [{"path": "a.cpp", "line": 1, "body": "[Functional risk] x"}]
    result = score.score_pr(label, collect_copilot.to_review(9, right))
    assert result.found == ["x"]
    assert result.false_positives == 0

    # The same location filed under another section must not satisfy the label.
    wrong = [{"path": "a.cpp", "line": 1, "body": "[Security] x"}]
    assert score.score_pr(label, collect_copilot.to_review(9, wrong)).found == []


def test_collect_main_offline_writes_scoreable_review(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "pr-7.comments.json").write_text(_pages(), encoding="utf-8")
    out = tmp_path / "out"
    code = collect_copilot.main(
        ["--prs", "7", "--out-dir", str(out), "--raw-dir", str(raw)]
    )
    assert code == 0
    written = json.loads((out / "pr-7.json").read_text(encoding="utf-8"))
    assert written["pr"] == 7
    assert len(written["sections"]["other"]["findings"]) == 1


def test_collect_main_reports_a_failed_pr_with_exit_code(tmp_path: Path):
    # No raw file for PR 8 makes the read fail; the run reports it and exits 1.
    assert (
        collect_copilot.main(
            [
                "--prs",
                "8",
                "--out-dir",
                str(tmp_path / "out"),
                "--raw-dir",
                str(tmp_path),
            ]
        )
        == 1
    )


def test_score_main_threshold_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    labels = tmp_path / "labels"
    reviews = tmp_path / "reviews"
    labels.mkdir()
    reviews.mkdir()
    (labels / "7.json").write_text(json.dumps(LABEL), encoding="utf-8")
    (reviews / "pr-7.json").write_text(
        json.dumps(_review({"functional_risk": [_finding(11, "blocking")]})),
        encoding="utf-8",
    )
    base = ["--reviews-dir", str(reviews), "--labels-dir", str(labels)]
    assert score.main(base) == 0
    assert score.main([*base, "--min-recall", "0.5"]) == 0
    assert score.main([*base, "--min-recall", "0.9"]) == 1
    assert score.main([*base, "--max-blocking-fp", "0"]) == 0
    capsys.readouterr()
    assert (
        score.main(
            ["--reviews-dir", str(reviews), "--labels-dir", str(tmp_path / "empty")]
        )
        == 2
    )
