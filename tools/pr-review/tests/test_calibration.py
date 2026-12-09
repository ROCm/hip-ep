#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Tests for tools/pr-review/replay.py and score.py (no network, no model)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import replay  # noqa: E402
import run_review  # noqa: E402
import score  # noqa: E402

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
        for key, _ in run_review.SECTIONS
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


def _fake_gh(args: list[str]) -> str:
    if "Accept: application/vnd.github.v3.diff" in args:
        return DIFF
    return json.dumps({"title": "T", "user": {"login": "someone"}, "body": None})


def test_fetch_pr_inputs_shapes_metadata():
    meta, diff = replay.fetch_pr_inputs("o/r", 7, runner=_fake_gh)
    assert meta == {"title": "T", "author": "someone", "body": ""}
    assert diff == DIFF


def test_replay_one_validates_locations_and_notes_missing_facts():
    reply = {
        "sections": {
            key: {"summary": "s", "findings": [], "questions": []}
            for key, _ in run_review.SECTIONS
        }
    }
    reply["sections"]["functional_risk"]["findings"] = [
        {
            "severity": "warning",
            "file": "lib/Runtime/foo.cpp",
            "line": 11,
            "text": "ok",
        },
        {
            "severity": "warning",
            "file": "lib/Runtime/foo.cpp",
            "line": 500,
            "text": "not in diff",
        },
    ]
    seen: list[str] = []

    def complete(messages: list[dict[str, str]]) -> str:
        seen.append(messages[1]["content"])
        return json.dumps(reply)

    data = replay.replay_one("o/r", 7, complete, "m", runner=_fake_gh)
    assert data["pr"] == 7
    assert [f["line"] for f in data["sections"]["functional_risk"]["findings"]] == [11]
    assert data["demoted"] == 1
    assert "Not computed" in seen[0]


def test_replay_main_offline_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reply = {
        "sections": {
            key: {"summary": "s", "findings": [], "questions": []}
            for key, _ in run_review.SECTIONS
        }
    }
    (tmp_path / "pr-7.reply.json").write_text(json.dumps(reply), encoding="utf-8")
    meta = {"title": "T", "author": "a", "body": ""}
    monkeypatch.setattr(
        replay, "fetch_pr_inputs", lambda repo, number, runner=None: (meta, DIFF)
    )
    out = tmp_path / "out"
    code = replay.main(
        ["--prs", "7", "--out-dir", str(out), "--reply-dir", str(tmp_path)]
    )
    assert code == 0
    assert json.loads((out / "pr-7.json").read_text(encoding="utf-8"))["pr"] == 7


def test_replay_main_requires_api_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for name in ("PR_REVIEW_API_URL", "PR_REVIEW_API_KEY", "PR_REVIEW_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert replay.main(["--prs", "7", "--out-dir", str(tmp_path)]) == 2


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
