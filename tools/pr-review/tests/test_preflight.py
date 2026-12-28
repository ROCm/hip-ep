#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU-free tests for tools/pr-review/preflight.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preflight  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _commit_file(repo: Path, name: str, content: str, message: str) -> str:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit_file(tmp_path, "shared.txt", "line1\nline2\nline3\n", "base")
    return tmp_path


def _merge_tree_supported(repo: Path) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-tree", "--write-tree", "HEAD", "HEAD"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def test_classify_files_groups_by_layer_and_prefers_specific_prefix():
    areas = preflight.classify_files(
        [
            "lib/Runtime/Kernels/gemm.hip",
            "lib/Runtime/hipdnn_ep_runtime.h",
            "lib/Dialect/Hip/Transforms/Pipelines.cpp",
            "lib/RocMlir/Transforms/Pipelines.cpp",
            "lib/Dialect/HipOps.cpp",
            "lib/RocMlir/Transforms/FuseRocMlirAnchor.cpp",
            "docs/design/foo.md",
            "README.md",
        ]
    )
    assert areas["custom-kernels"] == ["lib/Runtime/Kernels/gemm.hip"]
    assert areas["runtime"] == ["lib/Runtime/hipdnn_ep_runtime.h"]
    assert areas["pipeline-order"] == [
        "lib/Dialect/Hip/Transforms/Pipelines.cpp",
        "lib/RocMlir/Transforms/Pipelines.cpp",
    ]
    assert areas["hip-dialect"] == [
        "lib/Dialect/HipOps.cpp",
        "lib/RocMlir/Transforms/FuseRocMlirAnchor.cpp",
    ]
    assert areas["docs"] == ["docs/design/foo.md"]
    assert areas["other"] == ["README.md"]


def test_artifact_sensitive_only_returns_abi_and_artifact_paths():
    files = [
        "lib/Runtime/hipdnn_ep_runtime.h",
        "lib/Runtime/Kernels/softmax.hip",
        "docs/foo.md",
        "test/lit/foo.mlir",
        "tools/pr-review/preflight.py",
    ]
    assert preflight.artifact_sensitive(files) == [
        "lib/Runtime/Kernels/softmax.hip",
        "lib/Runtime/hipdnn_ep_runtime.h",
    ]


def test_artifact_sensitive_covers_the_compiler_that_produces_the_artifact():
    # The compiled-model cache is keyed on the ONNX graph, so a converter, dialect
    # or driver change can leave a cached model stale just as a lowering change can.
    files = [
        "lib/Conversion/OnnxToHip/Softmax.cpp",
        "lib/Conversion/HipToLLVM/SoftmaxLowering.cpp",
        "lib/Dialect/Hip/Transforms/PoolAllocs.cpp",
        "lib/Dialect/Hip/Transforms/Pipelines.cpp",
        "lib/Compiler/Driver.cpp",
        "include/hip/Dialect/Hip/IR/HipOps.td",
        "lib/RocMlir/Transforms/FuseRocMlirAnchor.cpp",
        "include/hip/RocMlir/Transforms/Passes.td",
    ]
    assert preflight.artifact_sensitive(files) == sorted(files)


def test_parse_merge_tree_clean():
    sim = preflight.parse_merge_tree(0, "deadbeef\n")
    assert sim.performed and sim.clean is True
    assert sim.conflicted_files == []


def test_parse_merge_tree_conflict_lists_names_until_blank_line():
    out = "deadbeef\na.txt\nb/c.txt\na.txt\n\nAuto-merging a.txt\n"
    sim = preflight.parse_merge_tree(1, out)
    assert sim.performed and sim.clean is False
    assert sim.conflicted_files == ["a.txt", "b/c.txt"]


def test_parse_merge_tree_error_is_not_reported_as_clean():
    sim = preflight.parse_merge_tree(128, "")
    assert not sim.performed
    assert sim.clean is None
    assert "128" in sim.note


def test_summarize_checks_not_provided():
    summary = preflight.summarize_checks(None)
    assert not summary.provided


def test_summarize_checks_classifies_runs_and_accepts_wrapped_payload():
    payload = {
        "check_runs": [
            {"name": "lit", "status": "completed", "conclusion": "success"},
            {"name": "build", "status": "completed", "conclusion": "failure"},
            {"name": "e2e", "status": "in_progress", "conclusion": None},
            {"name": "docs", "status": "completed", "conclusion": "skipped"},
        ]
    }
    summary = preflight.summarize_checks(payload)
    assert summary.provided
    assert summary.total == 4
    assert summary.passing == 2
    assert summary.failing == ["build"]
    assert summary.pending == ["e2e"]


@pytest.mark.parametrize(
    "conclusion",
    ["stale", "timed_out", "cancelled", "action_required", "a_future_value", None],
)
def test_summarize_checks_counts_every_non_passing_completion_as_failing(conclusion):
    # A completed run that is not a pass must land in `failing`. Otherwise it is in
    # `total` but in no other bucket, and a head or main with only such runs would
    # be rendered as having no failing checks.
    payload = [
        {"name": "ok", "status": "completed", "conclusion": "success"},
        {"name": "odd", "status": "completed", "conclusion": conclusion},
    ]
    summary = preflight.summarize_checks(payload)
    assert summary.failing == ["odd"]
    assert summary.passing == 1
    assert (
        summary.total == len(summary.pending) + len(summary.failing) + summary.passing
    )


def test_stale_main_check_is_not_reported_as_no_failing_checks(repo: Path):
    if not _merge_tree_supported(repo):
        pytest.skip("git merge-tree --write-tree requires git >= 2.38")
    _git(repo, "checkout", "-q", "-b", "feature")
    head = _commit_file(repo, "lib/Runtime/new.cpp", "x\n", "feature")
    _git(repo, "checkout", "-q", "main")
    stale = [{"name": "build", "status": "completed", "conclusion": "stale"}]
    facts = preflight.compute_facts(repo, "main", head, main_checks=stale)
    text = preflight.render_markdown(facts)
    assert "has failing check(s)" in text
    assert "no failing checks" not in text


def test_compute_facts_clean_merge_and_behind_count(repo: Path):
    if not _merge_tree_supported(repo):
        pytest.skip("git merge-tree --write-tree requires git >= 2.38")
    _git(repo, "checkout", "-q", "-b", "feature")
    head = _commit_file(repo, "lib/Runtime/new.cpp", "x\n", "feature")
    _git(repo, "checkout", "-q", "main")
    _commit_file(repo, "other.txt", "o\n", "main moves")
    _commit_file(repo, "other2.txt", "o\n", "main moves again")

    facts = preflight.compute_facts(repo, "main", head)
    assert facts.behind_by == 2
    assert facts.ahead_by == 1
    assert facts.changed_files == ["lib/Runtime/new.cpp"]
    assert facts.merge_simulation.clean is True
    assert "runtime" in facts.areas


def test_compute_facts_detects_textual_conflict(repo: Path):
    if not _merge_tree_supported(repo):
        pytest.skip("git merge-tree --write-tree requires git >= 2.38")
    _git(repo, "checkout", "-q", "-b", "feature")
    head = _commit_file(repo, "shared.txt", "line1\nFEATURE\nline3\n", "feature edit")
    _git(repo, "checkout", "-q", "main")
    _commit_file(repo, "shared.txt", "line1\nMAIN\nline3\n", "main edit")

    facts = preflight.compute_facts(repo, "main", head)
    assert facts.merge_simulation.performed
    assert facts.merge_simulation.clean is False
    assert facts.merge_simulation.conflicted_files == ["shared.txt"]
    text = preflight.render_markdown(facts)
    assert "textual conflicts" in text
    assert "shared.txt" in text


def test_render_markdown_flags_missing_ci_and_stale_head_ci(repo: Path):
    if not _merge_tree_supported(repo):
        pytest.skip("git merge-tree --write-tree requires git >= 2.38")
    _git(repo, "checkout", "-q", "-b", "feature")
    head = _commit_file(repo, "docs/a.md", "a\n", "docs")
    _git(repo, "checkout", "-q", "main")
    _commit_file(repo, "x.txt", "x\n", "main moves")

    no_ci = preflight.render_markdown(preflight.compute_facts(repo, "main", head))
    assert "not provided to the script (not checked)" in no_ci

    ci = {
        "check_runs": [{"name": "lit", "status": "completed", "conclusion": "success"}]
    }
    with_ci = preflight.render_markdown(
        preflight.compute_facts(repo, "main", head, head_checks=ci, main_checks=ci)
    )
    assert "older base" in with_ci
    assert "no failing checks" in with_ci


def test_diff_base_ref_excludes_parent_pr_changes(repo: Path):
    if not _merge_tree_supported(repo):
        pytest.skip("git merge-tree --write-tree requires git >= 2.38")
    _git(repo, "checkout", "-q", "-b", "parent")
    _commit_file(repo, "docs/parent.md", "p\n", "parent change")
    _git(repo, "checkout", "-q", "-b", "child")
    head = _commit_file(repo, "docs/child.md", "c\n", "child change")

    stacked = preflight.compute_facts(repo, "main", head, diff_base_ref="parent")
    assert stacked.changed_files == ["docs/child.md"]
    # Facts relative to the default branch still see both commits.
    assert stacked.ahead_by == 2

    default = preflight.compute_facts(repo, "main", head)
    assert default.changed_files == ["docs/child.md", "docs/parent.md"]


def test_code_span_cannot_be_closed_by_a_pr_controlled_name():
    # File and check-run names come from the PR author. A backtick or newline must not
    # end the span, or the author could inject links or mentions into the comment.
    hostile = "a`) [click](http://x) @someone`\nb"
    rendered = preflight._code(hostile)
    assert rendered.startswith("`") and rendered.endswith("`")
    assert "`" not in rendered[1:-1]
    assert "\n" not in rendered


def test_render_markdown_sanitizes_names_chosen_by_the_pr_author(repo: Path):
    if not _merge_tree_supported(repo):
        pytest.skip("git merge-tree --write-tree requires git >= 2.38")
    _git(repo, "checkout", "-q", "-b", "feature")
    head = _commit_file(repo, "docs/a.md", "a\n", "docs")
    hostile = "x` @someone `y"
    ci = {
        "check_runs": [
            {"name": hostile, "status": "completed", "conclusion": "failure"}
        ]
    }
    text = preflight.render_markdown(
        preflight.compute_facts(repo, "main", head, head_checks=ci, main_checks=ci)
    )
    assert "`x @someone y`" in text
    assert hostile not in text


def test_summarize_checks_ignores_the_run_that_writes_the_facts():
    base = "https://github.com/ROCm/hip-ep/actions/runs"
    payload = {
        "check_runs": [
            {
                "name": "facts",
                "status": "in_progress",
                "conclusion": None,
                "details_url": f"{base}/111/job/1",
            },
            {
                "name": "lit",
                "status": "completed",
                "conclusion": "success",
                "details_url": f"{base}/222/job/2",
            },
            {"name": "external", "status": "completed", "conclusion": "success"},
            # A run id that merely starts with the ignored one must stay.
            {
                "name": "other",
                "status": "in_progress",
                "conclusion": None,
                "details_url": f"{base}/1119/job/3",
            },
        ]
    }
    summary = preflight.summarize_checks(payload, ignore_run_id="111")
    assert summary.total == 3
    assert summary.passing == 2
    assert summary.pending == ["other"]
    assert preflight.summarize_checks(payload).pending == ["facts", "other"]
