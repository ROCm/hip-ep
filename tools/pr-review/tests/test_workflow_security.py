#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Guardrails for .github/workflows/pr-merge-facts.yml.

The workflow runs from the default branch with a write-scoped job token and reads
pull request content, so a careless edit could let untrusted pull request code run
with that token. These tests pin the properties that keep it safe.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOW = (
    Path(__file__).resolve().parents[3] / ".github" / "workflows" / "pr-merge-facts.yml"
)

# Context values an author controls. They must never be spliced into shell text.
UNTRUSTED_EXPRESSION = re.compile(
    r"\$\{\{[^}]*(github\.event\.(pull_request|issue|comment)\.(title|body|head|user)|"
    r"github\.head_ref|inputs\.)[^}]*\}\}"
)

FORBIDDEN_COMMANDS = re.compile(
    r"\b(git\s+(checkout|switch|merge|rebase|pull|apply|am|worktree|submodule)(?![-\w])|"
    r"pip3?\s+install|npm|yarn|cmake|make|ninja|bash\s+\S*\.sh|source)\b"
)


@pytest.fixture(scope="module")
def workflow():
    # PyYAML parses the bare key `on` as the boolean True.
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))
    return data


def _steps(workflow):
    return workflow["jobs"]["facts"]["steps"]


def test_top_level_permissions_are_empty(workflow):
    assert workflow["permissions"] == {}


def test_job_permissions_cannot_push_or_approve(workflow):
    perms = workflow["jobs"]["facts"]["permissions"]
    assert perms["contents"] == "read"
    assert set(perms) <= {"contents", "pull-requests", "issues", "checks"}


def test_job_runs_by_default_and_can_be_switched_off(workflow):
    condition = " ".join(str(workflow["jobs"]["facts"]["if"]).split())
    assert "vars.PR_MERGE_FACTS_ENABLED != 'false'" in condition


def test_no_step_checks_out_the_pull_request_head(workflow):
    for step in _steps(workflow):
        if str(step.get("uses", "")).startswith("actions/checkout"):
            ref = str(step["with"].get("ref", ""))
            assert "pull_request" not in ref and "head" not in ref
            assert step["with"].get("persist-credentials") is False


def test_untrusted_context_never_reaches_shell_text(workflow):
    for step in _steps(workflow):
        script = step.get("run")
        if script:
            assert not UNTRUSTED_EXPRESSION.search(script), step.get("name")


def test_run_steps_never_materialize_or_build_pr_content(workflow):
    # The PR head is fetched into a ref and read through git diff and merge-tree only.
    for step in _steps(workflow):
        script = step.get("run") or ""
        assert not FORBIDDEN_COMMANDS.search(script), step.get("name")


def test_posting_is_default_and_can_be_switched_to_dry_run(workflow):
    post = [s for s in _steps(workflow) if "Post or update" in s.get("name", "")]
    assert len(post) == 1
    assert "vars.PR_MERGE_FACTS_POST != 'false'" in post[0]["if"]


def test_no_model_api_or_secret_is_used(workflow):
    # Code review comments come from Copilot. This workflow only reports script facts,
    # so it must not hold an API key or call a model endpoint.
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets." not in text
    assert "PR_REVIEW_" not in text
    assert "run_review" not in text


SELF_TEST_WORKFLOW = WORKFLOW.with_name("pr-review-tools-test.yml")


def test_self_test_workflow_is_unprivileged_and_runs_the_pr_own_files():
    # pr-merge-facts.yml runs from the default branch, so it cannot test a change to
    # itself. This workflow does, and it runs pull request code, so it must use the
    # plain pull_request event with a read-only token and no secrets.
    text = SELF_TEST_WORKFLOW.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    triggers = data.get(True, data.get("on"))
    assert set(triggers) == {"pull_request"}
    assert "pull_request_target" not in text
    assert "secrets." not in text
    perms = data["permissions"]
    assert set(perms) <= {"contents", "checks"}
    assert all(value == "read" for value in perms.values())
    paths = triggers["pull_request"]["paths"]
    assert "tools/pr-review/**" in paths
    assert ".github/workflows/pr-merge-facts.yml" in paths
    # It must not post, comment, or review.
    assert "createComment" not in text and "gh pr " not in text


def test_checkout_falls_back_to_the_default_branch(workflow):
    # The privileged triggers never set scripts_ref, so they must resolve to the
    # default branch. Only the self-test caller supplies a ref.
    checkouts = [
        s
        for s in _steps(workflow)
        if str(s.get("uses", "")).startswith("actions/checkout")
    ]
    assert len(checkouts) == 1
    ref = str(checkouts[0]["with"]["ref"])
    assert "github.event.repository.default_branch" in ref
    assert set(workflow["on"]) >= {
        "pull_request_target",
        "workflow_dispatch",
        "workflow_call",
    }


def test_scripts_ref_never_reaches_a_run_step(workflow):
    for step in _steps(workflow):
        assert "scripts_ref" not in (step.get("run") or ""), step.get("name")


def test_self_test_facts_job_is_limited_to_this_repository():
    data = yaml.safe_load(SELF_TEST_WORKFLOW.read_text(encoding="utf-8"))
    job = data["jobs"]["facts-selftest"]
    assert "head.repo.full_name == github.repository" in job["if"]
    assert job["uses"] == "./.github/workflows/pr-merge-facts.yml"
    assert job["with"]["scripts_ref"] == "${{ github.sha }}"
    # The self-test posts under its own marker so it never edits the real comment.
    assert job["with"]["comment_marker"] != "<!-- hip-ep-merge-facts -->"
    perms = job["permissions"]
    assert perms["pull-requests"] == "write" and perms["issues"] == "write"
    assert set(perms) <= {"contents", "pull-requests", "issues", "checks"}
    # Only that job may write; the job that runs the unit tests stays read-only.
    assert "permissions" not in data["jobs"]["test"]


def test_token_is_dropped_before_the_script_runs(workflow):
    # In a self-test the script is the pull request's own. The token is needed only
    # for the git fetches, so it must be unset before preflight.py starts.
    steps = [s for s in _steps(workflow) if "preflight.py" in (s.get("run") or "")]
    assert len(steps) == 1
    script = steps[0]["run"]
    assert script.index("unset GH_TOKEN") < script.index("preflight.py")
    assert "--ignore-run-id" in script
