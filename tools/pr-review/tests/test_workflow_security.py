#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Guardrails for .github/workflows/pr-ai-review.yml.

The workflow runs from the default branch with repository secrets, so a careless
edit can turn it into a way to run untrusted pull request code with those
secrets. These tests pin the properties that keep it safe.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOW = (
    Path(__file__).resolve().parents[3] / ".github" / "workflows" / "pr-ai-review.yml"
)

# Context values an author controls. They must never be spliced into shell text.
UNTRUSTED_EXPRESSION = re.compile(
    r"\$\{\{[^}]*(github\.event\.(pull_request|issue|comment)\.(title|body|head|user)|"
    r"github\.head_ref|inputs\.)[^}]*\}\}"
)


@pytest.fixture(scope="module")
def workflow():
    # PyYAML parses the bare key `on` as the boolean True.
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))
    return data


def _steps(workflow):
    return workflow["jobs"]["review"]["steps"]


def test_top_level_permissions_are_empty(workflow):
    assert workflow["permissions"] == {}


def test_job_permissions_cannot_push_or_approve(workflow):
    perms = workflow["jobs"]["review"]["permissions"]
    assert perms["contents"] == "read"
    assert set(perms) <= {"contents", "pull-requests", "issues", "checks"}


def test_job_is_gated_by_enable_variable_and_author_association(workflow):
    condition = " ".join(str(workflow["jobs"]["review"]["if"]).split())
    assert "vars.PR_AI_REVIEW_ENABLED == 'true'" in condition
    assert condition.count("author_association") >= 2
    assert (
        "OWNER" in condition and "MEMBER" in condition and "COLLABORATOR" in condition
    )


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


FORBIDDEN_COMMANDS = re.compile(
    r"\b(git\s+(checkout|switch|merge|rebase|pull|apply|am|worktree|submodule)(?![-\w])|"
    r"pip3?\s+install|npm|yarn|cmake|make|ninja|bash\s+\S*\.sh|source)\b"
)


def test_run_steps_never_materialize_or_build_pr_content(workflow):
    # The PR head is fetched into a ref and read through `git diff` only.
    for step in _steps(workflow):
        script = step.get("run") or ""
        assert not FORBIDDEN_COMMANDS.search(script), step.get("name")


def test_posting_is_gated_by_its_own_variable(workflow):
    post = [s for s in _steps(workflow) if "Post or update" in s.get("name", "")]
    assert len(post) == 1
    assert "vars.PR_AI_REVIEW_POST == 'true'" in post[0]["if"]


def test_secret_is_only_used_by_the_review_step(workflow):
    text = WORKFLOW.read_text(encoding="utf-8")
    assert text.count("secrets.PR_REVIEW_API_KEY") == 1
    holder = [
        s for s in _steps(workflow) if "PR_REVIEW_API_KEY" in str(s.get("env", {}))
    ]
    assert [s["name"] for s in holder] == ["Generate the review"]
