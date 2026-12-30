#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Guardrails for the pull request comment and generic compiler pass review workflows.

pr-merge-facts.yml and pr-policy-reminder.yml run from the default branch with a
write-scoped job token, triggered through `workflow_run` by pr-event.yml, which runs
the pull request's own files. A careless edit could let untrusted pull request code
or data reach that token. These tests pin the properties that keep it safe.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "pr-merge-facts.yml"
EVENT_WORKFLOW = WORKFLOWS / "pr-event.yml"
REMINDER_WORKFLOW = WORKFLOWS / "pr-policy-reminder.yml"
TRANSFORM_EVENT = WORKFLOWS / "transform-review-event.yml"
TRANSFORM_WRITER = WORKFLOWS / "transform-review.yml"
APPROVAL_WRITER = WORKFLOWS / "approval-current.yml"
APPROVAL_SCRIPT = WORKFLOWS.parents[1] / "tools" / "pr-review" / "approval-current.js"

# Context values an author controls. They must never be spliced into shell text.
UNTRUSTED_EXPRESSION = re.compile(
    r"\$\{\{[^}]*(github\.event\.(pull_request|issue|comment)\.(title|body|head|user)|"
    r"github\.event\.workflow_run\.(head_branch|head_commit|display_title|"
    r"head_repository|pull_requests)|"
    r"github\.head_ref|inputs\.)[^}]*\}\}"
)

FORBIDDEN_COMMANDS = re.compile(
    r"\b(git\s+(checkout|switch|merge|rebase|pull|apply|am|worktree|submodule)(?![-\w])|"
    r"pip3?\s+install|npm|yarn|cmake|make|ninja|bash\s+\S*\.sh|source)\b"
)


def _load(path):
    # PyYAML parses the bare key `on` as the boolean True.
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))
    return data


@pytest.fixture(scope="module")
def workflow():
    return _load(WORKFLOW)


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
    assert ".github/CODEOWNERS" in paths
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
    assert set(workflow["on"]) == {"workflow_run", "workflow_dispatch", "workflow_call"}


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


# Two-stage trigger: pr-event.yml (pull_request, untrusted) -> workflow_run (trusted).


@pytest.mark.parametrize("path", [EVENT_WORKFLOW, TRANSFORM_EVENT])
def test_event_workflow_is_unprivileged_and_produces_nothing(path):
    # The pull request's own copy must hold no token scope and hand nothing
    # to the second stage.
    data = _load(path)
    text = path.read_text(encoding="utf-8")
    if path == TRANSFORM_EVENT:
        assert set(data["on"]) == {"pull_request", "pull_request_review", "merge_group"}
        assert "edited" in data["on"]["pull_request"]["types"]  # Base changes.
        assert "dismissed" in data["on"]["pull_request_review"]["types"]
        assert data["on"]["merge_group"]["types"] == ["checks_requested"]
    else:
        assert data["name"] == "PR event"
        assert set(data["on"]) == {"pull_request"}
    assert data["permissions"] == {}
    for job in data["jobs"].values():
        assert "permissions" not in job
        assert all("uses" not in step for step in job["steps"])
    assert "secrets." not in text and "upload-artifact" not in text


def test_transform_writer_only_runs_default_branch_code_with_status_write():
    data = _load(TRANSFORM_WRITER)
    assert data["on"] == {
        "workflow_run": {
            "workflows": [_load(TRANSFORM_EVENT)["name"]],
            "types": ["completed"],
        }
    }
    assert data["permissions"] == {}
    assert set(data["jobs"]) == {"evaluate"}
    job = data["jobs"]["evaluate"]
    assert job["permissions"] == {
        "contents": "read",
        "pull-requests": "read",
        "issues": "read",
        "statuses": "write",
    }
    checkout, writer = job["steps"]
    assert re.fullmatch(r"actions/checkout@[0-9a-f]{40}", checkout["uses"])
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["sparse-checkout-cone-mode"] is False
    assert set(checkout["with"]["sparse-checkout"].splitlines()) == {
        "/tools/pr-review/",
        "/.github/CODEOWNERS",
    }
    assert re.fullmatch(r"actions/github-script@[0-9a-f]{40}", writer["uses"])
    script = writer["with"]["script"]
    assert "require('./tools/pr-review/transform-review.js')" in script
    assert "report(github, context, core)" in script
    assert "${{" not in script
    text = TRANSFORM_WRITER.read_text(encoding="utf-8")
    assert "secrets." not in text and "download-artifact" not in text


def test_approval_writer_only_runs_default_branch_code():
    # It may dismiss reviews, so it must never run or check out PR content.
    data = _load(APPROVAL_WRITER)
    assert data["on"] == {
        "workflow_run": {
            "workflows": [_load(TRANSFORM_EVENT)["name"]],
            "types": ["completed"],
        }
    }
    assert data["permissions"] == {}
    assert set(data["jobs"]) == {"evaluate"}
    job = data["jobs"]["evaluate"]
    assert job["permissions"] == {
        "contents": "read",
        "pull-requests": "write",
        "statuses": "write",
    }
    checkout, writer = job["steps"]
    assert re.fullmatch(r"actions/checkout@[0-9a-f]{40}", checkout["uses"])
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["sparse-checkout-cone-mode"] is False
    assert set(checkout["with"]["sparse-checkout"].splitlines()) == {
        "/tools/pr-review/"
    }
    assert re.fullmatch(r"actions/github-script@[0-9a-f]{40}", writer["uses"])
    script = writer["with"]["script"]
    assert "require('./tools/pr-review/approval-current.js')" in script
    assert "report(github, context, core)" in script
    assert "${{" not in script
    text = APPROVAL_WRITER.read_text(encoding="utf-8")
    assert "secrets." not in text and "download-artifact" not in text


def test_approval_script_only_reads_git_objects():
    # The PR head is fetched into a bare repository and read through merge-tree,
    # merge-file, diff and cat-file. Nothing may materialize or execute it.
    text = APPROVAL_SCRIPT.read_text(encoding="utf-8")
    assert "'--bare'" in text
    forbidden = r"'(checkout|switch|merge|rebase|pull|apply|am|worktree|submodule|reset|restore)'"
    assert not re.search(forbidden, text)
    assert "execFileSync('git'" in text and "exec(" not in text and "shell:" not in text


@pytest.mark.parametrize("path", [WORKFLOW, REMINDER_WORKFLOW])
def test_second_stage_subscribes_to_the_event_workflow(path):
    data = _load(path)
    text = path.read_text(encoding="utf-8")
    assert "pull_request_target" not in text
    trigger = data["on"]["workflow_run"]
    assert trigger["workflows"] == [_load(EVENT_WORKFLOW)["name"]]
    assert trigger["types"] == ["completed"]
    assert data["permissions"] == {}
    for job in data["jobs"].values():
        condition = " ".join(str(job["if"]).split())
        assert "github.event.workflow_run.event == 'pull_request'" in condition
        assert "github.event.workflow_run.conclusion == 'success'" in condition


@pytest.mark.parametrize("path", [WORKFLOW, REMINDER_WORKFLOW])
def test_second_stage_trusts_nothing_from_the_first_stage(path):
    # The pull request is found through the API and must match the run's head SHA.
    # Artifacts and outputs of pr-event.yml are written by pull request code.
    text = path.read_text(encoding="utf-8")
    assert "download-artifact" not in text
    assert "listWorkflowRunArtifacts" not in text
    assert "p.head.sha === run.head_sha" in text
    assert "pull_requests" not in text


def test_policy_reminder_cannot_push_or_run_pr_content():
    data = _load(REMINDER_WORKFLOW)
    text = REMINDER_WORKFLOW.read_text(encoding="utf-8")
    assert "secrets." not in text and "actions/checkout" not in text
    for job in data["jobs"].values():
        assert set(job["permissions"]) <= {"pull-requests", "issues"}
        assert all("run" not in step for step in job["steps"])
    # It fires on every push, so it must post the reminder only once.
    assert "hip-ep-policy-reminder" in text


@pytest.mark.parametrize(
    ("permission", "gh_status", "expected_allowed"),
    [
        ("admin", 0, "true"),
        ("write", 0, "true"),
        ("read", 0, "false"),
        ("none", 0, "false"),
        ("", 1, None),
        ("", 0, None),
    ],
    ids=["admin", "write", "read", "none", "api-error", "empty-response"],
)
def test_fork_gpu_permission_lookup(tmp_path, permission, gh_status, expected_allowed):
    import os
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if os.name == "nt" or bash is None:
        pytest.skip("requires a POSIX Bash")

    gh = tmp_path / "gh"
    gh.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$STUB_GH_PERMISSION"\nexit "$STUB_GH_STATUS"\n',
        encoding="utf-8",
    )
    gh.chmod(0o755)
    output = tmp_path / "github_output"
    output.touch()
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        "EVENT": "pull_request",
        "REPO": "upstream/project",
        "HEAD_REPO": "contributor/project",
        "AUTHOR": "contributor",
        "GITHUB_OUTPUT": str(output),
        "STUB_GH_PERMISSION": permission,
        "STUB_GH_STATUS": str(gh_status),
    }
    jobs = _load(WORKFLOWS / "windows-build.yml")["jobs"]
    script = jobs["board_access"]["steps"][0]["run"]
    result = subprocess.run(
        [bash, "-c", script], env=env, capture_output=True, text=True, timeout=10
    )
    assert (result.returncode == 0) == (expected_allowed is not None), result.stderr
    expected_output = (
        "" if expected_allowed is None else f"allowed={expected_allowed}\n"
    )
    assert output.read_text(encoding="utf-8") == expected_output


def test_external_fork_pull_requests_stay_off_the_gpu_runners():
    jobs = _load(WORKFLOWS / "windows-build.yml")["jobs"]
    access = jobs["board_access"]
    assert access["runs-on"] == "ubuntu-latest"
    script = access["steps"][0]["run"]
    assert "${{" not in script
    assert "collaborators/$AUTHOR/permission" in script

    # A failed lookup must leave the required check unreported, not green.
    for name in ("gpu_test", "rmt_test"):
        job = jobs[name]
        assert "board_access" in job["needs"]
        assert "needs.board_access.result == 'success'" in job["if"]
        assert (
            "needs.board_access.outputs.allowed != 'true'" in job["with"]["docs_only"]
        )
    assert "board_access" in jobs["kernel_ut"]["needs"]
    assert "needs.board_access.outputs.allowed == 'true'" in jobs["kernel_ut"]["if"]

    # Every self-hosted job of the callees must honor the skip.
    for callee in ("windows-gpu-test.yml", "windows-rmt-test.yml"):
        for name, job in _load(WORKFLOWS / callee)["jobs"].items():
            if job["runs-on"] == "ubuntu-latest":
                continue
            guarded = "!inputs.docs_only" in str(job.get("if", ""))
            hosted = "inputs.docs_only && 'ubuntu-latest'" in job["runs-on"]
            assert guarded or hosted, f"{callee}: {name}"


def test_gpu_result_comments_skip_forks_and_never_fail_the_step():
    guard = "github.event.pull_request.head.repo.full_name == github.repository &&"
    checked = 0
    for name in (
        "windows-gpu-test.yml",
        "windows-kernel-ut.yml",
        "windows-rmt-test.yml",
    ):
        for job in _load(WORKFLOWS / name)["jobs"].values():
            for step in job.get("steps", []):
                script = step.get("run", "")
                if "gh pr comment" not in script and "issues/comments/" not in script:
                    continue
                checked += 1
                where = f"{name}: {step['name']}"
                assignment = re.search(r"^\$prNumber = (.*)$", script, re.M)
                assert assignment and guard in assignment.group(1), where
                assert "-and $prNumber)" in script, where
                # pwsh steps end with the exit code of the last native command.
                assert script.rstrip().endswith("\nexit 0"), where
    assert checked == 6
