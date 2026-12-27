#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compute the deterministic merge-state facts for a pull request review.

The review checklist's "Merge to latest main" section asks questions that have
exact answers: how far behind main the PR is, whether merging main produces
textual conflicts, which layers the diff touches, and whether CI ran on the PR
head. A reviewer, human or model, should be handed those answers, not asked to
guess them, so this script computes them from git and from check-run JSON
supplied by the caller.

The script only reads. It never checks out, builds, or executes PR content.

Usage:
    preflight.py --repo-dir . --base-ref origin/main --head-ref <sha> \
        [--checks-json head_checks.json] [--main-checks-json main_checks.json] \
        [--ignore-run-id <run id>] [--json-out facts.json] [--md-out facts.md]

Check-run JSON is the ``check_runs`` array from
``GET /repos/{repo}/commits/{sha}/check-runs`` (or an object containing it).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Ordered: the first matching prefix wins, so more specific prefixes go first.
AREA_PREFIXES: list[tuple[str, str]] = [
    ("lib/Runtime/Kernels/", "custom-kernels"),
    ("lib/Runtime/", "runtime"),
    ("lib/Conversion/OnnxToHip/", "onnx-to-hip-conversion"),
    ("lib/Conversion/HipToLLVM/", "hip-to-llvm-lowering"),
    ("lib/Dialect/Hip/Transforms/Pipelines.cpp", "pipeline-order"),
    ("lib/RocMlir/Transforms/Pipelines.cpp", "pipeline-order"),
    ("lib/Dialect/", "hip-dialect"),
    ("include/hip/Dialect/", "hip-dialect"),
    ("lib/RocMlir/", "hip-dialect"),
    ("include/hip/RocMlir/", "hip-dialect"),
    ("lib/Compiler/", "compiler-driver"),
    ("backend-mlir-compiler/", "ort-integration"),
    ("morphizen/", "ort-integration"),
    ("tools/", "tools"),
    ("test/lit/", "tests-lit"),
    ("test/e2e/", "tests-e2e"),
    ("test/numeric/", "tests-numeric"),
    ("test/runtime/", "tests-runtime"),
    ("test/", "tests-other"),
    ("docs/", "docs"),
    (".github/", "ci-and-repo-policy"),
]

# Paths whose change can alter the wrapper ABI or the compiled artifact, which
# makes the compiled-model cache key relevant. The cache is keyed on the ONNX
# graph, not on the compiler build, so a change anywhere in the conversion,
# dialect, or compiler driver can leave an existing cached model stale, not only a
# change to the lowering or the runtime ABI.
ARTIFACT_SENSITIVE_PREFIXES = (
    "lib/Runtime/hipdnn_ep_runtime.h",
    "lib/Runtime/Kernels/",
    "lib/Conversion/",
    "lib/Dialect/",
    "lib/Compiler/",
    "include/hip/Dialect/",
    "lib/RocMlir/",
    "include/hip/RocMlir/",
)

# A completed check run counts as passing only with one of these conclusions. Any
# other completed conclusion (failure, timed_out, cancelled, action_required,
# stale, or a value GitHub adds later) is reported as failing, so a run can never
# fall out of the pending, failing, and passing counts.
PASSING_CONCLUSIONS = {"success", "neutral", "skipped"}


@dataclass
class MergeSimulation:
    """Outcome of simulating a merge of the base ref into the PR head."""

    performed: bool
    clean: bool | None = None
    conflicted_files: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class CheckSummary:
    """Condensed view of the check runs on one commit."""

    provided: bool
    total: int = 0
    pending: list[str] = field(default_factory=list)
    failing: list[str] = field(default_factory=list)
    passing: int = 0


@dataclass
class Facts:
    base_ref: str
    head_sha: str
    base_sha: str
    merge_base: str
    behind_by: int
    ahead_by: int
    changed_files: list[str]
    areas: dict[str, list[str]]
    artifact_sensitive_files: list[str]
    merge_simulation: MergeSimulation
    head_checks: CheckSummary
    main_checks: CheckSummary


def run_git(
    repo_dir: Path, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run a read-only git command and return the completed process."""
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=check,
    )


def classify_files(files: list[str]) -> dict[str, list[str]]:
    """Group changed files by the repository layer they belong to."""
    areas: dict[str, list[str]] = {}
    for path in files:
        area = "other"
        for prefix, name in AREA_PREFIXES:
            if path.startswith(prefix):
                area = name
                break
        areas.setdefault(area, []).append(path)
    return {name: sorted(paths) for name, paths in sorted(areas.items())}


def artifact_sensitive(files: list[str]) -> list[str]:
    """Return changed files that can invalidate cached compiled artifacts."""
    return sorted(f for f in files if f.startswith(ARTIFACT_SENSITIVE_PREFIXES))


def parse_merge_tree(returncode: int, stdout: str) -> MergeSimulation:
    """Interpret ``git merge-tree --write-tree --name-only`` output.

    Exit status 0 is a clean merge. Status 1 is a conflicted merge; the output
    is the tree id, then the conflicted file names, then a blank line and
    informational messages. Any other status is an error.
    """
    if returncode == 0:
        return MergeSimulation(performed=True, clean=True)
    if returncode == 1:
        lines = stdout.splitlines()
        conflicted: list[str] = []
        # Skip the first line (tree id); names run until the first blank line.
        for line in lines[1:]:
            if not line.strip():
                break
            conflicted.append(line.strip())
        return MergeSimulation(
            performed=True, clean=False, conflicted_files=sorted(set(conflicted))
        )
    return MergeSimulation(
        performed=False, note=f"git merge-tree exited with status {returncode}"
    )


def simulate_merge(repo_dir: Path, base_sha: str, head_sha: str) -> MergeSimulation:
    """Simulate merging the base into the head without touching the work tree."""
    proc = run_git(
        repo_dir,
        "merge-tree",
        "--write-tree",
        "--name-only",
        "--no-messages",
        base_sha,
        head_sha,
        check=False,
    )
    if proc.returncode not in (0, 1):
        return MergeSimulation(
            performed=False,
            note=f"git merge-tree failed (status {proc.returncode}): {proc.stderr.strip()[:200]}",
        )
    return parse_merge_tree(proc.returncode, proc.stdout)


def _check_runs(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("check_runs", [])
    return [item for item in payload if isinstance(item, dict)]


def _run_id_of(run: dict[str, Any]) -> str | None:
    """Return the Actions workflow run id a check run belongs to, if it has one."""
    for key in ("details_url", "html_url"):
        match = re.search(r"/actions/runs/(\d+)(?:/|$)", str(run.get(key) or ""))
        if match:
            return match.group(1)
    return None


def summarize_checks(
    payload: Any | None, ignore_run_id: str | None = None
) -> CheckSummary:
    """Condense check-run JSON into pending/failing/passing counts.

    ``ignore_run_id`` drops the check runs of one Actions run. The workflow that
    writes the facts passes its own run id, so its still-running job is not listed
    as a pending check in the comment it is about to post.
    """
    if payload is None:
        return CheckSummary(provided=False)
    runs = [
        run
        for run in _check_runs(payload)
        if ignore_run_id is None or _run_id_of(run) != str(ignore_run_id)
    ]
    summary = CheckSummary(provided=True, total=len(runs))
    for run in runs:
        name = str(run.get("name", "<unnamed>"))
        status = run.get("status")
        conclusion = run.get("conclusion")
        if status != "completed":
            summary.pending.append(name)
        elif conclusion in PASSING_CONCLUSIONS:
            summary.passing += 1
        else:
            summary.failing.append(name)
    summary.pending = sorted(set(summary.pending))
    summary.failing = sorted(set(summary.failing))
    return summary


def compute_facts(
    repo_dir: Path,
    base_ref: str,
    head_ref: str,
    head_checks: Any | None = None,
    main_checks: Any | None = None,
    diff_base_ref: str | None = None,
    ignore_run_id: str | None = None,
) -> Facts:
    """Compute the facts.

    ``base_ref`` is what the PR is compared against for behind/ahead and the merge
    simulation (normally the default branch). ``diff_base_ref`` is the PR's own
    base, used to list changed files; it differs from ``base_ref`` for a PR that
    targets another PR's branch, so the parent's changes are not attributed to it.
    """
    base_sha = run_git(repo_dir, "rev-parse", base_ref).stdout.strip()
    head_sha = run_git(repo_dir, "rev-parse", head_ref).stdout.strip()
    merge_base = run_git(repo_dir, "merge-base", base_sha, head_sha).stdout.strip()
    behind_by = int(
        run_git(
            repo_dir, "rev-list", "--count", f"{head_sha}..{base_sha}"
        ).stdout.strip()
    )
    ahead_by = int(
        run_git(
            repo_dir, "rev-list", "--count", f"{base_sha}..{head_sha}"
        ).stdout.strip()
    )
    diff_base = run_git(repo_dir, "rev-parse", diff_base_ref or base_ref).stdout.strip()
    diff_merge_base = run_git(
        repo_dir, "merge-base", diff_base, head_sha
    ).stdout.strip()
    changed = run_git(
        repo_dir, "diff", "--name-only", diff_merge_base, head_sha
    ).stdout.splitlines()
    changed = sorted(f for f in changed if f)
    areas = classify_files(changed)
    head_summary = summarize_checks(head_checks, ignore_run_id)
    main_summary = summarize_checks(main_checks, ignore_run_id)
    return Facts(
        base_ref=base_ref,
        head_sha=head_sha,
        base_sha=base_sha,
        merge_base=merge_base,
        behind_by=behind_by,
        ahead_by=ahead_by,
        changed_files=changed,
        areas=areas,
        artifact_sensitive_files=artifact_sensitive(changed),
        merge_simulation=simulate_merge(repo_dir, base_sha, head_sha),
        head_checks=head_summary,
        main_checks=main_summary,
    )


def _code(text: str) -> str:
    """Render text from the pull request as an inline code span.

    File and check-run names are chosen by the PR author. A backtick or newline in
    one would end the span and let the author inject markdown (links, mentions)
    into a comment posted by the workflow, so those characters are removed.
    """
    cleaned = "".join(" " if ch.isspace() else ch for ch in str(text))
    cleaned = "".join(ch for ch in cleaned if ch != "`" and ch.isprintable())
    return f"`{cleaned}`"


def _short(sha: str) -> str:
    return sha[:10]


def render_markdown(facts: Facts) -> str:
    """Render the facts as markdown for the facts comment."""
    lines: list[str] = ["**Merge-state facts (computed by script)**", ""]
    lines.append(
        f"- PR head `{_short(facts.head_sha)}` is {facts.behind_by} commit(s) behind and "
        f"{facts.ahead_by} ahead of {_code(facts.base_ref)} (`{_short(facts.base_sha)}`)."
    )
    sim = facts.merge_simulation
    if not sim.performed:
        lines.append(
            f"- Merge simulation was not performed: {_code(sim.note or 'unknown reason')}."
        )
    elif sim.clean:
        lines.append("- Merging the current base into the PR head is textually clean.")
    else:
        names = (
            ", ".join(_code(f) for f in sim.conflicted_files) or "(names unavailable)"
        )
        lines.append(
            f"- Merging the current base into the PR head has **textual conflicts**: {names}."
        )

    hc = facts.head_checks
    if not hc.provided:
        lines.append("- CI on the PR head: not provided to the script (not checked).")
    else:
        parts = [f"{hc.total} check run(s) on head", f"{hc.passing} passing"]
        if hc.failing:
            parts.append("failing: " + ", ".join(_code(n) for n in hc.failing))
        if hc.pending:
            parts.append("pending: " + ", ".join(_code(n) for n in hc.pending))
        lines.append("- CI on the PR head: " + "; ".join(parts) + ".")
        if facts.behind_by:
            lines.append(
                "  Head CI ran against an older base; it does not prove the merged result passes."
            )

    mc = facts.main_checks
    if not mc.provided:
        lines.append(
            f"- CI on {_code(facts.base_ref)}: not provided to the script (not checked)."
        )
    elif mc.failing:
        names = ", ".join(_code(n) for n in mc.failing)
        lines.append(f"- CI on {_code(facts.base_ref)} has failing check(s): {names}.")
    else:
        lines.append(
            f"- CI on {_code(facts.base_ref)} has no failing checks ({mc.total} run(s))."
            if mc.total
            else f"- CI on {_code(facts.base_ref)}: no check runs found."
        )

    if facts.areas:
        lines.append("- Layers touched:")
        for area, paths in facts.areas.items():
            lines.append(f"  - {area}: {len(paths)} file(s)")
    else:
        lines.append("- The diff changes no files.")
    if facts.artifact_sensitive_files:
        shown = ", ".join(_code(f) for f in facts.artifact_sensitive_files[:8])
        more = len(facts.artifact_sensitive_files) - 8
        suffix = f" (+{more} more)" if more > 0 else ""
        lines.append(
            f"- Files that can change the wrapper ABI or compiled artifact (check the compiled-model cache key): {shown}{suffix}."
        )
    return "\n".join(lines) + "\n"


def _load_json(path: str | None) -> Any | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--head-ref", required=True)
    parser.add_argument(
        "--diff-base-ref",
        help="the PR's own base when it differs from --base-ref (stacked PRs)",
    )
    parser.add_argument("--checks-json", help="check_runs JSON for the PR head commit")
    parser.add_argument(
        "--main-checks-json", help="check_runs JSON for the base ref head commit"
    )
    parser.add_argument(
        "--ignore-run-id",
        help="Actions run id whose check runs are left out of the CI summary "
        "(the run that is writing the facts)",
    )
    parser.add_argument("--json-out")
    parser.add_argument("--md-out")
    args = parser.parse_args(argv)

    facts = compute_facts(
        Path(args.repo_dir),
        args.base_ref,
        args.head_ref,
        head_checks=_load_json(args.checks_json),
        main_checks=_load_json(args.main_checks_json),
        ignore_run_id=args.ignore_run_id,
        diff_base_ref=args.diff_base_ref,
    )
    markdown = render_markdown(facts)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(asdict(facts), indent=2) + "\n", encoding="utf-8"
        )
    if args.md_out:
        Path(args.md_out).write_text(markdown, encoding="utf-8")
    if not args.json_out and not args.md_out:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
