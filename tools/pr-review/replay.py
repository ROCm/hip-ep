#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Replay the automated review over existing pull requests.

Use this to measure the reviewer before it posts anywhere: run it on PRs whose
correct review is already known (see docs/pr_ai_review_calibration.md), then
score the output with ``score.py``.

For each PR the script fetches the title, description and diff through the
``gh`` CLI, runs the same ``run_review.review`` pipeline the workflow uses, and
writes ``pr-<number>.json``. Merge-state facts are not computed because they
describe the present, not the PR as it was reviewed; the facts block says so.

Offline mode (``--reply-dir``) reads ``pr-<number>.reply.json`` instead of
calling the model, which is how the tests run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_review  # noqa: E402

HISTORICAL_FACTS = (
    "**Merge-state facts (computed by script)**\n\n"
    "- Not computed: this is a replay of an existing PR, so behind-main, merge "
    "simulation, and CI state would describe today rather than the review time. "
    "Report the merge-to-latest-main section as not checked.\n"
)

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


def fetch_pr_inputs(
    repo: str, number: int, runner: GhRunner = gh
) -> tuple[dict[str, Any], str]:
    """Return (metadata, diff) for a PR."""
    meta_raw = json.loads(runner(["api", f"repos/{repo}/pulls/{number}"]))
    diff = runner(
        [
            "api",
            "-H",
            "Accept: application/vnd.github.v3.diff",
            f"repos/{repo}/pulls/{number}",
        ]
    )
    meta = {
        "title": meta_raw.get("title", ""),
        "author": (meta_raw.get("user") or {}).get("login", ""),
        "body": meta_raw.get("body") or "",
    }
    return meta, diff


def replay_one(
    repo: str,
    number: int,
    complete: run_review.CompleteFn,
    model: str,
    runner: GhRunner = gh,
    max_diff_chars: int = run_review.DEFAULT_MAX_DIFF_CHARS,
) -> dict[str, Any]:
    here = Path(__file__).resolve().parent
    meta, diff = fetch_pr_inputs(repo, number, runner)
    result = run_review.review(
        (here / "prompt.md").read_text(encoding="utf-8"),
        (here.parent.parent / "docs" / "pr_review_checklist.md").read_text(
            encoding="utf-8"
        ),
        HISTORICAL_FACTS,
        meta,
        diff,
        complete,
        model=model,
        max_diff_chars=max_diff_chars,
    )
    data = run_review.result_to_json(result)
    data["pr"] = number
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", default="ROCm/hip-ep")
    parser.add_argument("--prs", nargs="+", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--reply-dir",
        help="read pr-<n>.reply.json from here instead of calling the model",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("PR_REVIEW_MODEL", "")
    live: run_review.CompleteFn | None = None
    if not args.reply_dir:
        api_url = os.environ.get("PR_REVIEW_API_URL", "")
        api_key = os.environ.get("PR_REVIEW_API_KEY", "")
        if not (api_url and api_key and model):
            print(
                "PR_REVIEW_API_URL, PR_REVIEW_API_KEY and PR_REVIEW_MODEL must all be set",
                file=sys.stderr,
            )
            return 2
        live = run_review.make_http_completer(api_url, api_key, model)

    failures = 0
    for number in args.prs:
        if args.reply_dir:
            reply = (Path(args.reply_dir) / f"pr-{number}.reply.json").read_text(
                encoding="utf-8"
            )

            def complete(_messages: list[dict[str, str]], reply: str = reply) -> str:
                return reply
        else:
            assert live is not None
            complete = live
        try:
            data = replay_one(args.repo, number, complete, model)
        except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            print(
                f"PR #{number}: replay failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            failures += 1
            continue
        (out_dir / f"pr-{number}.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        print(f"PR #{number}: wrote {out_dir / f'pr-{number}.json'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
