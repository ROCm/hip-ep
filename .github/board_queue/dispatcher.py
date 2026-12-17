#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Route queued board jobs to free board runners in queue order.

Each cycle reads the runners, the active workflow runs and their jobs, and
the merge queue from GitHub, asks scheduler.plan_cycle what to change, and
adds or removes request labels on runners. All queue state lives on GitHub,
so a restarted dispatcher continues where the previous one stopped. Only one
dispatcher may run at a time; the Board Queue workflow's concurrency group
ensures that. See docs/ci-board-queue.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import scheduler
from github_client import (
    GitHub,
    fetch_active_runs,
    is_credential_error,
    merge_queue_positions,
)

TOKEN_EXPIRY_WARNING = timedelta(days=7)


def warn_if_token_expires_soon(expiration: str | None):
    """Warn while the token has less than TOKEN_EXPIRY_WARNING left."""
    if not expiration:
        return
    expires_at = datetime.strptime(expiration, "%Y-%m-%d %H:%M:%S %Z")
    remaining = expires_at.replace(tzinfo=timezone.utc) - datetime.now(timezone.utc)
    if remaining < TOKEN_EXPIRY_WARNING:
        print(
            f"::warning::BOARD_QUEUE_TOKEN expires at {expiration}. Replace it"
            " before then; once it expires, board jobs bypass the board queue."
        )


def collect_state(github: GitHub, pools: dict[str, frozenset[str]]):
    runners = [
        scheduler.Runner(
            id=runner["id"],
            name=runner["name"],
            online=runner["status"] == "online",
            busy=runner["busy"],
            labels=frozenset(label["name"] for label in runner["labels"]),
        )
        for runner in github.get_all(f"/repos/{github.repo}/actions/runners", "runners")
    ]

    active_runs, jobs_by_run = fetch_active_runs(github)
    jobs = []
    board_runs = []
    for run in active_runs.values():
        run_jobs = [
            board_job
            for job in jobs_by_run[run["id"]]
            if (board_job := scheduler.board_job_from_api(job, pools))
        ]
        if run_jobs:
            jobs.extend(run_jobs)
            board_runs.append(run)

    positions = merge_queue_positions(github, board_runs)
    runs = {
        run["id"]: scheduler.Run(run["id"], positions.get(run["id"]))
        for run in board_runs
    }
    return runners, jobs, runs


def describe_plan(
    plan: scheduler.Plan, runs: dict[int, scheduler.Run], dry_run: bool
) -> str:
    lines = ["Waiting board jobs, highest rank first:"]
    for rank, job in enumerate(plan.waiting, start=1):
        position = runs[job.run_id].merge_queue_position
        priority = f"merge queue #{position}" if position is not None else "normal"
        routing = "queued" if job.request_label else "direct label, not routed"
        lines.append(
            f"  {rank}. [{job.pool}] run {job.run_id} {job.name}"
            f" ({priority}, ready {job.created_at}, {routing})"
        )
    if not plan.waiting:
        lines.append("  (none)")
    verb = "Would" if dry_run else "Did"
    for runner, label in plan.releases:
        lines.append(f"{verb} release {label} from {runner.name}")
    for job, runner in plan.assignments:
        lines.append(f"{verb} assign run {job.run_id} {job.name} to {runner.name}")
    for job, runner in plan.observed_assignments:
        lines.append(
            f"Queue order would give {runner.name} to run {job.run_id} {job.name}"
        )
    return "\n".join(lines)


def run_cycle(github: GitHub, pools: dict[str, frozenset[str]], dry_run: bool) -> str:
    runners, jobs, runs = collect_state(github, pools)
    plan = scheduler.plan_cycle(runners, jobs, runs, pools)
    if not dry_run:
        for runner, label in plan.releases:
            github.remove_runner_label(runner.id, label)
        for job, runner in plan.assignments:
            github.add_runner_label(runner.id, job.request_label)
    github.forget_unused_cache_entries()
    return describe_plan(plan, runs, dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("pools.json")
    )
    parser.add_argument("--interval-seconds", type=int, default=30)
    parser.add_argument(
        "--duration-minutes",
        type=float,
        default=0,
        help="Keep dispatching for this long; 0 runs a single cycle.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report without changing labels."
    )
    args = parser.parse_args()

    token = os.environ.get("BOARD_QUEUE_TOKEN")
    if not token:
        print(
            "::warning::BOARD_QUEUE_TOKEN is not set; the board queue is not dispatching."
        )
        return 0
    if not args.repo:
        parser.error("--repo is required outside GitHub Actions")

    pools = scheduler.load_pools(json.loads(args.config.read_text()))
    github = GitHub(token, args.repo)
    deadline = time.monotonic() + args.duration_minutes * 60
    last_report = None
    while True:
        try:
            report = run_cycle(github, pools, args.dry_run)
        except Exception as error:
            if is_credential_error(error):
                # Stop so that the workflow fails: board jobs then stop using
                # the queue, and the workflow re-runs the ones already waiting
                # on it without the queue. See fallback.py.
                print(f"::error::Board queue credentials were rejected: {error}")
                return 1
            print("::warning::Board queue cycle failed; retrying next cycle.")
            traceback.print_exc()
        else:
            if last_report is None:
                warn_if_token_expires_soon(github.token_expiration)
            if report != last_report:
                print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                print(report, flush=True)
                last_report = report
        if time.monotonic() + args.interval_seconds >= deadline:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    sys.exit(main())
