#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Keep CI running when the board queue dispatcher cannot.

Both commands use the workflow's own GITHUB_TOKEN, never the dispatcher's
credentials, so they keep working when those expire or are revoked.

route    Run by the board_route job just before board jobs are created.
         Prints attempt=<run attempt> when board jobs should use the queue,
         that is when the queue is enabled and the dispatcher is healthy, and
         attempt= otherwise; the board jobs then use their runner labels
         directly. Any error also prints attempt=.
recover  Run by the Board Queue workflow after the dispatcher failed. Board
         jobs already waiting on a request label would wait forever, so it
         cancels their runs and re-runs the cancelled jobs. A re-run has a
         new run attempt, which differs from the attempt board_route printed,
         so the re-run jobs use their runner labels directly.
         A run with a job still running is left for a later pass, so that
         cancelling never stops a job that has started; only jobs that
         never ran are re-run.

A merge-group run cannot be re-run: cancelling it removes its PR from the
merge queue. Only the stuck entry nearest the head of the queue is
cancelled, and its PR gets a comment asking to add it again. GitHub then
rebuilds the entries behind it, whose new runs no longer use the queue.
Runs of superseded merge groups are cancelled.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import urllib.error
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import scheduler
from github_client import GitHub, fetch_active_runs, merge_queue_positions

DISPATCHER_WORKFLOW = "board-queue.yml"
DISPATCHER_JOB = "dispatch"
DISPATCHER_STEP = "Dispatch board jobs"
# A finished dispatcher counts as healthy for this long, which covers the
# start of the next one.
HANDOFF = timedelta(minutes=20)
CANCEL_TIMEOUT_SECONDS = 600
REMOVED_FROM_QUEUE_COMMENT = (
    "The CI board queue dispatcher stopped working, so the board jobs of this"
    " pull request's merge group could not start. The merge group was"
    " cancelled, which removed this pull request from the merge queue and"
    " lets the pull requests behind it continue without the board queue."
    " Please add it to the merge queue again."
)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def dispatcher_healthy(dispatch_steps, now: datetime) -> bool:
    """Decide from the newest dispatcher runs whether the dispatcher works.

    ``dispatch_steps`` yields, newest run first, the dispatch step of each
    run, or None when the run has no such step. The newest run whose step
    has started decides: the dispatcher is healthy while that step runs, and
    for HANDOFF after it succeeded.
    """
    for step in dispatch_steps:
        if step is None or step["status"] not in ("in_progress", "completed"):
            continue
        if step["status"] == "in_progress":
            return True
        finished = parse_time(step["completed_at"])
        return step["conclusion"] == "success" and now - finished <= HANDOFF
    return False


def stranded_board_jobs(jobs: list[dict]) -> list[dict]:
    """Return the jobs still waiting for a runner on a board queue request label."""
    return [
        job
        for job in jobs
        if job["status"] == "queued"
        and any(
            scheduler.REQUEST_LABEL_RE.match(label) for label in job.get("labels") or []
        )
    ]


@dataclass(frozen=True)
class Recovery:
    rerun: list[dict]
    cancel: list[dict]
    removed_from_queue: dict | None
    deferred: list[dict]


def plan_recovery(
    runs: list[dict], positions: dict[int, int], busy_run_ids: set[int]
) -> Recovery:
    """Decide what to do with the runs that have stranded board jobs.

    ``busy_run_ids`` are the runs with a job in progress. Such a run outside
    the merge queue is deferred until its running jobs have finished. A
    merge-group run is not deferred: cancelling it discards its results in
    any case.
    """
    rerun = []
    deferred = []
    for run in runs:
        if run["event"] == "merge_group":
            continue
        if run["id"] in busy_run_ids:
            deferred.append(run)
        else:
            rerun.append(run)
    cancel = [
        run
        for run in runs
        if run["event"] == "merge_group" and run["id"] not in positions
    ]
    queued = [run for run in runs if run["id"] in positions]
    removed = min(queued, key=lambda run: positions[run["id"]], default=None)
    if removed is not None:
        cancel.append(removed)
    return Recovery(rerun, cancel, removed, deferred)


def dispatch_steps(github: GitHub):
    path = (
        f"/repos/{github.repo}/actions/workflows/{DISPATCHER_WORKFLOW}/runs?per_page=10"
    )
    for run in github.get(path)["workflow_runs"]:
        if run["status"] not in ("in_progress", "completed"):
            yield None
            continue
        jobs = github.get_all(
            f"/repos/{github.repo}/actions/runs/{run['id']}/jobs?filter=latest", "jobs"
        )
        steps = [
            step
            for job in jobs
            if job["name"] == DISPATCHER_JOB
            for step in job.get("steps") or []
            if step["name"] == DISPATCHER_STEP
        ]
        yield steps[0] if steps else None


def route(github: GitHub) -> str:
    if os.environ.get("BOARD_QUEUE_ENABLED") != "true":
        return ""
    if not dispatcher_healthy(dispatch_steps(github), datetime.now(timezone.utc)):
        print(
            "::warning::The board queue dispatcher is not running;"
            " board jobs use their runner labels directly.",
            file=sys.stderr,
        )
        return ""
    return os.environ["GITHUB_RUN_ATTEMPT"]


def cancel_run(github: GitHub, run_id: int):
    try:
        github.post(f"/repos/{github.repo}/actions/runs/{run_id}/cancel")
    except urllib.error.HTTPError as error:
        # 409: the run already finished.
        if error.code != 409:
            raise


def wait_until_completed(github: GitHub, run_id: int):
    deadline = time.monotonic() + CANCEL_TIMEOUT_SECONDS
    while (
        github.get(f"/repos/{github.repo}/actions/runs/{run_id}")["status"]
        != "completed"
    ):
        if time.monotonic() > deadline:
            raise TimeoutError(f"run {run_id} did not finish cancelling")
        time.sleep(10)


def recover(github: GitHub):
    active_runs, jobs_by_run = fetch_active_runs(github)
    runs = [
        run
        for run in active_runs.values()
        if stranded_board_jobs(jobs_by_run[run["id"]])
    ]
    if not runs:
        print("No board jobs are waiting on the board queue.")
        return
    positions = merge_queue_positions(github, runs)
    busy_run_ids = {
        run_id
        for run_id, jobs in jobs_by_run.items()
        if any(job["status"] == "in_progress" for job in jobs)
    }
    plan = plan_recovery(runs, positions, busy_run_ids)

    for run in plan.deferred:
        print(f"Run {run['id']} still has running jobs; recovering it in a later pass")
    for run in plan.rerun + plan.cancel:
        print(f"Cancelling run {run['id']} ({run['name']}, {run['head_branch']})")
        cancel_run(github, run["id"])
    for run in plan.rerun:
        wait_until_completed(github, run["id"])
        print(
            f"Re-running the cancelled jobs of run {run['id']} without the board queue"
        )
        github.post(f"/repos/{github.repo}/actions/runs/{run['id']}/rerun-failed-jobs")
    if plan.removed_from_queue is not None:
        _, pr_number = scheduler.merge_queue_entry_of(
            plan.removed_from_queue["head_branch"]
        )
        print(f"Removed PR #{pr_number} from the merge queue")
        github.post(
            f"/repos/{github.repo}/issues/{pr_number}/comments",
            {"body": REMOVED_FROM_QUEUE_COMMENT},
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["route", "recover"])
    args = parser.parse_args()
    github = GitHub(os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"])

    if args.command == "recover":
        recover(github)
        return 0
    try:
        attempt = route(github)
    except Exception:
        print("::warning::Could not check the board queue dispatcher.", file=sys.stderr)
        traceback.print_exc()
        attempt = ""
    print(f"attempt={attempt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
