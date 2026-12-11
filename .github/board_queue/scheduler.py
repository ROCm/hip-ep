#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Board queue scheduling rules, independent of the GitHub API.

A board job asks for a board by running on a request label of the form
``hipboard-<pool>-<run_id>-<run_attempt>-<job>``. No runner carries that label
until the dispatcher adds it to a free runner of the pool, so GitHub can only
start the job on the runner the dispatcher chose. The label on the runner is
also the claim: the dispatcher removes it once the job has finished.

Ranking, shared by every pool:

1. Jobs of a merge-queue run come first, ordered by the run's current
   position in the merge queue.
2. Jobs of any other run follow, ordered by the time the run's first board
   job became ready.
3. Within a run, the job that became ready first goes first.

The rank belongs to the run, so one run keeps the same place in every pool
it uses. A free board is never held back for a job that is not ready yet,
and a running job is never preempted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

REQUEST_LABEL_RE = re.compile(
    r"^hipboard-(?P<pool>[A-Za-z0-9]+)-(?P<run_id>\d+)-(?P<attempt>\d+)-(?P<job>[A-Za-z0-9_.-]+)$"
)
MERGE_QUEUE_BRANCH_RE = re.compile(
    r"^gh-readonly-queue/(?P<base>.+)/pr-(?P<pr>\d+)-(?P<base_sha>[0-9a-f]{40})$"
)


@dataclass(frozen=True)
class Runner:
    id: int
    name: str
    online: bool
    busy: bool
    labels: frozenset[str]


@dataclass(frozen=True)
class BoardJob:
    """A job that runs on a board.

    ``request_label`` is None for a job that still targets a pool label
    directly. The dispatcher cannot route such a job and only reports where
    the queue would have placed it.
    """

    job_id: int
    run_id: int
    name: str
    status: str
    created_at: str
    pool: str
    request_label: str | None


@dataclass(frozen=True)
class Run:
    run_id: int
    merge_queue_position: int | None


@dataclass(frozen=True)
class Plan:
    releases: list[tuple[Runner, str]]
    assignments: list[tuple[BoardJob, Runner]]
    waiting: list[BoardJob]
    observed_assignments: list[tuple[BoardJob, Runner]]


def load_pools(config: dict) -> dict[str, frozenset[str]]:
    """Return pool name -> runner labels that make a runner part of the pool."""
    pools = {}
    for name, labels in config["pools"].items():
        if not re.fullmatch(r"[A-Za-z0-9]+", name):
            raise ValueError(f"pool name {name!r} must be alphanumeric")
        if not labels:
            raise ValueError(f"pool {name!r} has no runner labels")
        pools[name] = frozenset(labels)
    return pools


def board_job_from_api(job: dict, pools: dict[str, frozenset[str]]) -> BoardJob | None:
    """Build a BoardJob from a GitHub jobs API entry, or None for other jobs."""
    labels = job.get("labels") or []
    request_label = None
    pool = None
    for label in labels:
        match = REQUEST_LABEL_RE.match(label)
        if match and match["pool"] in pools:
            request_label = label
            pool = match["pool"]
            break
    if pool is None:
        pool = next(
            (name for name, pool_labels in pools.items() if pool_labels & set(labels)),
            None,
        )
    if pool is None:
        return None
    return BoardJob(
        job_id=job["id"],
        run_id=job["run_id"],
        name=job["name"],
        status=job["status"],
        created_at=job["created_at"],
        pool=pool,
        request_label=request_label,
    )


def merge_queue_entry_of(head_branch: str | None) -> tuple[str, int] | None:
    """Return (base branch, PR number) of a merge-group branch, else None."""
    match = MERGE_QUEUE_BRANCH_RE.match(head_branch or "")
    if not match:
        return None
    return match["base"], int(match["pr"])


def runs_ready_at(jobs: list[BoardJob]) -> dict[int, str]:
    """Return run ID -> time its first board job became ready."""
    ready_at: dict[int, str] = {}
    for job in jobs:
        if job.run_id not in ready_at or job.created_at < ready_at[job.run_id]:
            ready_at[job.run_id] = job.created_at
    return ready_at


def rank_jobs(
    jobs: list[BoardJob], runs: dict[int, Run], run_ready_at: dict[int, str]
) -> list[BoardJob]:
    """Sort jobs into the order in which they should get a board."""

    def sort_key(job: BoardJob) -> tuple:
        position = runs[job.run_id].merge_queue_position
        if position is not None:
            run_key = (0, position, "")
        else:
            run_key = (1, 0, run_ready_at[job.run_id])
        return (*run_key, job.run_id, job.created_at, job.job_id)

    return sorted(jobs, key=sort_key)


def assign_free_runners(
    ranked_jobs: list[BoardJob],
    free_runners: list[Runner],
    pools: dict[str, frozenset[str]],
) -> list[tuple[BoardJob, Runner]]:
    """Give each free runner to the highest-ranked waiting job of its pool."""
    available = sorted(free_runners, key=lambda runner: runner.name)
    assignments = []
    for job in ranked_jobs:
        runner = next((r for r in available if r.labels & pools[job.pool]), None)
        if runner is None:
            continue
        assignments.append((job, runner))
        available.remove(runner)
    return assignments


def plan_cycle(
    runners: list[Runner],
    jobs: list[BoardJob],
    runs: dict[int, Run],
    pools: dict[str, frozenset[str]],
) -> Plan:
    """Decide which claims to release and which waiting jobs get which runner.

    ``jobs`` must hold every board job of the latest attempt of each active
    run, finished ones included: the earliest one dates the run's place in
    the queue, and a claim whose job is no longer queued or running is
    released.
    """
    active_requests = {
        job.request_label
        for job in jobs
        if job.request_label and job.status in ("queued", "in_progress")
    }
    pool_labels = frozenset().union(*pools.values())

    releases = []
    claimed_requests = set()
    free_runners = []
    for runner in runners:
        kept = []
        for label in sorted(runner.labels):
            if not REQUEST_LABEL_RE.match(label):
                continue
            if runner.online and label in active_requests:
                kept.append(label)
            else:
                releases.append((runner, label))
        claimed_requests.update(kept)
        if (
            runner.online
            and not runner.busy
            and not kept
            and runner.labels & pool_labels
        ):
            free_runners.append(runner)

    waiting = rank_jobs(
        [
            job
            for job in jobs
            if job.status == "queued" and job.request_label not in claimed_requests
        ],
        runs,
        runs_ready_at(jobs),
    )
    routed_waiting = [job for job in waiting if job.request_label]
    assignments = assign_free_runners(routed_waiting, free_runners, pools)
    observed_assignments = []
    if len(routed_waiting) != len(waiting):
        observed_assignments = assign_free_runners(waiting, free_runners, pools)
    return Plan(releases, assignments, waiting, observed_assignments)
