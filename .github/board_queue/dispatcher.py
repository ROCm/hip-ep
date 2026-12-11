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
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import scheduler

API_URL = os.environ.get("GITHUB_API_URL", "https://api.github.com")
GRAPHQL_URL = os.environ.get("GITHUB_GRAPHQL_URL", f"{API_URL}/graphql")
PAGE_SIZE = 100
FETCH_WORKERS = 8
MERGE_QUEUE_QUERY = """
query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) {
    mergeQueue(branch: $branch) {
      entries(first: 100) {
        nodes { position headCommit { oid } pullRequest { number } }
      }
    }
  }
}
"""


class GitHub:
    """Minimal GitHub REST and GraphQL client.

    GET responses are cached by ETag. A conditional request answered with
    304 does not count against the rate limit, which keeps polling every run's
    jobs affordable.
    """

    def __init__(self, token: str, repo: str):
        self.token = token
        self.repo = repo
        self.etag_cache: dict[str, tuple[str, object]] = {}
        self.urls_used: set[str] = set()

    def request(self, method: str, url: str, body=None, etag: str | None = None):
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if etag:
            headers["If-None-Match"] = etag
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
            response_etag = response.headers.get("ETag")
        return response_etag, json.loads(payload) if payload else None

    def get(self, path: str):
        url = f"{API_URL}{path}"
        self.urls_used.add(url)
        cached = self.etag_cache.get(url)
        try:
            etag, data = self.request("GET", url, etag=cached[0] if cached else None)
        except urllib.error.HTTPError as error:
            if error.code == 304 and cached:
                return cached[1]
            raise
        if etag:
            self.etag_cache[url] = (etag, data)
        return data

    def get_all(self, path: str, key: str) -> list:
        separator = "&" if "?" in path else "?"
        items = []
        page = 1
        while True:
            batch = self.get(f"{path}{separator}per_page={PAGE_SIZE}&page={page}")[key]
            items.extend(batch)
            if len(batch) < PAGE_SIZE:
                return items
            page += 1

    def forget_unused_cache_entries(self):
        """Drop cached responses not requested since the last call."""
        self.etag_cache = {
            url: entry
            for url, entry in self.etag_cache.items()
            if url in self.urls_used
        }
        self.urls_used = set()

    def graphql(self, query: str, variables: dict) -> dict:
        _, result = self.request(
            "POST", GRAPHQL_URL, {"query": query, "variables": variables}
        )
        if result.get("errors"):
            raise RuntimeError(f"GraphQL errors: {result['errors']}")
        return result["data"]

    def add_runner_label(self, runner_id: int, label: str):
        url = f"{API_URL}/repos/{self.repo}/actions/runners/{runner_id}/labels"
        self.request("POST", url, {"labels": [label]})

    def remove_runner_label(self, runner_id: int, label: str):
        quoted = urllib.parse.quote(label, safe="")
        url = f"{API_URL}/repos/{self.repo}/actions/runners/{runner_id}/labels/{quoted}"
        try:
            self.request("DELETE", url)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise


def merge_queue_positions(github: GitHub, runs: list[dict]) -> dict[int, int]:
    """Return run ID -> merge queue position for runs of current queue entries.

    A merge-group run whose PR and head commit no longer match an entry of
    the queue belongs to a superseded group and gets no position.
    """
    owner, name = github.repo.split("/")
    entries_by_base: dict[str, dict[tuple[int, str], int]] = {}
    positions = {}
    for run in runs:
        if run["event"] != "merge_group":
            continue
        entry = scheduler.merge_queue_entry_of(run["head_branch"])
        if entry is None:
            continue
        base, pr_number = entry
        if base not in entries_by_base:
            data = github.graphql(
                MERGE_QUEUE_QUERY, {"owner": owner, "name": name, "branch": base}
            )
            queue = data["repository"]["mergeQueue"]
            nodes = queue["entries"]["nodes"] if queue else []
            entries = {}
            for node in nodes:
                if node["headCommit"]:
                    key = (node["pullRequest"]["number"], node["headCommit"]["oid"])
                    entries[key] = node["position"]
            entries_by_base[base] = entries
        position = entries_by_base[base].get((pr_number, run["head_sha"]))
        if position is not None:
            positions[run["id"]] = position
    return positions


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

    active_runs = {}
    for status in ("queued", "in_progress"):
        path = f"/repos/{github.repo}/actions/runs?status={status}"
        for run in github.get_all(path, "workflow_runs"):
            active_runs[run["id"]] = run

    def fetch_jobs(run_id: int) -> list:
        return github.get_all(
            f"/repos/{github.repo}/actions/runs/{run_id}/jobs?filter=latest", "jobs"
        )

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as executor:
        jobs_by_run = dict(zip(active_runs, executor.map(fetch_jobs, active_runs)))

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
        except Exception:
            print("::warning::Board queue cycle failed; retrying next cycle.")
            traceback.print_exc()
        else:
            if report != last_report:
                print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                print(report, flush=True)
                last_report = report
        if time.monotonic() + args.interval_seconds >= deadline:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    sys.exit(main())
