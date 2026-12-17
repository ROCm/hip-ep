#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GitHub REST and GraphQL access shared by the board queue scripts."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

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
        # Expiry date GitHub reports for a token that has one, such as a
        # fine-grained personal access token: "2027-01-10 00:00:00 UTC".
        self.token_expiration: str | None = None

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
            expiration = response.headers.get("GitHub-Authentication-Token-Expiration")
        if expiration:
            self.token_expiration = expiration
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

    def post(self, path: str, body=None):
        return self.request("POST", f"{API_URL}{path}", body)[1]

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


def is_credential_error(error: Exception) -> bool:
    """Return True for an error that retrying with the same credentials cannot fix.

    That is a 401, or a 403 that is not a rate limit: an exhausted primary
    limit reports no remaining requests, and a secondary limit asks to retry
    after a delay.
    """
    if not isinstance(error, urllib.error.HTTPError):
        return False
    if error.code == 401:
        return True
    rate_limited = (
        error.headers.get("X-RateLimit-Remaining") == "0"
        or error.headers.get("Retry-After") is not None
    )
    return error.code == 403 and not rate_limited


def fetch_active_runs(github: GitHub) -> tuple[dict[int, dict], dict[int, list]]:
    """Return the queued and in-progress runs, and the latest-attempt jobs of each."""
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
    return active_runs, jobs_by_run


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
