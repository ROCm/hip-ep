#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Move a pull request to just after the merge queue entries already in progress.

GitHub's "jump" puts a pull request at the front of the merge queue. With the
ALLGREEN grouping strategy every entry's merge group contains the entries
ahead of it, so a jump invalidates every group that is building and testing,
and all of them start over. This script instead places the pull request
right after the last entry whose checks have started:

1. Enqueue the pull request at the back of the queue if it is not queued yet.
   GitHub rejects it here if it cannot be merged, before anything else moves.
2. Dequeue every other entry that has not started (state QUEUED).
3. Enqueue them again in their original order, behind the pull request.

Entries whose checks have started keep their groups and are not restarted.
The entries moved in steps 2 and 3 had not started, so moving them discards
no work. Re-enqueueing must use a GitHub App or personal token: a merge group
created with the workflow's GITHUB_TOKEN would not trigger any workflow.
See docs/ci-merge-queue-priority.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.parse
from dataclasses import dataclass

from github_client import API_URL, GitHub

LABEL = "mq-priority"
ALLOWED_ROLES = ("admin", "maintain")
RETRIES = 3
RETRY_DELAY_SECONDS = 10

PULL_REQUEST_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      id number state isDraft headRefOid baseRefName
    }
  }
}
"""
MERGE_QUEUE_QUERY = """
query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) {
    mergeQueue(branch: $branch) {
      entries(first: 100) {
        nodes { position state pullRequest { id number headRefOid } }
      }
    }
  }
}
"""
ENQUEUE_MUTATION = """
mutation($id: ID!, $headOid: GitObjectID) {
  enqueuePullRequest(input: {pullRequestId: $id, expectedHeadOid: $headOid}) {
    mergeQueueEntry { position }
  }
}
"""
DEQUEUE_MUTATION = """
mutation($id: ID!) {
  dequeuePullRequest(input: {id: $id}) { mergeQueueEntry { position } }
}
"""


@dataclass(frozen=True)
class Entry:
    number: int
    pr_id: str
    head_oid: str
    position: int
    state: str


def entries_to_move(entries: list[Entry], target_number: int) -> list[Entry] | None:
    """Return the entries to re-enqueue behind the target, in queue order.

    None means there is nothing to do: the target's checks have already
    started, or it is already the first entry that has not started. An
    entry that has started is never moved. Every other entry that has not
    started is moved, including those behind the target, so that their
    relative order is kept.
    """
    waiting = sorted(
        (entry for entry in entries if entry.state == "QUEUED"),
        key=lambda entry: entry.position,
    )
    target = next((entry for entry in entries if entry.number == target_number), None)
    if target is not None and (target.state != "QUEUED" or waiting[0] == target):
        return None
    return [entry for entry in waiting if entry.number != target_number]


def with_retries(action, *args):
    for attempt in range(RETRIES):
        try:
            return action(*args)
        except (urllib.error.URLError, RuntimeError):
            if attempt == RETRIES - 1:
                raise
            time.sleep(RETRY_DELAY_SECONDS)


class MergeQueue:
    def __init__(self, github: GitHub):
        self.github = github
        self.owner, self.name = github.repo.split("/")

    def pull_request(self, number: int) -> dict:
        variables = {"owner": self.owner, "name": self.name, "number": number}
        return self.github.graphql(PULL_REQUEST_QUERY, variables)["repository"][
            "pullRequest"
        ]

    def entries(self, branch: str) -> list[Entry]:
        variables = {"owner": self.owner, "name": self.name, "branch": branch}
        queue = self.github.graphql(MERGE_QUEUE_QUERY, variables)["repository"][
            "mergeQueue"
        ]
        nodes = queue["entries"]["nodes"] if queue else []
        return [
            Entry(
                number=node["pullRequest"]["number"],
                pr_id=node["pullRequest"]["id"],
                head_oid=node["pullRequest"]["headRefOid"],
                position=node["position"],
                state=node["state"],
            )
            for node in nodes
        ]

    def enqueue(self, pr_id: str, head_oid: str):
        with_retries(
            self.github.graphql, ENQUEUE_MUTATION, {"id": pr_id, "headOid": head_oid}
        )

    def dequeue(self, pr_id: str):
        with_retries(self.github.graphql, DEQUEUE_MUTATION, {"id": pr_id})


def comment(github: GitHub, number: int, body: str):
    github.post(f"/repos/{github.repo}/issues/{number}/comments", {"body": body})


def remove_label(github: GitHub, number: int):
    label = urllib.parse.quote(LABEL, safe="")
    try:
        github.request(
            "DELETE", f"{API_URL}/repos/{github.repo}/issues/{number}/labels/{label}"
        )
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise


def role_of(github: GitHub, user: str) -> str:
    path = f"/repos/{github.repo}/collaborators/{urllib.parse.quote(user)}/permission"
    return github.get(path)["role_name"]


def move_behind(queue: MergeQueue, moving: list[Entry]) -> list[Entry]:
    """Dequeue the entries, then enqueue them again in order.

    Returns the entries that could not be enqueued again. Whatever happens
    while dequeuing, every entry already dequeued is enqueued again.
    """
    dequeued = []
    try:
        # From the back, so the entries that stay never change order.
        for entry in reversed(moving):
            queue.dequeue(entry.pr_id)
            dequeued.insert(0, entry)
    finally:
        failed = []
        for entry in dequeued:
            try:
                queue.enqueue(entry.pr_id, entry.head_oid)
            except Exception as error:
                print(f"::error::Could not enqueue #{entry.number} again: {error}")
                failed.append(entry)
    return failed


def prioritize(github: GitHub, number: int, requested_by: str, dry_run: bool) -> int:
    role = role_of(github, requested_by)
    if role not in ALLOWED_ROLES:
        print(
            f"::error::@{requested_by} has role {role}; {LABEL} needs {' or '.join(ALLOWED_ROLES)}."
        )
        if not dry_run:
            remove_label(github, number)
            comment(
                github,
                number,
                f"@{requested_by} `{LABEL}` is limited to repository maintainers and admins;"
                " the merge queue was not changed.",
            )
        return 1

    queue = MergeQueue(github)
    pr = queue.pull_request(number)
    entries = queue.entries(pr["baseRefName"])
    moving = entries_to_move(entries, number)
    started = sum(1 for entry in entries if entry.state != "QUEUED")
    queued = any(entry.number == number for entry in entries)
    if moving is None:
        print(f"#{number} is already being tested or next in the queue; nothing to do.")
    else:
        print(
            f"Entries already in progress: {started}; entries to move behind #{number}:"
            f" {[entry.number for entry in moving]}"
        )
    if dry_run:
        return 0

    if moving is None:
        remove_label(github, number)
        comment(
            github,
            number,
            f"`{LABEL}`: nothing to do, this pull request is already next in the merge queue or being tested.",
        )
        return 0
    if not queued:
        try:
            queue.enqueue(pr["id"], pr["headRefOid"])
        except Exception as error:
            remove_label(github, number)
            comment(
                github,
                number,
                f"`{LABEL}`: GitHub did not accept this pull request into the merge queue,"
                f" so the queue was not changed: {error}",
            )
            return 1

    failed = move_behind(queue, moving)
    for entry in failed:
        comment(
            github,
            entry.number,
            f"#{number} was moved ahead of this pull request in the merge queue (`{LABEL}`),"
            " but this pull request could not be added back. Please add it to the merge queue again.",
        )
    moved = ", ".join(f"#{entry.number}" for entry in moving) or "none"
    remove_label(github, number)
    comment(
        github,
        number,
        f"`{LABEL}` (requested by @{requested_by}): placed after the {started} merge queue"
        f" entries already in progress, which keep running. Moved behind it in their"
        f" original order: {moved}.",
    )
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--requested-by", required=True)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without changing anything.",
    )
    args = parser.parse_args()
    github = GitHub(os.environ["GITHUB_TOKEN"], args.repo)
    return prioritize(github, args.pr, args.requested_by, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
