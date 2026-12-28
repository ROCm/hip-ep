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

The label is the request: each run handles every open pull request that has
the label, oldest request first, and removes the label once the request is
handled. A request whose run was replaced or failed is handled by a later run.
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
PRIORITY_REQUESTS_QUERY = """
query($owner: String!, $name: String!, $label: String!) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, labels: [$label], first: 100) {
      nodes {
        number
        timelineItems(itemTypes: [LABELED_EVENT], last: 100) {
          nodes { ... on LabeledEvent { createdAt actor { login } label { name } } }
        }
      }
    }
  }
}
"""


@dataclass(frozen=True)
class Entry:
    number: int
    pr_id: str
    head_oid: str
    position: int
    state: str


@dataclass(frozen=True)
class Request:
    number: int
    requested_by: str
    requested_at: str


@dataclass(frozen=True)
class MoveResult:
    not_restored: list[Entry]
    error: Exception | None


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


def priority_requests(pull_requests: list[dict]) -> list[Request]:
    """Return one request per labeled pull request, oldest first.

    A request comes from the latest event that added the label, so its actor
    is the one whose role is checked.
    """
    requests = []
    for pull_request in pull_requests:
        events = [
            event
            for event in pull_request["timelineItems"]["nodes"]
            if event["label"]["name"] == LABEL
        ]
        if not events:
            print(
                f"::warning::#{pull_request['number']} has the {LABEL} label,"
                " but the event that added it was not found; skipping it."
            )
            continue
        latest = max(events, key=lambda event: event["createdAt"])
        actor = latest["actor"]["login"] if latest["actor"] else "ghost"
        requests.append(Request(pull_request["number"], actor, latest["createdAt"]))
    return sorted(requests, key=lambda request: request.requested_at)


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
        data = with_retries(self.github.graphql, MERGE_QUEUE_QUERY, variables)
        queue = data["repository"]["mergeQueue"]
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

    def priority_requests(self) -> list[Request]:
        variables = {"owner": self.owner, "name": self.name, "label": LABEL}
        data = self.github.graphql(PRIORITY_REQUESTS_QUERY, variables)
        return priority_requests(data["repository"]["pullRequests"]["nodes"])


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


def missing_from_queue(
    queue: MergeQueue, branch: str, entries: list[Entry]
) -> list[Entry]:
    """Return the entries that are not in the merge queue now.

    If the queue cannot be read, every entry counts as missing.
    """
    try:
        queued = {entry.number for entry in queue.entries(branch)}
    except Exception as error:
        print(f"::warning::Could not read the merge queue: {error}")
        return list(entries)
    return [entry for entry in entries if entry.number not in queued]


def move_behind(queue: MergeQueue, branch: str, moving: list[Entry]) -> MoveResult:
    """Dequeue the entries, then enqueue them again in order.

    A dequeue can take effect even when its response is lost, so the live
    queue decides which entries to enqueue again. Whatever happens, every
    entry this function tried to dequeue that is out of the queue is enqueued
    again. Returns the entries still out of the queue and the dequeue error.
    """
    attempted = []
    error = None
    try:
        # From the back, so the entries that stay never change order.
        for entry in reversed(moving):
            attempted.insert(0, entry)
            queue.dequeue(entry.pr_id)
    except Exception as dequeue_error:
        error = dequeue_error
        print(f"::error::Could not dequeue #{attempted[0].number}: {dequeue_error}")
    for entry in missing_from_queue(queue, branch, attempted):
        try:
            queue.enqueue(entry.pr_id, entry.head_oid)
        except Exception as enqueue_error:
            print(f"::error::Could not enqueue #{entry.number} again: {enqueue_error}")
    return MoveResult(missing_from_queue(queue, branch, attempted), error)


def prioritize(
    github: GitHub, queue: MergeQueue, request: Request, dry_run: bool
) -> int:
    number = request.number
    requested_by = request.requested_by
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

    result = move_behind(queue, pr["baseRefName"], moving)
    for entry in result.not_restored:
        comment(
            github,
            entry.number,
            f"#{number} was moved ahead of this pull request in the merge queue (`{LABEL}`),"
            " but this pull request could not be added back. Please add it to the merge queue again.",
        )
    if result.error is None:
        moved = ", ".join(f"#{entry.number}" for entry in moving) or "none"
        summary = (
            f"placed after the {started} merge queue entries already in progress,"
            f" which keep running. Moved behind it in their original order: {moved}."
        )
    else:
        summary = (
            f"could not move every waiting entry behind this pull request ({result.error})."
            " The entries already taken out of the queue were added back in their original order."
        )
    if result.not_restored:
        not_restored = ", ".join(f"#{entry.number}" for entry in result.not_restored)
        summary += f" Could not add back: {not_restored}."
    remove_label(github, number)
    comment(github, number, f"`{LABEL}` (requested by @{requested_by}): {summary}")
    return 1 if result.error or result.not_restored else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without changing anything.",
    )
    args = parser.parse_args()
    github = GitHub(os.environ["GITHUB_TOKEN"], args.repo)
    queue = MergeQueue(github)
    failures = 0
    for request in queue.priority_requests():
        print(f"::group::#{request.number}, requested by @{request.requested_by}")
        try:
            failures += prioritize(github, queue, request, args.dry_run)
        except Exception as error:
            print(
                f"::error::#{request.number}: {error}. The label stays, so a later"
                " run tries again."
            )
            failures += 1
        print("::endgroup::")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
