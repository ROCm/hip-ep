#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Unit tests for placing a pull request after the merge queue entries in progress.

Run from the repository root:
    python3 -m unittest discover -s .github/board_queue
"""

import unittest

from merge_queue_priority import (
    Entry,
    Request,
    entries_to_move,
    move_behind,
    priority_requests,
    prioritize,
)


def queue(*states):
    """Entries #101, #102, ... at positions 1, 2, ... with the given states."""
    return [
        Entry(
            number=100 + position,
            pr_id=f"id{position}",
            head_oid="a" * 40,
            position=position,
            state=state,
        )
        for position, state in enumerate(states, start=1)
    ]


def numbers(entries):
    return None if entries is None else [entry.number for entry in entries]


class EntriesToMoveTest(unittest.TestCase):
    def test_new_pull_request_goes_before_entries_not_started(self):
        entries = queue("AWAITING_CHECKS", "MERGEABLE", "QUEUED", "QUEUED")
        self.assertEqual(numbers(entries_to_move(entries, 200)), [103, 104])

    def test_queued_pull_request_moves_ahead_and_others_keep_their_order(self):
        entries = queue("AWAITING_CHECKS", "QUEUED", "QUEUED", "QUEUED")
        self.assertEqual(numbers(entries_to_move(entries, 103)), [102, 104])

    def test_entries_in_progress_are_never_moved(self):
        entries = queue("AWAITING_CHECKS", "UNMERGEABLE", "LOCKED", "QUEUED")
        self.assertEqual(numbers(entries_to_move(entries, 200)), [104])

    def test_new_pull_request_with_every_entry_in_progress_just_joins(self):
        entries = queue("AWAITING_CHECKS", "AWAITING_CHECKS")
        self.assertEqual(numbers(entries_to_move(entries, 200)), [])

    def test_nothing_to_do_when_already_in_progress(self):
        entries = queue("AWAITING_CHECKS", "QUEUED")
        self.assertIsNone(entries_to_move(entries, 101))

    def test_nothing_to_do_when_already_first_not_started(self):
        entries = queue("AWAITING_CHECKS", "QUEUED", "QUEUED")
        self.assertIsNone(entries_to_move(entries, 102))

    def test_empty_queue(self):
        self.assertEqual(numbers(entries_to_move([], 200)), [])


def labeled(name, login, created_at):
    return {"label": {"name": name}, "actor": {"login": login}, "createdAt": created_at}


class PriorityRequestsTest(unittest.TestCase):
    def test_oldest_request_first_from_the_latest_label_event(self):
        pull_requests = [
            {
                "number": 201,
                "timelineItems": {
                    "nodes": [
                        labeled("mq-priority", "alice", "2026-12-28T10:00:00Z"),
                        labeled("mq-priority", "bob", "2026-12-28T10:20:00Z"),
                    ]
                },
            },
            {
                "number": 202,
                "timelineItems": {
                    "nodes": [
                        labeled("mq-priority", "carol", "2026-12-28T10:10:00Z"),
                        labeled("other", "dave", "2026-12-28T10:30:00Z"),
                    ]
                },
            },
        ]
        self.assertEqual(
            priority_requests(pull_requests),
            [
                Request(202, "carol", "2026-12-28T10:10:00Z"),
                Request(201, "bob", "2026-12-28T10:20:00Z"),
            ],
        )

    def test_pull_request_without_a_label_event_is_skipped(self):
        pull_requests = [{"number": 201, "timelineItems": {"nodes": []}}]
        self.assertEqual(priority_requests(pull_requests), [])


class FakeQueue:
    """A merge queue whose mutations can fail, or take effect and lose their response."""

    def __init__(
        self,
        entries,
        fail_dequeue=(),
        lose_dequeue_response=(),
        fail_enqueue=(),
        fail_reads=0,
    ):
        self.entries_by_id = {entry.pr_id: entry for entry in entries}
        self.queued = [entry.pr_id for entry in entries]
        self.calls = []
        self.fail_dequeue = set(fail_dequeue)
        self.lose_dequeue_response = set(lose_dequeue_response)
        self.fail_enqueue = set(fail_enqueue)
        self.fail_reads = fail_reads

    def entries(self, branch):
        if self.fail_reads:
            self.fail_reads -= 1
            raise RuntimeError("read failed")
        return [self.entries_by_id[pr_id] for pr_id in self.queued]

    def dequeue(self, pr_id):
        self.calls.append(("dequeue", pr_id))
        if pr_id in self.fail_dequeue:
            raise RuntimeError("dequeue failed")
        self.queued.remove(pr_id)
        if pr_id in self.lose_dequeue_response:
            raise RuntimeError("response lost")

    def enqueue(self, pr_id, head_oid):
        self.calls.append(("enqueue", pr_id))
        if pr_id in self.fail_enqueue:
            raise RuntimeError("enqueue failed")
        self.queued.append(pr_id)


class MoveBehindTest(unittest.TestCase):
    def test_dequeues_from_the_back_and_enqueues_in_order(self):
        entries = queue("QUEUED", "QUEUED", "QUEUED")
        fake = FakeQueue(entries)
        result = move_behind(fake, "main", entries)
        self.assertEqual(result.not_restored, [])
        self.assertIsNone(result.error)
        self.assertEqual(
            fake.calls,
            [
                ("dequeue", "id3"),
                ("dequeue", "id2"),
                ("dequeue", "id1"),
                ("enqueue", "id1"),
                ("enqueue", "id2"),
                ("enqueue", "id3"),
            ],
        )

    def test_dequeued_entries_are_put_back_when_a_dequeue_fails(self):
        entries = queue("QUEUED", "QUEUED", "QUEUED")
        fake = FakeQueue(entries, fail_dequeue={"id1"})
        result = move_behind(fake, "main", entries)
        self.assertEqual(str(result.error), "dequeue failed")
        self.assertEqual(result.not_restored, [])
        self.assertEqual(fake.queued, ["id1", "id2", "id3"])

    def test_dequeue_whose_response_is_lost_is_put_back(self):
        entries = queue("QUEUED", "QUEUED", "QUEUED")
        fake = FakeQueue(entries, lose_dequeue_response={"id2"})
        result = move_behind(fake, "main", entries)
        self.assertEqual(str(result.error), "response lost")
        self.assertEqual(result.not_restored, [])
        self.assertEqual(fake.queued, ["id1", "id2", "id3"])

    def test_every_attempted_entry_is_enqueued_when_the_queue_cannot_be_read(self):
        entries = queue("QUEUED", "QUEUED")
        fake = FakeQueue(entries, fail_reads=1)
        result = move_behind(fake, "main", entries)
        self.assertEqual(result.not_restored, [])
        self.assertEqual(fake.queued, ["id1", "id2"])

    def test_entries_that_cannot_be_enqueued_again_are_reported(self):
        entries = queue("QUEUED", "QUEUED")
        fake = FakeQueue(entries, fail_enqueue={"id2"})
        result = move_behind(fake, "main", entries)
        self.assertEqual(numbers(result.not_restored), [102])


class FakeGitHub:
    repo = "ROCm/hip-ep"

    def __init__(self):
        self.comments = []
        self.removed_labels = []

    def get(self, path):
        return {"role_name": "maintain"}

    def post(self, path, body):
        self.comments.append((int(path.split("/")[-2]), body["body"]))

    def request(self, method, url):
        self.removed_labels.append(int(url.split("/")[-3]))


class FakePullRequestQueue(FakeQueue):
    def pull_request(self, number):
        return {"id": "id200", "headRefOid": "b" * 40, "baseRefName": "main"}


class PrioritizeTest(unittest.TestCase):
    def test_dequeue_and_restore_failures_are_reported_and_the_label_removed(self):
        target = Entry(200, "id200", "b" * 40, 0, "QUEUED")
        entries = queue("AWAITING_CHECKS", "QUEUED", "QUEUED")
        fake = FakePullRequestQueue(entries, fail_dequeue={"id2"}, fail_enqueue={"id3"})
        fake.entries_by_id["id200"] = target
        github = FakeGitHub()

        status = prioritize(github, fake, Request(200, "alice", ""), dry_run=False)

        self.assertEqual(status, 1)
        self.assertEqual(github.removed_labels, [200])
        self.assertEqual([number for number, _ in github.comments], [103, 200])
        self.assertIn("Please add it to the merge queue again", github.comments[0][1])
        self.assertIn("dequeue failed", github.comments[1][1])
        self.assertIn("Could not add back: #103", github.comments[1][1])


if __name__ == "__main__":
    unittest.main()
