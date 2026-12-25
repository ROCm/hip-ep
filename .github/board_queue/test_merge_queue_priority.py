#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Unit tests for placing a pull request after the merge queue entries in progress.

Run from the repository root:
    python3 -m unittest discover -s .github/board_queue
"""

import unittest

from merge_queue_priority import Entry, entries_to_move, move_behind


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


class FakeQueue:
    def __init__(self, fail_dequeue=(), fail_enqueue=()):
        self.calls = []
        self.fail_dequeue = set(fail_dequeue)
        self.fail_enqueue = set(fail_enqueue)

    def dequeue(self, pr_id):
        if pr_id in self.fail_dequeue:
            raise RuntimeError("dequeue failed")
        self.calls.append(("dequeue", pr_id))

    def enqueue(self, pr_id, head_oid):
        if pr_id in self.fail_enqueue:
            raise RuntimeError("enqueue failed")
        self.calls.append(("enqueue", pr_id))


class MoveBehindTest(unittest.TestCase):
    def test_dequeues_from_the_back_and_enqueues_in_order(self):
        fake = FakeQueue()
        failed = move_behind(fake, queue("QUEUED", "QUEUED", "QUEUED"))
        self.assertEqual(failed, [])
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
        fake = FakeQueue(fail_dequeue={"id1"})
        with self.assertRaises(RuntimeError):
            move_behind(fake, queue("QUEUED", "QUEUED", "QUEUED"))
        self.assertEqual(
            fake.calls,
            [
                ("dequeue", "id3"),
                ("dequeue", "id2"),
                ("enqueue", "id2"),
                ("enqueue", "id3"),
            ],
        )

    def test_entries_that_cannot_be_enqueued_again_are_reported(self):
        fake = FakeQueue(fail_enqueue={"id2"})
        failed = move_behind(fake, queue("QUEUED", "QUEUED"))
        self.assertEqual(numbers(failed), [102])


if __name__ == "__main__":
    unittest.main()
