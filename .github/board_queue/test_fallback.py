#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Unit tests for the board queue fallback decisions.

Run from the repository root:
    python3 -m unittest discover -s .github/board_queue
"""

import unittest
from datetime import datetime, timezone

from fallback import dispatcher_healthy, plan_recovery, stranded_board_jobs

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def step(status, conclusion=None, completed_at=None):
    return {"status": status, "conclusion": conclusion, "completed_at": completed_at}


class HealthTest(unittest.TestCase):
    def test_running_dispatcher_is_healthy(self):
        self.assertTrue(dispatcher_healthy([step("in_progress")], NOW))

    def test_recent_success_covers_the_handoff(self):
        # The newest run has not reached its dispatch step yet.
        steps = [None, step("completed", "success", "2026-12-16T11:50:00Z")]
        self.assertTrue(dispatcher_healthy(steps, NOW))

    def test_old_success_is_not_healthy(self):
        steps = [step("completed", "success", "2026-12-16T11:00:00Z")]
        self.assertFalse(dispatcher_healthy(steps, NOW))

    def test_newest_failure_wins_over_older_success(self):
        steps = [
            step("completed", "failure", "2026-12-16T11:59:00Z"),
            step("completed", "success", "2026-12-16T11:55:00Z"),
        ]
        self.assertFalse(dispatcher_healthy(steps, NOW))

    def test_no_dispatcher_runs(self):
        self.assertFalse(dispatcher_healthy([], NOW))


def run(run_id, event="pull_request", pr=None):
    branch = f"gh-readonly-queue/main/pr-{pr}-{'a' * 40}" if pr else "feat/x"
    return {"id": run_id, "event": event, "head_branch": branch}


class RecoveryTest(unittest.TestCase):
    def test_only_queued_jobs_on_request_labels_are_stranded(self):
        jobs = [
            {
                "id": 1,
                "status": "queued",
                "labels": ["hipboard-StrixHalo-7-1-gpu_test"],
            },
            {"id": 2, "status": "in_progress", "labels": ["hipboard-Strix-7-1-acc"]},
            {"id": 3, "status": "queued", "labels": ["StrixHalo"]},
        ]
        self.assertEqual([job["id"] for job in stranded_board_jobs(jobs)], [1])

    def test_pull_request_runs_are_rerun(self):
        plan = plan_recovery([run(1), run(2, event="push")], {}, set())
        self.assertEqual([r["id"] for r in plan.rerun], [1, 2])
        self.assertEqual(plan.cancel, [])
        self.assertIsNone(plan.removed_from_queue)

    def test_run_with_a_running_job_is_deferred(self):
        plan = plan_recovery([run(1), run(2)], {}, {2})
        self.assertEqual([r["id"] for r in plan.rerun], [1])
        self.assertEqual([r["id"] for r in plan.deferred], [2])

    def test_only_the_first_merge_queue_entry_is_removed(self):
        runs = [
            run(10, "merge_group", pr=101),
            run(11, "merge_group", pr=102),
            run(12, "merge_group", pr=103),
        ]
        # Merge-group runs are not deferred even while a job runs.
        plan = plan_recovery(runs, {10: 2, 11: 1}, {11})
        # Run 12 belongs to a superseded merge group; run 11 is first in the
        # queue; run 10 is rebuilt by GitHub once run 11's PR is removed.
        self.assertEqual([r["id"] for r in plan.cancel], [12, 11])
        self.assertEqual(plan.removed_from_queue["id"], 11)
        self.assertEqual(plan.rerun, [])


if __name__ == "__main__":
    unittest.main()
