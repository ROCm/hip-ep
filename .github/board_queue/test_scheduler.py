#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Unit tests for the board queue scheduling rules.

Run from the repository root:
    python3 -m unittest discover -s .github/board_queue
"""

import unittest

from scheduler import (
    BoardJob,
    Run,
    Runner,
    board_job_from_api,
    load_pools,
    merge_queue_entry_of,
    plan_cycle,
)

POOLS = load_pools(
    {
        "pools": {
            "StrixHalo": ["StrixHalo", "StrixHalo-MQ"],
            "Strix": ["Strix"],
            "GptHalo": ["GptHalo"],
        }
    }
)


def runner(name, pool_label, *, busy=False, online=True, claims=()):
    return Runner(
        id=hash(name) % 100000,
        name=name,
        online=online,
        busy=busy,
        labels=frozenset({"self-hosted", pool_label, *claims}),
    )


def job(job_id, run_id, pool, created_at, status="queued", routed=True):
    label = f"hipboard-{pool}-{run_id}-1-job{job_id}" if routed else None
    return BoardJob(job_id, run_id, f"job{job_id}", status, created_at, pool, label)


def assigned(plan):
    return [(job.job_id, runner.name) for job, runner in plan.assignments]


class RankingTest(unittest.TestCase):
    def test_merge_queue_job_outranks_earlier_ready_job(self):
        jobs = [job(1, 10, "StrixHalo", "T01"), job(2, 20, "StrixHalo", "T05")]
        runs = {10: Run(10, None), 20: Run(20, 3)}
        plan = plan_cycle([runner("board", "StrixHalo")], jobs, runs, POOLS)
        self.assertEqual(assigned(plan), [(2, "board")])

    def test_merge_queue_jobs_follow_queue_position_not_ready_time(self):
        jobs = [job(1, 10, "StrixHalo", "T01"), job(2, 20, "StrixHalo", "T05")]
        runs = {10: Run(10, 2), 20: Run(20, 1)}
        plan = plan_cycle([runner("board", "StrixHalo")], jobs, runs, POOLS)
        self.assertEqual(assigned(plan), [(2, "board")])

    def test_run_keeps_its_place_in_every_pool(self):
        # Run 10 reached board testing first, so its later Strix job still
        # goes ahead of run 20's Strix job that became ready earlier.
        jobs = [
            job(1, 10, "StrixHalo", "T01", status="in_progress"),
            job(2, 20, "Strix", "T03"),
            job(3, 10, "Strix", "T05"),
        ]
        runs = {10: Run(10, None), 20: Run(20, None)}
        plan = plan_cycle([runner("strix", "Strix")], jobs, runs, POOLS)
        self.assertEqual(assigned(plan), [(3, "strix")])

    def test_later_job_uses_board_while_earlier_one_is_not_ready(self):
        # The run at queue position 1 has no board job yet. Its board is not
        # held back, so position 2 takes it.
        jobs = [job(2, 20, "StrixHalo", "T05")]
        runs = {20: Run(20, 2)}
        plan = plan_cycle([runner("board", "StrixHalo")], jobs, runs, POOLS)
        self.assertEqual(assigned(plan), [(2, "board")])


class PoolTest(unittest.TestCase):
    def test_runner_goes_only_to_jobs_of_its_pool(self):
        jobs = [job(1, 10, "GptHalo", "T01"), job(2, 20, "Strix", "T05")]
        runs = {10: Run(10, None), 20: Run(20, None)}
        plan = plan_cycle([runner("strix", "Strix")], jobs, runs, POOLS)
        self.assertEqual(assigned(plan), [(2, "strix")])

    def test_every_runner_label_of_a_pool_counts(self):
        jobs = [job(1, 10, "StrixHalo", "T01"), job(2, 20, "StrixHalo", "T02")]
        runs = {10: Run(10, None), 20: Run(20, None)}
        runners = [runner("halo-a", "StrixHalo"), runner("halo-mq", "StrixHalo-MQ")]
        plan = plan_cycle(runners, jobs, runs, POOLS)
        self.assertEqual(assigned(plan), [(1, "halo-a"), (2, "halo-mq")])


class ClaimTest(unittest.TestCase):
    def test_finished_claim_is_released_and_runner_reused(self):
        done = job(1, 10, "StrixHalo", "T01", status="completed")
        waiting = job(2, 20, "StrixHalo", "T02")
        board = runner("board", "StrixHalo", claims=[done.request_label])
        runs = {10: Run(10, None), 20: Run(20, None)}
        plan = plan_cycle([board], [done, waiting], runs, POOLS)
        self.assertEqual(plan.releases, [(board, done.request_label)])
        self.assertEqual(assigned(plan), [(2, "board")])

    def test_claim_of_active_job_is_kept(self):
        claimed = job(1, 10, "StrixHalo", "T01")
        waiting = job(2, 20, "StrixHalo", "T02")
        board = runner("board", "StrixHalo", claims=[claimed.request_label])
        runs = {10: Run(10, None), 20: Run(20, None)}
        plan = plan_cycle([board], [claimed, waiting], runs, POOLS)
        self.assertEqual(plan.releases, [])
        self.assertEqual(assigned(plan), [])
        self.assertEqual([j.job_id for j in plan.waiting], [2])

    def test_claim_on_offline_runner_is_released_for_redispatch(self):
        claimed = job(1, 10, "StrixHalo", "T01")
        offline = runner(
            "offline", "StrixHalo", online=False, claims=[claimed.request_label]
        )
        spare = runner("spare", "StrixHalo")
        plan = plan_cycle([offline, spare], [claimed], {10: Run(10, None)}, POOLS)
        self.assertEqual(plan.releases, [(offline, claimed.request_label)])
        self.assertEqual(assigned(plan), [(1, "spare")])

    def test_busy_runner_is_not_assigned(self):
        plan = plan_cycle(
            [runner("board", "StrixHalo", busy=True)],
            [job(1, 10, "StrixHalo", "T01")],
            {10: Run(10, None)},
            POOLS,
        )
        self.assertEqual(assigned(plan), [])

    def test_direct_label_job_is_only_reported(self):
        legacy = job(1, 10, "StrixHalo", "T01", routed=False)
        plan = plan_cycle(
            [runner("board", "StrixHalo")], [legacy], {10: Run(10, None)}, POOLS
        )
        self.assertEqual(plan.assignments, [])
        self.assertEqual(
            [(j.job_id, r.name) for j, r in plan.observed_assignments], [(1, "board")]
        )


class ParsingTest(unittest.TestCase):
    def test_request_label_selects_pool(self):
        api_job = {
            "id": 5,
            "run_id": 7,
            "name": "gpu_test / test",
            "status": "queued",
            "created_at": "T01",
            "labels": ["hipboard-StrixHalo-7-1-gpu_test"],
        }
        board_job = board_job_from_api(api_job, POOLS)
        self.assertEqual(board_job.pool, "StrixHalo")
        self.assertEqual(board_job.request_label, "hipboard-StrixHalo-7-1-gpu_test")

    def test_pool_label_marks_direct_job(self):
        api_job = {
            "id": 5,
            "run_id": 7,
            "name": "gpu_test / test",
            "status": "queued",
            "created_at": "T01",
            "labels": ["StrixHalo-MQ"],
        }
        board_job = board_job_from_api(api_job, POOLS)
        self.assertEqual(board_job.pool, "StrixHalo")
        self.assertIsNone(board_job.request_label)

    def test_other_jobs_are_ignored(self):
        api_job = {
            "id": 5,
            "run_id": 7,
            "name": "build",
            "status": "queued",
            "created_at": "T01",
            "labels": ["windows-2022"],
        }
        self.assertIsNone(board_job_from_api(api_job, POOLS))

    def test_merge_queue_branch(self):
        branch = "gh-readonly-queue/release/1.0/pr-1580-" + "a" * 40
        self.assertEqual(merge_queue_entry_of(branch), ("release/1.0", 1580))
        self.assertIsNone(merge_queue_entry_of("feat/something"))


if __name__ == "__main__":
    unittest.main()
