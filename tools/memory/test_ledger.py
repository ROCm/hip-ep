#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Accounting contracts independent of a GPU, HIP, or a model."""

import unittest

from ledger import Ledger, analyze


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger()
        self.clock = 0

    def event(
        self,
        action,
        ptr="0x1",
        size=0,
        category="pool",
        backing="device",
        owner="session",
    ):
        self.clock += 1
        self.ledger.apply(
            dict(
                time_ns=self.clock,
                action=action,
                ptr=ptr,
                bytes=size,
                category=category,
                backing=backing,
                owner=owner,
            )
        )

    def test_arena_capacity_is_not_counted_twice(self):
        self.event("reserve", size=128, category="arena")
        self.event("alloc", size=64, backing="arena")
        self.assertEqual(self.ledger.peaks["reserved_device"], 128)
        self.assertEqual(self.ledger.peaks["live_device"], 64)
        self.event("free")
        self.event("release")
        self.assertFalse(self.ledger.issues)
        self.assertTrue(all(v == 0 for v in self.ledger.totals.values()))

    def test_allocator_cache_reuses_capacity_and_tracks_requested_bytes(self):
        self.event("reserve", size=256)
        self.event("alloc", size=150)
        self.event("free")
        self.assertEqual(sum(self.ledger.totals.values()), 256)
        self.event("alloc", size=200)
        self.assertEqual(self.ledger.peaks["reserved_device"], 256)
        self.assertEqual(self.ledger.peaks["live_device"], 200)
        self.event("release")  # allocator destruction, including a live buffer
        self.assertFalse(self.ledger.live)
        self.assertFalse(self.ledger.reserved)
        self.assertFalse(self.ledger.issues)

    def test_pinned_memory_and_failed_allocations_do_not_inflate_vram(self):
        self.event("reserve", size=1000, backing="pinned")
        self.event("alloc", size=900, backing="pinned")
        self.event("oom", size=2000)
        self.assertEqual(self.ledger.peaks["reserved_device"], 0)
        self.assertEqual(self.ledger.peaks["live_pinned"], 900)
        self.assertEqual(len(self.ledger.failures), 1)

    def test_pointer_reuse_across_categories_and_owners(self):
        self.event("reserve", size=30)
        self.event("release")
        self.event("reserve", size=40, category="scratch")
        self.event("reserve", size=20, owner="other")
        self.assertEqual(self.ledger.peaks["reserved_device"], 60)
        self.assertFalse(self.ledger.issues)

    def test_bad_or_incomplete_trace_is_reported(self):
        self.event("free")
        self.event("reserve", size=10)
        self.event("reserve", size=10)
        self.assertEqual(len(self.ledger.issues), 2)

    def test_interleaved_output_is_sorted_by_clock(self):
        def line(t, action, size):
            return f"[MEMORY] time_ns={t} action={action} owner=s category=c backing=device ptr=0x1 bytes={size}\n"

        ledger = analyze(
            ["other debug output\n", line(2, "release", 0), line(1, "reserve", 10)]
        )
        self.assertFalse(ledger.issues)
        self.assertEqual(ledger.peaks["reserved_device"], 10)

    def test_failure_uses_last_operation_for_its_owner(self):
        self.ledger.apply(
            dict(time_ns=1, action="op", owner="a", tokens=18367, index=0)
        )
        self.ledger.apply(dict(time_ns=2, action="op", owner="b", tokens=1, index=7))
        self.event("oom", owner="a", size=100)
        self.event("oom", owner="allocator", size=200)
        self.assertEqual(self.ledger.failures[0]["last_op"]["tokens"], 18367)
        self.assertIsNone(self.ledger.failures[1]["last_op"])

    def test_phase_snapshot_preserves_earlier_totals(self):
        self.event("reserve", size=256)
        self.event("mark", category="loaded", backing="none")
        self.event("release")
        summary = self.ledger.summary()
        self.assertEqual(summary["marks"][0]["totals"]["reserved/device/pool"], 256)
        self.assertEqual(summary["final_bytes"]["reserved/device/pool"], 0)


if __name__ == "__main__":
    unittest.main()
