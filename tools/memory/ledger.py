#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Reconstruct live buffers and driver reservations from MEMORY trace records."""

import argparse
import collections
import csv
import json
from pathlib import Path


def records(lines):
    for line in lines:
        if "[MEMORY] " not in line:
            continue
        fields = dict(
            word.split("=", 1) for word in line.split("[MEMORY] ", 1)[1].split()
        )
        for name in ("time_ns", "bytes", "index", "device", "tokens"):
            fields[name] = int(
                fields.get(name, -1 if name in ("index", "device", "tokens") else 0)
            )
        yield fields


class Ledger:
    """Separate maps: an arena reservation may share its first child's pointer."""

    def __init__(self):
        self.live = {}
        self.reserved = {}
        self.totals = collections.Counter()
        self.peaks = collections.Counter()
        self.issues = []
        self.failures = []
        self.operations = {}
        self.timeline = []
        self.marks = []

    @staticmethod
    def bucket(record):
        # Arena suballocations are live device buffers, but do not independently
        # reserve VRAM. Pinned host pages must never enter the device stack.
        kind = "device" if record["backing"] == "arena" else record["backing"]
        return kind, record["category"]

    def add(self, table, metric, key, record):
        if key in table:
            self.issues.append(f"duplicate {metric}: {key}")
            return
        table[key] = record.copy()
        kind, category = self.bucket(record)
        self.totals[metric, kind, category] += record["bytes"]

    def remove(self, table, metric, key, required=True):
        old = table.pop(key, None)
        if old is None:
            if required:
                self.issues.append(f"unmatched {metric} release: {key}")
            return
        kind, category = self.bucket(old)
        self.totals[metric, kind, category] -= old["bytes"]

    def apply(self, record):
        key = record.get("owner"), record.get("ptr")
        action = record["action"]
        if action == "reserve":
            self.add(self.reserved, "reserved", key, record)
        elif action == "alloc":
            self.add(self.live, "live", key, record)
        elif action == "free":
            self.remove(self.live, "live", key)
        elif action == "release":
            # Allocator destruction can release a still-checked-out buffer.
            self.remove(self.live, "live", key, required=False)
            self.remove(self.reserved, "reserved", key)
        elif action == "oom":
            self.failures.append(
                {
                    **record,
                    "last_op": self.operations.get(record.get("owner")),
                    "totals": {"/".join(k): v for k, v in sorted(self.totals.items())},
                }
            )
        elif action == "op":
            self.operations[record.get("owner")] = record
            return
        elif action == "mark":
            self.marks.append(record)
        else:
            self.issues.append(f"unknown action: {action}")
            return
        snapshot = dict(self.totals)
        for metric in ("live", "reserved"):
            for kind in ("device", "pinned"):
                total = sum(
                    v for (m, k, _), v in snapshot.items() if (m, k) == (metric, kind)
                )
                self.peaks[f"{metric}_{kind}"] = max(
                    self.peaks[f"{metric}_{kind}"], total
                )
        self.timeline.append((record, snapshot))

    def summary(self):
        def flatten(values):
            return {"/".join(k): v for k, v in sorted(values.items())}

        return {
            "peak_bytes": dict(self.peaks),
            "final_bytes": flatten(self.totals),
            "outstanding_live": list(self.live.values()),
            "outstanding_reservations": list(self.reserved.values()),
            "failures": self.failures,
            "issues": self.issues,
            "marks": [
                {**r, "totals": flatten(t)}
                for r, t in self.timeline
                if r["action"] == "mark"
            ],
            "coverage": "Instrumented runtime-state helpers, QMoE expert cache and HIP EP ORT allocator; excludes other raw runtime allocations, driver/library internals and other EP allocators. Values describe retained buffers, not per-kernel liveness.",
        }


def analyze(lines):
    ledger = Ledger()
    # Clock reads precede stdio locking; concurrent threads can print out of order.
    for record in sorted(records(lines), key=lambda r: r["time_ns"]):
        ledger.apply(record)
    return ledger


def write_outputs(ledger, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(
        json.dumps(ledger.summary(), indent=2) + "\n", encoding="utf-8"
    )
    columns = sorted(ledger.totals)
    start = ledger.timeline[0][0]["time_ns"] if ledger.timeline else 0
    with (directory / "timeline.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["time_ns", "elapsed_s", "action", "category"]
            + ["/".join(k) for k in columns]
        )
        for record, totals in ledger.timeline:
            writer.writerow(
                [
                    record["time_ns"],
                    (record["time_ns"] - start) / 1e9,
                    record["action"],
                    record["category"],
                ]
                + [totals.get(k, 0) for k in columns]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as stream:
        ledger = analyze(stream)
    write_outputs(ledger, args.out)
    print(
        json.dumps(
            {
                "peaks": dict(ledger.peaks),
                "failures": len(ledger.failures),
                "issues": len(ledger.issues),
            }
        )
    )


if __name__ == "__main__":
    main()
