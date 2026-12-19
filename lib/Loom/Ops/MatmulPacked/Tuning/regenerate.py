#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Regenerate the shipped schedule tables from tuning/sources (see README.md).

Each table holds one format-blind schedule per output policy: groups keyed by
(N, K) whose ranges every encoding the recipes decode uses.

  gfx1151.lut.json: FP32 from the T40 timings (measured with Q4_K weights),
      generated with the per-band noise thresholds, midpoint row-count
      ranges (schedule_interpolate.py) and the midpoint and forward margins.
      FP16 keeps the built-in schedule.
  gfx1201.lut.json: FP32 from the T41 timings (Q4_K weights; the corpus
      row counts plus M = 2 to 14), with their noise thresholds, midpoint
      ranges and the midpoint and forward margins. FP16 keeps the built-in
      schedule until it is regenerated with ranges and scored.

--check compares instead of writing and fails when a shipped table is out of
date.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

TUNING = Path(__file__).resolve().parent
sys.path.insert(0, str(TUNING.parents[2] / "Schedules"))

from schedule_generate import NoiseBands, generate, read_lines, read_measurements  # noqa: E402
from schedule_table import (  # noqa: E402
    F32_POLICY,
    POLICY,
    SCHEMA_VERSION,
    dump_table,
    read_tables,
)

SOURCES = TUNING / "sources"
# T40 FP32 winner and default repeats, nearest-rank p95 of the run-to-run
# change, below and from M = 16.
T40_BANDS = NoiseBands(epsilons=[0.0332, 0.05], edges=[16])
# One margin rule for both processors, chosen on the T41 corpus timings
# (README.md): narrow wins serve only their own M and shape.
MIDPOINT_MARGIN = 0.15
FORWARD_MARGIN = 0.4
# T41 FP32 default repeat, nearest-rank p95 as for T40. Below M = 16 the row
# kernel is bimodal across the rotated weight copies, hence the large threshold.
T41_BANDS = NoiseBands(epsilons=[0.3568, 0.0519], edges=[16])
# The weights each source's timings were measured with.
MEASURED_WITH = "q4_K"


def _read(name):
    return json.loads((SOURCES / name).read_text())


def _sha256(name):
    """SHA-256 of a source's content; a .gz source is hashed uncompressed, so
    the table provenance does not depend on the compression."""
    path = SOURCES / name
    data = (
        gzip.decompress(path.read_bytes())
        if path.suffix == ".gz"
        else path.read_bytes()
    )
    return hashlib.sha256(data).hexdigest()


def _finish(target, provenance, policies):
    table = {
        "schema_version": SCHEMA_VERSION,
        "target": target,
        "provenance": provenance,
        "policies": policies,
    }
    text = dump_table(table)
    read_tables(text.encode(), target)
    return text


EMPTY = {"configs": [], "groups": []}


def gfx1151():
    timings = SOURCES / "gfx1151-q4_K-f32-t40.jsonl.gz"
    measured, defaults = read_measurements(read_lines(timings))
    f32 = json.loads(
        generate(
            "gfx1151",
            {},
            measured,
            defaults,
            T40_BANDS,
            m_rule="midpoint",
            forward_margin=FORWARD_MARGIN,
            midpoint_margin=MIDPOINT_MARGIN,
        )
    )["policies"][F32_POLICY]
    provenance = {
        "f16": "built-in schedule only",
        "f32": {
            "measured_with": MEASURED_WITH,
            "source": _read("gfx1151-q4_K-f32-t40.provenance.json"),
            "source_sha256": _sha256(timings.name),
            "generated": "schedule_generate.py --epsilon 0.0332 0.05 --band-edges 16 "
            "--m-rule midpoint --midpoint-margin 0.15 --forward-margin 0.4",
        },
    }
    return _finish("gfx1151", provenance, {POLICY: EMPTY, F32_POLICY: f32})


def gfx1201():
    provenance = {}
    timings = SOURCES / "gfx1201-q4_K-f32-t41.jsonl.gz"
    measured, defaults = read_measurements(read_lines(timings))
    f32 = json.loads(
        generate(
            "gfx1201",
            {},
            measured,
            defaults,
            T41_BANDS,
            m_rule="midpoint",
            forward_margin=FORWARD_MARGIN,
            midpoint_margin=MIDPOINT_MARGIN,
        )
    )["policies"][F32_POLICY]
    provenance["f32"] = {
        "measured_with": MEASURED_WITH,
        "source": _read("gfx1201-q4_K-f32-t41.provenance.json"),
        "source_sha256": _sha256(timings.name),
        "generated": "schedule_generate.py --epsilon 0.3568 0.0519 --band-edges 16 "
        "--m-rule midpoint --midpoint-margin 0.15 --forward-margin 0.4",
    }
    return _finish("gfx1201", provenance, {POLICY: EMPTY, F32_POLICY: f32})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = []
    for processor, build in (("gfx1151", gfx1151), ("gfx1201", gfx1201)):
        path = TUNING / f"{processor}.lut.json"
        text = build()
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(path.name)
        else:
            path.write_text(text)
    if stale:
        raise SystemExit(f"out of date, run tuning/regenerate.py: {', '.join(stale)}")
    print("schedule tables: " + ("up to date" if args.check else "written"))


if __name__ == "__main__":
    main()
