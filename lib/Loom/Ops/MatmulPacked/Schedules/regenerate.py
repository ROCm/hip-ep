#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Regenerate the shipped schedule tables from sources/ (see README.md).

Each table holds one format-blind schedule per output policy: groups keyed by
(N, K) whose ranges every encoding the recipes decode uses.

  gfx1151.lut.json: FP32 from the timings of five training encodings
      (Q4_K, IQ2_XXS, Q1_0, IQ1_S, Q6_K), generated with the measured
      per-band noise thresholds, midpoint row-count ranges
      (schedule_interpolate.py), the midpoint and forward margins, and the
      table shipped before as --previous (sources/gfx1151-f32-previous.lut.json):
      an entry stays only where it beats every encoding's built-in schedule
      beyond the noise and no encoding is slower than with the previous
      choice. Below M = 9 every shape keeps the shipped choice. A range is
      forwarded to shapes the table does not list only where its winner beat
      every encoding's built-in schedule by the forward margin. At the row
      counts in sources/gfx1151-f32-keep.jsonl, where diff-timings of eleven
      and then fourteen decoders found the new choice slower in both orders
      on replay, the previous choice stays. FP16 keeps the built-in schedule.
  gfx1201.lut.json: FP32 from the timings of five encodings (Q4_K,
      IQ2_XXS, Q1_0, IQ1_S and Q6_K weights; the corpus row counts plus M = 2 to
      14), with their pooled noise thresholds, midpoint ranges and the
      midpoint and forward margins. An entry must beat every encoding's
      built-in schedule, and the previous table (generated from Q4_K timings
      alone) changes only where every encoding allows it. At the row counts
      in sources/gfx1201-f32-keep.jsonl, where a diff-timing of ten formats
      found the new choice slower, the previous choice stays. A shape measured
      only below the sweep's largest M ends its ranges at 1.15 times its
      largest measured M (--measured-reach); larger M keep the built-in
      schedule. FP16 keeps the built-in schedule until it is regenerated with
      ranges and scored.

--check compares instead of writing and fails when a shipped table is out of
date.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

# The packed-matmul schedule folder: tables, rules, sources and the generator.
SCHEDULES = Path(__file__).resolve().parent
sys.path.insert(0, str(SCHEDULES / "generator"))

from schedule_generate import (  # noqa: E402
    NoiseBands,
    generate,
    read_keep,
    read_lines,
    read_measurements,
)
from schedule_table import (  # noqa: E402
    F32_POLICY,
    POLICY,
    SCHEMA_VERSION,
    dump_table,
    read_tables,
)

SOURCES = SCHEDULES / "sources"
# The tags of the sweeps that measured each processor's current sources
# (sweep.py sources TAG).
GFX1151_TAG = "2026-12"
GFX1201_TAG = "2026-12"
# One margin rule for both processors, chosen on the earlier gfx1201 Q4_K
# corpus timings: narrow wins serve only their own M and shape.
MIDPOINT_MARGIN = 0.15
FORWARD_MARGIN = 0.4
# gfx1201 FP32 noise thresholds, below and from M = 16: a repeated built-in run
# of the five training encodings at every point, pooled per band; nearest-rank
# p95 of the run-to-run change, rounded up.
GFX1201_EPSILONS = [0.0440, 0.0377]
GFX1201_BANDS = NoiseBands(epsilons=GFX1201_EPSILONS, edges=[16])
# gfx1151 FP32 noise thresholds, below and from M = 16:
# nearest-rank p95 of the built-in schedule's repeat-to-repeat change at 1,345
# repeated points, pooled over the Q4_K, IQ2_XXS, Q1_0 and IQ1_S sweeps.
GFX1151_EPSILONS = [0.0373, 0.0362]
GFX1151_BANDS = NoiseBands(epsilons=GFX1151_EPSILONS, edges=[16])
# One gfx1151 FP32 schedule serves every format. These encodings cover the
# built-in FP32 kernel families at small M on gfx1151: native-block row tiles
# (Q4_K, Q1_0), split-half row tiles (Q6_K), staged-codebook row tiles
# (IQ2_XXS) and grouped-scale codebook rows (IQ1_S).
GFX1151_ENCODINGS = ["q4_K", "iq2_xxs", "q1_0", "iq1_s", "q6_K"]
GFX1151_PREVIOUS = "gfx1151-f32-previous.lut.json"
GFX1151_KEEP = "gfx1151-f32-keep.jsonl"
# Below M = 9 every listed shape keeps the shipped table's choice and forward
# mark (schedule_generate.py --previous-below), so small-M launches equal the
# shipped table's at every shape: the square32-or-built-in choice at M = 3 to 5
# differs between formats from shape to shape. A new range is forwarded only
# where its winner beat every encoding's built-in schedule by the forward
# margin (schedule_generate.py --forward-every): an M = 128 win carried by the
# IQ formats lost for Q4_K and Q6_K at a neighbouring K.
GFX1151_PREVIOUS_BELOW = 9
# One gfx1201 FP32 schedule serves every format. These encodings cover the
# built-in FP32 kernel families at small M: row tiles (Q4_K, Q1_0), codebook
# row tiles (IQ2_XXS), ordinary rows (IQ1_S) and split-half row tiles (Q6_K).
GFX1201_ENCODINGS = ["q4_K", "iq2_xxs", "q1_0", "iq1_s", "q6_K"]
GFX1201_PREVIOUS = "gfx1201-f32-previous.lut.json"
# How far above its largest measured M a gfx1201 shape's choices reach: the
# vocabulary-sized shapes were measured only up to M = 14, and their M = 14
# choice must not serve prefill row counts nobody timed. Shapes measured up to
# the sweep's largest M (16,384) keep their ranges to M_CAP. gfx1151 keeps the
# unlimited reach until its own tables are timed with it.
GFX1201_MEASURED_REACH = MIDPOINT_MARGIN
GFX1201_KEEP = "gfx1201-f32-keep.jsonl"


def _read(name):
    return json.loads((SOURCES / name).read_text())


def _sha256(name):
    """SHA-256 of a source's content; a .gz source is hashed uncompressed and a
    text source with LF line endings, so the table provenance depends on
    neither the compression nor the checkout's line endings."""
    path = SOURCES / name
    if path.suffix == ".gz":
        data = gzip.decompress(path.read_bytes())
    else:
        data = path.read_bytes().replace(b"\r\n", b"\n")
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
    timings = [
        f"gfx1151-{encoding}-f32-{GFX1151_TAG}.jsonl.gz"
        for encoding in GFX1151_ENCODINGS
    ]
    lines = [line for name in timings for line in read_lines(SOURCES / name)]
    measured, defaults = read_measurements(lines)
    f32 = json.loads(
        generate(
            "gfx1151",
            {},
            measured,
            defaults,
            GFX1151_BANDS,
            m_rule="midpoint",
            forward_margin=FORWARD_MARGIN,
            midpoint_margin=MIDPOINT_MARGIN,
            previous=_read(GFX1151_PREVIOUS),
            keep=read_keep(SOURCES / GFX1151_KEEP),
            forward_every=True,
            previous_below=GFX1151_PREVIOUS_BELOW,
        )
    )["policies"][F32_POLICY]
    provenance = {
        "f16": "built-in schedule only",
        "f32": {
            "measured_with": GFX1151_ENCODINGS,
            "source": _read(f"gfx1151-f32-{GFX1151_TAG}.provenance.json"),
            "source_sha256": {name: _sha256(name) for name in timings},
            "previous": GFX1151_PREVIOUS,
            "previous_sha256": _sha256(GFX1151_PREVIOUS),
            "keep": GFX1151_KEEP,
            "keep_sha256": _sha256(GFX1151_KEEP),
            "generated": "schedule_generate.py --epsilon {:.4f} {:.4f} --band-edges 16 "
            "--m-rule midpoint --midpoint-margin 0.15 --forward-margin 0.4 "
            "--forward-every --previous-below {} --previous sources/{} "
            "--keep sources/{}".format(
                *GFX1151_EPSILONS,
                GFX1151_PREVIOUS_BELOW,
                GFX1151_PREVIOUS,
                GFX1151_KEEP,
            ),
        },
    }
    return _finish("gfx1151", provenance, {POLICY: EMPTY, F32_POLICY: f32})


def gfx1201():
    provenance = {}
    timings = [
        f"gfx1201-{encoding}-f32-{GFX1201_TAG}.jsonl.gz"
        for encoding in GFX1201_ENCODINGS
    ]
    lines = [line for name in timings for line in read_lines(SOURCES / name)]
    measured, defaults = read_measurements(lines)
    f32 = json.loads(
        generate(
            "gfx1201",
            {},
            measured,
            defaults,
            GFX1201_BANDS,
            m_rule="midpoint",
            forward_margin=FORWARD_MARGIN,
            midpoint_margin=MIDPOINT_MARGIN,
            previous=_read(GFX1201_PREVIOUS),
            keep=read_keep(SOURCES / GFX1201_KEEP),
            measured_reach=GFX1201_MEASURED_REACH,
        )
    )["policies"][F32_POLICY]
    provenance["f32"] = {
        "measured_with": GFX1201_ENCODINGS,
        "source": _read(f"gfx1201-f32-{GFX1201_TAG}.provenance.json"),
        "source_sha256": {name: _sha256(name) for name in timings},
        "previous": GFX1201_PREVIOUS,
        "previous_sha256": _sha256(GFX1201_PREVIOUS),
        "keep": GFX1201_KEEP,
        "keep_sha256": _sha256(GFX1201_KEEP),
        "generated": "schedule_generate.py --epsilon {:.4f} {:.4f} --band-edges 16 "
        "--m-rule midpoint --midpoint-margin 0.15 --forward-margin 0.4 "
        "--previous sources/{} --keep sources/{} --measured-reach {}".format(
            *GFX1201_EPSILONS, GFX1201_PREVIOUS, GFX1201_KEEP, GFX1201_MEASURED_REACH
        ),
    }
    return _finish("gfx1201", provenance, {POLICY: EMPTY, F32_POLICY: f32})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = []
    for processor, build in (("gfx1151", gfx1151), ("gfx1201", gfx1201)):
        path = SCHEDULES / f"{processor}.lut.json"
        text = build()
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(path.name)
        else:
            path.write_text(text)
    if stale:
        raise SystemExit(
            f"out of date, run Schedules/regenerate.py: {', '.join(stale)}"
        )
    print("schedule tables: " + ("up to date" if args.check else "written"))


if __name__ == "__main__":
    main()
