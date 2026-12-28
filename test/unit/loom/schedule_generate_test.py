#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check that measured candidate timings generate the expected schema 4 table."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

F16 = "packed_matmul.f16_f32_f16.tree"
F32 = "packed_matmul.f32_io.f16_operands.accum_f32.tree"


def record(policy, m, config, time, n=4096, k=4096, encoding="q4_K", default=None):
    result = {
        "policy": policy,
        "encoding": encoding,
        "m": m,
        "n": n,
        "k": k,
        "config": config,
        "median_us": time,
    }
    if default is not None:
        result["default"] = default
    return result


DEFAULT = {"layout": "row"}
FASTER = {"layout": "square64"}


def pair(m, default_us, faster_us):
    """The built-in schedule and one alternative, measured at the same M."""
    return [
        record(F32, m, DEFAULT, default_us, default=True),
        record(F32, m, FASTER, faster_us),
    ]


def check_midpoint(work, command):
    """--m-rule midpoint: a choice covers M up to the log-M midpoints."""
    measurements = [
        *pair(1, 100.0, 100.0),  # the built-in schedule (a tie keeps it)
        *pair(8, 200.0, 100.0),
        *pair(32, 100.0, 200.0),  # the built-in schedule wins
        *pair(128, 300.0, 100.0),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    subprocess.run([*command, "--epsilon", "0.03", "--m-rule", "midpoint"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    # 8 covers isqrt(8)+1 = 3 .. isqrt(256) = 16; 128 covers isqrt(4096)+1 =
    # 65 up to the cap; the ranges of 1 and 32 are the built-in schedule's.
    assert f32["groups"][0]["ranges"] == [[3, 16, 0], [65, 65536, 0]], f32


def check_midpoint_legality(work, command):
    """A midpoint range stops where its layout is no longer legal: a decode
    layout won at M = 1 covers only M = 1 even though the next measured M is
    8 (M = 2 keeps the built-in schedule)."""
    decode, matrix = {"layout": "block_pair"}, {"layout": "square64"}
    measurements = [
        record(F32, 1, {}, 100.0, default=True),
        record(F32, 1, decode, 50.0),
        record(F32, 8, {}, 100.0, default=True),
        record(F32, 8, matrix, 50.0),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    subprocess.run([*command, "--epsilon", "0.03", "--m-rule", "midpoint"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["configs"] == [decode, matrix], f32["configs"]
    assert f32["groups"][0]["ranges"] == [[1, 1, 0], [3, 65536, 1]], f32


def check_noise_bands(work, command):
    """Entries need a win above the band's epsilon: 3% below M=16, 5% above."""
    measurements = [
        *pair(1, 103.0, 100.0),  # exactly 3%: no entry
        *pair(2, 103.01, 100.0),  # just above 3%
        *pair(15, 104.0, 100.0),  # 4% in the lower band
        *pair(16, 104.0, 100.0),  # 4% at the band edge: below 5%
        *pair(17, 105.0, 100.0),  # exactly 5%: no entry
        *pair(18, 105.01, 100.0),  # just above 5%
        *pair(32, 90.0, 100.0),  # the default is fastest
        # A measured group with no qualifying win is listed with no ranges.
        *[dict(r, n=8192) for r in pair(1, 101.0, 100.0)],
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    banded = [*command, "--epsilon", "0.03", "0.05", "--band-edges", "16"]
    subprocess.run(banded, check=True)
    table = json.loads((work / "t.json").read_text())
    f32 = table["policies"][F32]
    assert f32["configs"] == [FASTER], f32["configs"]
    assert f32["groups"] == [
        {
            "n": 4096,
            "k": 4096,
            "ranges": [[2, 2, 0], [15, 15, 0], [18, 18, 0]],
        },
        {"n": 8192, "k": 4096, "ranges": []},
    ], f32["groups"]

    # Without a marked default the rule cannot be applied.
    (work / "m.jsonl").write_text(json.dumps(record(F32, 1, FASTER, 1.0)) + "\n")
    result = subprocess.run(banded, capture_output=True, text=True)
    assert result.returncode and "no default config" in result.stderr, result.stderr
    # Two defaults for one M are ambiguous.
    (work / "m.jsonl").write_text(
        "\n".join(
            json.dumps(record(F32, 1, c, 1.0, default=True)) for c in (DEFAULT, FASTER)
        )
    )
    result = subprocess.run(banded, capture_output=True, text=True)
    assert result.returncode and "second default" in result.stderr, result.stderr
    # Bands and thresholds must agree.
    result = subprocess.run(
        [*command, "--epsilon", "0.03", "--band-edges", "16"],
        capture_output=True,
        text=True,
    )
    assert result.returncode and "one edge fewer" in result.stderr, result.stderr


def check_midpoint_margin(work, command):
    """--midpoint-margin: a winner that beat the built-in schedule by no more
    than the margin covers only its own M."""
    measurements = [
        *pair(1, 100.0, 100.0),  # the built-in schedule (a tie keeps it)
        *pair(8, 105.0, 100.0),  # 5%: exact
        *pair(32, 200.0, 100.0),  # 100%: its midpoint range
        *pair(128, 110.0, 100.0),  # exactly 10%: exact
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    midpoint = [*command, "--epsilon", "0.03", "--m-rule", "midpoint"]
    subprocess.run([*midpoint, "--midpoint-margin", "0.1"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[8, 8, 0], [17, 64, 0], [128, 128, 0]], f32
    result = subprocess.run(
        [*command, "--epsilon", "0.03", "--midpoint-margin", "0.1"],
        capture_output=True,
        text=True,
    )
    assert result.returncode and "--m-rule midpoint" in result.stderr, result.stderr


def encodings_at(m, default_us, faster_us, slower_us=None):
    """The built-in schedule and FASTER at one M for two encodings; a third
    config, SLOWER, where |slower_us| is given."""
    rows = []
    for encoding, default_time, faster_time in zip(
        ("q4_K", "iq2_xxs"), default_us, faster_us
    ):
        rows.append(
            record(F32, m, DEFAULT, default_time, encoding=encoding, default=True)
        )
        rows.append(record(F32, m, FASTER, faster_time, encoding=encoding))
    if slower_us is not None:
        for encoding, time in zip(("q4_K", "iq2_xxs"), slower_us):
            rows.append(record(F32, m, SLOWER, time, encoding=encoding))
    return rows


SLOWER = {"layout": "square32"}


def check_encodings(work, command):
    """With several encodings, an entry must beat every encoding's built-in
    schedule; the lowest geomean of time over default wins among those."""
    measurements = [
        *encodings_at(8, (100.0, 100.0), (50.0, 90.0)),  # both win
        *encodings_at(16, (100.0, 100.0), (50.0, 120.0)),  # one encoding loses
        # Both configs win for both; SLOWER has the lower geomean ratio.
        *encodings_at(32, (100.0, 100.0), (60.0, 60.0), (50.0, 70.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    subprocess.run([*command, "--epsilon", "0.03"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["configs"] == [SLOWER, FASTER], f32["configs"]
    assert f32["groups"][0]["ranges"] == [[8, 8, 1], [32, 32, 0]], f32
    # Every encoding must be measured at the same row counts.
    uneven = [*measurements, *encodings_at(64, (100.0, 100.0), (50.0, 50.0))[:2]]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in uneven))
    result = subprocess.run(
        [*command, "--epsilon", "0.03"], capture_output=True, text=True
    )
    assert result.returncode and "different M" in result.stderr, result.stderr
    # Every shape must be measured with every encoding.
    partial = [
        *encodings_at(8, (100.0, 100.0), (50.0, 90.0)),
        record(F32, 8, DEFAULT, 100.0, n=2048, default=True),
        record(F32, 8, FASTER, 50.0, n=2048),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in partial))
    result = subprocess.run(
        [*command, "--epsilon", "0.03"], capture_output=True, text=True
    )
    assert (
        result.returncode and "2048x4096: no measurements for iq2_xxs" in result.stderr
    ), result.stderr
    # The row counts between measured M's run every encoding's built-in
    # schedule, so FASTER at 8 (100% faster for q4_K, 11% for iq2_xxs) covers
    # its midpoint range from M = 2, where square64 becomes legal; at 32 it
    # beats neither built-in by more than the 15% margin and covers only 32.
    narrow = [
        *encodings_at(8, (100.0, 100.0), (50.0, 90.0)),
        *encodings_at(16, (100.0, 100.0), (50.0, 120.0)),
        *encodings_at(32, (100.0, 100.0), (95.0, 92.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in narrow))
    midpoint = [*command, "--epsilon", "0.03", "--m-rule", "midpoint"]
    subprocess.run([*midpoint, "--midpoint-margin", "0.15"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[2, 11, 0], [32, 32, 0]], f32


def check_forward_every(work, command):
    """--forward-every: a range is forwarded only when its winner beat the
    built-in schedule of every encoding by more than the forward margin; by
    default one encoding's wide win is enough."""
    measurements = [
        # FASTER wins 100% for q4_K but only 11% for iq2_xxs.
        *encodings_at(8, (100.0, 100.0), (50.0, 90.0)),
        # FASTER wins 200% for both.
        *encodings_at(128, (300.0, 300.0), (100.0, 100.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    marked = [*command, "--epsilon", "0.03", "--forward-margin", "0.3"]
    subprocess.run(marked, check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[8, 8, 0], [128, 128, 0]], f32
    subprocess.run([*marked, "--forward-every"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[8, 8, 0, 0], [128, 128, 0]], f32
    result = subprocess.run(
        [*command, "--epsilon", "0.03", "--forward-every"],
        capture_output=True,
        text=True,
    )
    assert result.returncode and "requires --forward-margin" in result.stderr, (
        result.stderr
    )


def check_previous(work, command):
    """--previous: a shipped choice changes only where every encoding allows
    it."""
    measurements = [
        # The shipped FASTER loses for q4_K but wins for iq2_xxs: kept.
        *encodings_at(8, (100.0, 100.0), (120.0, 50.0)),
        # The shipped FASTER loses for both encodings: dropped.
        *encodings_at(16, (100.0, 100.0), (120.0, 110.0)),
        # SLOWER beats both defaults but is slower than the shipped FASTER
        # for iq2_xxs, so FASTER stays.
        *encodings_at(32, (100.0, 100.0), (80.0, 50.0), (60.0, 80.0)),
        # SLOWER beats both defaults and the shipped FASTER: replaced.
        *encodings_at(64, (100.0, 100.0), (80.0, 80.0), (60.0, 70.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    shipped = {
        "schema_version": 4,
        "target": "gfx1151",
        "provenance": {},
        "policies": {
            F16: {"configs": [], "groups": []},
            F32: {
                "configs": [FASTER],
                "groups": [
                    {
                        "n": 4096,
                        "k": 4096,
                        "ranges": [[8, 8, 0], [16, 16, 0], [32, 32, 0], [64, 64, 0]],
                    }
                ],
            },
        },
    }
    (work / "previous.json").write_text(json.dumps(shipped))
    previous = ["--previous", str(work / "previous.json")]
    subprocess.run([*command, "--epsilon", "0.03", *previous], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["configs"] == [SLOWER, FASTER], f32["configs"]
    assert f32["groups"][0]["ranges"] == [[8, 8, 1], [32, 32, 1], [64, 64, 0]], f32
    # A kept choice extends between measured rows by its win for the encoding
    # it is kept for: FASTER at 8 beats the iq2_xxs default by 100%. Its
    # range starts at M = 2, where square64 becomes legal.
    midpoint = [*command, "--epsilon", "0.03", "--m-rule", "midpoint", *previous]
    subprocess.run([*midpoint, "--midpoint-margin", "0.15"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [
        [2, 11, 1],
        [23, 45, 1],
        [46, 65536, 0],
    ], f32
    # --keep: M = 30 had no shipped entry, so it returns to the built-in
    # schedule; M = 64 returns to the shipped FASTER with the shipped forward
    # mark (forwarded). Every other row count keeps its choice and forward mark.
    (work / "keep.jsonl").write_text(
        "\n".join(json.dumps({"n": 4096, "k": 4096, "m": m}) for m in (30, 64))
    )
    keep = ["--keep", str(work / "keep.jsonl")]
    subprocess.run([*midpoint, "--midpoint-margin", "0.15", *keep], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [
        [2, 11, 1],
        [23, 29, 1],
        [31, 45, 1],
        [46, 63, 0],
        [64, 64, 1],
        [65, 65536, 0],
    ], f32
    (work / "keep.jsonl").write_text(json.dumps({"n": 1024, "k": 4096, "m": 8}))
    result = subprocess.run([*midpoint, *keep], capture_output=True, text=True)
    assert result.returncode and "unmeasured shapes" in result.stderr, result.stderr
    result = subprocess.run(
        [*command, "--epsilon", "0.03", *keep], capture_output=True, text=True
    )
    assert result.returncode and "requires --previous" in result.stderr, result.stderr
    result = subprocess.run([*command, *previous], capture_output=True, text=True)
    assert result.returncode and "requires --epsilon" in result.stderr, result.stderr


def check_previous_marks(work, command):
    """--previous with --forward-margin: a previous choice that ties every
    encoding's built-in stays, and a choice equal to the previous one keeps
    the previous forward mark. A new choice is forwarded when it beat the
    built-in of any encoding by more than the margin."""
    measurements = [
        # The shipped FASTER ties both built-ins: it stays, still local.
        *encodings_at(2, (100.0, 100.0), (101.0, 99.0)),
        # The shipped FASTER ties both built-ins: it stays, still forwarded.
        *encodings_at(8, (100.0, 100.0), (101.0, 99.0)),
        # Re-chosen with a 100% win for both, but shipped local: stays local.
        *encodings_at(16, (100.0, 100.0), (50.0, 50.0)),
        # Re-chosen with an 11% win, shipped forwarded: stays forwarded.
        *encodings_at(32, (100.0, 100.0), (90.0, 90.0)),
        # New: 100% faster for q4_K, 11% for iq2_xxs: forwarded.
        *encodings_at(64, (100.0, 100.0), (50.0, 90.0)),
        # New: 11% faster for both: local.
        *encodings_at(128, (100.0, 100.0), (90.0, 90.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    shipped = {
        "schema_version": 4,
        "target": "gfx1151",
        "provenance": {},
        "policies": {
            F16: {"configs": [], "groups": []},
            F32: {
                "configs": [FASTER],
                "groups": [
                    {
                        "n": 4096,
                        "k": 4096,
                        "ranges": [
                            [2, 2, 0, 0],
                            [8, 8, 0],
                            [16, 16, 0, 0],
                            [32, 32, 0],
                        ],
                    }
                ],
            },
        },
    }
    (work / "previous.json").write_text(json.dumps(shipped))
    subprocess.run(
        [
            *command,
            "--epsilon",
            "0.03",
            "--forward-margin",
            "0.4",
            "--previous",
            str(work / "previous.json"),
        ],
        check=True,
    )
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["configs"] == [FASTER], f32["configs"]
    assert f32["groups"][0]["ranges"] == [
        [2, 2, 0, 0],
        [8, 8, 0],
        [16, 16, 0, 0],
        [32, 32, 0],
        [64, 64, 0],
        [128, 128, 0, 0],
    ], f32


def check_previous_below(work, command):
    """--previous-below B: every row count below B runs the previous table's
    choice with its forward mark, or the built-in schedule where the previous
    table had none; row counts from B are generated as usual."""
    measurements = [
        # FASTER beats both built-ins at every measured M.
        *encodings_at(2, (100.0, 100.0), (50.0, 50.0)),
        # The previous SLOWER (not forwarded) is slower than FASTER here.
        *encodings_at(4, (100.0, 100.0), (50.0, 50.0), (80.0, 80.0)),
        *encodings_at(16, (100.0, 100.0), (50.0, 50.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    shipped = {
        "schema_version": 4,
        "target": "gfx1151",
        "provenance": {},
        "policies": {
            F16: {"configs": [], "groups": []},
            F32: {
                "configs": [SLOWER],
                "groups": [{"n": 4096, "k": 4096, "ranges": [[4, 4, 0, 0]]}],
            },
        },
    }
    (work / "previous.json").write_text(json.dumps(shipped))
    base = [*command, "--epsilon", "0.03", "--previous", str(work / "previous.json")]
    subprocess.run(base, check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["configs"] == [FASTER], f32["configs"]
    assert f32["groups"][0]["ranges"] == [[2, 2, 0], [4, 4, 0], [16, 16, 0]], f32
    # Below 9, M = 2 returns to the built-in schedule (no previous choice) and
    # M = 4 to the previous SLOWER with its mark; M = 16 is generated.
    subprocess.run([*base, "--previous-below", "9"], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["configs"] == [SLOWER, FASTER], f32["configs"]
    assert f32["groups"][0]["ranges"] == [[4, 4, 0, 0], [16, 16, 1]], f32
    result = subprocess.run(
        [*command, "--epsilon", "0.03", "--previous-below", "9"],
        capture_output=True,
        text=True,
    )
    assert result.returncode and "requires --previous" in result.stderr, result.stderr


def check_previous_bounds(work, command):
    """--previous with --midpoint-margin: a previous choice kept at its
    measured M keeps its previous range bounds within that M's midpoint range;
    --keep restores a previous choice over its previous range."""
    shipped = {
        "schema_version": 4,
        "target": "gfx1151",
        "provenance": {},
        "policies": {
            F16: {"configs": [], "groups": []},
            F32: {
                "configs": [FASTER],
                "groups": [{"n": 4096, "k": 4096, "ranges": [[7, 8, 0]]}],
            },
        },
    }
    (work / "previous.json").write_text(json.dumps(shipped))
    generate = [
        *command,
        "--epsilon",
        "0.03",
        "--m-rule",
        "midpoint",
        "--midpoint-margin",
        "0.15",
        "--forward-margin",
        "0.4",
        "--previous",
        str(work / "previous.json"),
    ]
    rows = [
        *encodings_at(1, (100.0, 100.0), (100.0, 100.0)),
        # The shipped FASTER ties both built-ins at 8: it stays on [7, 8].
        *encodings_at(8, (100.0, 100.0), (101.0, 99.0)),
        *encodings_at(32, (100.0, 100.0), (200.0, 200.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    subprocess.run(generate, check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[7, 8, 0]], f32
    # A neighbour measured at 7 chooses SLOWER, which beats both built-ins
    # and FASTER; its midpoint range ends at 7, so FASTER keeps only [8, 8].
    neighbour = [*rows, *encodings_at(7, (100.0, 100.0), (100.0, 100.0), (60.0, 60.0))]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in neighbour))
    subprocess.run(generate, check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["configs"] == [SLOWER, FASTER], f32["configs"]
    assert f32["groups"][0]["ranges"] == [[3, 7, 0], [8, 8, 1]], f32
    # SLOWER replaces FASTER at 8 and covers its midpoint range [3, 16];
    # --keep at the unmeasured M = 7 restores FASTER on its previous range
    # [7, 8] with the shipped forward mark.
    replaced = [
        *encodings_at(1, (100.0, 100.0), (100.0, 100.0)),
        *encodings_at(8, (100.0, 100.0), (100.0, 100.0), (60.0, 60.0)),
        *encodings_at(32, (100.0, 100.0), (200.0, 200.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in replaced))
    subprocess.run(generate, check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[3, 16, 0]], f32
    (work / "keep.jsonl").write_text(json.dumps({"n": 4096, "k": 4096, "m": 7}))
    subprocess.run([*generate, "--keep", str(work / "keep.jsonl")], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[3, 6, 0], [7, 8, 1], [9, 16, 0]], f32


def check_keep_forward_mark(work, command):
    """--keep restores the previous forward mark: a range with the kept choice
    but another mark is split around the kept rows."""
    shipped = {
        "schema_version": 4,
        "target": "gfx1151",
        "provenance": {},
        "policies": {
            F16: {"configs": [], "groups": []},
            F32: {
                "configs": [SLOWER],
                "groups": [{"n": 4096, "k": 4096, "ranges": [[7, 7, 0, 0]]}],
            },
        },
    }
    (work / "previous.json").write_text(json.dumps(shipped))
    rows = [
        *encodings_at(1, (100.0, 100.0), (100.0, 100.0)),
        # SLOWER is new at 8, 100% faster than both built-ins: forwarded over
        # its midpoint range [3, 16].
        *encodings_at(8, (100.0, 100.0), (100.0, 100.0), (50.0, 50.0)),
        *encodings_at(32, (100.0, 100.0), (100.0, 100.0), (200.0, 200.0)),
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (work / "keep.jsonl").write_text(json.dumps({"n": 4096, "k": 4096, "m": 7}))
    generate = [
        *command,
        "--epsilon",
        "0.03",
        "--m-rule",
        "midpoint",
        "--midpoint-margin",
        "0.15",
        "--forward-margin",
        "0.4",
        "--previous",
        str(work / "previous.json"),
    ]
    subprocess.run(generate, check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[3, 16, 0]], f32
    # The shipped SLOWER at 7 was local, so M = 7 stays local.
    subprocess.run([*generate, "--keep", str(work / "keep.jsonl")], check=True)
    f32 = json.loads((work / "t.json").read_text())["policies"][F32]
    assert f32["groups"][0]["ranges"] == [[3, 6, 0], [7, 7, 0, 0], [8, 16, 0]], f32


def check_measured_reach(work, command):
    """--measured-reach: a shape measured below the sweep's largest M ends its
    ranges at (1 + reach) times its largest measured M, kept choices included;
    larger M keep the built-in schedule. A shape measured up to the sweep's
    largest M keeps the cap."""
    # 8192x4096 is measured up to M = 64, the sweep's largest M.
    deeper = [
        record(F32, m, config, time, n=8192, default=config is DEFAULT)
        for m in (8, 64)
        for config, time in ((DEFAULT, 200.0), (FASTER, 100.0))
    ]
    rows = [*pair(8, 200.0, 100.0), *pair(14, 200.0, 100.0), *deeper]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    midpoint = [*command, "--epsilon", "0.03", "--m-rule", "midpoint"]

    def ranges(n):
        f32 = json.loads((work / "t.json").read_text())["policies"][F32]
        return next(g["ranges"] for g in f32["groups"] if g["n"] == n)

    subprocess.run(midpoint, check=True)
    # 8 covers 2 (square64 needs M > 1) .. isqrt(112) = 10; 14, the largest
    # M, holds up to the cap.
    assert ranges(4096) == [[2, 10, 0], [11, 65536, 0]]
    assert ranges(8192) == [[2, 22, 0], [23, 65536, 0]]
    subprocess.run([*midpoint, "--measured-reach", "0.15"], check=True)
    # floor(14 * 1.15) = 16; 8192x4096 reached the sweep's largest M.
    assert ranges(4096) == [[2, 10, 0], [11, 16, 0]]
    assert ranges(8192) == [[2, 22, 0], [23, 65536, 0]]

    # A kept previous choice at the largest M is limited the same way.
    shipped = {
        "schema_version": 4,
        "target": "gfx1151",
        "provenance": {},
        "policies": {
            F16: {"configs": [], "groups": []},
            F32: {
                "configs": [SLOWER],
                "groups": [{"n": 4096, "k": 4096, "ranges": [[11, 65536, 0]]}],
            },
        },
    }
    (work / "previous.json").write_text(json.dumps(shipped))
    # The built-in schedule wins at 14, so only the kept point lists it.
    rows = [*pair(8, 200.0, 100.0), *pair(14, 100.0, 200.0), *deeper]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (work / "keep.jsonl").write_text(json.dumps({"n": 4096, "k": 4096, "m": 14}))
    kept = [
        *midpoint,
        "--previous",
        str(work / "previous.json"),
        "--keep",
        str(work / "keep.jsonl"),
    ]
    subprocess.run(kept, check=True)
    assert ranges(4096)[-1][:2] == [11, 65536]
    subprocess.run([*kept, "--measured-reach", "0.15"], check=True)
    assert ranges(4096)[-1][:2] == [11, 16]

    result = subprocess.run(
        [*command, "--epsilon", "0.03", "--measured-reach", "0.15"],
        capture_output=True,
        text=True,
    )
    assert result.returncode and "--m-rule midpoint" in result.stderr, result.stderr


def check_forward_margin(work, command, schedules):
    """--forward-margin: every range serves its own shape; one whose winner
    beat the built-in schedule by no more than the margin is marked 0."""
    measurements = [
        *pair(1, 100.0, 100.0),  # the built-in schedule (a tie keeps it)
        *pair(8, 110.0, 100.0),  # 10%: kept for its shape, not forwarded
        *pair(32, 130.0, 100.0),  # exactly 30%: not forwarded
        *pair(128, 300.0, 100.0),  # 200%: forwarded
    ]
    (work / "m.jsonl").write_text("\n".join(json.dumps(r) for r in measurements))
    marked = [*command, "--epsilon", "0.03", "--m-rule", "midpoint"]
    subprocess.run([*marked, "--forward-margin", "0.3"], check=True)
    raw = (work / "t.json").read_bytes()
    f32 = json.loads(raw)["policies"][F32]
    assert f32["groups"][0]["ranges"] == [
        [3, 16, 0, 0],
        [17, 64, 0, 0],
        [65, 65536, 0],
    ], f32["groups"]
    sys.path.insert(0, str(schedules))
    from schedule_table import read_tables

    groups = read_tables(raw, "gfx1151")[F32].groups
    forward = [r.forward for r in groups[(4096, 4096)]]
    assert forward == [False, False, True], forward
    # Only FP32 ranges may be marked, and only with 0.
    nonzero = json.loads(raw)
    nonzero["policies"][F32]["groups"][0]["ranges"][0][3] = 1
    f16 = json.loads(raw)
    f16["policies"][F16] = {
        "configs": [{"columns_per_wave": 1}],
        "groups": [{"n": 4096, "k": 4096, "ranges": [[1, 1, 0, 0]]}],
    }
    for bad in (nonzero, f16):
        try:
            read_tables(json.dumps(bad).encode(), "gfx1151")
        except ValueError as error:
            assert "marked 0" in str(error), error
        else:
            raise AssertionError("a misplaced forward mark was accepted")
    # The margin needs the noise test's marked defaults.
    result = subprocess.run(
        [*command, "--forward-margin", "0.3"], capture_output=True, text=True
    )
    assert result.returncode and "requires --epsilon" in result.stderr, result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", type=Path)
    args = parser.parse_args()
    measurements = [
        record(F32, 1, {"layout": "row"}, 20.0),
        record(F32, 1, {"layout": "block_pair"}, 15.0),
        record(F32, 64, {"layout": "square32"}, 90.0),
        record(F32, 64, {"layout": "square64"}, 80.0),
        # Equal times resolve to the lexically smaller config.
        record(F32, 128, {"layout": "square64"}, 100.0),
        record(F32, 128, {"layout": "square32"}, 100.0),
        record(F16, 1, {"columns_per_wave": 1}, 10.0),
    ]
    provenance = {"loom_pin": "227d180d", "sweep": "test"}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "m.jsonl").write_text(
            "\n".join(json.dumps(r) for r in measurements) + "\n"
        )
        (work / "p.json").write_text(json.dumps(provenance))
        command = [
            sys.executable,
            "-B",
            str(args.generator),
            str(work / "m.jsonl"),
            "--processor",
            "gfx1151",
            "--provenance",
            str(work / "p.json"),
            "--output",
            str(work / "t.json"),
        ]
        subprocess.run(command, check=True)
        table = json.loads((work / "t.json").read_text())
        f32 = table["policies"][F32]
        expected_configs = [
            {"layout": "block_pair"},
            {"layout": "square32"},
            {"layout": "square64"},
        ]
        assert table["provenance"] == provenance, table["provenance"]
        assert f32["configs"] == expected_configs, f32["configs"]
        assert f32["groups"] == [
            {
                "n": 4096,
                "k": 4096,
                "ranges": [[1, 1, 0], [64, 64, 2], [128, 128, 1]],
            }
        ], f32["groups"]
        assert table["policies"][F16]["groups"][0]["ranges"] == [[1, 1, 0]]

        # A winner that is illegal for its shape is rejected, not shipped.
        (work / "m.jsonl").write_text(
            json.dumps(record(F32, 4, {"layout": "block_pair"}, 1.0)) + "\n"
        )
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode and "require M=1" in result.stderr, result.stderr

        # Several encodings need the noise test: each has its own default.
        (work / "m.jsonl").write_text(
            "\n".join(
                json.dumps(record(F32, 1, {"layout": "row"}, 1.0, encoding=e))
                for e in ("q4_K", "q8_0")
            )
            + "\n"
        )
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode and "need the noise bands" in result.stderr, (
            result.stderr
        )

        check_noise_bands(work, command)
        check_midpoint(work, command)
        check_midpoint_legality(work, command)
        check_midpoint_margin(work, command)
        check_forward_margin(work, command, args.generator.parent)
        check_encodings(work, command)
        check_forward_every(work, command)
        check_previous_below(work, command)
        check_previous(work, command)
        check_previous_marks(work, command)
        check_previous_bounds(work, command)
        check_keep_forward_mark(work, command)
        check_measured_reach(work, command)
    print("schedule generator: ok")


if __name__ == "__main__":
    main()
