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

        # One format-blind schedule per policy: timings of two encodings
        # for one policy are ambiguous.
        (work / "m.jsonl").write_text(
            "\n".join(
                json.dumps(record(F32, 1, {"layout": "row"}, 1.0, encoding=e))
                for e in ("q4_K", "q8_0")
            )
            + "\n"
        )
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode and "one encoding per shape" in result.stderr, (
            result.stderr
        )

        check_noise_bands(work, command)
        check_midpoint(work, command)
        check_midpoint_legality(work, command)
        check_midpoint_margin(work, command)
        check_forward_margin(work, command, args.generator.parent)
    print("schedule generator: ok")


if __name__ == "__main__":
    main()
