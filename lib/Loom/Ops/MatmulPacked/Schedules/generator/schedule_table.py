#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Measured packed projection schedules shared by packaging, linking and inspection.

A schedule is a function of the processor, the output policy and the shape
(M, N, K) only. The weight encoding picks the decoder that a kernel inlines;
it is never a key, feature, exception or default of the schedule. A table
therefore keys its groups by (N, K), and every schedule in it must be legal
for every encoding the recipes decode (lib/Loom/Formats/Formats.def).
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import NamedTuple

from schedule_encodings import packed_encodings

POLICY = "packed_matmul.f16_f32_f16.tree"

# Storage and arithmetic are part of the schedule contract. In particular the
# GGUF F32 buffer policy still rounds the operands to F16 before accumulation.
F32_POLICY = "packed_matmul.f32_io.f16_operands.accum_f32.tree"

# Recipe capabilities, not processor choices. Change them together with the
# recipe that implements them:
#
# The (tile M, tile N, stage K) geometries the FP16 matrix command can issue:
# the rectangular 128x64 K32 tile and the wide 128/256x128 K32/K64 tiles
# (@hip.packed.f16.matrix_tile in recipes/matmul/commands/f16_rdna_prefill.loom).
# A matrix entry without a tile reuses the regular matrix schedule.
MATRIX_TILES = {(128, 64, 32)} | {
    (height, 128, stage) for height in (128, 256) for stage in (32, 64)
}
TILE_AXES = ("tile_m", "tile_n", "stage_k")


class PackedScheduleKey(NamedTuple):
    m: int
    k: int
    n: int


_KEY_FIELDS = frozenset(PackedScheduleKey._fields)


# Largest row count a schedule range may name; ranges cover [m_lo, m_hi].
M_LIMIT = 2**31 - 1


# A measured point where the recipes' built-in schedule won: no table entry.
DEFAULT = None


def midpoint_ranges(choices):
    """[(m_lo, m_hi, choice)] from {measured M: choice or DEFAULT}, covering
    1..M_LIMIT, with boundaries at the log-M midpoints; DEFAULT ranges are
    left out."""
    ms = sorted(choices)
    ranges = []
    for i, m in enumerate(ms):
        lo = 1 if i == 0 else math.isqrt(ms[i - 1] * m) + 1
        hi = M_LIMIT if i + 1 == len(ms) else math.isqrt(m * ms[i + 1])
        if choices[m] is not DEFAULT and lo <= hi:
            ranges.append((lo, hi, choices[m]))
    return ranges


class PackedScheduleRange(NamedTuple):
    m_lo: int
    m_hi: int
    preference: dict
    # Whether a shape the table does not list may use this range through
    # ScheduleForwarding.h. An FP32 range written [m_lo, m_hi, config, 0]
    # serves only its own group (schedule_generate.py --forward-margin).
    forward: bool = True


@dataclass
class PackedScheduleTable:
    """One output policy of one processor's measured schedule table.

    |groups| maps (N, K) to sorted, disjoint M ranges, each with one
    schedule from the policy's config pool.
    """

    target: str
    groups: dict[tuple[int, int], tuple[PackedScheduleRange, ...]]


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate packed schedule property: {k}")
        result[k] = v
    return result


def _positive(i):
    return type(i) is int and 0 < i <= M_LIMIT


SCHEMA_VERSION = 4
_TABLE_FIELDS = {"schema_version", "target", "provenance", "policies"}
_POLICY_FIELDS = {"configs", "groups"}
_GROUP_FIELDS = {"n", "k", "ranges"}


def dump_table(table):
    """Serialize a schema 4 table deterministically, one range per line."""
    lines = ["{"]
    lines.append(f' "schema_version": {json.dumps(table["schema_version"])},')
    lines.append(f' "target": {json.dumps(table["target"])},')
    lines.append(f' "provenance": {json.dumps(table["provenance"], sort_keys=True)},')
    lines.append(' "policies": {')
    policies = sorted(table["policies"].items())
    for p, (policy, profile) in enumerate(policies):
        lines.append(f"  {json.dumps(policy)}: {{")
        lines.append('   "configs": [')
        configs = profile["configs"]
        for i, config in enumerate(configs):
            comma = "," if i + 1 < len(configs) else ""
            lines.append(f"    {json.dumps(config, sort_keys=True)}{comma}")
        lines.append("   ],")
        lines.append('   "groups": [')
        groups = profile["groups"]
        for g, group in enumerate(groups):
            head = {k: group[k] for k in ("n", "k")}
            lines.append(f'    {json.dumps(head)[:-1]}, "ranges": [')
            ranges = group["ranges"]
            for r, item in enumerate(ranges):
                comma = "," if r + 1 < len(ranges) else ""
                lines.append(f"     {json.dumps(item)}{comma}")
            lines.append("    ]}" + ("," if g + 1 < len(groups) else ""))
        lines.append("   ]")
        lines.append("  }" + ("," if p + 1 < len(policies) else ""))
    lines.append(" }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def empty_table(target):
    """A table for |target| that keeps every recipe's built-in schedule."""
    return {
        "schema_version": SCHEMA_VERSION,
        "target": target,
        "provenance": {},
        "policies": {
            policy: {"configs": [], "groups": []} for policy in (POLICY, F32_POLICY)
        },
    }


def read_tables(raw, target):
    """Validate the two output profiles bound to this exact processor.

    Schema 4 stores each distinct schedule once in a per-policy config pool.
    Groups keyed by (N, K) assign pool indices to M ranges.
    """
    obj = json.loads(raw, object_pairs_hook=_unique)
    if (
        not isinstance(obj, dict)
        or set(obj) != _TABLE_FIELDS
        or type(obj["schema_version"]) is not int
        or obj["schema_version"] != SCHEMA_VERSION
        or not isinstance(obj["provenance"], dict)
    ):
        raise ValueError("invalid packed schedule table schema")
    if target != obj["target"]:
        raise ValueError(f"expected packed schedule for {target}, got {obj['target']}")
    profiles = obj["policies"]
    if not isinstance(profiles, dict) or set(profiles) != {POLICY, F32_POLICY}:
        raise ValueError("expected FP16 and FP32 packed schedule profiles")
    return {
        policy: _read_policy(target, policy, profile)
        for policy, profile in profiles.items()
    }


def _read_policy(target, policy, profile):
    if not isinstance(profile, dict) or set(profile) != _POLICY_FIELDS:
        raise ValueError("a packed schedule policy needs configs and groups")
    configs = profile["configs"]
    if not isinstance(configs, list) or not all(isinstance(c, dict) for c in configs):
        raise ValueError("packed schedule configs must be an array of objects")
    if len({json.dumps(c, sort_keys=True) for c in configs}) != len(configs):
        raise ValueError("duplicate packed schedule config")
    read = _read_f32_preference if policy == F32_POLICY else _read_preference

    def config(index, key):
        if type(index) is not int or not 0 <= index < len(configs):
            raise ValueError("packed schedule config index out of range")
        return _read_for_all(read, configs[index], key)

    if not isinstance(profile["groups"], list):
        raise ValueError("packed schedule groups must be an array")
    groups = {}
    for group in profile["groups"]:
        if not isinstance(group, dict) or set(group) != _GROUP_FIELDS:
            raise ValueError("a packed schedule group needs N, K and ranges")
        n, k = group["n"], group["k"]
        if not _positive(n) or not _positive(k) or k % _common_block():
            raise ValueError("illegal packed schedule dimensions")
        if (n, k) in groups:
            raise ValueError("duplicate packed schedule group")
        # An empty list records a measured shape where the built-in schedule
        # won at every measured M: the shape is listed, so the compiler does
        # not forward another shape's schedule to it (ScheduleForwarding.h).
        if not isinstance(group["ranges"], list):
            raise ValueError("packed schedule ranges must be an array")
        ranges = []
        for item in group["ranges"]:
            if not isinstance(item, list) or len(item) not in (3, 4):
                raise ValueError(
                    "a packed schedule range is [m_lo, m_hi, config] or, for FP32, "
                    "[m_lo, m_hi, config, 0]"
                )
            if len(item) == 4 and (
                policy != F32_POLICY or type(item[3]) is not int or item[3] != 0
            ):
                raise ValueError(
                    "only an FP32 packed schedule range may be marked 0: not forwarded"
                )
            m_lo, m_hi, index = item[:3]
            if not _positive(m_lo) or not _positive(m_hi) or m_lo > m_hi:
                raise ValueError("illegal packed schedule M range")
            if ranges and m_lo <= ranges[-1].m_hi:
                raise ValueError("packed schedule M ranges must be sorted and disjoint")
            # A schedule must be legal at both ends of its range. Each legality
            # rule is monotone in M, so the ends cover every row count between.
            preference = config(index, PackedScheduleKey(m_lo, k, n))
            config(index, PackedScheduleKey(m_hi, k, n))
            ranges.append(PackedScheduleRange(m_lo, m_hi, preference, len(item) == 3))
        groups[(n, k)] = tuple(ranges)
    return PackedScheduleTable(target, groups)


def _common_block():
    """The block size every decoded encoding divides K by: a table shape
    must be a legal projection for all of them."""
    return math.lcm(*(e.block_elements for e in packed_encodings().values()))


def _read_for_all(read, config, key):
    """|config| validated for every decoded encoding; one schedule serves all.
    The first encoding that rejects it is named in the error."""
    preference = None
    for name, encoding in sorted(packed_encodings().items()):
        try:
            preference = read({**key._asdict(), **config}, key, encoding)
        except ValueError as error:
            raise ValueError(f"{error} (not legal for {name})") from None
    return preference


def preference_is_legal(policy, config, n, k, m_lo, m_hi):
    """Whether |config| is a legal schedule at N, K and every M in
    [m_lo, m_hi] for every decoded encoding, by the rules read_tables
    applies."""
    return k % _common_block() == 0 and preference_fits(
        policy, config, n, k, m_lo, m_hi
    )


def preference_fits(policy, config, n, k, m_lo, m_hi):
    """Check the layout at the receiving shape. Only a listed training shape
    needs K divisible by the common block size of every encoded format."""
    read = _read_f32_preference if policy == F32_POLICY else _read_preference
    try:
        for m in (m_lo, m_hi):
            _read_for_all(read, config, PackedScheduleKey(m, k, n))
    except ValueError:
        return False
    return True


def _read_preference(row, key, encoding):
    fields = row.keys() - _KEY_FIELDS
    if fields == {"columns_per_wave"}:
        # One column per wave: the paired row kernel decodes only some
        # encodings, and a table's schedule must suit every encoding. The
        # recipes' own rule still pairs columns for the encodings that can.
        if type(row["columns_per_wave"]) is not int or row["columns_per_wave"] != 1:
            raise ValueError("illegal packed row layout")
    elif fields == {"matrix"}:
        tile = row["matrix"]
        if not isinstance(tile, dict) or key.m == 1:
            raise ValueError("a matrix preference requires multiple rows")
        if tile:
            if set(tile) != set(TILE_AXES):
                raise ValueError("invalid packed matrix geometry")
            geometry = tuple(tile[axis] for axis in TILE_AXES)
            if (
                not all(type(v) is int for v in geometry)
                or geometry not in MATRIX_TILES
                or key.k % geometry[2]
            ):
                raise ValueError("unsupported packed matrix tile or incomplete K stage")
    else:
        raise ValueError("choose exactly one packed schedule")
    return {field: row[field] for field in fields}


# Each tag selects a compiled F32-output kernel. It is internal to the
# linker and the command, not an encoding or a serialized recipe identifier.
F32_TILES = {
    "row": 1,
    "block_pair": 2,
    "square32": 3,
    "square64": 4,
    "rectangle128x64": 5,
    "wide128x128": 6,
}


def _read_f32_preference(row, key, encoding):
    if row.keys() - _KEY_FIELDS != {"layout"} or not isinstance(row["layout"], str):
        raise ValueError("expected one F32 output layout")
    layout = row["layout"]
    if layout not in F32_TILES:
        raise ValueError(f"unsupported F32 output layout {layout}")
    if layout in ("row", "block_pair"):
        if key.m != 1:
            raise ValueError("F32 decode preferences require M=1")
        # block_pair consumes two four-element packets per participating lane.
        # The small-block kernel uses four lanes; larger blocks use eight.
        lanes = 4 if encoding.block_elements == 32 else 8
        if layout == "block_pair" and encoding.block_elements % (2 * 4 * lanes):
            raise ValueError("paired F32 rows require complete decoder packets")
    elif key.m == 1 or (layout == "square64" and key.n < 64):
        raise ValueError("unsupported F32 matrix geometry")
    elif (layout == "wide128x128" and key.k % 64) or (
        layout == "rectangle128x64" and key.k % 32
    ):
        raise ValueError("incomplete F32 matrix K stage")
    return {"layout": layout}


def main():
    parser = argparse.ArgumentParser(
        description="Write an empty packed schedule table for a processor "
        "that has no measured table."
    )
    parser.add_argument("--empty", action="store_true", required=True)
    parser.add_argument("--processor", required=True)
    parser.add_argument("--output", type=Path, required=True, help="table to write")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dump_table(empty_table(args.processor)))


if __name__ == "__main__":
    main()
