#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Generate a processor's packed schedule table from measured candidate timings.

Input is JSON Lines with one record per timed candidate:

  {"policy": ..., "encoding": "q4_K", "m": 1, "n": 4096, "k": 4096,
   "config": {"layout": "block_pair"}, "median_us": 12.5}

The schedule is format-blind: "encoding" names the weights the timings were
measured with (provenance), and a table keys its groups by (N, K) only. A
policy's shapes must therefore come from one measured encoding, and every
emitted range must be legal for every encoding the recipes decode.

For each (policy, N, K, M) the fastest config wins. Each measured
M becomes a single-row range; generated tables are never edited by hand.
The provenance object (pin, package and kernel hashes, sweep identity) is
copied verbatim into the table.

With --epsilon, a table records only measured improvements. Each
(policy, encoding, N, K, M) must then mark exactly one record as the recipe's
built-in schedule with "default": true. The fastest config is emitted only
when the default's time exceeds the winner's by more than epsilon:

  default_us > winner_us * (1 + epsilon)

Otherwise there is no entry, and that M keeps the built-in schedule. One
epsilon may be given for each M band; --band-edges B1 ... separate the bands,
so band i covers B(i) <= M < B(i+1). Times and thresholds compare as exact
decimals, so a speedup of exactly epsilon emits no entry.

With --m-rule midpoint, each choice covers the row counts whose log is
closer to its M than to the neighbouring measured M's, and the largest
measured M's choice holds above it up to M_CAP (schedule_table.
midpoint_ranges); points where the built-in schedule won still emit nothing.
The cap keeps every range's launch grid provable at link time; the host
launch plan cannot evaluate the grid-limit check for a live M. The default, exact,
emits each measured M as a single-row range.

With --midpoint-margin X (midpoint rule; needs --epsilon), a winner that beat
the built-in schedule by no more than X at its M covers only that M (a
single-row range): a narrow win at one measured M often loses at the row
counts between it and its neighbours.

With --forward-margin F (FP32 only; needs --epsilon), every range still
serves its own (N, K), but a shape the table does not list forwards to it
(ScheduleForwarding.h) only when its winner beat the built-in schedule by
more than F at that range's measured M:

  default_us > winner_us * (1 + F)

Other ranges are written [m_lo, m_hi, config, 0]. A narrow win at one shape
often loses at its neighbours (schedule_interpolate.py --forward-margin
scores the rule).
"""

import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path

from schedule_table import (
    DEFAULT,
    F32_POLICY,
    POLICY,
    SCHEMA_VERSION,
    dump_table,
    midpoint_ranges,
    preference_is_legal,
    read_tables,
)

_RECORD_FIELDS = {"policy", "encoding", "m", "n", "k", "config", "median_us"}
# Largest row count a midpoint range covers. Every layout's grid at this M is
# within the launch limits (Y = M / tile rows <= 2048).
M_CAP = 65536


def read_lines(path):
    """The lines of a measurements file; a .gz file is read decompressed."""
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return stream.read().splitlines()
    return path.read_text().splitlines()


def read_measurements(lines):
    """Return ({(policy, encoding, n, k): {m: {config_json: median_us}}},
    {(policy, encoding, n, k, m): default config_json})."""
    measured = defaultdict(lambda: defaultdict(dict))
    defaults = {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not _RECORD_FIELDS <= record.keys():
            raise ValueError(f"measurement {number}: missing {sorted(_RECORD_FIELDS)}")
        if record["policy"] not in (POLICY, F32_POLICY):
            raise ValueError(f"measurement {number}: unknown policy {record['policy']}")
        time = record["median_us"]
        if not isinstance(time, (int, float)) or not time > 0:
            raise ValueError(f"measurement {number}: median_us must be positive")
        group = (record["policy"], record["encoding"], record["n"], record["k"])
        config = json.dumps(record["config"], sort_keys=True)
        timings = measured[group][record["m"]]
        if config in timings:
            raise ValueError(f"measurement {number}: duplicate candidate")
        # Exact decimal value of the recorded time, for threshold comparisons.
        timings[config] = Fraction(repr(float(time)))
        is_default = record.get("default", False)
        if not isinstance(is_default, bool):
            raise ValueError(f"measurement {number}: default must be a boolean")
        if is_default:
            if (*group, record["m"]) in defaults:
                raise ValueError(f"measurement {number}: second default config")
            defaults[(*group, record["m"])] = config
    return measured, defaults


class NoiseBands:
    """Per-M-band thresholds a winner must beat the default by."""

    def __init__(self, epsilons, edges):
        epsilons = [Fraction(str(e)) for e in epsilons]
        if len(edges) != len(epsilons) - 1:
            raise ValueError("--band-edges needs one edge fewer than --epsilon")
        if any(e < 0 for e in epsilons):
            raise ValueError("epsilon must not be negative")
        if any(e < 2 for e in edges) or edges != sorted(set(edges)):
            raise ValueError("band edges must be increasing row counts above 1")
        self.epsilons = epsilons
        self.edges = edges

    def epsilon(self, m):
        band = sum(1 for edge in self.edges if m >= edge)
        return self.epsilons[band]


def winners(group, timings, defaults=None, bands=None):
    """Fastest config per M; ties go to the lexically smallest config.

    With |bands|, an M whose winner does not beat the default by more than
    that band's epsilon has no entry.
    """
    chosen = {}
    for m, candidates in timings.items():
        best, best_time = min(candidates.items(), key=lambda item: (item[1], item[0]))
        if bands is not None:
            default = defaults.get((*group, m))
            if default is None:
                raise ValueError(f"no default config measured for {(*group, m)}")
            if not candidates[default] > best_time * (1 + bands.epsilon(m)):
                continue
        chosen[m] = best
    return chosen


def legal_range(policy, group, config, lo, hi, m):
    """Clip [lo, hi] to the rows around measured |m| where |config| is legal.

    A midpoint range can reach row counts its layout does not support (a
    decode layout chosen at M = 1 with the next measured M at 8 would cover
    M = 2). Each layout's legal rows form one interval containing m, and
    preference_is_legal checks a range's endpoints, so binary searches find
    the widest legal sub-range. Rows left out keep the built-in schedule."""
    rule = json.loads(config)

    def legal(a, b):
        return preference_is_legal(policy, rule, group[2], group[3], a, b)

    if legal(lo, hi):
        return lo, hi
    if not legal(m, m):
        raise ValueError(f"{config} is not legal at its measured M={m} for {group}")
    low, high = m, hi  # largest row count h with [m, h] legal
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if legal(m, middle) else (low, middle - 1)
    top = low
    low, high = lo, m  # smallest row count l with [l, m] legal
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if legal(middle, m) else (middle + 1, high)
    return low, top


def wins_by(group, timings, defaults, margin, m):
    """Whether the winner at |m| beats the built-in schedule by more than
    |margin| (exact decimals, like the epsilon test)."""
    candidates = timings[m]
    best = min(candidates.values())
    return candidates[defaults[(*group, m)]] > best * (1 + Fraction(str(margin)))


def generate(
    target,
    provenance,
    measured,
    defaults=None,
    bands=None,
    m_rule="exact",
    forward_margin=None,
    midpoint_margin=None,
):
    if bands is None and (forward_margin is not None or midpoint_margin is not None):
        raise ValueError(
            "a forward or midpoint margin needs the noise bands and defaults"
        )
    policies = {}
    for policy in (POLICY, F32_POLICY):
        groups = {}
        sources = {group[1] for group in measured if group[0] == policy}
        if len(sources) > 1:
            raise ValueError(
                f"{policy}: one format-blind schedule needs timings of one "
                f"encoding per shape, got {sorted(sources)}"
            )
        for group, timings in measured.items():
            if group[0] != policy:
                continue
            chosen = winners(group, timings, defaults, bands)
            if m_rule == "midpoint":
                choices = {m: chosen.get(m, DEFAULT) for m in timings}
                ranges = []
                for lo, hi, c in midpoint_ranges(choices):
                    if lo > M_CAP:
                        continue
                    m = next(x for x in chosen if lo <= x <= hi and chosen[x] == c)
                    hi = min(hi, M_CAP)
                    if midpoint_margin is not None and not wins_by(
                        group, timings, defaults, midpoint_margin, m
                    ):
                        lo = hi = m
                    ranges.append((*legal_range(policy, group, c, lo, hi, m), c))
            else:
                ranges = [(m, m, c) for m, c in sorted(chosen.items())]
            if forward_margin is not None and policy == F32_POLICY:
                marked = []
                for lo, hi, c in ranges:
                    # Each range holds exactly one measured M: its own.
                    m = next(x for x in chosen if lo <= x <= hi)
                    if wins_by(group, timings, defaults, forward_margin, m):
                        marked.append((lo, hi, c))
                    else:
                        marked.append((lo, hi, c, 0))
                ranges = marked
            # With measured defaults, a shape whose built-in schedule always
            # won is still listed, with no ranges, so it is not forwarded.
            if ranges or bands is not None:
                groups[group[2:]] = ranges
        configs = sorted({r[2] for ranges in groups.values() for r in ranges})
        index = {config: i for i, config in enumerate(configs)}
        policies[policy] = {
            "configs": [json.loads(c) for c in configs],
            "groups": [
                {
                    "n": n,
                    "k": k,
                    "ranges": [
                        [lo, hi, index[c], *mark] for lo, hi, c, *mark in ranges
                    ],
                }
                for (n, k), ranges in sorted(groups.items())
            ],
        }
    table = {
        "schema_version": SCHEMA_VERSION,
        "target": target,
        "provenance": provenance,
        "policies": policies,
    }
    text = dump_table(table)
    # Generated tables obey the same validation as shipped ones.
    read_tables(text.encode(), target)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="JSON Lines candidate timings")
    parser.add_argument("--processor", required=True)
    parser.add_argument(
        "--provenance", type=Path, required=True, help="JSON object for the table"
    )
    parser.add_argument("--output", type=Path, required=True, help="table to write")
    parser.add_argument(
        "--epsilon",
        nargs="+",
        type=Fraction,
        help="relative noise threshold per M band, e.g. 0.0289 0.0412",
    )
    parser.add_argument("--m-rule", choices=("exact", "midpoint"), default="exact")
    parser.add_argument(
        "--midpoint-margin",
        type=Fraction,
        help="midpoint rule: a winner that beat the built-in schedule by no "
        "more than this covers only its own M, e.g. 0.15",
    )
    parser.add_argument(
        "--forward-margin",
        type=Fraction,
        help="FP32: forward a range to unlisted shapes only when its winner "
        "beat the built-in schedule by more than this, e.g. 0.3",
    )
    parser.add_argument(
        "--band-edges",
        nargs="*",
        type=int,
        default=[],
        help="first M of each band after the first, e.g. 16",
    )
    args = parser.parse_args()
    if args.band_edges and not args.epsilon:
        parser.error("--band-edges requires --epsilon")
    if args.forward_margin is not None and not args.epsilon:
        parser.error("--forward-margin requires --epsilon")
    if args.midpoint_margin is not None and (
        not args.epsilon or args.m_rule != "midpoint"
    ):
        parser.error("--midpoint-margin requires --epsilon and --m-rule midpoint")
    bands = NoiseBands(args.epsilon, args.band_edges) if args.epsilon else None
    provenance = json.loads(args.provenance.read_text())
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a JSON object")
    measured, defaults = read_measurements(read_lines(args.measurements))
    args.output.write_text(
        generate(
            args.processor,
            provenance,
            measured,
            defaults,
            bands,
            args.m_rule,
            args.forward_margin,
            args.midpoint_margin,
        )
    )


if __name__ == "__main__":
    main()
