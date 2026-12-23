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
measured with, a table keys its groups by (N, K) only, and every emitted range
must be legal for every encoding the recipes decode. A policy may be measured
with several encodings at the same points. Where a table has no entry, each
encoding runs its own built-in schedule, so an entry is emitted only where it
beats every measured encoding's built-in schedule (see --epsilon).

For each (policy, N, K, M) the fastest config wins. Each measured
M becomes a single-row range; generated tables are never edited by hand.
The provenance object (pin, package and kernel hashes, sweep identity) is
copied verbatim into the table.

With --epsilon, a table records only measured improvements. Each
(policy, encoding, N, K, M) must then mark exactly one record as the recipe's
built-in schedule with "default": true. The fastest config is emitted only
when the default's time exceeds the winner's by more than epsilon:

  default_us > winner_us * (1 + epsilon)

Otherwise there is no entry, and that M keeps the built-in schedule. With
several encodings, a config is emitted only when every encoding's default
exceeds that config's time by more than epsilon; among those configs the one
with the lowest geomean of time over default wins. A layout an encoding did
not list at a point launched its built-in schedule and has the default's time.

With --previous TABLE, the table also changes the shipped choices only where
every measured encoding allows it. At a measured point whose previous choice
was a config P, a new config must also be no slower than P beyond epsilon for
every encoding. If none qualifies, P stays unless some encoding measures it
slower than its default beyond epsilon and none faster: a P that ties every
encoding's built-in changes no launch at the measured shape and keeps serving
the shapes it is forwarded to. A dropped P leaves the point without an entry. One
epsilon may be given for each M band; --band-edges B1 ... separate the bands,
so band i covers B(i) <= M < B(i+1). Times and thresholds compare as exact
decimals, so a speedup of exactly epsilon emits no entry.

With --keep POINTS (FP32, needs --previous), each listed (N, K, M) runs the
previous table's choice at that M, or the built-in schedule where the
previous table had none. POINTS is JSON Lines with "n", "k" and "m"; other
fields record the evidence, for example a timing of formats the sweeps did
not measure that found the new choice slower there. The kept choice covers
its previous range, within the row counts nearest the measured M closest to
that row count, with the previous forward mark; a range that covers those rows
with another choice or another forward mark is split around them and the rest
keeps its forward mark. A row count without a previous choice returns alone to
the built-in schedule.

With --previous-below B (FP32, needs --previous), every row count below B at
every measured shape runs the previous table's choice with its forward mark,
as if each were a --keep point. When the table lists the shapes the previous
table lists, a shape the table does not list also takes the previous table's
choice below B: it forwards from the same nearest group with the same ranges.

Every measured shape of a policy needs every measured encoding; a shape
missing one is an error.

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
counts between it and its neighbours. With several encodings the row counts
between measured M's would otherwise run every encoding's built-in schedule,
so a winner covers its midpoint range when it beat the built-in schedule of
any encoding by more than X, and only its own M when it beat none by more
than X. A choice equal to the previous table's at its M (re-chosen or kept)
that does not clear X keeps the previous table's range bounds instead, within
the row counts nearest its M: the previous table served those rows with it,
and no measured M between them chose otherwise.

With --measured-reach R (midpoint rule), a shape measured only below the
sweep's top row count (the largest M measured for any shape of the policy)
ends its ranges at the largest row count within a factor 1 + R of its
largest measured M:

  m_hi <= floor(largest measured M * (1 + R))

Without it, the largest measured M's choice holds up to M_CAP, so a shape
measured only at small M serves every larger M with a choice nobody timed
there. Larger M then keep the built-in schedule. Kept points (--keep) are
limited the same way. A shape measured up to the sweep's top keeps M_CAP:
no shape was timed above it, so the built-in schedule is no better measured
there.

With --forward-margin F (FP32 only; needs --epsilon), every range still
serves its own (N, K), but a shape the table does not list forwards to it
(ScheduleForwarding.h) only when its winner beat the built-in schedule by
more than F at that range's measured M:

  default_us > winner_us * (1 + F)

Other ranges are written [m_lo, m_hi, config, 0]. A narrow win at one shape
often loses at its neighbours (schedule_interpolate.py --forward-margin
scores the rule). With several encodings a shape the table does not list
would otherwise run every encoding's built-in schedule, so a range is
forwarded when its winner beat the built-in schedule of any encoding by more
than F. With --forward-every it is forwarded only when its winner beat the
built-in schedule of every encoding by more than F: a win carried by one
encoding (an IQ format's at M = 128, say) can lose for the others at a
neighbouring K. With --previous, a range whose choice equals the previous
table's at its measured M keeps the previous table's forward mark there.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
import json
import math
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


class Point:
    """The candidate times of every measured encoding at one (policy, N, K, M)."""

    def __init__(self, policy, n, k, m, per_encoding, defaults):
        self.m = m
        self.timings = {e: timings[m] for e, timings in per_encoding.items()}
        self.defaults = {}
        for encoding in per_encoding:
            key = (policy, encoding, n, k, m)
            if key not in defaults:
                raise ValueError(f"no default config measured for {key}")
            self.defaults[encoding] = defaults[key]

    def time(self, encoding, config):
        # A layout an encoding did not list launched its built-in schedule.
        timings = self.timings[encoding]
        return timings.get(config, timings[self.defaults[encoding]])

    def default_time(self, encoding):
        return self.timings[encoding][self.defaults[encoding]]

    def configs(self):
        listed = set().union(*self.timings.values())
        return sorted(listed - set(self.defaults.values()))

    def beats_defaults(self, config, margin, every=True):
        """Whether |config| beats the default by more than |margin| for every
        encoding, or with every=False for at least one."""
        margin = 1 + Fraction(str(margin))
        wins = [
            self.default_time(e) > self.time(e, config) * margin for e in self.timings
        ]
        return all(wins) if every else any(wins)

    def relative(self, config):
        """Sum over encodings of log(time / default time)."""
        return sum(
            math.log(self.time(e, config) / self.default_time(e)) for e in self.timings
        )


def point_choice(point, epsilon, previous):
    """(config, kept) for one measured point, or (DEFAULT, False)."""
    allowed = []
    for config in point.configs():
        if not point.beats_defaults(config, epsilon):
            continue
        if previous is not DEFAULT and any(
            point.time(e, config) > point.time(e, previous) * (1 + epsilon)
            for e in point.timings
        ):
            continue
        allowed.append(config)
    if allowed:
        return min(allowed, key=lambda c: (point.relative(c), c)), False
    if previous is not DEFAULT:
        # A previous choice goes only where some encoding measures it slower
        # than its built-in beyond epsilon and none faster; a tie keeps it.
        gains = point.beats_defaults(previous, epsilon, every=False)
        loses = any(
            point.time(e, previous) > point.default_time(e) * (1 + epsilon)
            for e in point.timings
        )
        if gains or not loses:
            return previous, True
    return DEFAULT, False


def previous_choices(previous, policy, n, k):
    """{(lo, hi): config json} of a previous table's policy at (N, K)."""
    if previous is None:
        return []
    profile = previous["policies"][policy]
    configs = [json.dumps(c, sort_keys=True) for c in profile["configs"]]
    for group in profile["groups"]:
        if (group["n"], group["k"]) == (n, k):
            return [(lo, hi, configs[index]) for lo, hi, index, *_ in group["ranges"]]
    return []


def previous_at(ranges, m):
    for lo, hi, config in ranges:
        if lo <= m <= hi:
            return config
    return DEFAULT


def previous_bounds(ranges, m):
    """(lo, hi) of the previous range holding row count m."""
    return next((lo, hi) for lo, hi, _ in ranges if lo <= m <= hi)


def nearest_rows(measured_ms, m):
    """(lo, hi) of the row counts whose log is closest to the measured M that
    is closest to m (the midpoint range of that M)."""
    intervals = midpoint_ranges({x: x for x in measured_ms})
    return next((lo, hi) for lo, hi, _ in intervals if lo <= m <= hi)


def previous_marks(previous, policy, n, k):
    """[(lo, hi, forwarded)] of a previous table's policy at (N, K)."""
    if previous is None:
        return []
    for group in previous["policies"][policy]["groups"]:
        if (group["n"], group["k"]) == (n, k):
            return [(lo, hi, not mark) for lo, hi, _, *mark in group["ranges"]]
    return []


def forwarded_at(marks, m):
    for lo, hi, forwarded in marks:
        if lo <= m <= hi:
            return forwarded
    return False


def read_keep(path):
    """{(n, k): {m, ...}} of a --keep file (JSON Lines with n, k and m)."""
    keep = defaultdict(set)
    for number, line in enumerate(read_lines(path), 1):
        if not line.strip():
            continue
        point = json.loads(line)
        if not isinstance(point, dict) or not {"n", "k", "m"} <= point.keys():
            raise ValueError(f"keep point {number}: needs n, k and m")
        keep[point["n"], point["k"]].add(point["m"])
    return dict(keep)


def keep_previous(ranges, earlier, marks, rows, measured_ms):
    """Make each row count in |rows| run the previous choice in |earlier|.

    A kept previous choice covers its previous range, within the row counts
    nearest the measured M closest to the row count (|measured_ms|), and keeps
    the previous table's forward mark (|marks|). A row count without a previous
    choice returns alone to the built-in schedule. A range that covers the kept
    rows with another choice or another forward mark is split around them; its
    other rows keep their forward mark."""
    for m in sorted(rows):
        shipped = previous_at(earlier, m)
        first, last = m, m
        kept_mark = ()
        if shipped is not DEFAULT:
            previous_lo, previous_hi = previous_bounds(earlier, m)
            nearest_lo, nearest_hi = nearest_rows(measured_ms, m)
            first = max(previous_lo, nearest_lo)
            last = min(previous_hi, nearest_hi)
            kept_mark = () if forwarded_at(marks, m) else (0,)
        # A range serves the kept rows as shipped only with the shipped choice
        # and its forward mark.
        kept = (shipped, kept_mark)
        split = []
        for lo, hi, config, *mark in ranges:
            if hi < first or last < lo or (config, tuple(mark)) == kept:
                split.append((lo, hi, config, *mark))
                continue
            if lo < first:
                split.append((lo, first - 1, config, *mark))
            if last < hi:
                split.append((last + 1, hi, config, *mark))
        if shipped is not DEFAULT:
            # Only ranges of the shipped choice and mark still overlap
            # [first, last]; they keep their bounds, and the kept choice fills
            # the gaps.
            start = first
            gaps = []
            for lo, hi, config, *mark in sorted(split):
                if (config, tuple(mark)) != kept or hi < start or last < lo:
                    continue
                if start < lo:
                    gaps.append((start, lo - 1))
                start = hi + 1
            if start <= last:
                gaps.append((start, last))
            split.extend((lo, hi, shipped, *kept_mark) for lo, hi in gaps)
        ranges = sorted(split)
    return ranges


def generate(
    target,
    provenance,
    measured,
    defaults=None,
    bands=None,
    m_rule="exact",
    forward_margin=None,
    midpoint_margin=None,
    previous=None,
    keep=None,
    measured_reach=None,
    forward_every=False,
    previous_below=None,
):
    if measured_reach is not None and m_rule != "midpoint":
        raise ValueError("a measured reach needs the midpoint rule")
    if bands is None and (forward_margin is not None or midpoint_margin is not None):
        raise ValueError(
            "a forward or midpoint margin needs the noise bands and defaults"
        )
    if bands is None and previous is not None:
        raise ValueError("a previous table needs the noise bands and defaults")
    if keep and previous is None:
        raise ValueError("keep points need a previous table")
    if previous_below is not None and previous is None:
        raise ValueError("--previous-below needs a previous table")
    if forward_every and forward_margin is None:
        raise ValueError("--forward-every needs a forward margin")
    unused = set(keep or {})
    policies = {}
    for policy in (POLICY, F32_POLICY):
        groups = {}
        shapes = defaultdict(dict)
        for (p, encoding, n, k), timings in measured.items():
            if p == policy:
                shapes[n, k][encoding] = timings
        # Every shape needs every encoding: an entry must beat each one's
        # built-in schedule, so a missing encoding would weaken that test.
        encodings = set().union(*shapes.values())
        for (n, k), per_encoding in sorted(shapes.items()):
            missing = sorted(encodings - per_encoding.keys())
            if missing:
                raise ValueError(
                    f"{policy} {n}x{k}: no measurements for {', '.join(missing)}"
                )
        # The largest M measured for any shape: --measured-reach limits only
        # the shapes measured below it.
        sweep_top = max(
            (max(t) for per_encoding in shapes.values() for t in per_encoding.values()),
            default=0,
        )
        for (n, k), per_encoding in shapes.items():
            group = (policy, "+".join(sorted(per_encoding)), n, k)
            rows = {frozenset(t) for t in per_encoding.values()}
            if len(rows) != 1:
                raise ValueError(f"{policy} {n}x{k}: encodings measured different M")
            if bands is None:
                if len(per_encoding) != 1:
                    raise ValueError("several encodings need the noise bands")
                ((encoding, timings),) = per_encoding.items()
                chosen = winners((policy, encoding, n, k), timings)
            else:
                earlier = previous_choices(previous, policy, n, k)
                marks = previous_marks(previous, policy, n, k)
                points = {
                    m: Point(policy, n, k, m, per_encoding, defaults)
                    for m in next(iter(per_encoding.values()))
                }
                chosen = {}
                for m, point in points.items():
                    choice, _ = point_choice(
                        point, bands.epsilon(m), previous_at(earlier, m)
                    )
                    if choice is not DEFAULT:
                        chosen[m] = choice

            def forwards(m):
                """Forwarding test. A choice equal to the previous table's at m
                keeps the previous forward mark. Another is forwarded when it
                beat the built-in of any encoding (of every encoding with
                forward_every) by more than the forward margin: a shape the
                table does not list would otherwise run every encoding's
                built-in."""
                if chosen[m] == previous_at(earlier, m):
                    return forwarded_at(marks, m)
                return points[m].beats_defaults(
                    chosen[m], forward_margin, every=forward_every
                )

            def covers_midpoints(m):
                """Midpoint test: the alternative between measured M's is every
                encoding's built-in, so one encoding's wide win is enough."""
                return points[m].beats_defaults(chosen[m], midpoint_margin, every=False)

            timings = next(iter(per_encoding.values()))
            reach = M_CAP
            if measured_reach is not None and max(timings) < sweep_top:
                factor = 1 + Fraction(str(measured_reach))
                reach = min(M_CAP, math.floor(max(timings) * factor))
            if m_rule == "midpoint":
                choices = {m: chosen.get(m, DEFAULT) for m in timings}
                ranges = []
                for lo, hi, c in midpoint_ranges(choices):
                    if lo > reach:
                        continue
                    m = next(x for x in chosen if lo <= x <= hi and chosen[x] == c)
                    hi = min(hi, reach)
                    if midpoint_margin is not None and not covers_midpoints(m):
                        if c == previous_at(earlier, m):
                            # A kept or re-chosen previous choice keeps its
                            # previous bounds within its midpoint range.
                            previous_lo, previous_hi = previous_bounds(earlier, m)
                            lo, hi = max(lo, previous_lo), min(hi, previous_hi)
                        else:
                            lo = hi = m
                    ranges.append((*legal_range(policy, group, c, lo, hi, m), c))
            else:
                ranges = [(m, m, c) for m, c in sorted(chosen.items())]
            if forward_margin is not None and policy == F32_POLICY:
                marked = []
                for lo, hi, c in ranges:
                    # Each range holds exactly one measured M: its own.
                    m = next(x for x in chosen if lo <= x <= hi)
                    if forwards(m):
                        marked.append((lo, hi, c))
                    else:
                        marked.append((lo, hi, c, 0))
                ranges = marked
            kept_rows = set()
            if policy == F32_POLICY:
                if keep and (n, k) in keep:
                    kept_rows |= keep[n, k]
                    unused.discard((n, k))
                if previous_below is not None:
                    kept_rows |= set(range(1, previous_below))
            if kept_rows:
                ranges = keep_previous(ranges, earlier, marks, kept_rows, timings)
                # A kept choice covers its previous bounds, which may reach
                # past the measured reach.
                ranges = [
                    (lo, min(hi, reach), *rest)
                    for lo, hi, *rest in ranges
                    if lo <= reach
                ]
            # With measured defaults, a shape whose built-in schedule always
            # won is still listed, with no ranges, so it is not forwarded.
            if ranges or bands is not None:
                groups[n, k] = ranges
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
    if unused:
        raise ValueError(f"keep points at unmeasured shapes: {sorted(unused)}")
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
        "--previous",
        type=Path,
        help="shipped table whose choices change only where every measured "
        "encoding allows it (needs --epsilon)",
    )
    parser.add_argument(
        "--band-edges",
        nargs="*",
        type=int,
        default=[],
        help="first M of each band after the first, e.g. 16",
    )
    parser.add_argument(
        "--keep",
        type=Path,
        help="JSON Lines of FP32 (n, k, m) points that keep the --previous "
        "table's choice",
    )
    parser.add_argument(
        "--measured-reach",
        type=Fraction,
        help="midpoint rule: end the ranges of each shape measured below the "
        "sweep's largest M at (1 + this) times its largest measured M; larger "
        "M keep the built-in schedule, e.g. 0.15",
    )
    parser.add_argument(
        "--forward-every",
        action="store_true",
        help="FP32: forward a range only when its winner beat the built-in "
        "schedule of every encoding by more than --forward-margin (default: "
        "of any encoding)",
    )
    parser.add_argument(
        "--previous-below",
        type=int,
        metavar="B",
        help="FP32: every row count below B runs the --previous table's choice "
        "with its forward mark at every measured shape, as a --keep point would",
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
    if args.previous is not None and not args.epsilon:
        parser.error("--previous requires --epsilon")
    if args.keep is not None and args.previous is None:
        parser.error("--keep requires --previous")
    if args.measured_reach is not None and args.m_rule != "midpoint":
        parser.error("--measured-reach requires --m-rule midpoint")
    if args.previous_below is not None and args.previous is None:
        parser.error("--previous-below requires --previous")
    if args.forward_every and args.forward_margin is None:
        parser.error("--forward-every requires --forward-margin")
    bands = NoiseBands(args.epsilon, args.band_edges) if args.epsilon else None
    previous = json.loads(args.previous.read_text()) if args.previous else None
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
            previous,
            read_keep(args.keep) if args.keep else None,
            args.measured_reach,
            args.forward_every,
            args.previous_below,
        )
    )


if __name__ == "__main__":
    main()
