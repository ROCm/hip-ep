#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Choose packed schedules for shapes and row counts a table does not list.

A schedule table holds measured winners at measured (N, K, M) points. This
module defines the candidate rules that extend it, and scores them by
leave-one-shape-out on a measurement set (schedule_generate.py records):

  - M rule: a measured choice holds for every M whose log is closer to its M
    than to the neighbouring measured M's (boundary floor(sqrt(m_i * m_i+1))).
    Midpoint ranges are capped and clipped to the same legal rows as the
    generated table. Where the built-in schedule won, no entry is emitted.
  - Shape rules, for an (N, K) the table does not list:
      nearest:   the measured shape nearest in (log N, log K);
      flops:     nearest in (log N*K, log N/K), weighting work per row twice
                 as much as aspect ratio;
      majority3: per M, the most common choice of the three nearest shapes
                 (by nearest's distance); ties go to the nearest shape.

  schedule_interpolate.py MEASUREMENTS... --epsilon E0 E1 --band-edges 16

prints, for each rule, the slowdown of the predicted layout against the best
measured layout with every (N, K) held out in turn: the geomean counting a
slowdown within its band's epsilon as none (the score), the plain geomean,
the worst case and how many points lose more than epsilon. With --agreement
TABLE, it also reports how often each rule reproduces a held-out shape's
measured winners in another table (exact M only; a tiebreak, not a speed
measure).

With --predict POINTS (JSON Lines of {"n", "k", "m"}), it instead prints the
chosen rule's layout for each point from all measured shapes: the input for
scoring the frozen rule on shapes it has never seen.

Selection: the lowest score wins; rules within 0.1% of it are tied, and ties
go to the higher agreement, then to the simpler rule (RULES order). The M rule
is chosen the same way from each M rule's best score, and a tie goes to
midpoint. Shape distances are compared after
rounding to 1e-9, so an exact tie between two shapes goes to the smaller
(N, K) regardless of floating-point rounding (ScheduleForwarding.cpp rounds
the same way).

--midpoint-margin and --forward-margin apply the generator's margins to
every candidate rule in both scoring and prediction. An exact group uses its
local ranges. Other shapes can use only forwardable ranges legal at their
dimensions. --check-table checks the selected M rule against the shipped
profile, including every range and forward mark.

--encoding names the measured weights to use; with several, the generator
emits an entry only where it beats every encoding's built-in schedule, and
each encoding's points are scored against its own best layout. --previous
passes the shipped table the generator changes only where every encoding
allows it (schedule_generate.py --previous), and --keep the points that keep
its choice (schedule_generate.py --keep). A kept point keeps the previous
forward mark, and a range split around it forwards only its other rows, so
kept points can change the scores. Every --encoding must be measured.
--measured-reach limits the midpoint profile's ranges as the generator does
(schedule_generate.py --measured-reach); the exact profile is unaffected.
"""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from schedule_generate import (
    NoiseBands,
    generate,
    read_keep,
    read_lines,
    read_measurements,
)
from schedule_table import DEFAULT, F32_POLICY, preference_fits


def lookup(ranges, m):
    for lo, hi, choice in ranges:
        if lo <= m <= hi:
            return choice
    return DEFAULT


def _nearest_distance(a, b):
    return math.hypot(math.log(a[0] / b[0]), math.log(a[1] / b[1]))


def _flops_distance(a, b):
    work = math.log((a[0] * a[1]) / (b[0] * b[1]))
    aspect = math.log((a[0] / a[1]) / (b[0] / b[1]))
    return math.hypot(2 * work, aspect)


def _rounded(distance):
    """|distance| in units of 1e-9, rounded half up (as ScheduleForwarding.cpp)."""
    return math.floor(distance * 1e9 + 0.5)


def _ranked(shape, shapes, distance):
    # Ties resolve to the smaller (N, K), so the rule is deterministic.
    return sorted(shapes, key=lambda other: (_rounded(distance(shape, other)), other))


def predict(rule, shape, m, schedules, forwarded=None, policy=F32_POLICY):
    """The choice for |shape| at |m| from {(n, k): ranges} of other shapes."""
    if shape in schedules:
        return lookup(schedules[shape], m)
    if not schedules or rule == "default":
        return DEFAULT
    shapes = list(schedules)
    available = schedules if forwarded is None else forwarded

    def vote(source):
        choice = lookup(available[source], m)
        if choice is DEFAULT or not preference_fits(policy, choice, *shape, m, m):
            return DEFAULT
        return choice

    if rule == "nearest":
        return vote(_ranked(shape, shapes, _nearest_distance)[0])
    if rule == "flops":
        return vote(_ranked(shape, shapes, _flops_distance)[0])
    if rule == "majority3":
        ranked = _ranked(shape, shapes, _nearest_distance)[:3]
        votes = [vote(s) for s in ranked]
        counts = Counter(json.dumps(v, sort_keys=True) for v in votes)
        best = max(counts.values())
        for choice in votes:  # nearest first
            if counts[json.dumps(choice, sort_keys=True)] == best:
                return choice
    raise ValueError(f"unknown rule {rule}")


RULES = ("nearest", "flops", "majority3", "default")
TIE = 0.001


def shape_schedules(profile):
    """Keep every measured shape, including empty groups, in both lookups."""
    listed, forwarded = {}, {}
    for group in profile["groups"]:
        shape = group["n"], group["k"]
        listed[shape], forwarded[shape] = [], []
        for lo, hi, index, *mark in group["ranges"]:
            row = (lo, hi, profile["configs"][index])
            listed[shape].append(row)
            if not mark:
                forwarded[shape].append(row)
    return listed, forwarded


def evaluate(measured, defaults, bands, rule, m_rule, schedules, forwarded):
    """Hold out one full shape at a time from the generated table."""
    logs, scored, worst, losses, points = 0.0, 0.0, (1.0, None), 0, 0
    regressions = 0
    for (p, e, n, k), timings in sorted(measured.items()):
        others = {s: r for s, r in schedules.items() if s != (n, k)}
        for m, candidates in sorted(timings.items()):
            default = defaults[(p, e, n, k, m)]
            choice = predict(rule, (n, k), m, others, forwarded, p)
            spelling = (
                default if choice is DEFAULT else json.dumps(choice, sort_keys=True)
            )
            # The corpus omits legal layouts whose launch equalled the built-in.
            time = candidates.get(spelling, candidates[default])
            slowdown = time / min(candidates.values())
            logs += math.log(slowdown)
            points += 1
            if slowdown > 1 + bands.epsilon(m):
                losses += 1
                scored += math.log(slowdown)
            if time > candidates[default] * (1 + bands.epsilon(m)):
                regressions += 1
            if slowdown > worst[0]:
                worst = (float(slowdown), (n, k, m))
    return {
        "rule": rule,
        "m_rule": m_rule,
        "regressions_beyond_epsilon": regressions,
        "points": points,
        "score": math.exp(scored / points),
        "geomean_slowdown": math.exp(logs / points),
        "worst_slowdown": worst[0],
        "worst_at": worst[1],
        "losses_beyond_epsilon": losses,
    }


def agreement(table, policy, rule):
    """Fraction of a table's entries that |rule| reproduces from the other
    shapes, holding each (N, K) out (exact M)."""
    profile = table["policies"][policy]
    schedules, forwarded = shape_schedules(profile)
    hits = total = 0
    for shape, ranges in schedules.items():
        others = {s: r for s, r in schedules.items() if s != shape}
        for lo, _, config in ranges:
            hits += predict(rule, shape, lo, others, forwarded, policy) == config
            total += 1
    if not total:
        raise SystemExit(f"--agreement: {policy} has no entries to agree with")
    return hits / total


def select(results):
    """The chosen rule name, by the selection rule in the module docstring."""
    best = min(r["score"] for r in results)
    tied = [r for r in results if r["score"] <= best * (1 + TIE)]
    return max(
        tied,
        key=lambda r: (r.get("agreement", 0.0), -RULES.index(r["rule"])),
    )["rule"]


def select_m_rule(results):
    """The M rule with the lowest best score; within TIE, midpoint."""
    best = {m: min(r["score"] for r in rs) for m, rs in results.items()}
    lowest = min(best.values())
    tied = [m for m in ("midpoint", "exact") if best[m] <= lowest * (1 + TIE)]
    return tied[0]


def rule_identity():
    """Hash of this file: the frozen rule's identity."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("measurements", type=Path, nargs="+")
    parser.add_argument(
        "--policy", default="packed_matmul.f32_io.f16_operands.accum_f32.tree"
    )
    parser.add_argument(
        "--encoding",
        nargs="+",
        default=["q4_K"],
        help="the measured weights to score (the rule is format-blind)",
    )
    parser.add_argument(
        "--previous",
        type=Path,
        help="shipped table the generator changes only where every encoding allows it",
    )
    parser.add_argument(
        "--keep",
        type=Path,
        help="FP32 (n, k, m) points that keep the --previous table's choice",
    )
    parser.add_argument(
        "--measured-reach",
        type=Fraction,
        help="midpoint profile: end the ranges of each shape measured below "
        "the sweep's largest M at (1 + this) times its largest measured M "
        "(schedule_generate.py --measured-reach)",
    )
    parser.add_argument(
        "--forward-every",
        action="store_true",
        help="schedule_generate.py --forward-every",
    )
    parser.add_argument(
        "--previous-below",
        type=int,
        metavar="B",
        help="schedule_generate.py --previous-below",
    )
    parser.add_argument("--epsilon", nargs="+", type=Fraction, required=True)
    parser.add_argument("--band-edges", nargs="*", type=int, default=[])
    parser.add_argument("--agreement", type=Path, help="table for the tiebreak")
    parser.add_argument(
        "--agreement-policy",
        help="the --agreement table's policy (default: --policy); it must have entries",
    )
    parser.add_argument("--predict", type=Path, help="points to predict")
    parser.add_argument(
        "--expect", nargs=2, metavar=("RULE", "M_RULE"), help="fail on another choice"
    )
    parser.add_argument("--rule", choices=RULES, default="nearest")
    parser.add_argument("--m-rule", choices=("midpoint", "exact"), default="midpoint")
    parser.add_argument(
        "--forward-margin",
        type=Fraction,
        help="forward only wins larger than this margin",
    )
    parser.add_argument(
        "--midpoint-margin",
        type=Fraction,
        help="extend only wins larger than this margin between measured Ms",
    )
    parser.add_argument(
        "--check-table",
        type=Path,
        help="fail if the selected rule generates a different policy",
    )
    args = parser.parse_args()
    lines = [line for path in args.measurements for line in read_lines(path)]
    measured, defaults = read_measurements(lines)
    measured = {
        g: times
        for g, times in measured.items()
        if g[0] == args.policy and g[1] in args.encoding
    }
    if not measured:
        parser.error("no measurements for the requested policy and encoding")
    missing = sorted(set(args.encoding) - {g[1] for g in measured})
    if missing:
        parser.error(f"no measurements for encoding {', '.join(missing)}")
    bands = NoiseBands(args.epsilon, args.band_edges)
    previous = json.loads(args.previous.read_text()) if args.previous else None
    keep = read_keep(args.keep) if args.keep else None

    def profile(m_rule):
        raw = generate(
            "interpolation",
            {},
            measured,
            defaults,
            bands,
            m_rule,
            args.forward_margin,
            args.midpoint_margin,
            previous,
            keep,
            args.measured_reach if m_rule == "midpoint" else None,
            args.forward_every,
            args.previous_below,
        )
        return json.loads(raw)["policies"][args.policy]

    if args.predict:
        if args.check_table:
            parser.error("--check-table requires rule selection")
        schedules, forwarded = shape_schedules(profile(args.m_rule))
        for line in args.predict.read_text().splitlines():
            if not line.strip():
                continue
            point = json.loads(line)
            shape = (point["n"], point["k"])
            choice = predict(
                args.rule, shape, point["m"], schedules, forwarded, args.policy
            )
            print(
                json.dumps(
                    {
                        **point,
                        "rule": args.rule,
                        "m_rule": args.m_rule,
                        "config": choice,  # null: the built-in schedule
                        "rule_sha256": rule_identity(),
                    },
                    sort_keys=True,
                )
            )
        return
    table = json.loads(args.agreement.read_text()) if args.agreement else None
    results = {}
    profiles = {}
    for m_rule in ("midpoint", "exact"):
        profiles[m_rule] = profile(m_rule)
        schedules, forwarded = shape_schedules(profiles[m_rule])
        results[m_rule] = []
        for rule in RULES:
            result = evaluate(
                measured, defaults, bands, rule, m_rule, schedules, forwarded
            )
            if table:
                result["agreement"] = agreement(
                    table, args.agreement_policy or args.policy, rule
                )
            results[m_rule].append(result)
    best_m_rule = select_m_rule(results)
    report = {
        "rule_sha256": rule_identity(),
        "chosen": {"m_rule": best_m_rule, "rule": select(results[best_m_rule])},
        "results": results["midpoint"] + results["exact"],
        "midpoint_margin": (
            str(args.midpoint_margin) if args.midpoint_margin is not None else None
        ),
        "forward_margin": (
            str(args.forward_margin) if args.forward_margin is not None else None
        ),
    }
    print(json.dumps(report, indent=1))
    if args.check_table:
        shipped = json.loads(args.check_table.read_text())["policies"][args.policy]
        if profiles[best_m_rule] != shipped:
            raise SystemExit(
                f"selected {best_m_rule} profile differs from {args.check_table}"
            )
    if args.expect and list(args.expect) != [report["chosen"]["rule"], best_m_rule]:
        raise SystemExit(f"expected {args.expect}, chose {report['chosen']}")


if __name__ == "__main__":
    main()
