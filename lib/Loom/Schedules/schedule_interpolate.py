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
    The largest measured M's choice holds above it. Where the built-in
    schedule won, no entry is emitted.
  - Shape rules, for an (N, K) the table does not list:
      nearest:   the measured shape nearest in (log N, log K);
      flops:     nearest in (log N*K, log N/K), weighting work per row twice
                 as much as aspect ratio;
      majority3: per M, the most common choice of the three nearest shapes
                 (by nearest's distance); ties go to the nearest shape.

  schedule_interpolate.py MEASUREMENTS --epsilon E0 E1 --band-edges 16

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
midpoint, whose ranges cover every M. Shape distances are compared after
rounding to 1e-9, so an exact tie between two shapes goes to the smaller
(N, K) regardless of floating-point rounding (ScheduleForwarding.cpp rounds
the same way).

With --forward-margin F it also scores what the packed compiler does for a
table generated with schedule_generate.py --forward-margin F: forward to the
nearest listed shape (every measured shape is listed), then use only that
shape's ranges whose winner beat the built-in schedule by more than F. Each
result also counts the points slower than the built-in schedule by more than
epsilon (regressions_beyond_epsilon). With --predict, the margin applies to
the predictions.
"""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from schedule_generate import NoiseBands, read_lines, read_measurements, winners
from schedule_table import DEFAULT, midpoint_ranges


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


def predict(rule, shape, m, schedules):
    """The choice for |shape| at |m| from {(n, k): ranges} of other shapes."""
    if shape in schedules:
        return lookup(schedules[shape], m)
    shapes = list(schedules)
    if rule == "nearest":
        return lookup(schedules[_ranked(shape, shapes, _nearest_distance)[0]], m)
    if rule == "flops":
        return lookup(schedules[_ranked(shape, shapes, _flops_distance)[0]], m)
    if rule == "majority3":
        ranked = _ranked(shape, shapes, _nearest_distance)[:3]
        votes = [lookup(schedules[s], m) for s in ranked]
        counts = Counter(json.dumps(v, sort_keys=True) for v in votes)
        best = max(counts.values())
        for vote in votes:  # nearest first
            if counts[json.dumps(vote, sort_keys=True)] == best:
                return vote
    if rule == "default":
        return DEFAULT
    raise ValueError(f"unknown rule {rule}")


def predict_forwarded(shape, m, listed, forwarded):
    """The packed compiler's choice for an unlisted |shape|: the nearest
    shape of |listed| (every measured shape, including those whose built-in
    schedule always won), restricted to its |forwarded| ranges."""
    if shape in listed:
        return lookup(listed[shape], m)
    source = _ranked(shape, list(listed), _nearest_distance)[0]
    return lookup(forwarded[source], m)


RULES = ("nearest", "flops", "majority3", "default")
TIE = 0.001


def shape_schedules(measured, defaults, bands, policy, encoding, m_rule="midpoint"):
    """{(n, k): ranges} from the ε-filtered winners at each measured M."""
    schedules = {}
    for (p, e, n, k), timings in measured.items():
        if (p, e) != (policy, encoding):
            continue
        chosen = winners((p, e, n, k), timings, defaults, bands)
        choices = {
            m: json.loads(chosen[m]) if m in chosen else DEFAULT for m in timings
        }
        if m_rule == "exact":
            schedules[(n, k)] = [
                (m, m, c) for m, c in sorted(choices.items()) if c is not DEFAULT
            ]
        else:
            schedules[(n, k)] = midpoint_ranges(choices)
    return schedules


def evaluate(
    measured, defaults, bands, policy, encoding, rule, m_rule, forward_margin=None
):
    """Leave each (N, K) out; score every measured point of it. With
    |forward_margin|, score predict_forwarded instead of |rule|."""
    schedules = shape_schedules(measured, defaults, bands, policy, encoding, m_rule)
    if forward_margin is not None:
        forwarded = shape_schedules(
            measured,
            defaults,
            NoiseBands([forward_margin], []),
            policy,
            encoding,
            m_rule,
        )
    logs, scored, worst, losses, points = 0.0, 0.0, (1.0, None), 0, 0
    regressions = 0
    for (p, e, n, k), timings in sorted(measured.items()):
        if (p, e) != (policy, encoding):
            continue
        others = {s: r for s, r in schedules.items() if s != (n, k)}
        for m, candidates in sorted(timings.items()):
            default = defaults[(p, e, n, k, m)]
            if forward_margin is None:
                choice = predict(rule, (n, k), m, others)
            else:
                choice = predict_forwarded((n, k), m, others, forwarded)
            spelling = (
                default if choice is DEFAULT else json.dumps(choice, sort_keys=True)
            )
            # A layout not measured here is illegal at this shape; the command
            # then falls back to the built-in schedule.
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
        "forward_margin": None if forward_margin is None else str(forward_margin),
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
    configs = profile["configs"]
    schedules = {
        (g["n"], g["k"]): [(lo, hi, configs[i]) for lo, hi, i, *_ in g["ranges"]]
        for g in profile["groups"]
    }
    hits = total = 0
    for shape, ranges in schedules.items():
        others = {s: r for s, r in schedules.items() if s != shape}
        for lo, _, config in ranges:
            hits += predict(rule, shape, lo, others) == config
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
    parser.add_argument("measurements", type=Path)
    parser.add_argument(
        "--policy", default="packed_matmul.f32_io.f16_operands.accum_f32.tree"
    )
    parser.add_argument(
        "--encoding",
        default="q4_K",
        help="the measured weights to score (provenance; the rule is format-blind)",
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
        help="also score forwarding only winners that beat the built-in "
        "schedule by more than this (schedule_generate.py --forward-margin)",
    )
    args = parser.parse_args()
    measured, defaults = read_measurements(read_lines(args.measurements))
    bands = NoiseBands(args.epsilon, args.band_edges)
    if args.predict:
        schedules = shape_schedules(
            measured, defaults, bands, args.policy, args.encoding, args.m_rule
        )
        if args.forward_margin is not None:
            forwarded = shape_schedules(
                measured,
                defaults,
                NoiseBands([args.forward_margin], []),
                args.policy,
                args.encoding,
                args.m_rule,
            )
        for line in args.predict.read_text().splitlines():
            if not line.strip():
                continue
            point = json.loads(line)
            shape = (point["n"], point["k"])
            if args.forward_margin is None:
                choice = predict(args.rule, shape, point["m"], schedules)
            else:
                choice = predict_forwarded(shape, point["m"], schedules, forwarded)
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
    for m_rule in ("midpoint", "exact"):
        results[m_rule] = []
        for rule in RULES:
            result = evaluate(
                measured, defaults, bands, args.policy, args.encoding, rule, m_rule
            )
            if table:
                result["agreement"] = agreement(
                    table, args.agreement_policy or args.policy, rule
                )
            results[m_rule].append(result)
    best_m_rule = select_m_rule(results)
    margin_results = []
    if args.forward_margin is not None:
        margin_results.append(
            evaluate(
                measured,
                defaults,
                bands,
                args.policy,
                args.encoding,
                "nearest",
                "midpoint",
                args.forward_margin,
            )
        )
    report = {
        "rule_sha256": rule_identity(),
        "chosen": {"m_rule": best_m_rule, "rule": select(results[best_m_rule])},
        "results": results["midpoint"] + results["exact"] + margin_results,
    }
    print(json.dumps(report, indent=1))
    if args.expect and list(args.expect) != [report["chosen"]["rule"], best_m_rule]:
        raise SystemExit(f"expected {args.expect}, chose {report['chosen']}")


if __name__ == "__main__":
    main()
