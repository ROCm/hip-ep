#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The compare stage (CPU only): Loom against llama.cpp's Vulkan backend at
every point of a benchmark plan ("schedule": "shipped").

Only records that belong to this plan count, and the stage exits otherwise:
every Loom record must have been timed with the plan's shipped table and
rules on its target, and every Vulkan record on the GPU the Loom records name
by PCI bus id. Every point of the plan needs a Loom time and, for each Vulkan
label, a time or an unsupported mark (GGML's Vulkan backend has no kernel for
the format), and each label needs at least one time.

A point's Loom time is the lowest median among its time-stage records
(repeat 0, and any repeat timed after the Vulkan runs); each Vulkan label's
time is the median the vulkan stage kept. The ratio is Vulkan time / Loom
time, so above 1 means Loom is faster. Unsupported points are listed and
left out of the means.

For each Vulkan label, a table gives the geometric mean of the ratios per
encoding (rows) and per row-count band (columns; --bands, default M = 1 for
decode and M = 128 to 512 for prefill), with an All row over every point of
the band. Shapes with at least --vocabulary columns (output projections) get
their own table: llama.cpp usually keeps that weight in another format and
runs it at large M only for perplexity, all logits or many sequences.

Writes WORK/compare.json (every point's times and ratios, the unsupported
points and the tables) and prints the tables in Markdown."""

import json
import math

import records


def parse_bands(text):
    """'1,128-512' -> [(1, 1), (128, 512)]."""
    bands = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        bands.append((int(low), int(high or low)))
    return bands


def band_name(band):
    low, high = band
    return f"M = {low}" if low == high else f"M = {low}-{high}"


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values)) if values else None


def loom_records(work, encoding, plan):
    """{(n, k, m): the record with the lowest median} of the shipped table's
    FP32 records. Exits on a record timed with another schedule, target,
    table or rules than the plan's, or without a PCI bus id."""
    build = plan["builds"][0]
    wanted = {
        "schedule": "shipped",
        "target": plan["target"],
        "table_sha256": build.get("table_sha256"),
    }
    if build.get("rules_sha256"):
        wanted["rules_sha256"] = build["rules_sha256"]
    path = work / "runs" / encoding / "results.jsonl"
    best = {}
    for r in records.load(path):
        if r["build"] != 0 or r["storage"] != "f32":
            continue
        point = f"{encoding} {r['n']}x{r['k']} M = {r['m']}"
        found = {key: r.get(key) for key in wanted}
        if found != wanted:
            raise SystemExit(
                f"{path}: {point} was timed with {found}, not this plan's {wanted}: "
                "time into a new work directory"
            )
        if not r.get("pci_bus_id"):
            raise SystemExit(
                f"{path}: {point} has no PCI bus id; time it again with the runner "
                "the build stage installs"
            )
        key = (r["n"], r["k"], r["m"])
        if key not in best or r["median_us"] < best[key]["median_us"]:
            best[key] = r
    return best


def vulkan_records(work, encoding, label):
    """{(n, k, m): record} of one Vulkan label; empty when the label was not
    timed for this encoding."""
    path = work / "runs" / encoding / f"vulkan-{label}.jsonl"
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "median_us" not in r and "unsupported" not in r:
                raise SystemExit(f"{path}: a record without a time: {line[:200]}")
            rows[(r["n"], r["k"], r["m"])] = r
    return rows


def compare(points, labels, bands, vocabulary):
    """The tables of |points| (dicts with format, n, k, m and ratio per
    label): {label: {"layers"|"vocabulary": {row: {band: geomean}}}}."""
    tables = {}
    for label in labels:
        tables[label] = {}
        for group, keep in (
            ("layers", lambda p: p["n"] < vocabulary),
            ("vocabulary", lambda p: p["n"] >= vocabulary),
        ):
            chosen = [p for p in points if keep(p) and label in p["ratio"]]
            if not chosen:
                continue
            rows = {}
            for row in sorted({p["format"] for p in chosen}) + ["All"]:
                rows[row] = {}
                for band in bands:
                    ratios = [
                        p["ratio"][label]
                        for p in chosen
                        if row in ("All", p["format"]) and band[0] <= p["m"] <= band[1]
                    ]
                    rows[row][band_name(band)] = geomean(ratios)
            tables[label][group] = rows
    return tables


def markdown(table, bands):
    names = [band_name(b) for b in bands]
    lines = ["| Format | " + " | ".join(names) + " |"]
    lines.append("|---|" + "---:|" * len(names))
    for row, values in table.items():
        cells = [f"{values[n]:.2f}" if values[n] is not None else "" for n in names]
        label = row if row == "All" else row.upper()
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _labels(work, labels):
    if labels:
        return labels
    found = {
        path.name[len("vulkan-") : -len(".jsonl")]
        for path in (work / "runs").glob("*/vulkan-*.jsonl")
        if not path.name.endswith(("-units.jsonl", "-stops.jsonl"))
    }
    if not found:
        raise SystemExit("no Vulkan records: run the vulkan stage first")
    return sorted(found)


def run(settings, bands="1,128-512", vocabulary=32768, labels=None):
    plan = settings.plan()
    if plan.get("schedule") != "shipped":
        raise SystemExit(
            'compare needs a benchmark plan ("schedule": "shipped"): a sweep times '
            "the built-in schedule and forced layouts, not what hip-ep runs"
        )
    bands = parse_bands(bands)
    work = settings.work
    labels = _labels(work, labels)
    points, unsupported, incomplete, gpus = [], [], [], set()
    timed = {label: 0 for label in labels}
    for encoding in sorted(plan["runs"]):
        loom = loom_records(work, encoding, plan)
        vulkan = {label: vulkan_records(work, encoding, label) for label in labels}
        for shape in plan["shapes"]:
            for m in shape["m"]:
                key = (shape["n"], shape["k"], m)
                if key not in loom:
                    incomplete.append([encoding, *key, "loom"])
                    continue
                pci = loom[key]["pci_bus_id"]
                gpus.add(pci)
                point = {
                    "format": encoding,
                    "n": key[0],
                    "k": key[1],
                    "m": m,
                    "pci_bus_id": pci,
                    "loom_us": loom[key]["median_us"],
                    "vulkan_us": {},
                    "ratio": {},
                }
                for label in labels:
                    row = vulkan[label].get(key)
                    if row is None:
                        incomplete.append([encoding, *key, label])
                    elif "unsupported" in row:
                        unsupported.append([encoding, *key, label, row["unsupported"]])
                    elif (row.get("pci_bus_id") or "").lower() != pci:
                        raise SystemExit(
                            f"Vulkan ({label}) timed {encoding} {key} on PCI "
                            f"{row.get('pci_bus_id')}, Loom on {pci}: not the same GPU"
                        )
                    else:
                        point["vulkan_us"][label] = row["median_us"]
                        point["ratio"][label] = (
                            row["median_us"] / loom[key]["median_us"]
                        )
                        timed[label] += 1
                points.append(point)
    if incomplete:
        raise SystemExit(
            f"{len(incomplete)} points have no record on one side (format, N, K, M, "
            f"side), for example {incomplete[:3]}: run the time and vulkan stages "
            "to completion"
        )
    if len(gpus) > 1:
        raise SystemExit(f"the Loom records name more than one GPU: {sorted(gpus)}")
    untimed = sorted(label for label, count in timed.items() if not count)
    if untimed:
        raise SystemExit(f"no Vulkan time for {', '.join(untimed)}: nothing to compare")
    tables = compare(points, labels, bands, vocabulary)
    result = {
        "target": plan["target"],
        "pci_bus_id": next(iter(gpus)),
        "table_sha256": plan["builds"][0]["table_sha256"],
        "labels": labels,
        "bands": [band_name(b) for b in bands],
        "vocabulary_columns": vocabulary,
        "tables": tables,
        "unsupported": unsupported,
        "points": points,
    }
    (work / "compare.json").write_text(json.dumps(result, indent=1))
    for label, groups in tables.items():
        for group, table in groups.items():
            title = "output projections" if group == "vocabulary" else "layer shapes"
            print(
                f"\nVulkan ({label}) time / Loom time, {title} "
                "(above 1: Loom is faster)\n"
            )
            print(markdown(table, bands))
    if unsupported:
        print(
            f"\n{len(unsupported)} points GGML's Vulkan backend has no kernel for, "
            f"left out of the means, for example {unsupported[:3]}"
        )
