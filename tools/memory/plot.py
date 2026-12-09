#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Plot a ledger's reservation and live-buffer stacks; requires matplotlib."""

import argparse
import csv
from pathlib import Path

from ledger import analyze


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--vram",
        type=Path,
        help="CSV produced by sample_vram.py, on the same Linux host",
    )
    parser.add_argument("--card", default="card0")
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as stream:
        ledger = analyze(stream)
    if not ledger.timeline:
        parser.error("No memory events found")
    start = ledger.timeline[0][0]["time_ns"]
    times = [(r["time_ns"] - start) / 1e9 for r, _ in ledger.timeline]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, layout="constrained")
    names = sorted({c for _, k, c in ledger.totals if k == "device"})
    colors = {name: plt.get_cmap("tab20")(i % 20) for i, name in enumerate(names)}
    for axis, metric in zip(axes, ("reserved", "live")):
        categories = sorted(
            c for m, k, c in ledger.totals if m == metric and k == "device"
        )
        series = [
            [
                totals.get((metric, "device", category), 0) / 2**30
                for _, totals in ledger.timeline
            ]
            for category in categories
        ]
        if series:
            axis.stackplot(
                times,
                series,
                labels=categories,
                colors=[colors[c] for c in categories],
                step="post",
                alpha=0.8,
            )
        axis.set_ylabel(f"{metric.capitalize()} device (GiB)")
        axis.grid(alpha=0.2)
        axis.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    if args.vram:
        with args.vram.open(encoding="utf-8") as stream:
            samples = [r for r in csv.DictReader(stream) if r["card"] == args.card]
        axes[0].plot(
            [(int(r["time_ns"]) - start) / 1e9 for r in samples],
            [int(r["used_bytes"]) / 2**30 for r in samples],
            color="black",
            linewidth=1,
            label=f"whole-device {args.card}",
        )
        axes[0].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    boundaries = [
        r
        for r in ledger.marks
        if r["category"].endswith(("loaded", "generator_destroyed", "model_destroyed"))
        or r["category"] == "failed"
    ]
    for i, record in enumerate(boundaries):
        label = record["category"]
        if label.endswith("generator_destroyed") and i + 1 < len(boundaries):
            following = boundaries[i + 1]
            if (
                following["category"].endswith("model_destroyed")
                and following["time_ns"] - record["time_ns"] < 250_000_000
            ):
                continue
        label = label.replace("generator_destroyed", "done").replace(
            "model_destroyed", "unloaded"
        )
        if label.endswith(("loaded", "done", "unloaded")) or label == "failed":
            x = (record["time_ns"] - start) / 1e9
            for axis in axes:
                axis.axvline(x, color="gray", linestyle=":", linewidth=0.7)
            axes[0].text(
                x,
                0.99,
                label,
                rotation=90,
                va="top",
                fontsize=7,
                transform=axes[0].get_xaxis_transform(),
            )
    axes[1].set_xlabel("Elapsed time (s)")
    fig.suptitle("HIP EP memory ownership — pinned host memory excluded")
    fig.savefig(args.out, dpi=160)


if __name__ == "__main__":
    main()
