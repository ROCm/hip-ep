#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Warmed, three-round No Ring / Ring / KV-Pareto attention campaign."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
CONTEXTS = [128 << n for n in range(12)]
MODES = ["stock", "ring", "k8v8"]
LABELS = {"stock": "No Ring", "ring": "Ring", "k8v8": "KV-Pareto"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=CONTEXTS)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--min-gbps", type=float, default=130)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "status.json").exists():
        raise SystemExit("Choose a new output directory to preserve prior evidence")
    state = {"status": "running", "started": time.time(), "completed": [], "events": []}
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    for flag in (
        "HIPDNN_EP_DEBUG",
        "HIPDNN_EP_PERF",
        "HIPDNN_EP_USE_RING_ATTENTION",
        "HIPDNN_EP_USE_KV_PARETO",
    ):
        env.pop(flag, None)
    manifest = {
        "package_provenance": json.loads(
            Path(env["HIPEP_BENCH_PROVENANCE"]).read_text()
        )
        if env.get("HIPEP_BENCH_PROVENANCE")
        else {},
        "runtime_isolation": json.loads(
            Path(env["HIPEP_RUNTIME_ISOLATION"]).read_text()
        )
        if env.get("HIPEP_RUNTIME_ISOLATION")
        else {},
        "upstream": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "origin/main"],
            text=True,
        ).strip(),
        "integration": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "package": env.get("HIPEP_V3_PACKAGE"),
        "modes": MODES,
        "package_revision": Path(env["HIPEP_V3_PACKAGE"], "hip-ep-revision.txt")
        .read_text()
        .strip(),
        "drivers": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(ROOT.glob("*.py"))
        },
        "protocol": "fresh process per context/mode/round, rotating order, one untimed prefill plus 16 untimed decode steps, three measured prefill calls through 64K or one at 128K/256K, 128 measured decode calls, medians across three rounds, synchronized ORT wall time including KV updates",
        "platform": env.get(
            "HIPEP_BENCH_PLATFORM", "Unspecified SDK; see package provenance"
        ),
        "binaries": {
            k: {
                "path": env[k],
                "sha256": hashlib.sha256(Path(env[k]).read_bytes()).hexdigest(),
            }
            for k in ("HIPEP_EP_LIBRARY", "HIPEP_KERNEL_LIBRARY")
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def save():
        (args.out / "status.json").write_text(json.dumps(state, indent=2) + "\n")

    try:
        for rnd in range(1, args.rounds + 1):
            for index, ctx in enumerate(args.contexts):
                shift = (rnd - 1 + index) % 3
                for mode in MODES[shift:] + MODES[:shift]:
                    label = f"r{rnd}-{mode}-{ctx}"
                    for attempt in range(3):
                        tag = label if attempt == 0 else f"{label}-retry{attempt}"
                        command = [
                            sys.executable,
                            str(ROOT / "attention_bench.py"),
                            "--mode",
                            mode,
                            "--prompt",
                            str(ctx),
                            "--decode-steps",
                            "128",
                            "--run-dir",
                            str(args.out),
                            "--label",
                            tag,
                        ]
                        state["current"] = tag
                        save()
                        print("START", tag, flush=True)
                        with (args.out / f"{tag}.log").open("w") as log:
                            result = subprocess.run(
                                command,
                                cwd=ROOT,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                timeout=1800,
                            )
                        state["events"].append(
                            {
                                "label": tag,
                                "returncode": result.returncode,
                                "ended": time.time(),
                            }
                        )
                        save()
                        if result.returncode:
                            raise RuntimeError(
                                f"{tag} failed; see {args.out / tag}.log"
                            )
                        leg = json.loads(
                            (args.out / "legs" / f"{tag}.json").read_text()
                        )
                        assert leg["warmup"] is True
                        assert len(leg["decode"]["ms"]) == 128
                        assert len(leg["prefill"]["ms"]) == (3 if ctx <= 65536 else 1)
                        if any(
                            not (0 <= leg[phase][key]["relative_l2"] < 0.005)
                            for phase, key in [
                                ("prefill", "check_last_rows"),
                                ("decode", "check_vs_cache_oracle"),
                            ]
                        ):
                            raise RuntimeError(f"{tag}: numerical oracle failed")
                        refs = [
                            leg["stream_reference"][side]["traffic_gbps"]
                            for side in ("before", "after")
                        ]
                        if min(refs) >= args.min_gbps:
                            state["completed"].append(
                                {
                                    "round": rnd,
                                    "context": ctx,
                                    "mode": mode,
                                    "label": tag,
                                }
                            )
                            save()
                            break
                        print("RETRY unhealthy stream", tag, refs, flush=True)
                    else:
                        raise RuntimeError(
                            f"{label}: bandwidth below threshold in 3 attempts"
                        )
        rows = [
            "| Context | No Ring prefill ms | No Ring decode ms/token | Ring prefill ms | Ring decode ms/token | KV-Pareto prefill ms | KV-Pareto decode ms/token |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        summary = []
        for ctx in args.contexts:
            row = [str(ctx)]
            rec = {"context": ctx}
            for mode in MODES:
                legs = [
                    json.loads((args.out / "legs" / f"{x['label']}.json").read_text())
                    for x in state["completed"]
                    if x["context"] == ctx and x["mode"] == mode
                ]
                pre = statistics.median(x["prefill"]["median_ms"] for x in legs)
                dec = statistics.median(x["decode"]["median_ms"] for x in legs)
                row += [f"{pre:.3f}", f"{dec:.4f}"]
                rec[mode] = {"prefill_ms": pre, "decode_ms": dec}
            rows.append("| " + " | ".join(row) + " |")
            summary.append(rec)
        (args.out / "kernel-table.md").write_text("\n".join(rows) + "\n")
        (args.out / "kernel-summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        state.update(status="complete", ended=time.time())
        save()
        print("COMPLETE", args.out, flush=True)
    except BaseException as error:
        state.update(status="failed", error=str(error), ended=time.time())
        save()
        raise


if __name__ == "__main__":
    main()
