#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Warmed Qwen comparison with three fresh process rounds and median results."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT))
from support import gpu_snapshot, gpu_sysfs, peaks, tree_rss  # noqa: E402

MODES = ["stock", "ring", "k8v8"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--genai-version", choices=["0.19.0"], default="0.19.0")
    parser.add_argument(
        "--prompts", type=int, nargs="+", default=[128 << n for n in range(10)]
    )
    parser.add_argument("--skip-eight-turn", action="store_true")
    parser.add_argument("--min-gbps", type=float, default=130)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "status.json").exists():
        raise SystemExit(
            "Choose a new output directory to preserve prior campaign evidence"
        )
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    for flag in (
        "HIPDNN_EP_DEBUG",
        "HIPDNN_EP_PERF",
        "HIPDNN_EP_USE_RING_ATTENTION",
        "HIPDNN_EP_USE_KV_PARETO",
    ):
        env.pop(flag, None)
    import onnxruntime as ort
    import onnxruntime_genai as og

    if og.__version__ != args.genai_version or ort.__version__ != "1.31.0":
        raise SystemExit(
            "GenAI/ORT package versions do not match the selected campaign"
        )
    package = Path(og.__file__).parent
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
        "integration": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "package_revision": Path(env["HIPEP_V3_PACKAGE"], "hip-ep-revision.txt")
        .read_text()
        .strip(),
        "genai_version": og.__version__,
        "genai_source_revision": getattr(og, "__commit__", None),
        "ort_build_info": ort.get_build_info(),
        "ort_version": ort.__version__,
        "dependency_status": env.get(
            "HIPEP_DEPENDENCY_STATUS",
            "GenAI 0.19; record actual wheel sources in provenance",
        ),
        "platform": env.get(
            "HIPEP_BENCH_PLATFORM", "Unspecified SDK; see package provenance"
        ),
        "genai_module": og.__file__,
        "model_dir": str(args.model_dir.resolve()),
        "model_revision": "9b37cf56a001720ba7ce98ff80ea651b02e5931b",
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "protocol": "three fresh process/model rounds per length/mode, rotating modes, one untimed same-length prefill plus four selected warm-up tokens for single-turn or one untimed full eight-turn conversation, one measured request/conversation per round, four initial tokens per turn excluded, 124 timed decode steps, 128 total output tokens, TTFT through first-token selection, medians of three round results",
        "memory_scope": "0.5s sampled whole-device Linux GTT/VRAM and child process RSS; includes other processes; does not count requested HIP allocations",
        "binaries": {
            key: {"path": env[key], "sha256": sha256(env[key])}
            for key in ("HIPEP_EP_LIBRARY", "HIPEP_KERNEL_LIBRARY")
        },
        "genai_binaries": {
            path.name: {"path": str(path), "sha256": sha256(path)}
            for path in package.glob("*.so")
        },
    }
    if manifest["integration"] != manifest["package_revision"]:
        changed = subprocess.check_output(
            [
                "git",
                "-C",
                str(REPO),
                "diff",
                "--name-only",
                manifest["package_revision"],
                manifest["integration"],
            ],
            text=True,
        ).splitlines()
        if any(
            not path.startswith(("docs/", "test/", "tools/kv_pareto/"))
            for path in changed
        ):
            raise SystemExit(
                "Built package implementation does not match the integration branch"
            )
        manifest["documentation_only_changes_since_build"] = changed
    manifest["drivers"] = {
        path.name: sha256(path) for path in sorted(ROOT.glob("*.py"))
    }
    manifest["weights"] = [
        {
            "file": str(path),
            "bytes": path.stat().st_size,
            "inode": path.stat().st_ino,
            "device": path.stat().st_dev,
        }
        for path in args.model_dir.glob("*.data")
    ]
    source = Path(env.get("HIPEP_GENAI_SOURCE", ""))
    if env.get("HIPEP_GENAI_SOURCE") and (source / ".git").exists():
        manifest["genai_source_revision"] = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        diff = subprocess.check_output(["git", "-C", str(source), "diff", "HEAD"])
        (args.out / "genai-source.patch").write_bytes(diff)
        manifest["genai_source_patch_sha256"] = hashlib.sha256(diff).hexdigest()
    write_json(args.out / "manifest.json", manifest)
    state = {"status": "running", "started": time.time(), "completed": [], "events": []}

    def save():
        write_json(args.out / "status.json", state)

    def stream():
        result = subprocess.run(
            [sys.executable, str(ROOT / "stream.py"), "--stream-only"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError("Stream reference failed: " + result.stderr[-500:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    try:
        cases = [(prompt, 1) for prompt in args.prompts]
        if not args.skip_eight_turn:
            cases.append((4096, 8))
        for rnd in range(1, args.rounds + 1):
            for index, (prompt, turns) in enumerate(cases):
                capacity = prompt + 256 if turns == 1 else 33920
                models = {}
                for variant in ("fp16", "k8v8"):
                    model = args.out / "models" / f"p{prompt}-t{turns}-{variant}"
                    command = [
                        sys.executable,
                        str(ROOT / "prepare_model.py"),
                        "--model-dir",
                        str(args.model_dir),
                        "--variant",
                        variant,
                        "--max-length",
                        str(capacity),
                        "--out",
                        str(model),
                        "--embedding-amdgpu",
                    ]
                    subprocess.run(
                        command,
                        cwd=ROOT,
                        env=env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    models[variant] = model
                shift = (rnd - 1 + index) % 3
                for mode in MODES[shift:] + MODES[:shift]:
                    label = f"r{rnd}-{mode}-p{prompt}-t{turns}"
                    for attempt in range(3):
                        tag = label if attempt == 0 else f"{label}-retry{attempt}"
                        state["current"] = tag
                        save()
                        print("START", tag, flush=True)
                        before = stream()
                        dev = gpu_sysfs()
                        idle = gpu_snapshot(dev)
                        samples = []
                        edges = []
                        warmup_ended = None
                        command = [
                            sys.executable,
                            str(ROOT / "model_bench.py"),
                            "--mode",
                            mode,
                            "--model",
                            str(models["k8v8" if mode == "k8v8" else "fp16"]),
                            "--prompt",
                            str(prompt),
                            "--turns",
                            str(turns),
                            "--repeats",
                            "1",
                            "--genai-version",
                            args.genai_version,
                            "--out",
                            str(args.out / f"{tag}.json"),
                        ]
                        stop = threading.Event()
                        with (args.out / f"{tag}.log").open("w") as log:
                            proc = subprocess.Popen(
                                command,
                                cwd=ROOT,
                                env=env,
                                stdout=subprocess.PIPE,
                                stderr=log,
                                text=True,
                            )

                            def sample():
                                while not stop.is_set():
                                    snap = gpu_snapshot(dev)
                                    snap["rss"] = tree_rss(proc.pid)
                                    samples.append(snap)
                                    stop.wait(0.5)

                            thread = threading.Thread(target=sample, daemon=True)
                            thread.start()

                            def kill_timeout():
                                proc.kill()

                            timer = threading.Timer(3600, kill_timeout)
                            timer.start()
                            try:
                                for line in proc.stdout:
                                    log.write(line)
                                    log.flush()
                                    if line.startswith("WARMUP_TURN_COMPLETE"):
                                        print(tag, line.strip(), flush=True)
                                    if line.startswith("WARMUP_COMPLETE"):
                                        warmup_ended = time.time()
                                    if line.startswith("{"):
                                        rec = json.loads(line)
                                        edges.append(time.time())
                                        print(
                                            f"  {tag} request={rec['repeat']} turn={rec['turn']} TTFT={rec['ttft_s']:.3f}s decode={rec['decode_ms_mean']:.3f}ms",
                                            flush=True,
                                        )
                                proc.wait()
                            finally:
                                timer.cancel()
                                stop.set()
                                thread.join()
                                if proc.poll() is None:
                                    proc.kill()
                                    proc.wait()
                        write_json(args.out / f"{tag}.samples.json", samples)
                        if proc.returncode:
                            raise RuntimeError(
                                f"{tag} failed with {proc.returncode}; see log"
                            )
                        after = stream()
                        record = json.loads((args.out / f"{tag}.json").read_text())
                        if len(record["results"]) != turns or len(edges) != turns:
                            raise RuntimeError(f"{tag} has incomplete request records")
                        if warmup_ended is None:
                            raise RuntimeError(
                                "Missing explicit warm-up completion boundary"
                            )
                        assert [
                            rec["prompt_sha256"] for rec in record["results"]
                        ] == record["warmup_prompt_hashes"]
                        edge0 = warmup_ended
                        for rec in record["results"]:
                            assert len(rec["decode_ms"]) == 124
                            assert rec["warmup_tokens"] == 4
                            assert rec["ttft_s"] >= rec["prefill_s"]
                        for rec, edge in zip(record["results"], edges):
                            rec["peak_sampled"] = peaks(
                                [s for s in samples if edge0 <= s["t"] <= edge], idle
                            )
                            edge0 = edge
                        record.update(
                            stream_before=before,
                            stream_after=after,
                            peak_process_sampled=peaks(samples, idle),
                            command=command,
                        )
                        write_json(args.out / f"{tag}.json", record)
                        state["events"].append(
                            {
                                "label": tag,
                                "ended": time.time(),
                                "returncode": proc.returncode,
                            }
                        )
                        save()
                        if (
                            min(before["traffic_gbps"], after["traffic_gbps"])
                            >= args.min_gbps
                        ):
                            state["completed"].append(
                                {
                                    "round": rnd,
                                    "prompt": prompt,
                                    "turns": turns,
                                    "mode": mode,
                                    "label": tag,
                                }
                            )
                            save()
                            break
                        print("RETRY unhealthy stream", tag, flush=True)
                    else:
                        raise RuntimeError(
                            f"{label} remained below streaming threshold"
                        )
        summary = []
        for prompt, turns in cases:
            for turn in range(1, turns + 1):
                row = {"prompt": prompt, "turn": turn, "turns": turns}
                hashes = []
                for mode in MODES:
                    legs = [
                        x
                        for x in state["completed"]
                        if x["prompt"] == prompt
                        and x["turns"] == turns
                        and x["mode"] == mode
                    ]
                    assert len(legs) == args.rounds
                    records = [
                        r
                        for leg in legs
                        for r in json.loads(
                            (args.out / f"{leg['label']}.json").read_text()
                        )["results"]
                        if r["turn"] == turn
                    ]
                    assert len(records) == args.rounds
                    hashes.append([r["prompt_sha256"] for r in records])
                    gtt = [r["peak_sampled"]["gtt_used"] for r in records]
                    row[mode] = {
                        "prefill_s": statistics.median(r["prefill_s"] for r in records),
                        "ttft_s": statistics.median(r["ttft_s"] for r in records),
                        "decode_ms": statistics.median(
                            r["decode_ms_mean"] for r in records
                        ),
                        "rounds": args.rounds,
                        "peak_sampled_gtt_gib": max(gtt) / 2**30
                        if all(x is not None for x in gtt)
                        else None,
                    }
                if any(value != hashes[0] for value in hashes[1:]):
                    raise RuntimeError("Prompt hashes differ between model modes")
                row["context"] = (
                    prompt if turns == 1 else turn * 4096 + (turn - 1) * 128
                )
                summary.append(row)
        write_json(args.out / "model-summary.json", summary)
        for turns, filename in (
            (1, "single-turn-table.md"),
            (8, "eight-turn-table.md"),
        ):
            rows = [
                "| Context | No Ring: TTFT s / decode ms / sampled GTT GiB | Ring: TTFT s / decode ms / sampled GTT GiB | KV-Pareto: TTFT s / decode ms / sampled GTT GiB |",
                "| --- | ---: | ---: | ---: |",
            ]
            for rec in (r for r in summary if r["turns"] == turns):
                cells = [
                    str(rec["context"])
                    if turns == 1
                    else f"{rec['turn']} / {rec['context']}"
                ]
                for mode in MODES:
                    r = rec[mode]
                    gtt = r["peak_sampled_gtt_gib"]
                    memory = f"{gtt:.3f}" if gtt is not None else "unavailable"
                    cells.append(f"{r['ttft_s']:.3f} / {r['decode_ms']:.3f} / {memory}")
                rows.append("| " + " | ".join(cells) + " |")
            (args.out / filename).write_text("\n".join(rows) + "\n")
        state.update(status="complete", ended=time.time())
        save()
        print("COMPLETE", args.out, flush=True)
    except BaseException as error:
        state.update(status="failed", error=str(error), ended=time.time())
        save()
        raise


if __name__ == "__main__":
    main()
