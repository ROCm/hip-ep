#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Linux gfx1201 campaign. Each measured leg runs in a fresh GenAI process."""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ("stock", "ring", "k8v8", "tq4")
MARKERS = {
    "ring": "Ring GQA",
    "k8v8": "KV-Pareto (?:prefill|decode)",
    "tq4": "TurboQuant KV",
}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def gpu_path():
    # Resolve the logical device in a child so the monitor retains no context.
    program = """
import ctypes as c, os
lib = c.CDLL(os.environ['HIP_PATH'] + '/lib/libamdhip64.so')
b = c.create_string_buffer(32)
if lib.hipDeviceGetPCIBusId(b, len(b), 0):
    raise RuntimeError('cannot resolve HIP device 0')
print(b.value.decode().lower())
"""
    bdf = subprocess.check_output([sys.executable, "-c", program], text=True).strip()
    path = Path("/sys/bus/pci/devices") / bdf
    if not (path / "mem_info_vram_used").is_file():
        raise RuntimeError(f"No VRAM counter for {bdf}")
    return path


def snapshot(dev):
    return {k: int((dev / f"mem_info_{k}_used").read_text()) for k in ("vram", "gtt")}


def run_leg(cmd, log, dev, env, timeout, max_idle_mib=None):
    idle = snapshot(dev)
    if max_idle_mib is not None and idle["vram"] > max_idle_mib * 2**20:
        return {"status": "busy", "idle": idle}
    peak = idle.copy()
    start = time.monotonic()
    with (
        log.open("w") as output,
        subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, env=env) as p,
    ):
        try:
            while p.poll() is None:
                for k, value in snapshot(dev).items():
                    peak[k] = max(peak[k], value)
                if time.monotonic() - start >= timeout:
                    p.kill()
                    p.wait()
                    return {"status": "timeout", "idle": idle, "peak": peak}
                time.sleep(0.05)
        finally:
            if p.poll() is None:
                p.kill()
    status = "ok"
    if p.returncode:
        text = log.read_text(errors="replace")
        status = (
            "oom"
            if re.search(
                r"out of memory|hipErrorOutOfMemory|hipErrorMemoryAllocation",
                text,
                re.IGNORECASE,
            )
            else "error"
        )
    return {
        "status": status,
        "exit": p.returncode,
        "idle": idle,
        "peak": peak,
        "sample_ms": 50,
        "vram_delta": peak["vram"] - idle["vram"],
        "elapsed": time.monotonic() - start,
    }


def prepare(args, mode, capacity):
    variant = mode if mode in ("tq4", "k8v8") else "fp16"
    path = args.out / "models" / f"{variant}-{capacity}"
    cmd = [
        sys.executable,
        str(ROOT / "prepare_model.py"),
        "--model-dir",
        str(args.model),
        "--out",
        str(path),
        "--variant",
        variant,
        "--max-length",
        str(capacity),
        "--chunk-size",
        str(args.chunk),
    ]
    if variant == "tq4":
        cmd.extend(["--codec-file", str(args.codec)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return path


def check_dispatch(text, mode, layers):
    # A successful generator is insufficient. Ring is allowed to fall back to GQA.
    for other, pattern in MARKERS.items():
        matches = re.findall(pattern + r" q=(\d+) past=(\d+)", text)
        if mode != other:
            if matches:
                return False
            continue
        phases = [
            sum(int(q) > 1 and int(past) == 0 for q, past in matches),
            sum(int(q) > 1 and int(past) > 0 for q, past in matches),
            sum(int(q) == 1 and int(past) > 0 for q, past in matches),
        ]
        if min(phases) < layers:
            return False
    # Reject a partial fallback even if enough calls from other layers matched.
    dense = "[REAL] wrap_group_query_attention (slim/fused)"
    if "DISPATCH_OK" not in text:
        return False
    if mode != "stock":
        return dense not in text
    lengths = re.findall(re.escape(dense) + r": batch=1 seq_q=(\d+) ", text)
    return all(lengths.count(q) >= layers for q in ("17", "1", "33"))


def cache_prefix(cache, width, rows=17, capacity=256):
    """Copy initialized bytes only. K8V8 stores three planes per tensor."""
    import numpy as np

    if cache.shape != (1, 4, capacity, width) or cache.dtype.itemsize != 2:
        raise ValueError(f"unexpected physical cache {cache.shape} {cache.dtype}")
    raw = np.ascontiguousarray(cache).view(np.uint8).reshape(-1)
    offset = 0
    prefix = []
    for size in (256, 16, 8) if width == 140 else (width * 2,):
        end = offset + 4 * capacity * size
        plane = raw[offset:end].reshape(4, capacity, size)
        prefix.append(plane[:, :rows].tobytes())
        offset = end
    return b"".join(prefix)


def probe_model(path, mode, names):
    import numpy as np
    import onnxruntime_genai as og

    model = og.Model(path)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=256, do_sample=False)
    g = og.Generator(model, params)
    width = {"k8v8": 140, "tq4": 66}.get(mode, 256)
    g.append_tokens(np.arange(100, 117, dtype=np.int32))
    g.get_logits()
    before = {name: cache_prefix(g.get_output(name), width) for name in names}
    g.generate_next_token()
    g.generate_next_token()
    g.append_tokens(np.arange(120, 153, dtype=np.int32))
    g.generate_next_token()
    if not np.isfinite(g.get_logits()).all():
        raise RuntimeError("nonfinite output")
    for name, old in before.items():
        if cache_prefix(g.get_output(name), width) != old:
            raise RuntimeError(f"cache prefix changed in {name}")
    print(f"DISPATCH_OK tensors={len(before)} width={width} prefix=17")


def probe(path, mode, log, dev, env, max_idle_mib=None):
    import onnx

    cfg = json.loads((path / "genai_config.json").read_text())
    graph = onnx.load(
        path / cfg["model"]["decoder"]["filename"], load_external_data=False
    ).graph
    nodes = [n for n in graph.node if n.op_type == "GroupQueryAttention"]
    layers = len(nodes)
    names = [name for n in nodes for name in n.output[1:3] if name]
    if not layers or len(set(names)) != 2 * layers:
        raise RuntimeError("Expected distinct K and V outputs for every GQA layer")
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from dgpu_campaign import probe_model; "
        "probe_model(sys.argv[2], sys.argv[3], sys.argv[4:])"
    )
    settings = dict(
        env,
        HIPDNN_EP_DEBUG="1",
        HIPDNN_EP_USE_RING_ATTENTION=str(int(mode == "ring")),
        HIPDNN_EP_USE_KV_PARETO=str(int(mode == "k8v8")),
    )
    state = run_leg(
        [sys.executable, "-c", script, str(ROOT), str(path), mode, *names],
        log,
        dev,
        settings,
        600,
        max_idle_mib,
    )
    if state["status"] == "ok" and not check_dispatch(
        log.read_text(errors="replace"), mode, layers
    ):
        state["status"] = "unverified_dispatch"
    state["layers"] = layers
    return state


def summarize(legs, rounds=3):
    groups = {}
    for leg in legs:
        if leg["status"] != "ok":
            continue
        for record in leg["results"]:
            key = (leg["prompt"], leg["turns"], record["turn"], leg["mode"])
            groups.setdefault(key, []).append((leg, record))
    rows = []
    for (prompt, turns, turn, mode), pairs in sorted(groups.items()):
        if {leg["round"] for leg, _ in pairs} != set(range(rounds)) or len(
            pairs
        ) != rounds:
            continue
        hashes = {record["prompt_sha256"] for _, record in pairs}
        if len(hashes) != 1:
            raise ValueError("prompt mismatch between rounds")
        rows.append(
            {
                "prompt": prompt,
                "turns": turns,
                "turn": turn,
                "mode": mode,
                "prompt_sha256": hashes.pop(),
                "ttft_s": statistics.median(r["ttft_s"] for _, r in pairs),
                "prefill_tps": statistics.median(
                    prompt / r["prefill_s"] for _, r in pairs
                ),
                "decode_tps": statistics.median(
                    1000 / r["decode_ms_mean"] for _, r in pairs
                ),
                "peak_vram_gib": max(leg["peak"]["vram"] for leg, _ in pairs) / 2**30,
                "max_vram_delta_gib": max(leg["vram_delta"] for leg, _ in pairs)
                / 2**30,
                "peak_gtt_gib": max(leg["peak"]["gtt"] for leg, _ in pairs) / 2**30,
            }
        )
    base = {
        (r["prompt"], r["turns"], r["turn"]): r for r in rows if r["mode"] == "stock"
    }
    for r in rows:
        b = base.get((r["prompt"], r["turns"], r["turn"]))
        if b:
            if b["prompt_sha256"] != r["prompt_sha256"]:
                raise ValueError("prompt mismatch between modes")
            for name in ("decode_tps", "prefill_tps", "ttft_s"):
                r[name + "_gain_pct"] = (r[name] / b[name] - 1) * (
                    -100 if name == "ttft_s" else 100
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--codec", type=Path, required=True)
    p.add_argument(
        "--prompts", type=int, nargs="*", default=[4096, 16384, 32768, 65536, 131072]
    )
    p.add_argument("--multi-turn", action="store_true")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--native-genai", action="store_true")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument(
        "--max-idle-mib",
        type=int,
        help="Mark a leg busy if device VRAM usage already exceeds this limit",
    )
    args = p.parse_args()
    if args.chunk < 1 or any(n < 1 for n in args.prompts):
        p.error("prompt and chunk sizes must be positive")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    dev = gpu_path()
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HIPDNN_EP_STRICT="1"
    )
    for name in (
        "HIPDNN_EP_DEBUG",
        "HIPDNN_EP_PERF",
        "HIPDNN_EP_TRACE_FILE",
        "HIPDNN_EP_USE_RING_ATTENTION",
        "HIPDNN_EP_USE_KV_PARETO",
    ):
        env.pop(name, None)
    files = [
        args.codec,
        Path(env["AMDGPU_EP_PATH"]),
        Path(env["HIP_CUSTOM_KERNELS_DIR"]) / "libcustom_kernels_gfx1201.so",
    ]
    manifest = {
        "model": str(args.model.resolve()),
        "pci": dev.name,
        "chunk": args.chunk,
        "command": sys.argv,
        "sha256": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }
    save(args.out / "manifest.json", manifest)
    checks, legs = {}, []
    for mode in MODES:
        path = prepare(args, mode, 4352)
        checks[mode] = probe(
            path, mode, args.out / f"check-{mode}.log", dev, env, args.max_idle_mib
        )
        print("dispatch", mode, checks[mode]["status"], flush=True)
        save(args.out / "dispatch.json", checks)
    cases = [(n, 1) for n in args.prompts] + ([(4096, 8)] if args.multi_turn else [])
    for prompt, turns in cases:
        capacity = prompt + 256 if turns == 1 else 33920
        models = {mode: prepare(args, mode, capacity) for mode in MODES}
        for rnd in range(3):
            for mode in MODES[rnd:] + MODES[:rnd]:
                tag = f"p{prompt}-t{turns}-r{rnd}-{mode}"
                leg = {
                    "mode": mode,
                    "prompt": prompt,
                    "turns": turns,
                    "round": rnd,
                    "tag": tag,
                }
                result = args.out / (tag + ".json")
                cmd = [
                    sys.executable,
                    str(ROOT / "model_bench.py"),
                    "--mode",
                    mode,
                    "--model",
                    str(models[mode]),
                    "--prompt",
                    str(prompt),
                    "--turns",
                    str(turns),
                    "--out",
                    str(result),
                ]
                if args.native_genai:
                    cmd.append("--native-genai")
                if checks[mode]["status"] != "ok":
                    leg["status"] = "dispatch_" + checks[mode]["status"]
                else:
                    leg.update(
                        run_leg(
                            cmd,
                            args.out / (tag + ".log"),
                            dev,
                            env,
                            args.timeout,
                            args.max_idle_mib,
                        )
                    )
                    if leg["status"] == "ok":
                        rec = json.loads(result.read_text())
                        rows = rec["results"]
                        if (
                            len(rows) != turns
                            or any(len(r["decode_ms"]) != 124 for r in rows)
                            or [r["prompt_sha256"] for r in rows]
                            != rec["warmup_prompt_hashes"]
                        ):
                            leg["status"] = "incomplete"
                        else:
                            leg["results"] = [
                                {k: v for k, v in r.items() if k != "decode_ms"}
                                for r in rows
                            ]
                legs.append(leg)
                save(args.out / "legs.json", legs)
                save(args.out / "summary.json", summarize(legs))
                print(tag, leg["status"], flush=True)


if __name__ == "__main__":
    main()
