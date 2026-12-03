#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Serial B1 Original/Eight performance; synchronized independent phase clocks."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path
from common import WORK, get_selector_asset, save, sha
from native_inference import INSTALL, Native
from fixture import load_timing_fixture
from preflight import power
import numpy as np
import psutil
import torch


def aggregate(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    result = {}
    for variant in ["Original", "Eight"]:
        group = [r for r in rows if r["variant"] == variant and r["kind"] == "measured"]
        if len(group) != 3:
            continue
        prefill = statistics.median(r["prefill_seconds"] for r in group)
        decode = statistics.median(r["decode_seconds"] for r in group)
        result[variant] = dict(
            requests=3,
            prefix_tokens=group[0]["prefix_tokens"],
            decode_tokens=64,
            prefill_seconds_median=prefill,
            decode_seconds_median=decode,
            prefill_tps=group[0]["prefix_tokens"] / prefill,
            decode_tps=64 / decode,
        )
    if len(result) == 2:
        result["speedup"] = {
            phase: result["Eight"][phase + "_tps"] / result["Original"][phase + "_tps"]
            for phase in ["prefill", "decode"]
        }
    return dict(
        state="complete" if len(result) == 3 else "partial",
        raw_rows=str(path),
        raw_rows_sha256=sha(path),
        aggregation_script_sha256=sha(Path(__file__)),
        variants=result,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefix", type=int, choices=[4096, 16384, 32768, 65472], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    assert power()["ac_line_status"] == 1
    fixture, raw_fixture, tokens = load_timing_fixture()
    assert isinstance(tokens, list) and len(tokens) >= args.prefix + 64
    ids = torch.tensor(tokens[: args.prefix + 64], device="cuda", dtype=torch.int64)[
        None
    ]
    save(
        args.output / "input-identity.json",
        dict(
            source=str(fixture),
            source_sha256=sha(fixture),
            source_uncompressed_sha256=hashlib.sha256(raw_fixture).hexdigest(),
            count=ids.numel(),
            int64_le_sha256=hashlib.sha256(
                np.asarray(tokens[: args.prefix + 64], dtype="<i8").tobytes()
            ).hexdigest(),
        ),
    )
    asset = get_selector_asset("llama-eight")
    info = dict(
        state="loading",
        platform=platform.platform(),
        gpu=str(torch.cuda.get_device_properties(0)),
        torch=torch.__version__,
        hip=torch.version.hip,
        onnxruntime=__import__("onnxruntime").__version__,
        batch=1,
        prefix=args.prefix,
        capacity=args.prefix + 64,
        power_before=power(),
        selector_asset=asset.receipt(),
        build_hashes={
            str(p.relative_to(INSTALL)): sha(p)
            for p in [
                INSTALL / "bin/hipgpu.dll",
                INSTALL / "bin/custom_kernels_gfx1151.dll",
                INSTALL / "bin/hip-compiler.exe",
                INSTALL / "bin/hip-mlir-opt.exe",
            ]
        },
        models={},
        cold_load_seconds={},
        timing="CPU perf_counter; runtime.run synchronizes GPU before and after each full session; independent phase clocks; binding excluded",
    )
    models = {}
    for variant in ["Original", "Eight"]:
        started = time.perf_counter()
        models[variant] = Native(
            WORK / "models" / variant,
            args.prefix + 64,
            caches=models["Original"].caches if variant == "Eight" else None,
        )
        info["cold_load_seconds"][variant] = time.perf_counter() - started
        info["models"][variant] = models[variant].export
    bindings = {}
    started = time.perf_counter()
    for variant, model in models.items():
        bindings[variant] = (
            model.prepare(ids[:, : args.prefix]),
            [
                model.prepare(ids[:, p : p + 1], past=p)
                for p in range(args.prefix, args.prefix + 64)
            ],
        )
    info["binding_seconds"] = time.perf_counter() - started
    info["cache_pointers"] = {
        k: t.data_ptr() for k, t in models["Original"].caches.items()
    }
    save(args.output / "runtime.json", info)
    rows = args.output / "requests.jsonl"
    start_variant = 0 if args.prefix in [4096, 32768] else 1
    order = ["Original", "Eight"] if start_variant == 0 else ["Eight", "Original"]
    schedule = [("warmup", -1, v) for v in order]
    for pair in range(3):
        schedule.extend(
            ("measured", pair, v) for v in (order if pair % 2 == 0 else order[::-1])
        )
    replays = {}
    for kind, pair, variant in schedule:
        assert power()["ac_line_status"] == 1, "AC power disconnected"
        assert psutil.virtual_memory().available >= 4 * 2**30, "Available RAM guard"
        model = models[variant]
        pre, steps = bindings[variant]
        torch.cuda.synchronize()
        started = time.perf_counter()
        prefill_logits = model.execute(pre)
        prefill_seconds = time.perf_counter() - started
        torch.cuda.synchronize()
        started = time.perf_counter()
        for step in steps:
            final_logits = model.execute(step)
        decode_seconds = time.perf_counter() - started
        assert torch.isfinite(prefill_logits).all() and all(
            torch.isfinite(step["logits"]).all() for step in steps
        )
        assert info["cache_pointers"] == {
            k: t.data_ptr() for k, t in model.caches.items()
        }
        digest = hashlib.sha256(
            prefill_logits.cpu().numpy().tobytes()
            + final_logits.cpu().numpy().tobytes()
        ).hexdigest()
        assert variant not in replays or replays[variant] == digest, (
            "Non-deterministic replay"
        )
        replays[variant] = digest
        started = time.perf_counter()
        for step in steps:
            int(step["logits"].argmax())
        argmax_seconds = time.perf_counter() - started
        row = dict(
            kind=kind,
            pair=pair,
            variant=variant,
            prefix_tokens=args.prefix,
            decode_tokens=64,
            capacity=args.prefix + 64,
            prefill_seconds=prefill_seconds,
            decode_seconds=decode_seconds,
            prefill_tps=args.prefix / prefill_seconds,
            decode_tps=64 / decode_seconds,
            greedy_argmax_seconds_64=argmax_seconds,
            output_sha256=digest,
            available_ram_bytes=psutil.virtual_memory().available,
            power=power(),
            finished_unix=time.time(),
        )
        with rows.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
        save(args.output / "summary.json", aggregate(rows))
    assert sha(asset.weights) == asset.spec["files"]["selectors.safetensors"]
    info.update(state="complete", power_after=power(), frozen_selectors_after=True)
    save(args.output / "runtime.json", info)


if __name__ == "__main__":
    main()
