#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""One warmed model round with explicit TTFT and decode samples.

Prepare each model with prepare_model.py using capacity = prompt + 256 for
single-turn, or 33920 for eight-turn (4096 prompt + 128 output per turn).
Run one untimed same-length prefill request, followed by independent measured
generators/conversations. Exclude four initial tokens from decode timing.
No logits or cache readback is performed during timing.
Linux GPU-mapped memory must be sampled by a supervising controller;
it is not the Windows imported-HIP allocation counter used in PR #1402.
"""

import argparse
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import onnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["stock", "ring", "k8v8", "tq4"], required=True
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", type=int, default=4096)
    parser.add_argument("--turns", type=int, choices=[1, 8], default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup-tokens", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--genai-version",
        choices=["0.19.0"],
        default="0.19.0",
        help="Qualified GenAI version; use the matching CI wheel",
    )
    parser.add_argument(
        "--native-genai",
        action="store_true",
        help="Use a staged native GenAI extension instead of CI wheels",
    )
    args = parser.parse_args()
    if not 1 <= args.warmup_tokens < 128:
        raise SystemExit("Warm-up token count must be between 1 and 127")
    for key in ("HIPDNN_EP_DEBUG", "HIPDNN_EP_PERF"):
        if os.environ.get(key, "0") not in ("", "0"):
            raise SystemExit(f"{key} must be disabled for timing")
    os.environ.pop("HIPDNN_EP_USE_RING_ATTENTION", None)
    os.environ.pop("HIPDNN_EP_USE_KV_PARETO", None)
    if args.mode == "ring":
        os.environ["HIPDNN_EP_USE_RING_ATTENTION"] = "1"
    if args.mode == "k8v8":
        os.environ["HIPDNN_EP_USE_KV_PARETO"] = "1"
    import onnxruntime_genai as og

    if args.native_genai:
        # Staged pybind modules omit the wheel package version. Capture their
        # identity explicitly instead of reporting the default version.
        genai_version = (
            "sha256:" + hashlib.sha256(Path(og.__file__).read_bytes()).hexdigest()
        )
        ort_version = (
            "sha256:"
            + hashlib.sha256(Path(os.environ["ORT_LIB_PATH"]).read_bytes()).hexdigest()
        )
    else:
        import onnxruntime as ort

        genai_version, ort_version = og.__version__, ort.__version__
    if not args.native_genai and (
        genai_version != args.genai_version or ort_version != "1.31.0"
    ):
        raise SystemExit(
            f"This campaign requires GenAI {args.genai_version} and ORT 1.31.0"
        )
    cfg = json.loads((args.model / "genai_config.json").read_text())
    expected_capacity = args.prompt + 256 if args.turns == 1 else 33920
    if args.turns == 8 and args.prompt != 4096:
        raise SystemExit("Eight-turn protocol requires 4096 new prompt tokens per turn")
    if cfg["search"]["max_length"] != expected_capacity:
        raise SystemExit(f"Prepare model at capacity {expected_capacity}")
    options = cfg["model"]["decoder"]["session_options"]["provider_options"]
    selected = {
        k: v
        for entry in options
        for provider, opts in entry.items()
        for k, v in opts.items()
        if provider.lower() == "amdgpu"
    }
    effective_options = dict(selected)
    if selected.get("config_file"):
        custom = json.loads(Path(selected["config_file"]).read_text())
        effective_options = dict(custom.get("provider_options", {}), **selected)
    codec = effective_options.get("kv_cache_codec")
    if codec != {"k8v8": "k8v8_g32_planar_v1", "tq4": "tq4_mse_qr_v1"}.get(args.mode):
        raise SystemExit("Model provider options do not match the requested mode")
    hip = ctypes.CDLL(str(Path(os.environ["HIP_PATH"]) / "lib/libamdhip64.so"))

    def sync():
        status = hip.hipDeviceSynchronize()
        if status:
            raise RuntimeError(f"hipDeviceSynchronize failed: {status}")

    started = time.perf_counter()
    model = og.Model(str(args.model))
    load = time.perf_counter() - started
    graph = onnx.load(
        args.model / cfg["model"]["decoder"]["filename"], load_external_data=False
    ).graph
    prefix, suffix = cfg["model"]["decoder"]["inputs"]["past_key_names"].split("%d")
    cache_inputs = [
        value
        for value in graph.input
        if value.name.startswith(prefix) and value.name.endswith(suffix)
    ]
    width = {"k8v8": 140, "tq4": 66}.get(args.mode, 256)
    if not cache_inputs or any(
        value.type.tensor_type.shape.dim[3].dim_value != width for value in cache_inputs
    ):
        raise SystemExit(
            "Timing requires previously qualified static physical cache metadata"
        )
    shape = [1, 4, expected_capacity, width]
    record = {
        "mode": args.mode,
        "model": str(args.model),
        "genai_version": genai_version,
        "ort_version": ort_version,
        "dependency_status": os.environ.get(
            "HIPEP_DEPENDENCY_STATUS",
            "Native extension"
            if args.native_genai
            else "GenAI 0.19; record actual wheel sources in provenance",
        ),
        "genai_module": og.__file__,
        "provider_options": options,
        "effective_ep_options": effective_options,
        "capacity": expected_capacity,
        "model_load_s": load,
        "timing_scope": "TTFT from append_tokens through first-token selection and GPU synchronization, prompt-logits interval recorded separately, 124 timed decode model steps after four initial tokens, pending-token flush included on subsequent append",
        "warmup_request_count": 1,
        "warmup_prefill_tokens": args.prompt,
        "warmup_initial_tokens_per_measured_turn": args.warmup_tokens,
        "cache_readback_calls": 0,
        "cache_shape_validation": "static ONNX metadata; actual allocation qualified in separate integration process",
        "generated_tokens_per_turn": 128,
        "results": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Warm the same prompt shape and model session before a fresh measured cache.
    warm_params = og.GeneratorParams(model)
    warm_params.set_search_options(
        max_length=expected_capacity, min_length=expected_capacity, do_sample=False
    )
    warm_gen = og.Generator(model, warm_params)
    warm_rng = np.random.default_rng(1234)
    warm_hashes = []
    warm_start = time.perf_counter_ns()
    for warm_turn in range(args.turns):
        warm_ids = warm_rng.integers(
            1000,
            min(cfg["model"]["vocab_size"], 150000),
            size=(1, args.prompt),
            dtype=np.int32,
        )
        warm_hashes.append(hashlib.sha256(warm_ids.tobytes()).hexdigest())
        sync()
        warm_gen.append_tokens(warm_ids)
        sync()
        # Match the eight-turn history before the independent measured conversation.
        warm_tokens = 128 if args.turns == 8 else args.warmup_tokens
        for _ in range(warm_tokens):
            warm_gen.generate_next_token()
            sync()
        print(f"WARMUP_TURN_COMPLETE {warm_turn + 1}/{args.turns}", flush=True)
    record["warmup_request_s"] = (time.perf_counter_ns() - warm_start) / 1e9
    record["warmup_prefill_calls"] = args.turns
    record["warmup_generated_tokens_per_turn"] = (
        128 if args.turns == 8 else args.warmup_tokens
    )
    record["warmup_prompt_sha256"] = warm_hashes[0]
    record["warmup_prompt_hashes"] = warm_hashes
    del warm_gen, warm_params
    sync()
    print("WARMUP_COMPLETE", flush=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    for repeat in range(1, args.repeats + 1):
        params = og.GeneratorParams(model)
        params.set_search_options(
            max_length=expected_capacity, min_length=expected_capacity, do_sample=False
        )
        gen = og.Generator(model, params)
        rng = np.random.default_rng(1234)
        context = 0
        for turn in range(1, args.turns + 1):
            ids = rng.integers(
                1000,
                min(cfg["model"]["vocab_size"], 150000),
                size=(1, args.prompt),
                dtype=np.int32,
            )
            sync()
            start = time.perf_counter_ns()
            prompt_start = start
            gen.append_tokens(ids)
            sync()
            prefill = (time.perf_counter_ns() - start) / 1e9
            context += args.prompt
            gen.generate_next_token()
            sync()  # first token selected from prefill logits
            ttft = (time.perf_counter_ns() - prompt_start) / 1e9
            for _ in range(args.warmup_tokens - 1):
                gen.generate_next_token()
                sync()
            samples = []
            for _ in range(128 - args.warmup_tokens):
                start = time.perf_counter_ns()
                gen.generate_next_token()
                sync()
                samples.append((time.perf_counter_ns() - start) / 1e6)
            rec = {
                "repeat": repeat,
                "turn": turn,
                "context": context,
                "prompt": args.prompt,
                "prefill_s": prefill,
                "ttft_s": ttft,
                "warmup_tokens": args.warmup_tokens,
                "timed_decode_steps": 128 - args.warmup_tokens,
                "decode_ms_mean": float(np.mean(samples)),
                "decode_ms": samples,
                "cache_shape_expected": shape,
                "prompt_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
            }
            record["results"].append(rec)
            args.out.write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps(rec), flush=True)
            context += 128
        del gen, params


if __name__ == "__main__":
    main()
