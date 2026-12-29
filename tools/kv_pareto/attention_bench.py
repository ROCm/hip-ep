#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""One fresh-process leg of the Qwen3.8-27B attention table (stock FP16 vs K8V8 v3).

Geometry: one full-attention GQA layer of Qwen3.8-27B: 24 query heads, 4 KV
heads, head size 256, scale 1/16, external RoPE, FP16 activations. The graph is
the stock com.microsoft GroupQueryAttention node; no QDQ. K8V8 is selected only
by provider options and the cache tensors' physical width (140 carriers).

Full rows follow the PR #1254 table: prompt P, capacity P + 128, one fresh
prefill call of P tokens (timed; 3 measured calls through 64K, 1 at 128K, after
one untimed warm call), then 128 decode steps at lengths P+1 .. P+128 (one
untimed warm pass of 16 steps first). Synthetic rows (--synthetic) use capacity
262,144: seeded random history is written directly into the cache (FP16 rows for
stock; the same values encoded by hip_k8v8_encode for K8V8), 8 warm decode
steps, then 128 measured steps ending at the last cache row. No prefill or TTFT.

Timing: synchronized run_with_iobinding per call, GPU-resident I/O, uploads and
length writes outside the timer. A shader streaming kernel brackets the decode
block as the bandwidth reference. Validation: final decode step and the last
prefill rows against an FP64 oracle (over the dequantized packed cache for
K8V8), plus byte-exact codec rows for sampled cache rows.
"""

import argparse
import ctypes as C
import gc
import json
import os
import time
from pathlib import Path


import numpy as np
import onnx
from onnx import TensorProto
from onnx import helper

from codec_reference import quantize
from support import StreamReference, gpu_state
from support import Device
from support import session

H, G, D = 24, 4, 256
WIDTH = {"stock": 256, "ring": 256, "k8v8": 140}
CODEC_OPTIONS = {"kvCacheQuantizationBits": "8", "kv_cache_codec": "k8v8_g32_planar_v1"}
SYNTHETIC_CAPACITY = 262144
DECODE_STEPS, DECODE_WARM, SYNTHETIC_WARM = 128, 16, 8
LAYERS = 16  # Qwen3.8-27B full-attention layers
CHECK_ROWS = 2
ACT_SCALE = 0.25
STREAM_ARRAY_BYTES = 128 << 20


def make_model(path, capacity, width, heads=H):
    hidden = {"query": heads * D, "key": G * D, "value": G * D}
    inputs = [
        helper.make_tensor_value_info(n, TensorProto.FLOAT16, [1, "N", d])
        for n, d in hidden.items()
    ]
    inputs += [
        helper.make_tensor_value_info(n, TensorProto.FLOAT16, [1, G, capacity, width])
        for n in ["past_key", "past_value"]
    ]
    inputs += [
        helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [1]),
        helper.make_tensor_value_info("total_seq", TensorProto.INT32, []),
    ]
    outputs = [
        helper.make_tensor_value_info(
            "output", TensorProto.FLOAT16, [1, "N", heads * D]
        )
    ]
    outputs += [
        helper.make_tensor_value_info(n, TensorProto.FLOAT16, [1, G, capacity, width])
        for n in ["present_key", "present_value"]
    ]
    node = helper.make_node(
        "GroupQueryAttention",
        [x.name for x in inputs],
        [x.name for x in outputs],
        name="qwen38_27b_full_attention",
        domain="com.microsoft",
        num_heads=heads,
        kv_num_heads=G,
        scale=1 / 16,
        do_rotary=0,
        rotary_interleaved=0,
    )
    model = helper.make_model(
        helper.make_graph([node], "qwen38_27b_gqa", inputs, outputs),
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 13
    onnx.checker.check_model(model)
    onnx.save(model, path)


class Bound:
    """Fixed-N binding; past/present caches alias one device buffer each."""

    def __init__(self, sess, device, n, caches, total_seq, heads=H):
        self.sess, self.device = sess, device
        self.inputs = {
            name: device.empty((1, n, d), np.float16)
            for name, d in [("query", heads * D), ("key", G * D), ("value", G * D)]
        }
        self.inputs["seqlens_k"] = device.empty([1], np.int32)
        self.inputs["past_key"], self.inputs["past_value"] = caches
        self.inputs["total_seq"] = total_seq
        self.outputs = {
            "output": device.empty((1, n, heads * D), np.float16),
            "present_key": caches[0],
            "present_value": caches[1],
        }
        self.binding = sess.io_binding()
        for name, value in self.inputs.items():
            self.binding.bind_ortvalue_input(name, value)
        for name, value in self.outputs.items():
            self.binding.bind_ortvalue_output(name, value)

    def write(self, feed):
        for name, value in feed.items():
            self.device.upload(value, self.inputs[name])

    def length(self, seqlens_k):
        self.device.upload(np.array([seqlens_k], np.int32), self.inputs["seqlens_k"])

    def run(self):
        self.sess.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()


def dequantize_cache(raw, capacity, length):
    """Packed cache bytes -> FP32 [4, length, 256] exactly as the decoder sees it."""
    raw = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    pay_end = G * capacity * D
    sc_end = pay_end + G * capacity * 8 * 2
    payload = raw[:pay_end].view(np.int8).reshape(G, capacity, D)[:, :length]
    scale_bits = raw[pay_end:sc_end].view(np.uint16).reshape(G, capacity, 8)[:, :length]
    zero = raw[sc_end:].view(np.int8).reshape(G, capacity, 8)[:, :length]
    scale = (scale_bits.astype(np.uint32) << 16).view(np.float32)
    out = (
        payload.astype(np.float32).reshape(G, length, 8, 32)
        - zero.astype(np.float32)[..., None]
    ) * scale[..., None]
    return out.reshape(G, length, D)


def check_codec_rows(raw, capacity, heads_values, rows):
    """Byte-exact payload/scale/zero for sampled rows against the reference codec."""
    raw = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    pay_end = G * capacity * D
    sc_end = pay_end + G * capacity * 8 * 2
    payload = raw[:pay_end].view(np.int8).reshape(G, capacity, D)
    scale_bits = raw[pay_end:sc_end].view(np.uint16).reshape(G, capacity, 8)
    zero = raw[sc_end:].view(np.int8).reshape(G, capacity, 8)
    _, want_payload, want_scale, want_zero = quantize(heads_values)
    want_scale = np.asarray(want_scale).view(np.uint16).reshape(G, len(rows), 8)
    np.testing.assert_array_equal(payload[:, rows], want_payload)
    np.testing.assert_array_equal(scale_bits[:, rows], want_scale)
    np.testing.assert_array_equal(zero[:, rows], want_zero.reshape(G, len(rows), 8))


def oracle(q_rows, positions, keys, values, scale=1 / 16):
    """q_rows [r, H, 256]; keys/values [4, T, 256]; causal; returns FP64 [r, H*256]."""
    out = np.empty((len(positions), H, D))
    for g in range(G):
        k = keys[g].astype(np.float64)
        v = values[g].astype(np.float64)
        for r, p in enumerate(positions):
            qs = q_rows[r, g * (H // G) : (g + 1) * (H // G)].astype(np.float64)
            s = qs @ k[: p + 1].T * scale
            w = np.exp(s - s.max(-1, keepdims=True))
            out[r, g * (H // G) : (g + 1) * (H // G)] = (
                w / w.sum(-1, keepdims=True)
            ) @ v[: p + 1]
    return out.reshape(len(positions), H * D)


def compare(actual, expected):
    actual = actual.astype(np.float64).reshape(-1)
    expected = expected.reshape(-1)
    rel = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    cos = float(actual @ expected / (np.linalg.norm(actual) * np.linalg.norm(expected)))
    return {
        "relative_l2": rel,
        "cosine": cos,
        "max_abs": float(np.abs(actual - expected).max()),
    }


def hip_memory(device):
    free, total = C.c_size_t(), C.c_size_t()
    device.hip.hipMemGetInfo.argtypes = [C.POINTER(C.c_size_t)] * 2
    device.check(device.hip.hipMemGetInfo(C.byref(free), C.byref(total)))
    return total.value - free.value


def main():
    global H, LAYERS, DECODE_STEPS
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(WIDTH), required=True)
    parser.add_argument("--prompt", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--prefill-reps", type=int, default=None)
    parser.add_argument(
        "--no-warmup", action="store_true", help="retain first calls, as in PR #1402"
    )
    parser.add_argument("--decode-steps", type=int, default=DECODE_STEPS)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--variant", default=None, help="label recorded in the report")
    parser.add_argument(
        "--heads",
        type=int,
        choices=[24, 16],
        default=24,
        help="24 = Qwen3.8-27B layer (16 full-attention layers); "
        "16 = Qwen3.5-4B layer (8 full-attention layers)",
    )
    args = parser.parse_args()
    DECODE_STEPS = args.decode_steps
    assert DECODE_STEPS > 0
    H = args.heads
    LAYERS = 16 if H == 24 else 8
    for key in ["HIPDNN_EP_PERF", "HIPDNN_EP_DEBUG"]:
        assert os.getenv(key, "0") in ("", "0"), f"{key} must be off for timing"
    synthetic = args.synthetic
    assert synthetic != (args.prompt > 0), "give --prompt P or --synthetic"
    P = args.prompt
    capacity = SYNTHETIC_CAPACITY if synthetic else P + DECODE_STEPS
    # KV-Pareto bounds (same as Ring attention): capacity <= 262,272 and up to
    # 262,144 new tokens per call, so a 256K prompt plus 128 decode steps fits.
    assert capacity <= 262272 and (synthetic or P <= 262144)
    reps = args.prefill_reps or (3 if P <= 65536 else 1)
    width, packed = WIDTH[args.mode], args.mode == "k8v8"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "models").mkdir(exist_ok=True)
    path = args.run_dir / "models" / f"{args.label}.onnx"
    make_model(path, capacity, width, heads=H)

    # KV-Pareto builds honor the codec only with the opt-in flag (read once per
    # process); stock legs leave it unset and run hip-ep's default path.
    if packed:
        os.environ["HIPDNN_EP_USE_KV_PARETO"] = "1"
    else:
        os.environ.pop("HIPDNN_EP_USE_KV_PARETO", None)
    os.environ.pop("HIPDNN_EP_USE_RING_ATTENTION", None)
    if args.mode == "ring":
        os.environ["HIPDNN_EP_USE_RING_ATTENTION"] = "1"
    compile_start = time.perf_counter()
    sess = session(path, provider_options=CODEC_OPTIONS if packed else None)
    compile_s = time.perf_counter() - compile_start
    device = Device()
    loaded = sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libcustom_kernels_" in line
        }
    )
    assert len(loaded) == 1, loaded
    assert (
        Path(loaded[0]).resolve() == Path(os.environ["HIPEP_KERNEL_LIBRARY"]).resolve()
    )
    vram_start = hip_memory(device)

    caches = [device.zeros((1, G, capacity, width), np.float16) for _ in range(2)]
    total_seq = device.upload(np.array(capacity, np.int32))
    rng = np.random.default_rng(20261020)
    history = 0
    report = {
        "mode": args.mode,
        "variant": args.variant or args.mode,
        "capacity": capacity,
        "prompt": None if synthetic else P,
        "synthetic": synthetic,
        "geometry": {"num_heads": H, "kv_num_heads": G, "head_dim": D, "scale": 1 / 16},
        "layers": LAYERS,
        "loaded_kernel_library": loaded[0],
        "compile_s": compile_s,
        "warmup": not args.no_warmup,
    }

    if synthetic:
        history = capacity - DECODE_STEPS - SYNTHETIC_WARM
        hist_k = (rng.normal(size=(G, history, D)) * ACT_SCALE).astype(np.float16)
        hist_v = (rng.normal(size=(G, history, D)) * ACT_SCALE).astype(np.float16)
        if packed:
            lib = C.CDLL(os.environ["HIPEP_KERNEL_LIBRARY"])
            # KV-Pareto builds renamed the encoder; older packages keep hip_k8v8_encode.
            encode = (
                getattr(lib, "hip_kv_pareto_k8v8_encode", None) or lib.hip_k8v8_encode
            )
            encode.argtypes = [C.c_void_p] * 5 + [C.c_int] * 3
            chunk = 8192
            kbuf = device.empty((chunk, G, D), np.float16)
            vbuf = device.empty((chunk, G, D), np.float16)
            for start in range(0, history, chunk):
                n = min(chunk, history - start)
                kx = np.zeros((chunk, G, D), np.float16)
                vx = np.zeros((chunk, G, D), np.float16)
                kx[:n] = hist_k[:, start : start + n].transpose(1, 0, 2)
                vx[:n] = hist_v[:, start : start + n].transpose(1, 0, 2)
                device.upload(kx, kbuf)
                device.upload(vx, vbuf)
                rc = encode(
                    None,
                    kbuf.data_ptr(),
                    vbuf.data_ptr(),
                    caches[0].data_ptr(),
                    caches[1].data_ptr(),
                    start,
                    n,
                    capacity,
                )
                assert rc == 0, rc
                device.sync()
            del kbuf, vbuf
        else:
            full = np.zeros((1, G, capacity, D), np.float16)
            full[0, :, :history] = hist_k
            device.upload(full, caches[0])
            full[0, :, :history] = hist_v
            device.upload(full, caches[1])
            del full
        report["prefill"] = None
    else:
        history = P
        q = (rng.normal(size=(1, P, H * D)) * ACT_SCALE).astype(np.float16)
        k = (rng.normal(size=(1, P, G * D)) * ACT_SCALE).astype(np.float16)
        v = (rng.normal(size=(1, P, G * D)) * ACT_SCALE).astype(np.float16)
        prefill = Bound(sess, device, P, caches, total_seq, heads=H)
        prefill.write({"query": q, "key": k, "value": v})
        prefill.length(P - 1)
        times = []
        for i in range(reps + (not args.no_warmup)):
            device.sync()
            begin = time.perf_counter_ns()
            prefill.run()
            elapsed = (time.perf_counter_ns() - begin) / 1e6
            if args.no_warmup or i:
                times.append(elapsed)
        vram_prefill = hip_memory(device)
        out = device.read(prefill.outputs["output"])[0]
        rows = list(range(P - CHECK_ROWS, P))
        hist_k = k[0].reshape(P, G, D).transpose(1, 0, 2)
        hist_v = v[0].reshape(P, G, D).transpose(1, 0, 2)
        expected = oracle(q[0, rows].reshape(-1, H, D), rows, hist_k, hist_v)
        prefill_check = compare(out[rows], expected)
        report["prefill"] = {
            "measured_calls": reps,
            "ms": times,
            "median_ms": float(np.median(times)),
            "check_last_rows": prefill_check,
        }
        report["prefill_output_fingerprint"] = float(
            np.abs(out[rows].astype(np.float64)).sum()
        )
        report["vram_after_prefill_bytes"] = vram_prefill
        del prefill, q, k, v, out
        gc.collect()

    # Codec bytes for sampled history rows (encoder check).
    if packed:
        sample = sorted(
            set(
                list(range(min(16, history)))
                + list(range(max(0, history - 16), history))
                + rng.integers(0, history, 32).tolist()
            )
        )
        for idx, cache in enumerate(caches):
            raw = device.read(cache)
            check_codec_rows(
                raw, capacity, (hist_k if idx == 0 else hist_v)[:, sample], sample
            )
            del raw
        report["codec_rows_checked"] = len(sample)

    # Decode.
    steps = DECODE_STEPS + (SYNTHETIC_WARM if synthetic else 0)
    step_q = (rng.normal(size=(steps, 1, 1, H * D)) * ACT_SCALE).astype(np.float16)
    step_k = (rng.normal(size=(steps, 1, 1, G * D)) * ACT_SCALE).astype(np.float16)
    step_v = (rng.normal(size=(steps, 1, 1, G * D)) * ACT_SCALE).astype(np.float16)
    decode = Bound(sess, device, 1, caches, total_seq, heads=H)
    stream = StreamReference(device, STREAM_ARRAY_BYTES)

    def run_steps(indices, timed):
        host = []
        for i in indices:
            decode.write({"query": step_q[i], "key": step_k[i], "value": step_v[i]})
            decode.length(history + i)
            device.sync()
            begin = time.perf_counter_ns()
            decode.run()
            if timed:
                host.append((time.perf_counter_ns() - begin) / 1e6)
        return host

    if synthetic:
        run_steps(range(SYNTHETIC_WARM), False)
        measured = range(SYNTHETIC_WARM, steps)
    else:
        if not args.no_warmup:
            run_steps(range(min(DECODE_WARM, steps)), False)
        measured = range(steps)
    state_before = gpu_state()
    stream_before = stream.measure()
    gc.collect()
    gc.disable()
    host = run_steps(measured, True)
    gc.enable()
    stream_after = stream.measure()
    state_after = gpu_state()
    stream.close()
    vram_decode = hip_memory(device)

    # Final decode step vs FP64 oracle over exactly what the cache holds.
    total = history + steps
    actual = device.read(decode.outputs["output"])[0]
    raw_k, raw_v = device.read(caches[0]), device.read(caches[1])
    if packed:
        keys = dequantize_cache(raw_k, capacity, total)
        values = dequantize_cache(raw_v, capacity, total)
        tail_k = step_k[:, 0, 0].reshape(steps, G, D).transpose(1, 0, 2)
        tail_v = step_v[:, 0, 0].reshape(steps, G, D).transpose(1, 0, 2)
        # The current token is attended from its direct FP16 K/V.
        keys[:, -1] = tail_k[:, -1]
        values[:, -1] = tail_v[:, -1]
        tail_rows = list(range(history, total))
        check_codec_rows(raw_k, capacity, tail_k, tail_rows)
        check_codec_rows(raw_v, capacity, tail_v, tail_rows)
        # Quantization error of the stored history vs the FP16 values.
        dense_k = np.concatenate([hist_k, tail_k], axis=1)
        dense_v = np.concatenate([hist_v, tail_v], axis=1)
    else:
        keys = raw_k[0, :, :total]
        values = raw_v[0, :, :total]
        hist_k = hist_v = None
        dense_k, dense_v = keys, values
    del raw_k, raw_v
    q_last = step_q[-1].reshape(1, H, D)
    packed_reference = oracle(q_last, [total - 1], keys, values)
    dense_reference = (
        oracle(q_last, [total - 1], dense_k, dense_v) if packed else packed_reference
    )
    decode_check = compare(actual, packed_reference)
    decode_vs_dense = compare(actual, dense_reference)
    compression_only = compare(packed_reference, dense_reference)
    del keys, values, dense_k, dense_v

    cache_bytes = 2 * G * capacity * width * 2
    report.update(
        {
            "status": "passed",
            "decode": {
                "steps": len(host),
                "ms": host,
                "median_ms": float(np.median(host)),
                "mean_ms": float(np.mean(host)),
                "lengths": [history + measured[0] + 1, total],
                "check_vs_cache_oracle": decode_check,
                "check_vs_fp16_history": decode_vs_dense,
                "compression_only_vs_fp16_history": compression_only,
                "references": {
                    "kernel": "GPU output vs FP64 oracle over same dequantized history and direct current FP16 row",
                    "original": "GPU output vs FP64 attention over original FP16 history/current row",
                    "compression_only": "FP64 dequantized-history oracle vs FP64 original-FP16-history oracle",
                },
            },
            "stream_reference": {"before": stream_before, "after": stream_after},
            "gpu_state": {"before": state_before, "after": state_after},
            "memory": {
                "kv_bytes_per_layer": cache_bytes,
                "kv_gib_all_layers": cache_bytes * LAYERS / 2**30,
                "history_bytes_read_per_decode_step_at_end": 2
                * G
                * total
                * (280 if packed else 512),
                "vram_used_start_bytes": vram_start,
                "vram_used_after_decode_bytes": vram_decode,
            },
            "timing_scope": "synchronized run_with_iobinding per call; GPU-resident I/O; uploads outside",
        }
    )
    del sess
    gc.collect()
    (args.run_dir / "legs").mkdir(exist_ok=True)
    (args.run_dir / "legs" / f"{args.label}.json").write_text(
        json.dumps(report, indent=2)
    )
    summary = {
        "mode": args.mode,
        "prompt": P,
        "synthetic": synthetic,
        "prefill_ms": report["prefill"]["median_ms"] if report["prefill"] else None,
        "decode_ms": report["decode"]["median_ms"],
        "decode_rel_l2": decode_check["relative_l2"],
        "vs_fp16_cos": decode_vs_dense["cosine"],
        "stream_gbps": [stream_before["traffic_gbps"], stream_after["traffic_gbps"]],
    }
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
