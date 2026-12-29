#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""GenAI H16/H24 cache allocation, bytes, append and rejection regression.

Use --allocation-mode custom-config with CI-built GenAI 0.19 / ORT 1.31.
The generated one-layer fixture uses seed 227 and an FP64 attention reference
over dequantized history plus direct FP16 current K/V. This is a kernel/lifecycle
check, not a full-model quality evaluation. See README.md for commands.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path


import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from codec_reference import quantize

G, D, VOCAB, MAX_LENGTH = 4, 256, 16, 64
CODEC = "k8v8_g32_planar_v1"
TOL = 5e-3
CASES = {
    "stock": ({}, D),
    "k8v8": ({"kvCacheQuantizationBits": "8", "kv_cache_codec": CODEC}, 140),
    "bits8": ({"kvCacheQuantizationBits": "8"}, None),
    "direct8": ({"kvCacheQuantizationBits": "8"}, None),
    "invalid": ({"kvCacheQuantizationBits": "8", "kv_cache_codec": "invalid"}, None),
}


def build(path, heads, tables, cache_width=None):
    kv = ["batch_size", G, "past_sequence_length", cache_width or "kv_cache_dim"]
    inputs = [
        h.make_tensor_value_info(
            "input_ids", T.INT32, ["batch_size", "sequence_length"]
        ),
        h.make_tensor_value_info(
            "attention_mask", T.INT32, ["batch_size", "total_sequence_length"]
        ),
        h.make_tensor_value_info("past_key_values.0.key", T.FLOAT16, kv),
        h.make_tensor_value_info("past_key_values.0.value", T.FLOAT16, kv),
    ]
    outputs = [
        h.make_tensor_value_info(
            "logits", T.FLOAT, ["batch_size", "sequence_length", VOCAB]
        ),
        h.make_tensor_value_info("present.0.key", T.FLOAT16, kv),
        h.make_tensor_value_info("present.0.value", T.FLOAT16, kv),
    ]
    init = [
        nh.from_array(x, n)
        for n, x in [
            ("qtab", tables["q"]),
            ("ktab", tables["k"]),
            ("vtab", tables["v"]),
            ("axis1", np.array([1], np.int64)),
            ("one", np.array(1, np.int32)),
            ("channels", np.arange(VOCAB, dtype=np.int64)),
        ]
    ]
    nodes = [
        h.make_node("Gather", [n + "tab", "input_ids"], [n], axis=0) for n in "qkv"
    ]
    nodes += [
        h.make_node("ReduceSum", ["attention_mask", "axis1"], ["lengths"], keepdims=0),
        h.make_node("Sub", ["lengths", "one"], ["seqlens"]),
        h.make_node("ReduceMax", ["lengths"], ["total"], keepdims=0),
        h.make_node(
            "GroupQueryAttention",
            [
                "q",
                "k",
                "v",
                "past_key_values.0.key",
                "past_key_values.0.value",
                "seqlens",
                "total",
            ],
            ["o", "present.0.key", "present.0.value"],
            domain="com.microsoft",
            num_heads=heads,
            kv_num_heads=G,
            scale=1 / 16,
            do_rotary=0,
        ),
        # Gather, not Slice: hip-ep main 7579ebf7 fails to compile a dynamic-shape Slice
        # with a static end ("expected type tensor<?x?x16xf16>"), independent of K8V8.
        h.make_node("Gather", ["o", "channels"], ["logits16"], axis=2),
        h.make_node("Cast", ["logits16"], ["logits"], to=T.FLOAT),
    ]
    model = h.make_model(
        h.make_graph(nodes, "k8v8_genai_check", inputs, outputs, init),
        opset_imports=[h.make_opsetid("", 18), h.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, path / "decoder.onnx")


def config(path, heads, provider, allocation_mode="provider-options"):
    cfg = {
        "model": {
            "type": "llama",
            "context_length": MAX_LENGTH,
            "vocab_size": VOCAB,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "decoder": {
                "filename": "decoder.onnx",
                "head_size": D,
                "hidden_size": heads * D,
                "num_attention_heads": heads,
                "num_key_value_heads": G,
                "num_hidden_layers": 1,
                "inputs": {
                    "input_ids": "input_ids",
                    "attention_mask": "attention_mask",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "session_options": {
                    "provider_options": [{"AMDGPU": provider}],
                    "session.disable_cpu_ep_fallback": "1",
                },
            },
        },
        "search": {
            "max_length": MAX_LENGTH,
            "past_present_share_buffer": True,
            "num_beams": 1,
            "do_sample": False,
        },
    }
    if allocation_mode == "custom-config":
        template = Path(__file__).resolve().parents[2] / "etc/morphizen_config.json"
        custom = json.loads(template.read_text())
        custom.setdefault("provider_options", {}).update(provider)
        custom_path = (path / "morphizen_config.json").resolve()
        custom_path.write_text(json.dumps(custom, indent=2) + "\n")
        cfg["model"]["decoder"]["session_options"]["provider_options"] = [
            {"AMDGPU": {"profile": "hip", "config_file": str(custom_path)}}
        ]
    (path / "genai_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def unpack(raw, rows):
    """Planar K8V8 cache [1,4,L,140] -> payload, scale bits, zero for the first `rows` tokens."""
    raw = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    pay_end = G * MAX_LENGTH * D
    sc_end = pay_end + G * MAX_LENGTH * 8 * 2
    payload = raw[:pay_end].view(np.int8).reshape(G, MAX_LENGTH, D)[:, :rows]
    scale = raw[pay_end:sc_end].view(np.uint16).reshape(G, MAX_LENGTH, 8)[:, :rows]
    zero = raw[sc_end:].view(np.int8).reshape(G, MAX_LENGTH, 8)[:, :rows]
    return payload, scale, zero


def dequantize(raw, rows):
    payload, scale_bits, zero = unpack(raw, rows)
    scale = (scale_bits.astype(np.uint32) << 16).view(np.float32)
    out = (
        payload.astype(np.float32).reshape(G, rows, 8, 32) - zero[..., None]
    ) * scale[..., None]
    return out.reshape(G, rows, D)


def attention_row(q, keys, values, heads):
    """Last-query attention; q [H,256], keys/values [4,T,256] -> first 16 output channels."""
    hpg = heads // G
    s = (
        q[:hpg].astype(np.float64) @ keys[0].astype(np.float64).T / 16
    )  # head 0 uses KV group 0
    w = np.exp(s[0] - s[0].max())
    return (w / w.sum()) @ values[0].astype(np.float64)[:, :VOCAB]


def run_case(og, work, heads, tables, name, allocation_mode="provider-options"):
    if name == "direct8":
        allocation_mode = "provider-options"
    provider, want_width = CASES[name]
    path = work / f"h{heads}-{name}"
    path.mkdir(parents=True, exist_ok=True)
    cache_width = (
        (D if name == "stock" else 140) if allocation_mode == "custom-config" else None
    )
    build(path, heads, tables, cache_width)
    config(path, heads, provider, allocation_mode)
    record = {
        "case": name,
        "heads": heads,
        "provider_options": provider,
        "allocation_mode": allocation_mode,
        "genai_provider_options": json.loads((path / "genai_config.json").read_text())[
            "model"
        ]["decoder"]["session_options"]["provider_options"],
    }
    model = og.Model(str(path))
    params = og.GeneratorParams(model)
    # min_length keeps the tiny vocabulary from ending generation on EOS (as in PR #1254).
    params.set_search_options(
        max_length=MAX_LENGTH, min_length=MAX_LENGTH, do_sample=False
    )
    gen = og.Generator(model, params)
    prompt = np.arange(3, 8, dtype=np.int32)
    try:
        gen.append_tokens(prompt[None])
        np.asarray(gen.get_logits())
    except Exception as error:  # GenAI surfaces EP failures as RuntimeError
        record.update(status="rejected", error=str(error)[:400])
        try:
            record["cache_shape"] = list(gen.get_output("present.0.key").shape)
        except Exception:
            pass
        return record
    width = int(gen.get_output("present.0.key").shape[-1])
    record["cache_shape"] = list(gen.get_output("present.0.key").shape)
    if want_width is None:
        record.update(
            status="FAILED", reason=f"accepted a width-{width} cache it cannot decode"
        )
        return record
    if width != want_width:
        record.update(
            status="FAILED",
            reason=f"GenAI allocated width {width}, hip-ep needs {want_width}",
        )
        return record

    errors = []

    def q_of(t):
        return tables["q"][t].reshape(heads, D)

    def k_of(ts):
        return tables["k"][ts].reshape(-1, G, D).transpose(1, 0, 2)

    def v_of(ts):
        return tables["v"][ts].reshape(-1, G, D).transpose(1, 0, 2)

    # Prefill: no history, so attention sees the direct FP16 rows.
    seq = gen.get_sequence(0).copy()
    want = attention_row(q_of(seq[-1]), k_of(seq), v_of(seq), heads)
    got = np.asarray(gen.get_logits()).reshape(-1, VOCAB)[-1]
    errors.append(float(np.max(np.abs(got - want))))
    for _ in range(6):
        gen.generate_next_token()
        got = np.asarray(gen.get_logits()).reshape(-1, VOCAB)[-1].copy()
        seq = gen.get_sequence(0).copy()
        if name == "k8v8":
            key, value = (
                gen.get_output(f"present.0.{kind}") for kind in ("key", "value")
            )
            hist = len(seq) - 1
            keys = np.concatenate(
                [dequantize(key, hist), k_of(seq[-1:]).astype(np.float32)], 1
            )
            values = np.concatenate(
                [dequantize(value, hist), v_of(seq[-1:]).astype(np.float32)], 1
            )
            for raw, dense in ((key, k_of(seq[:hist])), (value, v_of(seq[:hist]))):
                payload, scale, zero = unpack(raw, hist)
                _, want_payload, want_scale, want_zero = quantize(dense)
                np.testing.assert_array_equal(payload, want_payload)
                np.testing.assert_array_equal(
                    scale, np.asarray(want_scale).view(np.uint16).reshape(G, hist, 8)
                )
                np.testing.assert_array_equal(zero, want_zero.reshape(G, hist, 8))
        else:
            keys, values = k_of(seq), v_of(seq)
        want = attention_row(q_of(seq[-1]), keys, values, heads)
        errors.append(float(np.max(np.abs(got - want))))
    # Repeated append must preserve old packed bytes and flush a pending token.
    append_errors = []
    for pending, new_ids in ((False, [7, 8, 9]), (True, [10, 11, 12, 13, 14])):
        np.asarray(gen.get_logits())
        previous = gen.get_sequence(0).copy()
        before = (
            [
                tuple(
                    x.copy()
                    for x in unpack(gen.get_output(f"present.0.{kind}"), len(previous))
                )
                for kind in ("key", "value")
            ]
            if name == "k8v8"
            else None
        )
        if pending:
            gen.generate_next_token()
            previous = gen.get_sequence(0).copy()
        gen.append_tokens(np.array(new_ids, np.int32)[None])
        got = np.asarray(gen.get_logits()).reshape(-1, VOCAB)[-1]
        seq = gen.get_sequence(0).copy()
        np.testing.assert_array_equal(seq, np.concatenate((previous, new_ids)))
        if name == "k8v8":
            vectors = []
            for index, kind in enumerate(("key", "value")):
                raw = gen.get_output(f"present.0.{kind}")
                old = before[index]
                for actual, expected_bytes in zip(unpack(raw, old[0].shape[1]), old):
                    np.testing.assert_array_equal(actual, expected_bytes)
                dense = (k_of if kind == "key" else v_of)(seq)
                payload, scale, zero = unpack(raw, len(seq))
                _, want_payload, want_scale, want_zero = quantize(dense)
                np.testing.assert_array_equal(payload, want_payload)
                np.testing.assert_array_equal(
                    scale,
                    np.asarray(want_scale).view(np.uint16).reshape(G, len(seq), 8),
                )
                np.testing.assert_array_equal(zero, want_zero.reshape(G, len(seq), 8))
                vectors.append(
                    np.concatenate(
                        [
                            dequantize(raw, len(previous)),
                            (k_of if kind == "key" else v_of)(new_ids),
                        ],
                        1,
                    )
                )
            keys, values = vectors
        else:
            keys, values = k_of(seq), v_of(seq)
        want = attention_row(q_of(seq[-1]), keys, values, heads)
        append_errors.append(float(np.max(np.abs(got - want))))
    worst = max(errors + append_errors)
    record.update(
        status="passed" if worst <= TOL else "FAILED",
        worst_abs_error=worst,
        tokens=int(len(seq)),
        codec_rows_byte_exact=name == "k8v8",
        append_turns=2,
        pending_token_append=True,
        append_abs_errors=append_errors,
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--heads", type=int, choices=(16, 24), default=24)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--cases", default="stock,k8v8,bits8,direct8,invalid")
    parser.add_argument(
        "--allocation-mode",
        choices=("provider-options", "custom-config"),
        default="custom-config",
    )
    args = parser.parse_args()
    if "AMDGPU_EP_PATH" not in os.environ and "HIPEP_EP_LIBRARY" in os.environ:
        os.environ["AMDGPU_EP_PATH"] = os.environ["HIPEP_EP_LIBRARY"]
    import onnxruntime_genai as og

    rng = np.random.default_rng(227)
    tables = {
        "q": rng.normal(size=(VOCAB, args.heads * D)).astype(np.float16),
        "k": rng.normal(size=(VOCAB, G * D)).astype(np.float16),
        "v": rng.normal(size=(VOCAB, G * D)).astype(np.float16),
    }
    work = args.work or Path(tempfile.mkdtemp(prefix="genai-k8v8-"))
    results = {
        "fixture": {
            "seed": 227,
            "vocab": VOCAB,
            "layers": 1,
            "heads": args.heads,
            "kv_heads": G,
            "head_dim": D,
            "logits": "first 16 output channels",
            "reference": "FP64 attention over dequantized history plus direct FP16 current K/V",
        },
        "genai_version": getattr(og, "__version__", "?"),
        "numpy_version": np.__version__,
        "table_sha256": {
            key: hashlib.sha256(value.tobytes()).hexdigest()
            for key, value in tables.items()
        },
        "amdgpu_ep_path": os.environ.get("AMDGPU_EP_PATH"),
        "cases": [],
    }
    for name in args.cases.split(","):
        results["cases"].append(
            run_case(og, work, args.heads, tables, name, args.allocation_mode)
        )
        print(json.dumps(results["cases"][-1]), flush=True)
    expected = {
        "stock": "passed",
        "k8v8": "passed",
        "bits8": "rejected",
        "direct8": "rejected",
        "invalid": "rejected",
    }
    ok = all(r["status"] == expected[r["case"]] for r in results["cases"])
    results["status"] = "passed" if ok else "FAILED"
    (work / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"status": results["status"], "work": str(work)}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
