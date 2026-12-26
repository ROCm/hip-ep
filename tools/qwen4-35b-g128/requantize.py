#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Build GS128 INT4 weights for Qwen4-35B-A3B from its BF16 checkpoint."""

import argparse
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

BLOCK = 128


class Checkpoint:
    def __init__(self, path):
        self.tensors = {}
        for shard in sorted(path.glob("*.safetensors")):
            with shard.open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                header = json.loads(stream.read(size))
            for name, metadata in header.items():
                if name == "__metadata__":
                    continue
                if name in self.tensors:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                self.tensors[name] = (shard, 8 + size, metadata)

    def __getitem__(self, name):
        shard, start, tensor = self.tensors[name]
        lo, hi = tensor["data_offsets"]
        dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[tensor["dtype"]]
        with shard.open("rb") as stream:
            stream.seek(start + lo)
            data = stream.read(hi - lo)
        if len(data) != hi - lo:
            raise ValueError(f"Truncated checkpoint tensor: {name}")
        values = np.frombuffer(data, dtype).reshape(tensor["shape"])
        if tensor["dtype"] == "BF16":
            return (values.astype(np.uint32) << 16).view(np.float32)
        return values.astype(np.float32)


def quantize_dense(weights):
    from onnxruntime.capi._pybind_state import quantize_matmul_4bits

    n, k = weights.shape
    values = np.ascontiguousarray(weights.astype(np.float16).astype(np.float32).T)
    packed = np.zeros((n, k // BLOCK, BLOCK // 2), dtype=np.uint8)
    scales = np.zeros(n * (k // BLOCK), dtype=np.float32)
    zeros = np.zeros(n * ((k // BLOCK + 1) // 2), dtype=np.uint8)
    quantize_matmul_4bits(packed, values, scales, zeros, BLOCK, n, k, True)
    return packed, scales.astype(np.float16).reshape(n, k // BLOCK)


def quantize_expert(weights):
    n, k = weights.shape
    values = weights.astype(np.float16).astype(np.float32).reshape(n, k // BLOCK, BLOCK)
    extreme = np.take_along_axis(values, np.abs(values).argmax(-1)[..., None], -1)
    scale = (-extreme / 8).astype(np.float16)
    ratio = np.divide(
        values, scale.astype(np.float32), out=np.zeros_like(values), where=scale != 0
    )
    codes = (np.clip(np.rint(ratio), -8, 7) + 8).astype(np.uint8).reshape(n, k)
    return codes[:, ::2] | (codes[:, 1::2] << 4), scale[..., 0]


def write_weights(src, config, stream):
    manifest = {"tensors": {}, "blocks": {}}

    def put(name, values):
        stream.write(b"\0" * (-stream.tell() % 64))
        offset = stream.tell()
        data = np.ascontiguousarray(values).tobytes()
        stream.write(data)
        manifest["tensors"][name] = {
            "offset": offset,
            "length": len(data),
            "dims": list(values.shape),
            "dtype": str(values.dtype),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def dense(name, weights, legacy=False):
        packed, scale = quantize_dense(weights)
        put(name + (".input_1_Q4" if legacy else ".weight_Q4"), packed)
        put(name + (".input_1_scales" if legacy else ".weight_scales"), scale)
        manifest["blocks"][name] = BLOCK

    heads, head_size = config["num_attention_heads"], config["head_dim"]
    prefix = "model.language_model."
    for i in range(config["num_hidden_layers"]):
        source, target = f"{prefix}layers.{i}.", f"model.layers.{i}."

        def get(name):
            return src[source + name]

        if source + "self_attn.q_proj.weight" in src.tensors:
            qg = get("self_attn.q_proj.weight").reshape(heads, 2 * head_size, -1)
            q = qg[:, :head_size].reshape(heads * head_size, -1)
            gate = qg[:, head_size:].reshape(heads * head_size, -1)
            dense(
                target + "attn.qkv_proj.MatMul",
                np.concatenate(
                    [q, get("self_attn.k_proj.weight"), get("self_attn.v_proj.weight")]
                ),
            )
            for name, w in (
                ("gate_proj", gate),
                ("o_proj", get("self_attn.o_proj.weight")),
                (
                    "indexer.index_qk_proj",
                    get("self_attn.indexer.index_qk_proj.weight"),
                ),
            ):
                dense(target + f"attn.{name}.MatMul", w)
        else:
            dense(
                target + "linear_attn.qkv_z_proj.MatMul",
                np.concatenate(
                    [
                        get("linear_attn.in_proj_qkv.weight"),
                        get("linear_attn.in_proj_z.weight"),
                    ]
                ),
            )
            dense(
                target + "linear_attn.out_proj.MatMul",
                get("linear_attn.out_proj.weight"),
            )
        for name, weight in (
            ("moe.router", "mlp.gate"),
            ("shared_expert_gate", "mlp.shared_expert_gate"),
            ("mlp.down_proj", "mlp.shared_expert.down_proj"),
        ):
            dense(target + f"{name}.MatMul", get(weight + ".weight"))
        dense(
            target + "mlp.gate_up_proj.MatMul",
            np.concatenate(
                [
                    get("mlp.shared_expert.gate_proj.weight"),
                    get("mlp.shared_expert.up_proj.weight"),
                ]
            ),
            legacy=True,
        )
        for name in ("key_proj", "value_proj"):
            key = f"ple.{name}.weight"
            if source + key in src.tensors:
                dense(target + f"ple.{name}.MatMul", get(key))
        for name in ("gate_up_proj", "down_proj"):
            weights = get(f"mlp.experts.{name}")
            if name == "gate_up_proj":
                experts, rows, width = weights.shape
                weights = (
                    weights.reshape(experts, 2, rows // 2, width)
                    .transpose(0, 2, 1, 3)
                    .reshape(weights.shape)
                )
            packed, scales = zip(*(quantize_expert(w) for w in weights), strict=True)
            put(f"{target}moe.experts.{name}.qweight", np.stack(packed))
            put(f"{target}moe.experts.{name}.scales", np.stack(scales))
        manifest["blocks"][target + "moe.QMoE"] = BLOCK
        print(f"Quantized layer {i + 1}/{config['num_hidden_layers']}", flush=True)
    dense("lm_head.MatMul", src["lm_head.weight"])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Local Qwen/Qwen4-35B-A3B snapshot"
    )
    parser.add_argument(
        "output", type=Path, help="New directory for weights and manifest"
    )
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "weights"
        stage.mkdir()
        with (stage / "text_g128.onnx.data").open("wb") as stream:
            manifest = write_weights(
                Checkpoint(args.checkpoint), config.get("text_config", config), stream
            )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
