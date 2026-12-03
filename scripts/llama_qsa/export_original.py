#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Export the official Instruct checkpoint as frozen native RTN W4A16."""

import argparse
import importlib.util
import json
from pathlib import Path

import onnx
import torch
from onnx import TensorProto as T
from onnx import helper as h
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from common import MAX_CAPACITY, MODEL, REVISION, ROOT, WORK, save, sha

spec = importlib.util.spec_from_file_location(
    "olmo_export_primitives", ROOT / "scripts/qsa/export_original.py"
)
primitives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(primitives)


class Export(primitives.Export):
    def __init__(self, folder, layers=32):
        self.folder, self.layers, self.bits = Path(folder), layers, 4
        self.folder.mkdir(parents=True, exist_ok=False)
        self.snapshot = WORK / "base-model"
        self.weights = json.loads(
            (self.snapshot / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.nodes, self.initializers, self.quantization = [], [], {}
        self.used = set()
        self.data = (self.folder / "original.weights.bin").open("wb")

    def source(self, name):
        self.used.add(name)
        with safe_open(self.snapshot / self.weights[name], framework="pt") as stream:
            return stream.get_tensor(name)

    def norm(self, x, name):
        weight = self.constant(
            name + ".weight", self.source(name + ".weight").half().numpy()
        )
        return self.node(
            "SimplifiedLayerNormalization",
            [x, weight],
            name,
            axis=-1,
            epsilon=1e-5,
            stash_type=1,
        )

    def build(self):
        verified = json.loads((WORK / "source-verification.json").read_text())
        assert verified["repo_id"] == MODEL and verified["revision"] == REVISION
        c = AutoConfig.from_pretrained(self.snapshot, local_files_only=True)
        assert (
            c.model_type,
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.num_hidden_layers,
            c.intermediate_size,
        ) == ("llama", 4096, 32, 8, 32, 14336)
        assert (
            c.rms_norm_eps == 1e-5
            and c.vocab_size == 128256
            and not c.tie_word_embeddings
        )
        with torch.inference_mode():
            rotary = LlamaRotaryEmbedding(c)
            cosine, sine = rotary(
                torch.empty(1, dtype=torch.float32), torch.arange(MAX_CAPACITY)[None]
            )
        self.constant("cos_cache", cosine[0, :, :64].float().numpy())
        self.constant("sin_cache", sine[0, :, :64].float().numpy())
        embedding = self.constant(
            "embedding", self.source("model.embed_tokens.weight").half().numpy()
        )
        x = self.node("Gather", [embedding, "input_ids"], "embedded", axis=0)
        inputs = [
            h.make_tensor_value_info("input_ids", T.INT64, [1, "sequence"]),
            h.make_tensor_value_info("position_ids", T.INT64, [1, "sequence"]),
            h.make_tensor_value_info("seqlens_k", T.INT32, [1]),
            h.make_tensor_value_info("capacity", T.INT32, []),
            h.make_tensor_value_info("logits_positions", T.INT64, ["logits_sequence"]),
        ]
        outputs = []
        for layer in range(self.layers):
            prefix = f"model.layers.{layer}"
            hidden = self.norm(x, prefix + ".input_layernorm")
            q, k, v = [
                self.linear(hidden, prefix + ".self_attn." + kind + "_proj")
                for kind in "qkv"
            ]
            rotated = []
            for kind, value, heads in [("q", q, 32), ("k", k, 8)]:
                f32 = self.node(
                    "Cast", [value], prefix + f".{kind}_rope_input_fp32", to=T.FLOAT
                )
                result = self.node(
                    "RotaryEmbedding",
                    [f32, "position_ids", "cos_cache", "sin_cache"],
                    prefix + f".{kind}_rope_fp32",
                    domain="com.microsoft",
                    num_heads=heads,
                    rotary_embedding_dim=128,
                    interleaved=0,
                )
                rotated.append(
                    self.node(
                        "Cast", [result], prefix + f".{kind}_rotated", to=T.FLOAT16
                    )
                )
            q, k = rotated
            for kind in ["key", "value"]:
                inputs.append(
                    h.make_tensor_value_info(
                        f"past_{layer}_{kind}", T.FLOAT16, [1, 8, "cache_capacity", 128]
                    )
                )
                outputs.append(
                    h.make_tensor_value_info(
                        f"present_{layer}_{kind}",
                        T.FLOAT16,
                        [1, 8, "cache_capacity", 128],
                    )
                )
            attention = self.node(
                "GroupQueryAttention",
                [
                    q,
                    k,
                    v,
                    f"past_{layer}_key",
                    f"past_{layer}_value",
                    "seqlens_k",
                    "capacity",
                    "",
                    "",
                ],
                [
                    prefix + ".attention",
                    f"present_{layer}_key",
                    f"present_{layer}_value",
                ],
                domain="com.microsoft",
                num_heads=32,
                kv_num_heads=8,
                scale=128**-0.5,
                do_rotary=0,
                rotary_interleaved=0,
                local_window_size=-1,
            )
            projected = self.linear(attention, prefix + ".self_attn.o_proj")
            x = self.node("Add", [x, projected], prefix + ".attention_residual")
            hidden = self.norm(x, prefix + ".post_attention_layernorm")
            gate, up = [
                self.linear(hidden, prefix + ".mlp." + kind + "_proj")
                for kind in ["gate", "up"]
            ]
            sigmoid = self.node("Sigmoid", [gate], prefix + ".sigmoid")
            activated = self.node("Mul", [gate, sigmoid], prefix + ".silu")
            multiplied = self.node("Mul", [activated, up], prefix + ".gated")
            down = self.linear(multiplied, prefix + ".mlp.down_proj")
            x = self.node("Add", [x, down], prefix + ".output")
            print(
                f"Exported Llama layer {layer}: {self.data.tell() / 2**30:.3f} GiB",
                flush=True,
            )
        hidden = self.norm(x, "model.norm")
        selected = self.node(
            "Gather", [hidden, "logits_positions"], "selected_hidden", axis=1
        )
        self.linear(selected, "lm_head", quantized=False)
        self.node("Identity", ["lm_head"], "logits")
        outputs.insert(
            0,
            h.make_tensor_value_info(
                "logits", T.FLOAT16, [1, "logits_sequence", c.vocab_size]
            ),
        )
        model = h.make_model(
            h.make_graph(
                self.nodes,
                "Llama31_Instruct_RTN_W4A16",
                inputs,
                outputs,
                self.initializers,
            ),
            opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)],
            ir_version=10,
        )
        h.set_model_props(
            model,
            dict(
                model=MODEL,
                model_revision=REVISION,
                training_updates="0",
                quantization="RTN_W4A16_group128",
            ),
        )
        if self.layers == 32:
            assert self.used == set(self.weights), (
                "Every official learned tensor must be consumed"
            )
        self.data.close()
        onnx.save(model, self.folder / "original.onnx")
        receipt = dict(
            model=MODEL,
            revision=REVISION,
            layers=self.layers,
            variant="Original",
            bits=4,
            quantization="RTN W4A16 group128; FP16 absmax scales; ties-to-even; implicit midpoint8",
            activations="FP16",
            kv="FP16",
            selectors_loaded=False,
            rotary="full128; official llama3 scaling; FP32 native tables/rotation, then FP16 Q/K",
            maximum_capacity=MAX_CAPACITY,
            projections=self.quantization,
            vocab_size=c.vocab_size,
            config=c.to_dict(),
            source_verification=verified,
            onnx_sha256=sha(self.folder / "original.onnx"),
            data_sha256=sha(self.folder / "original.weights.bin"),
            exporter_sha256=sha(Path(__file__)),
            training_updates=0,
        )
        save(self.folder / "export.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "models/Original")
    parser.add_argument("--layers", type=int, default=32, choices=[2, 32])
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    Export(args.output, args.layers).build()


if __name__ == "__main__":
    main()
