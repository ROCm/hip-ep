#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Independent Torch interpretation of the exported frozen W4A16 Llama graph.

This is a numerical control, never the timed implementation. Dequantization is
explicit and shares no native runtime or attention implementation.
"""

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from common import LAYERS, WORK, get_selector_asset
from validate_kernels import rms, rotate


class Reference:
    def __init__(self):
        self.folder = WORK / "models/Original"
        graph = onnx.load(self.folder / "original.onnx", load_external_data=False)
        self.initializers = {t.name: t for t in graph.graph.initializer}
        self.weights = {}
        self.kv = {}
        self.raw_keys = {}
        self.selector = {
            k: v.cuda() for k, v in get_selector_asset("llama-eight").tensors().items()
        }
        self.cosine, self.sine = self.read("cos_cache"), self.read("sin_cache")

    def read(self, name):
        if name not in self.weights:
            tensor = self.initializers[name]
            meta = {e.key: e.value for e in tensor.external_data}
            raw = np.memmap(
                self.folder / meta["location"],
                dtype=onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type),
                mode="r",
                offset=int(meta["offset"]),
                shape=tuple(tensor.dims),
            )
            self.weights[name] = torch.from_numpy(np.array(raw, copy=True)).cuda()
        return self.weights[name]

    def linear(self, x, name):
        if name not in self.weights:
            packed = self.read(name + ".packed")
            scales = self.read(name + ".scales")
            codes = (
                torch.stack([packed & 15, packed >> 4], -1)
                .reshape(packed.shape[0], packed.shape[1], 128)
                .float()
                - 8
            )
            self.weights[name] = (codes * scales.float()[..., None]).half().flatten(1)
            del self.weights[name + ".packed"], self.weights[name + ".scales"]
        return F.linear(x, self.weights[name])

    def norm(self, x, name):
        y = x.float()
        return (
            y
            * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)
            * self.read(name + ".weight").float()
        ).half()

    def attention(self, q, k, v, hidden, layer, past, sparse):
        n = q.shape[1]
        q = rotate(
            q.reshape(1, n, 32, 128),
            self.cosine[past : past + n][None, :, None],
            self.sine[past : past + n][None, :, None],
        ).transpose(1, 2)
        k = rotate(
            k.reshape(1, n, 8, 128),
            self.cosine[past : past + n][None, :, None],
            self.sine[past : past + n][None, :, None],
        ).transpose(1, 2)
        v = v.reshape(1, n, 8, 128).transpose(1, 2)
        if past:
            oldk, oldv = self.kv[layer]
            k, v = torch.cat([oldk, k], 2), torch.cat([oldv, v], 2)
        self.kv[layer] = k, v
        if not sparse or layer not in LAYERS:
            mask = (
                torch.arange(past + n, device="cuda")[None]
                <= torch.arange(past, past + n, device="cuda")[:, None]
            )
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            return y.transpose(1, 2).reshape(1, n, 4096)
        prefix = f"selectors.{layer}."
        projected = F.linear(
            hidden.bfloat16(), self.selector[prefix + "projection.weight"]
        )
        raw = projected[..., 512:]
        if past:
            raw = torch.cat([self.raw_keys[layer], raw], 1)
        self.raw_keys[layer] = raw
        groups = (past + n) // 4
        pooled = (
            raw[:, : groups * 4].float().reshape(1, groups, 4, 128).mean(2).bfloat16()
        )
        pooled = rotate(
            rms(pooled, self.selector[prefix + "k_norm.weight"]),
            self.cosine[: groups * 4 : 4][None],
            self.sine[: groups * 4 : 4][None],
        )
        features = rotate(
            rms(
                projected[..., :512].reshape(1, n, 4, 128),
                self.selector[prefix + "q_norm.weight"],
            ),
            self.cosine[past : past + n][None, :, None],
            self.sine[past : past + n][None, :, None],
        )
        outputs = []
        # A tiny query chunk bounds temporary gathered K/V memory.
        for first in range(0, n, 8):
            stop = min(first + 8, n)
            scores = (
                torch.einsum(
                    "bqhd,bgd->bqhg", features[:, first:stop].float(), pooled.float()
                )
                .relu()
                .sum(2)
                * 128**-0.5
            )
            indices = []
            for offset, position in enumerate(range(past + first, past + stop)):
                historical = position // 4
                if historical <= 512:
                    chosen = torch.arange(historical, device="cuda")
                else:
                    chosen = (
                        torch.argsort(
                            scores[0, offset, :historical], descending=True, stable=True
                        )[:512]
                        .sort()
                        .values
                    )
                chosen = torch.cat([chosen, torch.tensor([historical], device="cuda")])
                address = (
                    chosen[:, None] * 4 + torch.arange(4, device="cuda")[None]
                ).flatten()
                address = address[address <= position]
                indices.append(address)
            width = max(len(a) for a in indices)
            addresses = torch.zeros(
                (stop - first, width), device="cuda", dtype=torch.int64
            )
            mask = torch.zeros((stop - first, width), device="cuda", dtype=torch.bool)
            for row, address in enumerate(indices):
                addresses[row, : len(address)], mask[row, : len(address)] = (
                    address,
                    True,
                )
            key = k[0, :, addresses].permute(1, 0, 2, 3).repeat_interleave(4, 1).float()
            value = (
                v[0, :, addresses].permute(1, 0, 2, 3).repeat_interleave(4, 1).float()
            )
            logits = (
                torch.einsum(
                    "qhd,qhkd->qhk", q[0, :, first:stop].transpose(0, 1).float(), key
                )
                * 128**-0.5
            )
            probabilities = logits.masked_fill(~mask[:, None], float("-inf")).softmax(
                -1
            )
            outputs.append(torch.einsum("qhk,qhkd->qhd", probabilities, value).half())
        return torch.cat(outputs, 0).reshape(1, n, 4096)

    @torch.inference_mode()
    def forward(self, ids, sparse=False, past=0):
        if not past:
            self.kv.clear()
            self.raw_keys.clear()
        x = F.embedding(ids, self.read("embedding"))
        for layer in range(32):
            prefix = f"model.layers.{layer}"
            hidden = self.norm(x, prefix + ".input_layernorm")
            q, k, v = [
                self.linear(hidden, prefix + ".self_attn." + kind + "_proj")
                for kind in "qkv"
            ]
            y = self.attention(q, k, v, hidden, layer, past, sparse)
            x = x + self.linear(y, prefix + ".self_attn.o_proj")
            hidden = self.norm(x, prefix + ".post_attention_layernorm")
            gate, up = [
                self.linear(hidden, prefix + ".mlp." + kind + "_proj")
                for kind in ["gate", "up"]
            ]
            activated = (gate * gate.sigmoid()).half()
            x = x + self.linear((activated * up).half(), prefix + ".mlp.down_proj")
        return self.norm(x, "model.norm")[:, -1:] @ self.read(
            "lm_head.weight_transposed"
        )
