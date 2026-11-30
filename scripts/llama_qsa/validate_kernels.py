#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Independent destination controls for Llama features, ranking and attention."""

# ruff: noqa: E402
import ctypes
import json

import native_inference
from common import WORK, get_selector_asset, save, sha

import numpy as np
import onnx
import torch
import torch.nn.functional as F


def relative(actual, expected):
    return float(
        (actual.float() - expected.float()).square().mean().sqrt()
        / expected.float().square().mean().sqrt().clamp_min(1e-12)
    )


def rms(x, weight):
    y = x.float()
    return (
        y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * weight.float()
    ).to(torch.bfloat16)


def rotate(x, cosine, sine):
    width = x.shape[-1] // 2
    turned = torch.cat([-x[..., width:], x[..., :width]], -1)
    c = torch.cat([cosine, cosine], -1)
    s = torch.cat([sine, sine], -1)
    return (x.float() * c + turned.float() * s).to(x.dtype)


def tables():
    folder = WORK / "models/Original"
    graph = onnx.load(folder / "original.onnx", load_external_data=False)
    result = []
    for name in ["cos_cache", "sin_cache"]:
        tensor = next(t for t in graph.graph.initializer if t.name == name)
        meta = {e.key: e.value for e in tensor.external_data}
        data = np.memmap(
            folder / meta["location"],
            dtype=np.float32,
            mode="r",
            offset=int(meta["offset"]),
            shape=tuple(tensor.dims),
        )
        result.append(torch.from_numpy(np.array(data, copy=True)).cuda())
    return result


class Kernels:
    def __init__(self):
        self.path = native_inference.INSTALL / "bin/custom_kernels_gfx1151.dll"
        self.dll = ctypes.CDLL(str(self.path))
        self.stream = torch.cuda.current_stream().cuda_stream

    def call(self, name, pointers, dimensions):
        fn = getattr(self.dll, "hip_llama_qsa_" + name)
        fn.argtypes = [ctypes.c_void_p] * (len(pointers) + 1) + [ctypes.c_int] * len(
            dimensions
        )
        fn.restype = ctypes.c_int
        result = fn(self.stream, *[p.data_ptr() for p in pointers], *dimensions)
        assert result == 0, (name, result)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(20261130)
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151")
    asset = get_selector_asset("llama-eight")
    weights = {name: value.cuda() for name, value in asset.tensors().items()}
    cosine, sine = tables()
    kernels = Kernels()
    result = dict(
        status="running",
        selector_asset=asset.receipt(),
        kernel_sha256=sha(kernels.path),
        gates=dict(features_relative_rms=0.01, attention_relative_rms=0.003),
        controls={},
    )
    n, extra = 2053, 137
    c = n + extra + 4
    groups = (c + 3) // 4
    for layer in asset.config["layers"]:
        prefix = f"selectors.{layer}."
        projection, q_norm, k_norm = [
            weights[prefix + kind + ".weight"]
            for kind in ["projection", "q_norm", "k_norm"]
        ]
        hidden = (torch.randn((1, n + extra, 4096), device="cuda") * 0.1).half()
        projected = F.linear(hidden.bfloat16(), projection).contiguous()
        expected_q = rms(projected[..., :512].reshape(1, n + extra, 4, 128), q_norm)
        expected_q = rotate(
            expected_q,
            cosine[: n + extra][None, :, None],
            sine[: n + extra][None, :, None],
        ).reshape(1, n + extra, 512)
        raw = projected[..., 512:]
        pooled = (
            raw[:, : ((n + extra) // 4) * 4]
            .float()
            .reshape(1, -1, 4, 128)
            .mean(2)
            .bfloat16()
        )
        expected_pool = rotate(
            rms(pooled, k_norm),
            cosine[0 : ((n + extra) // 4) * 4 : 4][None],
            sine[0 : ((n + extra) // 4) * 4 : 4][None],
        )
        pool = torch.empty((1, groups, 128), device="cuda", dtype=torch.bfloat16)
        tail = torch.empty((1, 4, 128), device="cuda", dtype=torch.bfloat16)
        queries = torch.empty((1, n, 512), device="cuda", dtype=torch.bfloat16)
        kernels.call(
            "features",
            [
                projected[:, :n].contiguous(),
                q_norm,
                k_norm,
                cosine,
                sine,
                queries,
                pool,
                tail,
            ],
            [1, n, 0, groups],
        )
        query_error = relative(queries, expected_q[:, :n])
        step_queries = []
        for position in range(n, n + extra):
            q = torch.empty((1, 1, 512), device="cuda", dtype=torch.bfloat16)
            kernels.call(
                "features",
                [
                    projected[:, position : position + 1].contiguous(),
                    q_norm,
                    k_norm,
                    cosine,
                    sine,
                    q,
                    pool,
                    tail,
                ],
                [1, 1, position, groups],
            )
            step_queries.append(q)
        incremental_error = relative(torch.cat(step_queries, 1), expected_q[:, n:])
        pool_error = relative(pool[:, : (n + extra) // 4], expected_pool)
        out = torch.empty((1, 1, 640), device="cuda", dtype=torch.bfloat16)
        positions = torch.tensor([[2190]], device="cuda", dtype=torch.int64)
        flag = torch.zeros(1, device="cuda", dtype=torch.int32)
        kernels.call(
            "project_decode",
            [hidden[:, -1:].contiguous(), projection, positions, out, flag],
            [1, 2190],
        )
        projection_error = relative(out, projected[:, -1:])
        assert max(query_error, incremental_error, pool_error, projection_error) <= 0.01
        assert flag.item() == 0
        result["controls"][str(layer)] = dict(
            query_rms=query_error,
            incremental_query_rms=incremental_error,
            pool_rms=pool_error,
            decode_projection_rms=projection_error,
            incremental_steps=extra,
        )
    ranks, attention = [], []
    for past in [0, 2052, 2053, 2055, 4097, 65535]:
        capacity = 65536
        groups = capacity // 4
        query_features = torch.randint(-2, 3, (1, 1, 512), device="cuda").bfloat16()
        pool_features = torch.randint(-2, 3, (1, groups, 128), device="cuda").bfloat16()
        if past == 65535:
            query_features.zero_()  # Exact stable-tie control at maximum capacity.
        scores = torch.empty((1, 1, groups), device="cuda", dtype=torch.float32)
        selected = torch.empty((1, 1, 513), device="cuda", dtype=torch.int32)
        kernels.call(
            "select",
            [query_features, pool_features, scores, selected],
            [1, 1, past, 0, 1, groups],
        )
        historical = past // 4
        if historical <= 512:
            chosen = torch.arange(historical, device="cuda", dtype=torch.int64)
        else:
            dots = (
                query_features.float().reshape(4, 128)
                @ pool_features[0, :historical].float().t()
            )
            values = dots.relu().sum(0) * 128**-0.5
            chosen = (
                torch.argsort(values, descending=True, stable=True)[:512].sort().values
            )
        expected = torch.cat([chosen, torch.tensor([historical], device="cuda")]).int()
        assert torch.equal(selected[0, 0, : len(expected)], expected)
        ranks.append(
            dict(
                position=past,
                historical=historical,
                selected_groups=len(expected),
                exact_stable_indices=True,
            )
        )
        q = (torch.randn((1, 1, 4096), device="cuda") * 0.2).half()
        k = (torch.randn((1, 8, capacity, 128), device="cuda") * 0.2).half()
        v = (torch.randn_like(k) * 0.2).half()
        out = torch.empty_like(q)
        partial = torch.empty((1, 1, 32, 16, 128), device="cuda", dtype=torch.float32)
        stats = torch.empty((1, 1, 32, 16, 2), device="cuda", dtype=torch.float32)
        kernels.call(
            "attend",
            [q, k, v, selected, partial, stats, out],
            [1, 1, past, 0, 1, capacity],
        )
        slots = min(historical, 512) * 4 + past % 4 + 1
        addresses = (
            expected.long()[:, None] * 4 + torch.arange(4, device="cuda")[None]
        ).reshape(-1)[:slots]
        key = k[0, :, addresses].repeat_interleave(4, 0).float()
        value = v[0, :, addresses].repeat_interleave(4, 0).float()
        logits = torch.einsum("hd,hkd->hk", q.reshape(32, 128).float(), key) * 128**-0.5
        reference = (
            torch.einsum("hk,hkd->hd", logits.softmax(-1), value)
            .reshape(1, 1, 4096)
            .half()
        )
        error = relative(out, reference)
        assert error <= 0.003 and torch.isfinite(out).all()
        attention.append(dict(position=past, slots=slots, relative_rms=error))
    result.update(
        status="passed",
        stable_rank_controls=ranks,
        selected_attention_controls=attention,
        gpu="Radeon gfx1151",
        training_updates=0,
    )
    save(WORK / "kernel-validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
