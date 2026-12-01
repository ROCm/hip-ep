#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU oracle for native-cache append; run only after acquiring the GPU lock."""

import ctypes as c
import os
import sys
from protocol import ROOT, WORK, INSTALL, MODELS, load, save, sha


def main():
    os.environ["QSA_HIP_EP_INSTALL"] = str(INSTALL)
    sys.path.insert(0, str(ROOT / "scripts/qsa"))
    import runtime  # Configure DLL paths before importing Torch.
    import torch
    import onnx
    import numpy as np

    assert runtime.INSTALL == INSTALL
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / "scripts/qwen_qsa"))
    from selector_reference import norm, rotate, select
    from selector_assets import get_selector_asset

    weights = get_selector_asset("qwen-eight", offline=True).tensors()
    graph = onnx.load(MODELS / "Original/text.onnx", load_external_data=False)
    tables = {}
    for kind in ["cos", "sin"]:
        tensor = next(
            t
            for t in graph.graph.initializer
            if t.name == f"model.rotary_emb.{kind}_cache"
        )
        tables[kind] = torch.from_numpy(
            np.array(
                onnx.numpy_helper.to_array(tensor, base_dir=str(MODELS / "Original")),
                copy=True,
            )
        )
    cos, sin = [tables[k].cuda() for k in ["cos", "sin"]]
    dllpath = INSTALL / "bin/custom_kernels_gfx1151.dll"
    dll = c.CDLL(str(dllpath))
    stream = torch.cuda.current_stream().cuda_stream

    def call(name, pointers, numbers):
        function = getattr(dll, name)
        function.argtypes = [c.c_void_p] * (1 + len(pointers)) + [c.c_int] * len(
            numbers
        )
        function.restype = c.c_int
        assert function(stream, *[x.data_ptr() for x in pointers], *numbers) == 0

    def relative(actual, expected):
        a, b = actual.float(), expected.float()
        return float(
            (a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)
        )

    result = dict(
        state="running",
        rows=[],
        projection_rows=[],
        causal_ranking_rows=[],
        kernel_sha256=sha(dllpath),
        validator_sha256=sha(__file__),
        export_sha256=sha(MODELS / "export.json"),
        numerical_oracle="CPU frozen BF16 feature contract plus bit-exact full-vs-chunked GPU keys/queries/tail",
    )
    path = WORK / "append-validation.json"
    save(path, result)
    with torch.inference_mode():
        rng = torch.Generator().manual_seed(20261130)
        for layer in load(MODELS / "export.json")["layers"]:
            hidden = torch.randn(1, 1, 5120, generator=rng).half()
            projection = weights[f"selectors.{layer}.projection.weight"]
            gpu_hidden, gpu_projection = hidden.cuda(), projection.cuda()
            positions = torch.zeros(3, 1, 1, device="cuda", dtype=torch.int64)
            error = torch.zeros(1, device="cuda", dtype=torch.int32)
            decoded = torch.empty(1, 1, 640, device="cuda", dtype=torch.bfloat16)
            call(
                "hip_qwen_qsa_project_decode",
                [gpu_hidden, gpu_projection, positions, decoded, error],
                [1, 0],
            )
            expected = torch.nn.functional.linear(hidden.to(torch.bfloat16), projection)
            projection_error = relative(decoded.cpu(), expected)
            assert projection_error < 0.002 and error.item() == 0
            result["projection_rows"].append(
                dict(layer=layer, relative_rms=projection_error)
            )
            del gpu_hidden, gpu_projection, decoded
            norms = [
                weights[f"selectors.{layer}.{kind}.weight"]
                for kind in ["q_norm", "token_k_norm", "pool_k_norm"]
            ]
            gpu_norms = [x.cuda() for x in norms]
            for capacity, length, prefixes in [
                (62473, 2071, [1, 2, 3, 4, 2048, 2049, 2050, 2051]),
                (65536, 65535, [65517, 65518, 65519, 65520]),
            ]:
                # All eight selectors get boundary tests; bound long tests to
                # one frozen layer since pooling arithmetic is layer invariant.
                if length > 2071 and layer != 3:
                    continue
                raw = torch.randn(1, length, 640, generator=rng).to(torch.bfloat16)
                projected = raw.cuda()
                reference_pool = torch.full(
                    (1, capacity, 128),
                    float("nan"),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                tail = reference_pool[:, capacity // 4 : capacity // 4 + 4]
                queries = torch.empty(
                    1, length, 512, device="cuda", dtype=torch.bfloat16
                )
                call(
                    "hip_qwen_qsa_features",
                    [projected, *gpu_norms, cos, sin, queries, reference_pool, tail],
                    [1, length, 0, (capacity + 3) // 4],
                )
                # Independent CPU oracle uses the same original BF16 projected
                # inputs; no selector re-training/projection approximation.
                cpu_keys = norm(raw[..., 512:], norms[1])
                groups = length // 4
                pooled = (
                    cpu_keys[:, : groups * 4]
                    .float()
                    .reshape(1, groups, 4, 128)
                    .mean(2)
                    .to(torch.bfloat16)
                )
                pooled = norm(pooled, norms[2])
                tc = torch.cat([tables["cos"][: groups * 4 : 4]] * 2, -1)[None]
                ts = torch.cat([tables["sin"][: groups * 4 : 4]] * 2, -1)[None]
                pooled = rotate(pooled, tc, ts)
                oracle_error = relative(reference_pool[:, :groups].cpu(), pooled)
                assert oracle_error < 0.002, oracle_error
                if length == 2071:
                    position = 2052
                    poisoned = reference_pool.clone()
                    poisoned[:, position // 4 :] = float("nan")
                    scores = torch.empty(
                        1, 1, (capacity + 3) // 4, device="cuda", dtype=torch.float32
                    )
                    selected = torch.empty(1, 1, 513, device="cuda", dtype=torch.int32)
                    call(
                        "hip_qwen_qsa_select",
                        [queries, poisoned, scores, selected],
                        [1, length, 0, position, 1, (capacity + 3) // 4],
                    )
                    expected = select(
                        queries[0, position].reshape(4, 128).cpu(),
                        reference_pool[0, : position // 4].cpu(),
                        position,
                    )
                    assert torch.equal(selected[0, 0].cpu(), expected)
                    assert int(selected[0, 0, -1]) == position // 4
                    assert (selected[0, 0, :512] < position // 4).all()
                    result["causal_ranking_rows"].append(
                        dict(
                            layer=layer,
                            position=position,
                            exact_cpu_indices=True,
                            current_and_future_pooled_keys_poisoned=True,
                        )
                    )
                    del poisoned, scores, selected
                for prefix in prefixes:
                    count = min(7, length - prefix)
                    state = torch.full_like(reference_pool, float("nan"))
                    state_tail = state[:, capacity // 4 : capacity // 4 + 4]
                    initial = raw[:, :prefix].contiguous().cuda()
                    initial_q = torch.empty(
                        1, prefix, 512, device="cuda", dtype=torch.bfloat16
                    )
                    call(
                        "hip_qwen_qsa_features",
                        [initial, *gpu_norms, cos, sin, initial_q, state, state_tail],
                        [1, prefix, 0, (capacity + 3) // 4],
                    )
                    chunk = raw[:, prefix : prefix + count].contiguous().cuda()
                    chunk_q = torch.empty(
                        1, count, 512, device="cuda", dtype=torch.bfloat16
                    )
                    call(
                        "hip_qwen_oga_qsa_features_append",
                        [chunk, *gpu_norms, cos, sin, chunk_q, state, state_tail],
                        [1, count, prefix, (capacity + 3) // 4],
                    )
                    end = prefix + count
                    assert torch.equal(chunk_q, queries[:, prefix:end])
                    assert torch.equal(
                        state[:, : end // 4], reference_pool[:, : end // 4]
                    )
                    if end % 4:
                        expected = projected[:, end // 4 * 4 : end, 512:]
                        assert torch.equal(state_tail[:, : end % 4], expected)
                    assert state[:, (capacity + 3) // 4 + 4 :].isnan().all()
                    result["rows"].append(
                        dict(
                            layer=layer,
                            capacity=capacity,
                            prefix=prefix,
                            append_tokens=count,
                            pooled_rows=end // 4,
                            tail_rows=end % 4,
                            bit_exact_gpu_append=True,
                            pooled_cpu_relative_rms=oracle_error,
                        )
                    )
                    save(path, result)
                del (
                    projected,
                    reference_pool,
                    queries,
                    state,
                    initial,
                    initial_q,
                    chunk,
                    chunk_q,
                )
        torch.cuda.synchronize()
    result["state"] = "passed"
    save(path, result)
    print(f"Passed {len(result['rows'])} BF16 native-cache append controls", flush=True)


if __name__ == "__main__":
    main()
