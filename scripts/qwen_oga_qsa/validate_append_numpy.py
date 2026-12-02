#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Frozen CPU BF16 oracles and native HIP controls without Torch/older HIP."""

import ctypes as c
import hashlib
import os

import ml_dtypes
import numpy as np
import onnx

from protocol import CORE, DEV, INSTALL, MODELS, WORK, SPEC, load, save, sha

BF = ml_dtypes.bfloat16


def norm(value, weight):
    floating = value.astype(np.float32)
    inverse = 1 / np.sqrt(np.mean(floating * floating, axis=-1, keepdims=True) + 1e-6)
    return (
        floating
        * inverse
        * ((1 if SPEC["model"] == "qwen" else 0) + weight.astype(np.float32))
    ).astype(BF)


def rotate(value, cos, sin):
    width = 64 if SPEC["model"] == "qwen" else 128
    result = value.copy()
    first = value[..., :width].astype(np.float32)
    half = width // 2
    swapped = np.concatenate([-first[..., half:], first[..., :half]], axis=-1)
    result[..., :width] = (first * cos + swapped * sin).astype(BF)
    return result


def select(query, pool, position):
    """Source's 16-lane reduction, nonnegative heads and stable index ties."""
    historical = position // 4
    partial = np.zeros((historical, 4, 16), np.float32)
    for first in range(0, 128, 16):
        partial += pool[:historical, None, first : first + 16].astype(
            np.float32
        ) * query[None, :, first : first + 16].astype(np.float32)
    for offset in [8, 4, 2, 1]:
        partial[:, :, :offset] += partial[:, :, offset : 2 * offset]
    scores = np.zeros(historical, np.float32)
    for head in range(4):
        scores += np.maximum(partial[:, head, 0], 0)
    scores *= np.float32(0.08838834764831845)
    chosen = np.sort(np.argsort(-scores, stable=True)[:512]).astype(np.int32)
    return np.concatenate([chosen, np.array([historical], np.int32)])


def relative(actual, expected):
    a, b = actual.astype(np.float32), expected.astype(np.float32)
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b * b)), 1e-12))


def rope_table(tensor, directory):
    """Read the fixed release table without weakening ONNX's generic file policy."""
    assert tensor.data_type == onnx.TensorProto.FLOAT
    assert list(tensor.dims) == [262144, 32]
    metadata = {entry.key: entry.value for entry in tensor.external_data}
    assert metadata["location"] == "text.onnx.data"
    path = (directory / metadata["location"]).resolve(strict=True)
    assert path.is_relative_to(directory.resolve())
    offset, length = int(metadata.get("offset", "0")), int(metadata["length"])
    assert length == 262144 * 32 * 4
    assert 0 <= offset <= path.stat().st_size - length
    with path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(length)
    assert len(raw) == length
    result = np.frombuffer(raw, dtype="<f4").reshape(262144, 32).copy()
    assert np.isfinite(result).all()
    return result


def main():
    handles = [
        os.add_dll_directory(str(p))
        for p in {CORE / "bin", DEV / "bin", INSTALL / "bin"}
    ]
    hip = c.CDLL(str(CORE / "bin/amdhip64_7.dll"))
    hip.hipMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
    hip.hipFree.argtypes = [c.c_void_p]
    hip.hipMemcpy.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int]
    version = c.c_int()
    assert hip.hipRuntimeGetVersion(c.byref(version)) == 0
    assert version.value // 100000 == 716, version.value
    dllpath = INSTALL / "bin/custom_kernels_gfx1151.dll"
    dll = c.CDLL(str(dllpath))

    class Device:
        def __init__(self, array, owner=None, offset=0, shape=None):
            self.owner, self.closed = owner, False
            if owner is not None:
                self.shape, self.dtype = shape, owner.dtype
                self.ptr = c.c_void_p(owner.ptr.value + offset)
            else:
                array = np.ascontiguousarray(array)
                self.shape, self.dtype = array.shape, array.dtype
                self.ptr = c.c_void_p()
                assert hip.hipMalloc(c.byref(self.ptr), array.nbytes) == 0
                assert (
                    hip.hipMemcpy(
                        self.ptr, c.c_void_p(array.ctypes.data), array.nbytes, 1
                    )
                    == 0
                )

        def get(self):
            result = np.empty(self.shape, self.dtype)
            assert (
                hip.hipMemcpy(
                    c.c_void_p(result.ctypes.data), self.ptr, result.nbytes, 2
                )
                == 0
            )
            return result

        def close(self):
            if not self.closed and self.owner is None:
                assert hip.hipFree(self.ptr) == 0
                self.closed = True

        def __del__(self):
            self.close()

    def call(name, pointers, numbers):
        function = getattr(dll, name)
        function.argtypes = [c.c_void_p] * (1 + len(pointers)) + [c.c_int] * len(
            numbers
        )
        function.restype = c.c_int
        assert function(None, *[x.ptr for x in pointers], *numbers) == 0
        assert hip.hipDeviceSynchronize() == 0

    export = load(MODELS / "export.json")
    assert (
        sha(MODELS / "Original" / SPEC["filename"])
        == export["release_files"][SPEC["filename"]]["sha256"]
    )
    payload = (MODELS / SPEC["variant"] / "qsa.selectors.bin").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == export["selector_data_sha256"]
    weights = {}
    for name, spec in export["selector_tensors"].items():
        raw = payload[spec["offset"] : spec["offset"] + spec["bytes"]]
        assert hashlib.sha256(raw).hexdigest() == spec["sha256"]
        weights[name] = np.frombuffer(raw, dtype=BF).reshape(spec["shape"])
    graph = onnx.load(MODELS / "Original" / SPEC["filename"], load_external_data=False)
    tables = {}
    for kind in ["cos", "sin"]:
        if SPEC["model"] == "qwen":
            tensor = next(
                t
                for t in graph.graph.initializer
                if t.name == f"model.rotary_emb.{kind}_cache"
            )
            tables[kind] = rope_table(tensor, MODELS / "Original")
        else:
            spec = export["selector_rope_tables"][kind + "_cache"]
            raw = payload[spec["offset"] : spec["offset"] + spec["bytes"]]
            assert hashlib.sha256(raw).hexdigest() == spec["sha256"]
            tables[kind] = np.frombuffer(raw, dtype="<f4").reshape(65536, 64).copy()
    cos, sin = [Device(tables[k]) for k in ["cos", "sin"]]
    rng = np.random.default_rng(20261130)
    result = dict(
        state="running",
        rows=[],
        projection_rows=[],
        causal_ranking_rows=[],
        attention_rows=[],
        kernel_sha256=sha(dllpath),
        hip_sha256=sha(CORE / "bin/amdhip64_7.dll"),
        actual_hip_runtime_version=version.value,
        validator_sha256=sha(__file__),
        export_sha256=sha(MODELS / "export.json"),
        numerical_oracle="Independent NumPy/CPU frozen BF16 features and stable ranking; exact full/chunked GPU state; native HIP7.16 without Torch/older HIP",
    )
    path = WORK / "append-validation.json"
    save(path, result)
    for layer in export["layers"]:
        hidden = rng.standard_normal((1, 1, SPEC["hidden"]), dtype=np.float32).astype(
            np.float16
        )
        projection = weights[f"selectors.{layer}.projection.weight"]
        inputs = [
            Device(hidden),
            Device(projection),
            Device(
                np.zeros((3, 1, 1) if SPEC["model"] == "qwen" else (1, 1), np.int64)
            ),
            Device(np.empty((1, 1, 640), BF)),
            Device(np.zeros(1, np.int32)),
        ]
        call("hip_" + SPEC["model"] + "_qsa_project_decode", inputs, [1, 0])
        expected = (
            hidden.astype(BF).astype(np.float32) @ projection.astype(np.float32).T
        ).astype(BF)
        error = relative(inputs[3].get(), expected)
        assert error < 0.002 and inputs[4].get().item() == 0, error
        result["projection_rows"].append(dict(layer=layer, relative_rms=error))
        for tensor in inputs:
            tensor.close()
        norms = [
            weights[f"selectors.{layer}.{name}.weight"]
            for name in (
                ["q_norm", "token_k_norm", "pool_k_norm"]
                if SPEC["model"] == "qwen"
                else ["q_norm", "k_norm"]
            )
        ]
        gpu_norms = [Device(x) for x in norms]
        for capacity, length, prefixes in [
            (62473, 2071, [1, 2, 3, 4, 2048, 2049, 2050, 2051]),
            (65536, 65535, [65517, 65518, 65519, 65520]),
        ]:
            if length > 2071 and layer != export["layers"][0]:
                continue
            raw = rng.standard_normal((1, length, 640), dtype=np.float32).astype(BF)
            projected = Device(raw)
            reference_pool = Device(np.full((1, capacity, 128), np.nan, BF))
            tail = Device(
                None,
                owner=reference_pool,
                offset=(capacity // 4) * 128 * 2,
                shape=(1, 4, 128),
            )
            queries = Device(np.empty((1, length, 512), BF))
            call(
                "hip_" + SPEC["model"] + "_qsa_features",
                [projected, *gpu_norms, cos, sin, queries, reference_pool, tail],
                [1, length, 0, (capacity + 3) // 4],
            )
            actual_pool, actual_q, normalized = (
                reference_pool.get(),
                queries.get(),
                projected.get(),
            )
            keys = (
                norm(raw[..., 512:], norms[1])
                if SPEC["model"] == "qwen"
                else raw[..., 512:]
            )
            query = norm(raw[..., :512].reshape(1, length, 4, 128), norms[0])
            query_cos = np.concatenate([tables["cos"][:length]] * 2, -1)[None, :, None]
            query_sin = np.concatenate([tables["sin"][:length]] * 2, -1)[None, :, None]
            query_error = relative(
                actual_q.reshape(1, length, 4, 128), rotate(query, query_cos, query_sin)
            )
            assert query_error < 0.002, query_error
            groups = length // 4
            pooled = (
                keys[:, : groups * 4]
                .astype(np.float32)
                .reshape(1, groups, 4, 128)
                .mean(2)
                .astype(BF)
            )
            pooled = norm(pooled, norms[-1])
            tc = np.concatenate([tables["cos"][: groups * 4 : 4]] * 2, -1)[None]
            ts = np.concatenate([tables["sin"][: groups * 4 : 4]] * 2, -1)[None]
            oracle_error = relative(actual_pool[:, :groups], rotate(pooled, tc, ts))
            assert oracle_error < 0.002, oracle_error
            if length == 2071:
                position = 2052
                poisoned = actual_pool.copy()
                poisoned[:, position // 4 :] = np.nan
                ranking = [
                    Device(poisoned),
                    Device(np.empty((1, 1, (capacity + 3) // 4), np.float32)),
                    Device(np.empty((1, 1, 513), np.int32)),
                ]
                call(
                    "hip_" + SPEC["model"] + "_qsa_select",
                    [queries, *ranking],
                    [1, length, 0, position, 1, (capacity + 3) // 4],
                )
                expected = select(
                    actual_q[0, position].reshape(4, 128),
                    actual_pool[0, : position // 4],
                    position,
                )
                assert np.array_equal(ranking[-1].get()[0, 0], expected)
                assert (
                    expected[-1] == position // 4
                    and (expected[:512] < position // 4).all()
                )
                result["causal_ranking_rows"].append(
                    dict(
                        layer=layer,
                        position=position,
                        exact_cpu_indices=True,
                        current_and_future_pooled_keys_poisoned=True,
                    )
                )
                for tensor in ranking:
                    tensor.close()
            for prefix in prefixes:
                count = min(7, length - prefix)
                state = Device(np.full((1, capacity, 128), np.nan, BF))
                state_tail = Device(
                    None,
                    owner=state,
                    offset=(capacity // 4) * 128 * 2,
                    shape=(1, 4, 128),
                )
                initial, initial_q = (
                    Device(raw[:, :prefix]),
                    Device(np.empty((1, prefix, 512), BF)),
                )
                call(
                    "hip_" + SPEC["model"] + "_qsa_features",
                    [initial, *gpu_norms, cos, sin, initial_q, state, state_tail],
                    [1, prefix, 0, (capacity + 3) // 4],
                )
                chunk, chunk_q = (
                    Device(raw[:, prefix : prefix + count]),
                    Device(np.empty((1, count, 512), BF)),
                )
                call(
                    "hip_" + SPEC["model"] + "_oga_qsa_features_append",
                    [chunk, *gpu_norms, cos, sin, chunk_q, state, state_tail],
                    [1, count, prefix, (capacity + 3) // 4],
                )
                end = prefix + count
                actual = state.get()
                assert np.array_equal(
                    chunk_q.get().view(np.uint16),
                    actual_q[:, prefix:end].view(np.uint16),
                )
                assert np.array_equal(
                    actual[:, : end // 4].view(np.uint16),
                    actual_pool[:, : end // 4].view(np.uint16),
                )
                if end % 4:
                    assert np.array_equal(
                        state_tail.get()[:, : end % 4].view(np.uint16),
                        normalized[:, end // 4 * 4 : end, 512:].view(np.uint16),
                    )
                assert np.isnan(
                    actual[:, (capacity + 3) // 4 + 4 :].astype(np.float32)
                ).all()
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
                        query_cpu_relative_rms=query_error,
                    )
                )
                save(path, result)
                for tensor in [state, initial, initial_q, chunk, chunk_q]:
                    tensor.close()
            for tensor in [projected, reference_pool, queries]:
                tensor.close()
        for tensor in gpu_norms:
            tensor.close()
    # Independent FP64 reference for selected main attention, including the
    # first pruning position and a poisoned causal tail near cache capacity.
    q_heads, kv_heads, head_size = (
        (24, 4, 256) if SPEC["model"] == "qwen" else (32, 8, 128)
    )
    cases = [(1, position, 0, 1) for position in [0, 7, 2051, 2052, 4095, 65534]]
    cases += [(40, 2040, 0, 32), (65535, 0, 65500, 32)]
    for sequence, past, first, count in cases:
        capacity = min(past + sequence + 2, 65536)
        selected = np.full((1, count, 513), -1, np.int32)
        indices = []
        for offset in range(count):
            position = past + first + offset
            historical = position // 4
            chosen = np.sort(
                rng.choice(historical, size=min(historical, 512), replace=False)
            ).astype(np.int32)
            ids = np.concatenate([chosen, np.asarray([historical], np.int32)])
            selected[0, offset, : len(ids)] = ids
            slots = min(historical, 512) * 4 + position % 4 + 1
            indices.append((ids[:, None] * 4 + np.arange(4)[None]).reshape(-1)[:slots])
        query = (
            rng.standard_normal((1, sequence, q_heads * head_size), dtype=np.float32)
            * 0.2
        ).astype(np.float16)
        key = (
            rng.standard_normal((1, kv_heads, capacity, head_size), dtype=np.float32)
            * 0.2
        ).astype(np.float16)
        value = (rng.standard_normal(key.shape, dtype=np.float32) * 0.2).astype(
            np.float16
        )
        key[:, :, past + sequence :] = np.nan
        value[:, :, past + sequence :] = np.nan
        splits = 16 if sequence == 1 else 1
        pointers = [
            Device(query),
            Device(key),
            Device(value),
            Device(selected),
            Device(np.empty((1, count, q_heads, splits, head_size), np.float32)),
            Device(np.empty((1, count, q_heads, splits, 2), np.float32)),
            Device(np.empty_like(query)),
        ]
        call(
            "hip_" + SPEC["model"] + "_qsa_attend",
            pointers,
            [1, sequence, past, first, count, capacity],
        )
        actual = pointers[-1].get()[:, first : first + count]
        errors = []
        for offset, addresses in enumerate(indices):
            keys = np.repeat(
                key[0][:, addresses].astype(np.float64), q_heads // kv_heads, axis=0
            )
            values = np.repeat(
                value[0][:, addresses].astype(np.float64), q_heads // kv_heads, axis=0
            )
            logits = np.einsum(
                "hd,hkd->hk",
                query[0, first + offset].reshape(q_heads, head_size).astype(np.float64),
                keys,
            ) / np.sqrt(head_size)
            probabilities = np.exp(logits - logits.max(-1, keepdims=True))
            probabilities /= probabilities.sum(-1, keepdims=True)
            expected = (
                np.einsum("hk,hkd->hd", probabilities, values)
                .reshape(1, 1, q_heads * head_size)
                .astype(np.float16)
            )
            error = relative(actual[:, offset : offset + 1], expected)
            assert (
                np.isfinite(actual[:, offset : offset + 1]).all() and error <= 0.003
            ), (sequence, past, first + offset, error)
            errors.append(error)
        result["attention_rows"].append(
            dict(
                kind="decode" if sequence == 1 else "prefill_chunk",
                past_tokens=past,
                query_sequence_tokens=sequence,
                query_first=first,
                query_count=count,
                capacity=capacity,
                selected_tokens_min=min(map(len, indices)),
                selected_tokens_max=max(map(len, indices)),
                fp64_reference_max_relative_rms=max(errors),
                causal_future_poisoned=True,
            )
        )
        save(path, result)
        for tensor in pointers:
            tensor.close()
    assert hip.hipDeviceSynchronize() == 0
    result["state"] = "passed"
    save(path, result)
    assert handles
    print(
        f"Passed {len(result['rows'])} BF16 native HIP7.16 append controls", flush=True
    )


if __name__ == "__main__":
    main()
