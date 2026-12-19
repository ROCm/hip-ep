#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for com.microsoft PagedAttention (causal, without rotary).

The query tokens of every sequence are packed back to back. Each token's key
and value go into the paged cache at the slot its position maps to through the
block table, and the token then attends to all earlier positions of its
sequence, read through the same table.

ORT CPU has no PagedAttention kernel, so the reference is an equivalent graph.
Each sequence gathers its history from the cache, appends its new keys and
values, and runs plain scaled-dot-product attention with a causal mask;
ScatterND produces the updated caches. The sequence lengths, past lengths and
block table are baked into the reference graph, so its cumulative_sequence_length,
past_seqlens and block_table inputs go unused.

The cache outputs are separate buffers from the cache inputs here, so these
cases cover the path that first copies the whole input cache.
"""

import math

import numpy as np
import pytest
from onnx import TensorProto as TP
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_OPSETS = dict(opset=22, extra_opsets=[helper.make_opsetid("com.microsoft", 1)])

_ATOL, _RTOL = 5e-3, 1e-2


@pytest.mark.parametrize("alias_caches", [False, True])
def test_packed_bf16_attention(model_runner, tmp_path, alias_caches):
    import onnxruntime as ort
    from ml_dtypes import bfloat16

    rng = np.random.default_rng(42)
    heads, kv_heads, dim, page, blocks, window = 2, 1, 128, 16, 5, 4
    scale, epsilon = dim**-0.5, 1e-6
    cu = np.array([0, 3, 5], dtype=np.int32)
    past = np.array([15, 16], dtype=np.int32)
    table = np.array([[3, 1], [4, 0]], dtype=np.int32)
    cache_shape = (blocks, page, kv_heads, dim)
    packed = rng.normal(0, 0.5, (5, heads + 2 * kv_heads, dim)).astype(bfloat16)
    key, value = (rng.normal(0, 0.5, cache_shape).astype(bfloat16) for _ in range(2))
    angles = np.arange(32)[:, None] * np.linspace(0.01, 0.2, dim // 2)[None, :]
    cos = np.cos(angles).astype(bfloat16)
    sin = np.sin(angles).astype(bfloat16)
    q_weight, k_weight = (rng.uniform(0.5, 1.5, dim).astype(bfloat16) for _ in range(2))
    inputs = {
        "query": packed.reshape(5, -1),
        "key_cache": key,
        "value_cache": value,
        "cu": cu,
        "past": past,
        "table": table,
        "cos": cos,
        "sin": sin,
        "q_weight": q_weight,
        "k_weight": k_weight,
    }
    outputs = {
        "Y": (5, heads * dim),
        "present_key": cache_shape,
        "present_value": cache_shape,
    }
    node = helper.make_node(
        "PagedAttention",
        [
            "query",
            "",
            "",
            "key_cache",
            "value_cache",
            "cu",
            "past",
            "table",
            "cos",
            "sin",
            "",
            "",
            "q_weight",
            "k_weight",
        ],
        list(outputs),
        domain="com.microsoft",
        num_heads=heads,
        kv_num_heads=kv_heads,
        is_causal=0,
        do_rotary=1,
        local_window_size=window,
        scale=scale,
        qk_norm_epsilon=epsilon,
    )
    model = make_model_from_nodes(
        [node],
        [
            helper.make_tensor_value_info(
                name, TP.INT32 if array.dtype == np.int32 else TP.BFLOAT16, array.shape
            )
            for name, array in inputs.items()
        ],
        [
            helper.make_tensor_value_info(name, TP.BFLOAT16, shape)
            for name, shape in outputs.items()
        ],
        **_OPSETS,
    )
    model.ir_version = 10
    path = tmp_path / "packed_bf16_attention.onnx"
    path.write_bytes(model.SerializeToString())
    session = model_runner.backend.create_session(str(path))

    def rotate(row, weight, position):
        row = row.astype(np.float64)
        normalized = (
            row / np.sqrt(np.mean(row**2) + epsilon) * weight.astype(np.float64)
        )
        rounded = normalized.astype(np.float32).astype(bfloat16).astype(np.float32)
        first = (rounded * np.tile(cos[position].astype(np.float32), 2)).astype(
            bfloat16
        )
        second = np.roll(rounded, dim // 2) * np.tile(
            sin[position].astype(np.float32), 2
        )
        second = second.astype(bfloat16).astype(np.float32)
        second[: dim // 2] *= -1
        return (first.astype(np.float32) + second).astype(bfloat16)

    expected_key, expected_value = key.copy(), value.copy()
    expected = np.empty((5, heads, dim), dtype=bfloat16)
    for request, prefix in enumerate(past):
        start, stop = cu[request : request + 2]
        end = prefix + stop - start
        for token in range(start, stop):
            position = prefix + token - start
            physical, offset = divmod(_slot(table, page, request, position), page)
            expected_key[physical, offset, 0] = rotate(
                packed[token, heads], k_weight, position
            )
            expected_value[physical, offset, 0] = packed[token, heads + kv_heads]
        for token in range(start, stop):
            position = prefix + token - start
            slots = [
                _slot(table, page, request, item)
                for item in range(max(0, position - window + 1), end)
            ]
            keys = expected_key.reshape(-1, dim)[slots].astype(np.float32)
            values = expected_value.reshape(-1, dim)[slots].astype(np.float32)
            for head in range(heads):
                query = rotate(packed[token, head], q_weight, position).astype(
                    np.float32
                )
                scores = (keys @ query) * scale
                weights = np.exp(scores - scores.max())
                expected[token, head] = (weights @ values) / weights.sum()

    def bind(page_table):
        binding = session.io_binding()
        feeds = {
            **inputs,
            "table": page_table,
            "key_cache": key.copy(),
            "value_cache": value.copy(),
        }
        buffers = {
            name: np.full(shape, -9, dtype=bfloat16) for name, shape in outputs.items()
        }
        if alias_caches:
            buffers.update(
                present_key=feeds["key_cache"], present_value=feeds["value_cache"]
            )
        for name, array in feeds.items():
            if array.dtype == np.int32:
                binding.bind_cpu_input(name, array)
            else:
                binding.bind_ortvalue_input(
                    name,
                    ort.OrtValue.ortvalue_from_numpy_with_onnx_type(
                        array.view(np.uint16), TP.BFLOAT16
                    ),
                )
        for name, array in buffers.items():
            binding.bind_ortvalue_output(
                name,
                ort.OrtValue.ortvalue_from_numpy_with_onnx_type(
                    array.view(np.uint16), TP.BFLOAT16
                ),
            )
        return binding, feeds, buffers

    binding, feeds, buffers = bind(table)
    session.run_with_iobinding(binding)
    np.testing.assert_array_equal(buffers["present_key"], expected_key)
    np.testing.assert_array_equal(buffers["present_value"], expected_value)
    np.testing.assert_allclose(
        buffers["Y"].astype(np.float32),
        expected.reshape(5, -1).astype(np.float32),
        rtol=2**-7,
        atol=1e-6,
    )
    for invalid_page in (blocks, table[1, 1]):
        invalid = table.copy()
        invalid[0, 1] = invalid_page
        binding, feeds, buffers = bind(invalid)
        snapshots = {name: array.copy() for name, array in buffers.items()}
        with pytest.raises(RuntimeError):
            session.run_with_iobinding(binding)
        for name, snapshot in snapshots.items():
            np.testing.assert_array_equal(buffers[name], snapshot)
        np.testing.assert_array_equal(feeds["key_cache"], key)
        np.testing.assert_array_equal(feeds["value_cache"], value)


def _layout(seq_lens, past_lens, block_size, rng):
    """Returns (block_table, num_blocks, max_blocks) with scattered blocks."""
    needed = [-(-(p + n) // block_size) for n, p in zip(seq_lens, past_lens)]
    max_blocks = max(needed)
    num_blocks = sum(needed) + 3
    ids = rng.permutation(num_blocks)
    table = np.full((len(seq_lens), max_blocks), -1, dtype=np.int32)
    used = 0
    for b, count in enumerate(needed):
        table[b, :count] = ids[used : used + count]
        used += count
    return table, num_blocks, max_blocks


def _slot(table, block_size, b, pos):
    return int(table[b, pos // block_size]) * block_size + pos % block_size


def _io(seq_lens, num_heads, kv_heads, head_size, block_size, num_blocks, max_blocks):
    total = sum(seq_lens)
    batch = len(seq_lens)
    cache = [num_blocks, block_size, kv_heads, head_size]
    f16 = TP.FLOAT16
    inputs = [
        helper.make_tensor_value_info("query", f16, [total, num_heads * head_size]),
        helper.make_tensor_value_info("key", f16, [total, kv_heads * head_size]),
        helper.make_tensor_value_info("value", f16, [total, kv_heads * head_size]),
        helper.make_tensor_value_info("key_cache", f16, cache),
        helper.make_tensor_value_info("value_cache", f16, cache),
        helper.make_tensor_value_info(
            "cumulative_sequence_length", TP.INT32, [batch + 1]
        ),
        helper.make_tensor_value_info("past_seqlens", TP.INT32, [batch]),
        helper.make_tensor_value_info("block_table", TP.INT32, [batch, max_blocks]),
    ]
    outputs = [
        helper.make_tensor_value_info("output", f16, [total, num_heads * head_size]),
        helper.make_tensor_value_info("key_cache_out", f16, cache),
        helper.make_tensor_value_info("value_cache_out", f16, cache),
    ]
    return inputs, outputs


def _make_model(shape, scale, window=-1):
    seq_lens, num_heads, kv_heads, head_size, block_size, num_blocks, max_blocks = shape
    attrs = dict(num_heads=num_heads, kv_num_heads=kv_heads)
    if scale is not None:
        attrs["scale"] = scale
    if window > 0:
        attrs["local_window_size"] = window
    node = helper.make_node(
        "PagedAttention",
        [
            "query",
            "key",
            "value",
            "key_cache",
            "value_cache",
            "cumulative_sequence_length",
            "past_seqlens",
            "block_table",
        ],
        ["output", "key_cache_out", "value_cache_out"],
        domain="com.microsoft",
        **attrs,
    )
    inputs, outputs = _io(*shape)
    return make_model_from_nodes([node], inputs, outputs, **_OPSETS)


def _make_reference_model(shape, past_lens, table, scale, window=-1):
    seq_lens, num_heads, kv_heads, head_size, block_size, num_blocks, max_blocks = shape
    total = sum(seq_lens)
    group = num_heads // kv_heads
    attn_scale = scale if scale is not None else 1.0 / math.sqrt(head_size)
    slots = num_blocks * block_size
    inits = []

    def const(name, values, dtype=np.int64):
        inits.append(numpy_helper.from_array(np.array(values, dtype=dtype), name))
        return name

    nodes = [
        helper.make_node("Cast", [n], [f"{n}32"], to=TP.FLOAT)
        for n in ("query", "key", "value", "key_cache", "value_cache")
    ]

    def reshape(src, dst, dims):
        nodes.append(helper.make_node("Reshape", [src, const(f"{dst}_s", dims)], [dst]))

    reshape("query32", "q3", [total, num_heads, head_size])
    reshape("key32", "k3", [total, kv_heads, head_size])
    reshape("value32", "v3", [total, kv_heads, head_size])
    reshape("key_cache32", "kc", [slots, kv_heads, head_size])
    reshape("value_cache32", "vc", [slots, kv_heads, head_size])

    head_map = const("head_map", [h // group for h in range(num_heads)])
    outs = []
    new_slots = []
    start = 0
    for b, (n, past) in enumerate(zip(seq_lens, past_lens)):
        s = f"s{b}"
        hist = [_slot(table, block_size, b, pos) for pos in range(past)]
        new_slots += [_slot(table, block_size, b, past + i) for i in range(n)]

        def rows(src_cache, src_new, tag):
            parts = []
            if past:
                nodes.append(
                    helper.make_node(
                        "Gather",
                        [src_cache, const(f"{s}_{tag}_slots", hist)],
                        [f"{s}_{tag}_hist"],
                        axis=0,
                    )
                )
                parts.append(f"{s}_{tag}_hist")
            nodes.append(
                helper.make_node(
                    "Slice",
                    [
                        src_new,
                        const(f"{s}_{tag}_a", [start]),
                        const(f"{s}_{tag}_b", [start + n]),
                        const(f"{s}_{tag}_ax", [0]),
                    ],
                    [f"{s}_{tag}_new"],
                )
            )
            parts.append(f"{s}_{tag}_new")
            nodes.append(helper.make_node("Concat", parts, [f"{s}_{tag}_all"], axis=0))
            nodes.append(
                helper.make_node(
                    "Gather", [f"{s}_{tag}_all", head_map], [f"{s}_{tag}_rep"], axis=1
                )
            )
            return f"{s}_{tag}_rep"

        k_rep = rows("kc", "k3", "k")
        v_rep = rows("vc", "v3", "v")
        nodes += [
            helper.make_node(
                "Slice",
                [
                    "q3",
                    const(f"{s}_qa", [start]),
                    const(f"{s}_qb", [start + n]),
                    const(f"{s}_qax", [0]),
                ],
                [f"{s}_q"],
            ),
            helper.make_node("Transpose", [f"{s}_q"], [f"{s}_qt"], perm=[1, 0, 2]),
            helper.make_node("Transpose", [k_rep], [f"{s}_kt"], perm=[1, 2, 0]),
            helper.make_node("Transpose", [v_rep], [f"{s}_vt"], perm=[1, 0, 2]),
            helper.make_node("MatMul", [f"{s}_qt", f"{s}_kt"], [f"{s}_scores"]),
            helper.make_node(
                "Mul",
                [f"{s}_scores", const(f"{s}_scale", attn_scale, np.float32)],
                [f"{s}_scaled"],
            ),
        ]
        keys = past + n
        abs_q = (past + np.arange(n))[:, None]
        visible = np.arange(keys)[None, :] <= abs_q
        if window > 0:
            visible &= np.arange(keys)[None, :] > abs_q - window
        mask = np.where(visible, 0.0, -1e30).astype(np.float32)[None]
        nodes += [
            helper.make_node(
                "Add",
                [f"{s}_scaled", const(f"{s}_mask", mask, np.float32)],
                [f"{s}_masked"],
            ),
            helper.make_node("Softmax", [f"{s}_masked"], [f"{s}_probs"], axis=-1),
            helper.make_node("MatMul", [f"{s}_probs", f"{s}_vt"], [f"{s}_ctx"]),
            helper.make_node("Transpose", [f"{s}_ctx"], [f"{s}_ctxt"], perm=[1, 0, 2]),
            helper.make_node(
                "Reshape",
                [f"{s}_ctxt", const(f"{s}_flat", [n, num_heads * head_size])],
                [f"{s}_out"],
            ),
        ]
        outs.append(f"{s}_out")
        start += n

    indices = const("new_slots", np.array(new_slots).reshape(total, 1))
    nodes += [
        helper.make_node("Concat", outs, ["out32"], axis=0),
        helper.make_node("Cast", ["out32"], ["output"], to=TP.FLOAT16),
        helper.make_node("ScatterND", ["kc", indices, "k3"], ["kc_new"]),
        helper.make_node("ScatterND", ["vc", indices, "v3"], ["vc_new"]),
    ]
    cache_dims = [num_blocks, block_size, kv_heads, head_size]
    for src, dst in (("kc_new", "key_cache_out"), ("vc_new", "value_cache_out")):
        nodes += [
            helper.make_node(
                "Reshape", [src, const(f"{dst}_s", cache_dims)], [f"{dst}32"]
            ),
            helper.make_node("Cast", [f"{dst}32"], [dst], to=TP.FLOAT16),
        ]
    inputs, outputs = _io(*shape)
    return make_model_from_nodes(nodes, inputs, outputs, inits, **_OPSETS)


class TestPagedAttention:
    @pytest.mark.parametrize(
        "num_heads,kv_heads,head_size,block_size,seq_lens,past_lens,scale,window",
        [
            # Sliding window, head size 256: prefill whose window skips whole
            # K/V tiles, decode, and a history longer than the window.
            (8, 2, 256, 32, [40], [0], 0.0625, 8),
            (16, 8, 256, 16, [150], [0], 1.0, 40),
            (6, 2, 256, 64, [33, 3], [50, 7], 0.0625, 16),
            (16, 8, 256, 16, [64, 20], [300, 40], 1.0, 100),
            (16, 8, 256, 16, [1, 1], [300, 40], 1.0, 100),
            # Sliding window at head size 128 for comparison.
            (8, 2, 128, 16, [150], [0], 0.0883883, 40),
            # Per-token kernel: prefill with and without history.
            (4, 2, 64, 16, [20, 9], [0, 5], 0.125, -1),
            # Decode: one token per request, default scale.
            (4, 2, 64, 16, [1, 1, 1], [17, 40, 3], None, -1),
            # Long history, so the context is split across blocks.
            (6, 2, 64, 16, [1], [700], 0.125, -1),
            # Head size 256: decode with grouped heads.
            (8, 2, 256, 32, [1, 1], [33, 100], None, -1),
            # Head size 256: tiled prefill, with and without history.
            (8, 2, 256, 32, [40], [0], 0.0625, -1),
            (6, 2, 256, 64, [33, 3], [50, 7], 0.0625, -1),
            # Head size 256: split decode with one KV head.
            (4, 1, 256, 32, [1], [700], None, -1),
        ],
    )
    def test_paged_attention(
        self,
        model_runner,
        num_heads,
        kv_heads,
        head_size,
        block_size,
        seq_lens,
        past_lens,
        scale,
        window,
    ):
        rng = np.random.default_rng(0xA77 + sum(seq_lens) + sum(past_lens) + head_size)
        table, num_blocks, max_blocks = _layout(seq_lens, past_lens, block_size, rng)
        shape = (
            seq_lens,
            num_heads,
            kv_heads,
            head_size,
            block_size,
            num_blocks,
            max_blocks,
        )
        total = sum(seq_lens)
        cache_shape = (num_blocks, block_size, kv_heads, head_size)

        def rand(*dims):
            return (rng.standard_normal(dims) * 0.5).astype(np.float16)

        feeds = [
            rand(total, num_heads * head_size),
            rand(total, kv_heads * head_size),
            rand(total, kv_heads * head_size),
            rand(*cache_shape),
            rand(*cache_shape),
            np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int32),
            np.array(past_lens, dtype=np.int32),
            table,
        ]

        actual, expected = model_runner.run_sample(
            _make_model(shape, scale, window),
            feeds,
            reference_model=_make_reference_model(
                shape, past_lens, table, scale, window
            ),
        )
        compare_outputs(actual[:1], expected[:1], atol=_ATOL, rtol=_RTOL)
        # The caches only move fp16 values, so they must match exactly,
        # including the blocks this call does not write.
        compare_outputs(actual[1:], expected[1:], atol=0, rtol=0)
