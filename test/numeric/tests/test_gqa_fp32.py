#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""fp32 GroupQueryAttention over an fp32 KV cache.

Causal fp32 GQA with head_dim 64, 96, 128 or 256 runs the fp32 kernels. Decode
also needs 1, 2, 3, 4, 5, 6, 8 or 16 query heads per KV head. Every other shape
runs the decomposed hipBLASLt pipeline. Set ``HIPDNN_EP_GQA_FP32_DECOMPOSED=1``
to run this file on that pipeline instead.

The reference is attention computed here in fp64, so the tolerances check the
kernels against the exact result rather than against another fp32 implementation.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes


def _make_model(
    batch,
    seq_len,
    past_seq,
    present_seq,
    num_heads,
    kv_num_heads,
    head_dim,
    window=-1,
    smooth=False,
    sink=None,
):
    vi = helper.make_tensor_value_info
    f32 = TensorProto.FLOAT
    q_hidden, kv_hidden = num_heads * head_dim, kv_num_heads * head_dim
    past = [batch, kv_num_heads, past_seq, head_dim]
    present = [batch, kv_num_heads, present_seq, head_dim]
    names = [
        "query",
        "key",
        "value",
        "past_key",
        "past_value",
        "seqlens_k",
        "total_seq",
    ]
    initializers = []
    if sink is not None:
        names += ["", "", "", "", "head_sink"]
        initializers.append(numpy_helper.from_array(sink, name="head_sink"))
    attrs = {"local_window_size": window} if window > 0 else {}
    if smooth:
        attrs["smooth_softmax"] = 1
    node = helper.make_node(
        "GroupQueryAttention",
        names,
        ["output", "present_key", "present_value"],
        domain="com.microsoft",
        num_heads=num_heads,
        kv_num_heads=kv_num_heads,
        scale=float(1.0 / np.sqrt(head_dim)),
        do_rotary=0,
        **attrs,
    )
    model = make_model_from_nodes(
        [node],
        [
            vi("query", f32, [batch, seq_len, q_hidden]),
            vi("key", f32, [batch, seq_len, kv_hidden]),
            vi("value", f32, [batch, seq_len, kv_hidden]),
            vi("past_key", f32, past),
            vi("past_value", f32, past),
            vi("seqlens_k", TensorProto.INT32, [batch]),
            vi("total_seq", TensorProto.INT32, []),
        ],
        [
            vi("output", f32, [batch, seq_len, q_hidden]),
            vi("present_key", f32, present),
            vi("present_value", f32, present),
        ],
        initializers=initializers,
        extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 8
    return model


def _reference(query, keys, values, past, window, smooth, sink):
    """query [B, S, H, d]; keys/values [B, G, past + S, d]."""
    batch, seq_len, num_heads, head_dim = query.shape
    groups, total = keys.shape[1:3]
    q = query.astype(np.float64).transpose(0, 2, 1, 3)
    k = np.repeat(keys.astype(np.float64), num_heads // groups, axis=1)
    v = np.repeat(values.astype(np.float64), num_heads // groups, axis=1)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(head_dim)
    last = past + np.arange(seq_len)[:, None]
    column = np.arange(total)[None, :]
    visible = column <= last
    if window > 0:
        visible &= column > last - window
    scores = np.where(visible, scores, -np.inf)
    extra = None
    if sink is not None:
        extra = np.broadcast_to(
            sink.astype(np.float64)[None, :, None, None], scores.shape[:3] + (1,)
        )
    elif smooth:
        extra = np.zeros(scores.shape[:3] + (1,))
    logits = scores if extra is None else np.concatenate([scores, extra], axis=-1)
    top = logits.max(axis=-1, keepdims=True)
    weights = np.exp(scores - top) / np.exp(logits - top).sum(axis=-1, keepdims=True)
    return (weights @ v).transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)


def _check(
    model_runner,
    tmp_path,
    seq_len,
    past,
    num_heads,
    kv_num_heads,
    head_dim,
    *,
    batch=1,
    capacity=None,
    window=-1,
    smooth=False,
    with_sink=False,
    value_scale=1.0,
):
    """capacity None: past grows into a longer present. Otherwise both hold
    ``capacity`` rows and seqlens_k gives the valid length."""
    import onnx

    total = past + seq_len
    past_seq, present_seq = (past, total) if capacity is None else (capacity, capacity)
    rng = np.random.default_rng(11)
    sink = rng.uniform(-3, 5, num_heads).astype(np.float32) if with_sink else None
    model = _make_model(
        batch,
        seq_len,
        past_seq,
        present_seq,
        num_heads,
        kv_num_heads,
        head_dim,
        window,
        smooth,
        sink,
    )
    path = tmp_path / "gqa_fp32.onnx"
    onnx.save(model, path)

    def normal(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    query = normal(batch, seq_len, num_heads * head_dim)
    key = normal(batch, seq_len, kv_num_heads * head_dim)
    value = normal(batch, seq_len, kv_num_heads * head_dim) * np.float32(value_scale)
    past_key = normal(batch, kv_num_heads, past_seq, head_dim)
    past_value = normal(batch, kv_num_heads, past_seq, head_dim)
    past_value *= np.float32(value_scale)
    # Rows past the valid length must not be attended.
    past_key[:, :, past:] = 50
    past_value[:, :, past:] = 1e6

    output, present_key, present_value = model_runner.backend.run(
        str(path),
        [
            query,
            key,
            value,
            past_key,
            past_value,
            np.full(batch, total - 1, dtype=np.int32),
            np.array(present_seq, dtype=np.int32),
        ],
    )

    def rows(x):
        return x.reshape(batch, seq_len, kv_num_heads, head_dim).transpose(0, 2, 1, 3)

    keys = np.concatenate([past_key[:, :, :past], rows(key)], axis=2)
    values = np.concatenate([past_value[:, :, :past], rows(value)], axis=2)
    expected = _reference(
        query.reshape(batch, seq_len, num_heads, head_dim),
        keys,
        values,
        past,
        window,
        smooth,
        sink,
    )
    # A windowed layer does not copy the rows no later step can read.
    first = max(0, total - window) if window > 0 else 0
    np.testing.assert_array_equal(
        present_key[:, :, first:total], keys[:, :, first:total]
    )
    np.testing.assert_array_equal(
        present_value[:, :, first:total], values[:, :, first:total]
    )
    error = np.abs(output.astype(np.float64) - expected)
    print(
        f"max_abs={error.max():.3e} "
        f"rel={np.linalg.norm(error) / np.linalg.norm(expected):.3e}"
    )
    np.testing.assert_allclose(output, expected, rtol=1e-4, atol=2e-5 * value_scale)


@pytest.mark.parametrize("head_dim", [64, 96, 128, 256])
@pytest.mark.parametrize("seq_len,past", [(1, 127), (37, 20)])
@pytest.mark.parametrize("capacity", [None, 192], ids=["growing", "fixed"])
def test_head_dims(model_runner, tmp_path, head_dim, seq_len, past, capacity):
    _check(model_runner, tmp_path, seq_len, past, 8, 2, head_dim, capacity=capacity)


@pytest.mark.parametrize("heads_per_group", [1, 2, 3, 4, 5, 6, 8, 16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seq_len,past", [(1, 100), (9, 40)])
def test_heads_per_group(
    model_runner, tmp_path, heads_per_group, head_dim, seq_len, past
):
    """HpG 4, 5, 6 and 8 at head_dim 128 with a growing present are the shapes
    for which the fp16 decode copies the cache inside the attention kernel."""
    _check(model_runner, tmp_path, seq_len, past, 2 * heads_per_group, 2, head_dim)


@pytest.mark.parametrize(
    "num_heads,kv_num_heads,head_dim", [(18, 2, 128), (14, 2, 64), (8, 2, 80)]
)
@pytest.mark.parametrize("seq_len,past", [(1, 63), (17, 20)])
def test_other_geometries(
    model_runner, tmp_path, num_heads, kv_num_heads, head_dim, seq_len, past
):
    """Shapes at least one fp32 kernel is not built for, such as HpG 9 decode."""
    _check(model_runner, tmp_path, seq_len, past, num_heads, kv_num_heads, head_dim)


@pytest.mark.parametrize("total", [1, 2, 15, 16, 17, 31, 32, 33, 1023, 4097])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_decode_lengths(model_runner, tmp_path, total, head_dim):
    """Partial tiles, and split counts from one to many."""
    _check(model_runner, tmp_path, 1, total - 1, 8, 2, head_dim, capacity=total + 7)


@pytest.mark.parametrize(
    "seq_len,past",
    [(2, 0), (31, 0), (32, 0), (33, 0), (300, 0), (1024, 0), (64, 1000), (2, 4095)],
)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_prefill_lengths(model_runner, tmp_path, seq_len, past, head_dim):
    """Partial query tiles, and key ranges shorter and longer than the splits."""
    _check(
        model_runner,
        tmp_path,
        seq_len,
        past,
        8,
        2,
        head_dim,
        capacity=seq_len + past + 7,
    )


@pytest.mark.parametrize("head_dim", [64, 96, 128, 256])
@pytest.mark.parametrize("seq_len,past", [(1, 200), (50, 100)])
@pytest.mark.parametrize("window", [1, 32, 100, 1000])
def test_local_window(model_runner, tmp_path, head_dim, seq_len, past, window):
    _check(model_runner, tmp_path, seq_len, past, 8, 2, head_dim, window=window)


@pytest.mark.parametrize("head_dim", [64, 96, 128, 256])
@pytest.mark.parametrize("seq_len,past", [(1, 90), (33, 20)])
@pytest.mark.parametrize("kind", ["smooth", "sink"])
def test_smooth_softmax(model_runner, tmp_path, head_dim, seq_len, past, kind):
    _check(
        model_runner,
        tmp_path,
        seq_len,
        past,
        8,
        2,
        head_dim,
        smooth=kind == "smooth",
        with_sink=kind == "sink",
    )


@pytest.mark.parametrize("seq_len,past", [(1, 90), (33, 20)])
@pytest.mark.parametrize("capacity", [None, 128], ids=["growing", "fixed"])
def test_batch(model_runner, tmp_path, seq_len, past, capacity):
    _check(model_runner, tmp_path, seq_len, past, 8, 2, 64, batch=3, capacity=capacity)


@pytest.mark.parametrize("seq_len,past", [(1, 90), (33, 20)])
def test_values_beyond_fp16(model_runner, tmp_path, seq_len, past):
    """Values near 1e6 overflow fp16, so any narrowing gives inf."""
    _check(model_runner, tmp_path, seq_len, past, 8, 2, 64, value_scale=1e6)


@pytest.mark.parametrize("seq_len", [1, 16])
@pytest.mark.parametrize("batch", [1, 2])
def test_seqlens_k_sentinel(model_runner, tmp_path, seq_len, batch):
    """ORT prefill sentinel seqlens_k=-1 must normalize to past_len=0, total_seq=sq."""
    import onnx

    num_heads, kv_num_heads, head_dim, capacity = 8, 2, 64, 32
    model = _make_model(
        batch,
        seq_len,
        capacity,
        capacity,
        num_heads,
        kv_num_heads,
        head_dim,
        window=-1,
        smooth=False,
        sink=None,
    )
    path = tmp_path / "gqa_fp32_sentinel.onnx"
    onnx.save(model, path)

    rng = np.random.default_rng(19)
    query = rng.standard_normal((batch, seq_len, num_heads * head_dim)).astype(
        np.float32
    )
    key = rng.standard_normal((batch, seq_len, kv_num_heads * head_dim)).astype(
        np.float32
    )
    value = rng.standard_normal((batch, seq_len, kv_num_heads * head_dim)).astype(
        np.float32
    )
    # Poison the pre-allocated cache so skipped writes are caught immediately.
    past_key = np.full(
        (batch, kv_num_heads, capacity, head_dim), 50.0, dtype=np.float32
    )
    past_value = np.full(
        (batch, kv_num_heads, capacity, head_dim), 1e6, dtype=np.float32
    )

    output, present_key, present_value = model_runner.backend.run(
        str(path),
        [
            query,
            key,
            value,
            past_key,
            past_value,
            np.full(batch, -1, dtype=np.int32),
            np.array(capacity, dtype=np.int32),
        ],
    )

    keys = key.reshape(batch, seq_len, kv_num_heads, head_dim).transpose(0, 2, 1, 3)
    values = value.reshape(batch, seq_len, kv_num_heads, head_dim).transpose(0, 2, 1, 3)
    expected = _reference(
        query.reshape(batch, seq_len, num_heads, head_dim),
        keys,
        values,
        past=0,
        window=-1,
        smooth=False,
        sink=None,
    )
    np.testing.assert_array_equal(present_key[:, :, :seq_len], keys)
    np.testing.assert_array_equal(present_value[:, :, :seq_len], values)
    np.testing.assert_allclose(output, expected, rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("seq_len,past", [(1, 1), (1, 127), (2, 0), (33, 64)])
def test_overflow_safe_large_values(model_runner, tmp_path, seq_len, past):
    """Zero logits with 2e38 values must stay finite (2e38), not overflow to inf."""
    import onnx

    batch, num_heads, kv_num_heads, head_dim = 1, 8, 2, 64
    total = past + seq_len
    capacity = total + 7
    model = _make_model(
        batch,
        seq_len,
        capacity,
        capacity,
        num_heads,
        kv_num_heads,
        head_dim,
        window=-1,
        smooth=False,
        sink=None,
    )
    path = tmp_path / "gqa_fp32_overflow.onnx"
    onnx.save(model, path)

    val = np.float32(2e38)
    query = np.zeros((batch, seq_len, num_heads * head_dim), dtype=np.float32)
    key = np.zeros((batch, seq_len, kv_num_heads * head_dim), dtype=np.float32)
    value = np.full((batch, seq_len, kv_num_heads * head_dim), val, dtype=np.float32)
    past_key = np.zeros((batch, kv_num_heads, capacity, head_dim), dtype=np.float32)
    past_value = np.full(
        (batch, kv_num_heads, capacity, head_dim), val, dtype=np.float32
    )

    output, _, _ = model_runner.backend.run(
        str(path),
        [
            query,
            key,
            value,
            past_key,
            past_value,
            np.full(batch, total - 1, dtype=np.int32),
            np.array(capacity, dtype=np.int32),
        ],
    )
    expected = np.full(output.shape, val, dtype=np.float32)
    assert np.all(np.isfinite(output)), "output overflowed to inf/nan"
    np.testing.assert_allclose(output, expected, rtol=1e-4, atol=0)


def test_seqlens_k_sentinel_batched_rope(model_runner, tmp_path):
    """Batched in-place decode with RoPE and seqlens_k=[-1,-1] must use pos=0."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend for aliased GPU IOBinding")

    batch, seq_len, num_heads, kv_num_heads, head_dim, capacity = 2, 1, 8, 2, 64, 32
    half_rot = head_dim // 2
    inputs = [
        helper.make_tensor_value_info(
            "query", TensorProto.FLOAT, [batch, seq_len, num_heads * head_dim]
        ),
        helper.make_tensor_value_info(
            "key", TensorProto.FLOAT, [batch, seq_len, kv_num_heads * head_dim]
        ),
        helper.make_tensor_value_info(
            "value", TensorProto.FLOAT, [batch, seq_len, kv_num_heads * head_dim]
        ),
        helper.make_tensor_value_info(
            "past_key", TensorProto.FLOAT, [batch, kv_num_heads, capacity, head_dim]
        ),
        helper.make_tensor_value_info(
            "past_value", TensorProto.FLOAT, [batch, kv_num_heads, capacity, head_dim]
        ),
        helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [batch]),
        helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, []),
        helper.make_tensor_value_info(
            "cos_cache", TensorProto.FLOAT, [capacity, half_rot]
        ),
        helper.make_tensor_value_info(
            "sin_cache", TensorProto.FLOAT, [capacity, half_rot]
        ),
    ]
    outputs = [
        helper.make_tensor_value_info(
            "output", TensorProto.FLOAT, [batch, seq_len, num_heads * head_dim]
        ),
        helper.make_tensor_value_info(
            "present_key", TensorProto.FLOAT, [batch, kv_num_heads, capacity, head_dim]
        ),
        helper.make_tensor_value_info(
            "present_value",
            TensorProto.FLOAT,
            [batch, kv_num_heads, capacity, head_dim],
        ),
    ]
    node = helper.make_node(
        "GroupQueryAttention",
        inputs=[
            "query",
            "key",
            "value",
            "past_key",
            "past_value",
            "seqlens_k",
            "total_sequence_length",
            "cos_cache",
            "sin_cache",
        ],
        outputs=["output", "present_key", "present_value"],
        domain="com.microsoft",
        num_heads=num_heads,
        kv_num_heads=kv_num_heads,
        do_rotary=1,
    )
    graph = helper.make_graph([node], "gqa_fp32_sentinel_rope", inputs, outputs)
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=9,
    )
    path = tmp_path / "gqa_fp32_sentinel_rope.onnx"
    onnx.save(model, path)

    rng = np.random.default_rng(23)
    query = rng.standard_normal((batch, seq_len, num_heads * head_dim)).astype(
        np.float32
    )
    key = rng.standard_normal((batch, seq_len, kv_num_heads * head_dim)).astype(
        np.float32
    )
    value = rng.standard_normal((batch, seq_len, kv_num_heads * head_dim)).astype(
        np.float32
    )
    past_key = np.full(
        (batch, kv_num_heads, capacity, head_dim), 50.0, dtype=np.float32
    )
    past_value = np.full(
        (batch, kv_num_heads, capacity, head_dim), 1e6, dtype=np.float32
    )
    angles = rng.uniform(-np.pi, np.pi, (capacity, half_rot)).astype(np.float32)
    cos_cache = np.cos(angles).astype(np.float32)
    sin_cache = np.sin(angles).astype(np.float32)

    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(
        [backend._ep_device], dict(backend._provider_options)
    )
    session = ort.InferenceSession(str(path), sess_options=options)
    caches = [
        ort.OrtValue.ortvalue_from_shape_and_type(
            list(past_key.shape), np.float32, "gpu", 0, 0x1002
        )
        for _ in range(2)
    ]
    for cache, values in zip(caches, [past_key, past_value]):
        cache.update_inplace(values)

    io = session.io_binding()
    for name, array in {
        "query": query,
        "key": key,
        "value": value,
        "seqlens_k": np.full(batch, -1, dtype=np.int32),
        "total_sequence_length": np.array(capacity, dtype=np.int32),
        "cos_cache": cos_cache,
        "sin_cache": sin_cache,
    }.items():
        io.bind_cpu_input(name, array)
    io.bind_output("output", "cpu")
    for kind, cache in zip(["key", "value"], caches):
        io.bind_ortvalue_input("past_" + kind, cache)
        io.bind_ortvalue_output("present_" + kind, cache)
    session.run_with_iobinding(io)
    io.synchronize_outputs()
    for actual, cache in zip(io.get_outputs()[1:], caches):
        assert actual.data_ptr() == cache.data_ptr()
    output, present_key, present_value = io.copy_outputs_to_cpu()

    # With seq_len=1 and past_len=0, there is only 1 visible key, so attention
    # output equals V (broadcast across head groups) and present_key[:, :, 0]
    # holds K rotated at position 0.
    k_bshd = key.reshape(batch, seq_len, kv_num_heads, head_dim)
    k1, k2 = k_bshd[..., :half_rot], k_bshd[..., half_rot:]
    c0, s0 = cos_cache[0], sin_cache[0]
    k_rot = np.concatenate([k1 * c0 - k2 * s0, k2 * c0 + k1 * s0], axis=-1).transpose(
        0, 2, 1, 3
    )
    v_bnsd = value.reshape(batch, seq_len, kv_num_heads, head_dim).transpose(0, 2, 1, 3)
    expected_out = (
        np.repeat(v_bnsd, num_heads // kv_num_heads, axis=1)
        .transpose(0, 2, 1, 3)
        .reshape(batch, seq_len, num_heads * head_dim)
    )
    np.testing.assert_allclose(present_key[:, :, :1], k_rot, rtol=1e-4, atol=2e-5)
    np.testing.assert_array_equal(present_value[:, :, :1], v_bnsd)
    np.testing.assert_allclose(output, expected_out, rtol=1e-4, atol=2e-5)


def test_seqlens_k_mixed_batch_separate_buffers_rejected(model_runner, tmp_path):
    """Mixed per-batch seqlens_k with separate past/present buffers must fail."""
    import onnx

    batch, seq_len, num_heads, kv_num_heads, head_dim = 2, 1, 8, 2, 64
    past_seq, present_seq = 3, 4
    model = _make_model(
        batch,
        seq_len,
        past_seq,
        present_seq,
        num_heads,
        kv_num_heads,
        head_dim,
        window=-1,
        smooth=False,
        sink=None,
    )
    path = tmp_path / "gqa_fp32_mixed_batch.onnx"
    onnx.save(model, path)

    rng = np.random.default_rng(29)
    query = rng.standard_normal((batch, seq_len, num_heads * head_dim)).astype(
        np.float32
    )
    key = rng.standard_normal((batch, seq_len, kv_num_heads * head_dim)).astype(
        np.float32
    )
    value = rng.standard_normal((batch, seq_len, kv_num_heads * head_dim)).astype(
        np.float32
    )
    past_key = rng.standard_normal((batch, kv_num_heads, past_seq, head_dim)).astype(
        np.float32
    )
    past_value = rng.standard_normal((batch, kv_num_heads, past_seq, head_dim)).astype(
        np.float32
    )

    with pytest.raises(Exception):
        model_runner.backend.run(
            str(path),
            [
                query,
                key,
                value,
                past_key,
                past_value,
                np.array([-1, 3], dtype=np.int32),
                np.array(present_seq, dtype=np.int32),
            ],
        )
