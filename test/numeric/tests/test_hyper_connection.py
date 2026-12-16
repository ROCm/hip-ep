#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""com.microsoft HyperConnectionPreMix and HyperConnectionPostMix."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_TENSOR_PROTO = {
    np.float16: TensorProto.FLOAT16,
    np.float32: TensorProto.FLOAT,
}


def _model(nodes, inputs, outputs, initializers=None):
    return make_model_from_nodes(
        nodes,
        inputs,
        outputs,
        initializers=initializers,
        extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
    )


def _compare(actual, expected, dtype):
    if dtype == np.float16:
        compare_outputs(actual, expected, atol=2e-3, rtol=1e-3)
    else:
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-4)


def _vi(name, dtype, shape):
    return helper.make_tensor_value_info(name, _TENSOR_PROTO[dtype], shape)


@pytest.mark.parametrize(
    "streams, gate, branches, scale, dtype",
    [
        # Flattened streams, 4 branches, hidden scaled down from 2560 to 8.
        (["batch", "seq", 32], ["batch", "seq", 32], 4, 0.25, np.float16),
        (["batch", "seq", 10240], ["batch", "seq", 10240], 4, 0.25, np.float16),
        # Prefill-sized grids take the 16-byte chunked kernel.
        ([1, 64, 10240], [1, 64, 10240], 4, 0.25, np.float16),
        ([1, 64, 10240], [1, 64, 4], 4, 1.0, np.float32),
        # Per-branch gate on flattened streams.
        ([2, 3, 20], [2, 3, 4], 4, 1.0, np.float32),
        # Grouped streams, per-feature gate.
        ([2, 3, 4, 6], [2, 3, 4, 6], 0, 0.5, np.float16),
        # (C, 1) gate.
        ([1, 2, 4, 8], [1, 2, 4, 1], 0, 1.0, np.float32),
    ],
)
def test_hyper_connection_pre_mix(model_runner, streams, gate, branches, scale, dtype):
    hidden = streams[-1] // branches if branches else streams[-1]
    out_shape = list(streams[: -1 if branches else -2]) + [hidden]
    attrs = {"reduction_scale": scale}
    if branches:
        attrs["num_branches"] = branches
    node = helper.make_node(
        "HyperConnectionPreMix",
        ["streams", "pre_mix"],
        ["out"],
        domain="com.microsoft",
        **attrs,
    )
    model = _model(
        [node],
        [_vi("streams", dtype, streams), _vi("pre_mix", dtype, gate)],
        [_vi("out", dtype, out_shape)],
    )
    rng = np.random.default_rng(38)
    run_streams = [2 if d == "batch" else 3 if d == "seq" else d for d in streams]
    run_gate = [2 if d == "batch" else 3 if d == "seq" else d for d in gate]
    actual, expected = model_runner.run_sample(
        model,
        [
            rng.uniform(-1, 1, run_streams).astype(dtype),
            rng.uniform(0, 1, run_gate).astype(dtype),
        ],
    )
    _compare(actual, expected, dtype)


@pytest.mark.parametrize(
    "streams, gate, mix, branches, dtype",
    [
        (["batch", "seq", 32], ["batch", "seq", 4], None, 4, np.float16),
        (["batch", "seq", 10240], ["batch", "seq", 4], None, 4, np.float16),
        ([2, 3, 4, 8], [2, 3, 4, 8], [2, 3, 4, 4], 0, np.float32),
        ([1, 2, 4, 8], [1, 2, 4, 1], None, 0, np.float16),
    ],
)
def test_hyper_connection_post_mix(model_runner, streams, gate, mix, branches, dtype):
    hidden = streams[-1] // branches if branches else streams[-1]
    block = list(streams[: -1 if branches else -2]) + [hidden]
    inputs = ["streams", "block", "post_mix"] + (["stream_mix"] if mix else [])
    attrs = {"num_branches": branches} if branches else {}
    node = helper.make_node(
        "HyperConnectionPostMix",
        inputs,
        ["out"],
        domain="com.microsoft",
        **attrs,
    )
    vis = [
        _vi("streams", dtype, streams),
        _vi("block", dtype, block),
        _vi("post_mix", dtype, gate),
    ]
    if mix:
        vis.append(_vi("stream_mix", dtype, mix))
    model = _model([node], vis, [_vi("out", dtype, streams)])
    rng = np.random.default_rng(39)

    def run_shape(shape):
        return [2 if d == "batch" else 3 if d == "seq" else d for d in shape]

    feeds = [
        rng.uniform(-1, 1, run_shape(streams)).astype(dtype),
        rng.uniform(-1, 1, run_shape(block)).astype(dtype),
        rng.uniform(0, 1, run_shape(gate)).astype(dtype),
    ]
    if mix:
        feeds.append(rng.uniform(-0.5, 0.5, run_shape(mix)).astype(dtype))
    actual, expected = model_runner.run_sample(model, feeds)
    _compare(actual, expected, dtype)


def _scalar(name, value, dtype):
    return helper.make_node(
        "Constant",
        [],
        [name],
        value=numpy_helper.from_array(np.array(value, dtype=dtype), name=name),
    )


def _run_shape(shape):
    return [2 if d == "batch" else 3 if d == "seq" else d for d in shape]


@pytest.mark.parametrize(
    "streams, gate, branches, scale, dtype",
    [
        (["batch", "seq", 32], ["batch", "seq", 32], 4, 0.25, np.float16),
        ([2, 3, 4, 6], [2, 3, 4, 6], 0, 0.5, np.float32),
    ],
)
def test_hyper_connection_pre_mix_sigmoid(
    model_runner, streams, gate, branches, scale, dtype
):
    hidden = streams[-1] // branches if branches else streams[-1]
    out_shape = list(streams[: -1 if branches else -2]) + [hidden]
    attrs = {"reduction_scale": scale}
    if branches:
        attrs["num_branches"] = branches
    sigmoid = helper.make_node("Sigmoid", ["pre_mix"], ["gate"])
    node = helper.make_node(
        "HyperConnectionPreMix",
        ["streams", "gate"],
        ["out"],
        domain="com.microsoft",
        **attrs,
    )
    model = _model(
        [sigmoid, node],
        [_vi("streams", dtype, streams), _vi("pre_mix", dtype, gate)],
        [_vi("out", dtype, out_shape)],
    )
    rng = np.random.default_rng(40)
    actual, expected = model_runner.run_sample(
        model,
        [
            rng.uniform(-1, 1, _run_shape(streams)).astype(dtype),
            rng.uniform(-2, 2, _run_shape(gate)).astype(dtype),
        ],
    )
    _compare(actual, expected, dtype)


@pytest.mark.parametrize(
    "lead, dtype, hidden",
    [
        # Below the fused kernel's 1024-row threshold: GEMM, then pre_mix.
        ([1, 1], np.float16, 2560),
        ([1, 7], np.float16, 2560),
        (["batch", "seq"], np.float16, 2560),
        ([2, 100], np.float16, 2560),
        # Fused WMMA kernel; 1200 rows ends inside a 128-row tile.
        ([2, 600], np.float16, 2560),
        ([1, 2048], np.float16, 2560),
        # The last block covers 8 of its 32 hidden columns.
        ([1, 1100], np.float16, 200),
        # f32 always takes the two-op path.
        ([1, 16], np.float32, 2560),
    ],
)
def test_hyper_connection_pre_mix_gemm(model_runner, lead, dtype, hidden):
    """Flash-Next pre_mix gate: MatMulNBits(K=320, N=4*hidden) -> Sigmoid."""
    model, feeds = _pre_mix_gemm_sample(lead, dtype, hidden)
    actual, expected = model_runner.run_sample(model, feeds)
    # The gate is a 320-term GEMM with fp16 compute (accuracy_level 4) whose
    # accumulation order differs from the reference, for f32 I/O as well.
    compare_outputs(actual, expected, atol=5e-3, rtol=1e-2)


def _pre_mix_gemm_sample(lead, dtype, hidden):
    k, branches, block_size = 320, 4, 32
    n = branches * hidden
    n_blocks = k // block_size
    rng = np.random.default_rng(43)
    weight = numpy_helper.from_array(
        rng.integers(0, 256, [n, n_blocks, block_size // 2], dtype=np.uint8),
        name="weight_Q4",
    )
    scales = numpy_helper.from_array(
        rng.uniform(-0.05, 0.05, [n, n_blocks]).astype(dtype), name="weight_scales"
    )
    nodes = [
        helper.make_node(
            "MatMulNBits",
            ["x", "weight_Q4", "weight_scales"],
            ["pre_mix"],
            domain="com.microsoft",
            K=k,
            N=n,
            bits=4,
            block_size=block_size,
            accuracy_level=4,
        ),
        helper.make_node("Sigmoid", ["pre_mix"], ["gate"]),
        helper.make_node(
            "HyperConnectionPreMix",
            ["streams", "gate"],
            ["out"],
            domain="com.microsoft",
            num_branches=branches,
            reduction_scale=0.25,
        ),
    ]
    model = _model(
        nodes,
        [_vi("x", dtype, lead + [k]), _vi("streams", dtype, lead + [n])],
        [_vi("out", dtype, lead + [hidden])],
        initializers=[weight, scales],
    )
    run_lead = _run_shape(lead)
    return (
        model,
        [
            rng.uniform(-1, 1, run_lead + [k]).astype(dtype),
            rng.uniform(-1, 1, run_lead + [n]).astype(dtype),
        ],
    )


def test_pre_mix_concurrent_sessions(model_runner, tmp_path):
    import concurrent.futures
    import threading
    import onnx

    model, feeds = _pre_mix_gemm_sample([1, 1024], np.float16, 2560)
    sessions = []
    for index in range(2):
        if index:
            scales = model.graph.initializer[1]
            values = numpy_helper.to_array(scales).copy() * np.float16(-1)
            scales.CopyFrom(numpy_helper.from_array(values, scales.name))
        path = tmp_path / f"pre_mix_{index}.onnx"
        onnx.save(model, path)
        sessions.append(model_runner.backend.create_session(str(path)))
    inputs = dict(zip(["x", "streams"], feeds))
    expected = [session.run(None, inputs)[0] for session in sessions]
    barrier = threading.Barrier(2)

    def run(index):
        for _ in range(8):
            barrier.wait()
            actual = sessions[index].run(None, inputs)[0]
            np.testing.assert_array_equal(actual, expected[index])

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, range(2)))


def _post_norm_model(streams, gate, mix, branches, dtype, activate):
    hidden = streams[-1] // branches if branches else streams[-1]
    block = list(streams[: -1 if branches else -2]) + [hidden]
    nodes = []
    post_gate = "post_mix"
    if activate:
        nodes.extend(
            [
                _scalar("four", 4, dtype),
                _scalar("two", 2, dtype),
                helper.make_node("Div", ["post_mix", "four"], ["div"]),
                helper.make_node("Sigmoid", ["div"], ["sig"]),
                helper.make_node("Mul", ["sig", "two"], ["mul"]),
            ]
        )
        post_gate = "mul"
    post_inputs = ["streams", "block", post_gate] + (["stream_mix"] if mix else [])
    attrs = {"num_branches": branches} if branches else {}
    nodes.append(
        helper.make_node(
            "HyperConnectionPostMix",
            post_inputs,
            ["residual"],
            domain="com.microsoft",
            **attrs,
        )
    )
    nodes.append(
        helper.make_node(
            "BranchwiseRMSNorm",
            ["residual", "scale"],
            ["normed"],
            domain="com.microsoft",
            epsilon=1e-6,
            num_branches=branches,
        )
    )
    vis = [
        _vi("streams", dtype, streams),
        _vi("block", dtype, block),
        _vi("post_mix", dtype, gate),
    ]
    if mix:
        vis.append(_vi("stream_mix", dtype, mix))
    scale_len = branches * hidden
    rng = np.random.default_rng(41)
    scale = numpy_helper.from_array(
        rng.uniform(0.5, 1.5, [scale_len]).astype(dtype), name="scale"
    )
    model = _model(
        nodes,
        vis,
        [_vi("residual", dtype, streams), _vi("normed", dtype, streams)],
        initializers=[scale],
    )
    return model, block


@pytest.mark.parametrize(
    "streams, gate, mix, branches, dtype, activate",
    [
        # 2 * sigmoid(x / 4), branch gate, no stream mix.
        (["batch", "seq", 32], ["batch", "seq", 4], None, 4, np.float16, True),
        ([2, 3, 20], [2, 3, 4], None, 4, np.float32, True),
        # Decode uses one wide block per branch.
        ([1, 1, 10240], [1, 1, 4], None, 4, np.float16, True),
        # Flash-Next shape: one 16-byte chunk per thread, 320 threads per row.
        ([1, 64, 10240], [1, 64, 4], None, 4, np.float16, True),
        # Qwen4-35B-A3B prefill shape: hidden 2048, 256 chunks, one per thread.
        ([1, 64, 8192], [1, 64, 4], None, 4, np.float16, True),
        (["batch", "seq", 10240], ["batch", "seq", 4], None, 4, np.float16, True),
        ([1, 16, 10240], [1, 16, 4], None, 4, np.float32, True),
        # 1500 chunks: two per thread, last wave partly idle.
        ([1, 8, 48000], [1, 8, 4], None, 4, np.float16, True),
        # 40 chunks, fewer branches than the register arrays hold.
        ([1, 8, 640], [1, 8, 2], None, 2, np.float16, True),
        # Feature gate keeps the per-branch kernel at the same shape.
        ([1, 8, 10240], [1, 8, 4, 2560], None, 4, np.float16, True),
        # Gate already applied, plus stream mix.
        (
            ["batch", "seq", 32],
            ["batch", "seq", 4],
            ["batch", "seq", 4, 4],
            4,
            np.float16,
            False,
        ),
        # Feature gate, stream mix, and the sigmoid chain. Streams stay flattened.
        (
            ["batch", "seq", 32],
            ["batch", "seq", 4, 8],
            ["batch", "seq", 4, 4],
            4,
            np.float16,
            True,
        ),
    ],
)
def test_hyper_connection_post_mix_norm(
    model_runner, streams, gate, mix, branches, dtype, activate
):
    model, block = _post_norm_model(streams, gate, mix, branches, dtype, activate)
    rng = np.random.default_rng(42)
    feeds = [
        rng.uniform(-1, 1, _run_shape(streams)).astype(dtype),
        rng.uniform(-1, 1, _run_shape(block)).astype(dtype),
        rng.uniform(-1, 1, _run_shape(gate)).astype(dtype),
    ]
    if mix:
        feeds.append(rng.uniform(-0.5, 0.5, _run_shape(mix)).astype(dtype))
    actual, expected = model_runner.run_sample(model, feeds)
    _compare(actual, expected, dtype)


def _up_pre_mix_model(seq, branches, hidden, k, readers):
    """ScaledSiLU -> int4 MatMulNBits -> Sigmoid -> HyperConnectionPreMix, the
    pre-mix gate of a hyper-connection block, fused into
    hip.hyper_connection_up_pre_mix. `readers` MatMulNBits of the mixed output
    make it write the quantized activation they read."""
    rng = np.random.default_rng(43)
    n = branches * hidden
    blocks = k // 32
    inits = [
        numpy_helper.from_array(
            rng.integers(0, 256, [n, blocks, 16], dtype=np.uint8), name="up_q4"
        ),
        numpy_helper.from_array(
            rng.uniform(0.005, 0.03, [n, blocks]).astype(np.float16), name="up_s"
        ),
    ]
    nbits = dict(domain="com.microsoft", bits=4, block_size=32, accuracy_level=4)
    nodes = [
        helper.make_node(
            "ScaledSiLU", ["x"], ["act"], domain="com.microsoft", alpha=0.25
        ),
        helper.make_node(
            "MatMulNBits", ["act", "up_q4", "up_s"], ["up"], K=k, N=n, **nbits
        ),
        helper.make_node("Sigmoid", ["up"], ["gate"]),
        helper.make_node(
            "HyperConnectionPreMix",
            ["streams", "gate"],
            ["mixed"],
            domain="com.microsoft",
            num_branches=branches,
            reduction_scale=1.0 / branches,
        ),
    ]
    outs = [_vi("mixed", np.float16, [1, seq, hidden])]
    for i in range(readers):
        inits += [
            numpy_helper.from_array(
                rng.integers(0, 256, [128, hidden // 32, 16], dtype=np.uint8),
                name=f"r{i}_q4",
            ),
            numpy_helper.from_array(
                rng.uniform(-0.02, 0.02, [128, hidden // 32]).astype(np.float16),
                name=f"r{i}_s",
            ),
        ]
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                ["mixed", f"r{i}_q4", f"r{i}_s"],
                [f"r{i}"],
                K=hidden,
                N=128,
                **nbits,
            )
        )
        outs.append(_vi(f"r{i}", np.float16, [1, seq, 128]))
    model = _model(
        nodes,
        [
            _vi("streams", np.float16, [1, seq, n]),
            _vi("x", np.float16, [1, seq, k]),
        ],
        outs,
        initializers=inits,
    )
    return model


@pytest.mark.parametrize(
    "seq, hidden, readers",
    [
        # Decode and verify rows take the fused kernel; 9 and 64 rows run the
        # swish, MatMulNBits and pre-mix kernels it replaces.
        (1, 2048, 0),
        (1, 2048, 2),
        (4, 2048, 0),
        (8, 1024, 2),
        (9, 1024, 0),
        (64, 512, 2),
    ],
)
def test_hyper_connection_up_pre_mix(model_runner, seq, hidden, readers):
    branches, k = 4, 256
    model = _up_pre_mix_model(seq, branches, hidden, k, readers)
    rng = np.random.default_rng(44)
    feeds = [
        rng.uniform(-1, 1, [1, seq, branches * hidden]).astype(np.float16),
        rng.uniform(-6, 6, [1, seq, k]).astype(np.float16),
    ]
    actual, expected = model_runner.run_sample(model, feeds)
    # The reference MatMulNBits at accuracy_level 4 quantizes its activation
    # to int8; the readers inherit that difference.
    compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.9995)
