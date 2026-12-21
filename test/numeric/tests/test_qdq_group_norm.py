#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A GroupNormalization, InstanceNormalization or BatchNormalization between a
DequantizeLinear and a QuantizeLinear.

hip-fusion-transform moves the two into the norm kernels (QdqKernelIo.pdll):
hip.group_norm and hip.instance_norm then read and write the quantized codes,
while scale and bias stay fp32. The shapes below reach the fused kernel (one
block per group), the split reduction that large groups take, and for an
instance norm both its own kernel and the group norm kernels it uses for
large planes.

A batch norm is an affine map per channel with its mean and variance given;
its four per-channel vectors stay fp32 as well.

The outputs are compared with the chain computed in float64, where a code may
differ by one at a rounding boundary of the fp32 kernels, and more loosely
with ORT CPU: its fp32 InstanceNormalization is itself up to a few dozen
16-bit codes (about 1e-3 of the range) away from the float64 result on large
planes, so that check allows a thousandth of the code range. The compiled IR
is checked for the two ops.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(271)
_DUMP_HEADER = "// -----// IR Dump After"
_COMPILED_DUMP = _DUMP_HEADER + " OneShotBufferizePass"
_ONNX_TYPE = {
    np.uint8: TensorProto.UINT8,
    np.int8: TensorProto.INT8,
    np.uint16: TensorProto.UINT16,
    np.int16: TensorProto.INT16,
}
# (input scale, input zero point), (output scale, output zero point). A
# normalized group has unit variance before scale and bias, so the output
# scale spreads about +-4 over the codes and the tails saturate.
_PARAMS = {
    np.uint8: ((0.02, 128), (8.0 / 255 * 0.9173, 121)),
    np.int8: ((0.05, -7), (8.0 / 255 * 0.9173, 3)),
    np.uint16: ((0.0002, 30000), (8.0 / 65535 * 0.9173, 31000)),
    np.int16: ((0.001, 0), (8.0 / 65535 * 0.9173, -900)),
}
_STORAGES = [np.uint8, np.int8, np.uint16, np.int16]
_IDS = ["ui8", "i8", "ui16", "i16"]
_EPSILON = 1e-5


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _model(storage, shape, groups, gamma, beta):
    """`groups` None builds an InstanceNormalization."""
    (s0, z0), (s1, z1) = _PARAMS[storage]
    if groups is None:
        norm = helper.make_node(
            "InstanceNormalization", ["f", "gamma", "beta"], ["n"], epsilon=_EPSILON
        )
    else:
        norm = helper.make_node(
            "GroupNormalization",
            ["f", "gamma", "beta"],
            ["n"],
            num_groups=groups,
            epsilon=_EPSILON,
        )
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        norm,
        helper.make_node("QuantizeLinear", ["n", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], shape)],
        initializers=[
            _scalar("s0", s0, np.float32),
            _scalar("z0", z0, storage),
            _scalar("s1", s1, np.float32),
            _scalar("z1", z1, storage),
            numpy_helper.from_array(gamma, "gamma"),
            numpy_helper.from_array(beta, "beta"),
        ],
        opset=21,
    )


def _codes(storage, shape):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=shape, dtype=np.int64)
    # A plane of one code: a group or an instance whose variance is small or
    # zero.
    x[0, 0] = (info.min + info.max) // 2
    return x.astype(storage)


def _reference(codes, groups, gamma, beta):
    """Q(norm(DQ(codes))) in float64; `groups` None is one group per
    channel."""
    (s0, z0), (s1, z1) = _PARAMS[codes.dtype.type]
    info = np.iinfo(codes.dtype)
    x = (codes.astype(np.float64) - z0) * np.float64(np.float32(s0))
    n, c = x.shape[:2]
    g = c if groups is None else groups
    grouped = x.reshape(n, g, -1)
    d = grouped - grouped.mean(axis=-1, keepdims=True)
    y = d / np.sqrt(
        (d * d).mean(axis=-1, keepdims=True) + np.float64(np.float32(_EPSILON))
    )
    y = y.reshape(x.shape)
    bshape = [1, c] + [1] * (x.ndim - 2)
    y = y * gamma.astype(np.float64).reshape(bshape) + beta.astype(np.float64).reshape(
        bshape
    )
    q = np.rint(y / np.float64(np.float32(s1))) + z1
    return np.clip(q, info.min, info.max).astype(codes.dtype)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-group-norm-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(model, inputs)
        dumps = sorted(Path(dump_dir).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    start = ir.find(_COMPILED_DUMP)
    if start < 0:
        pytest.fail("no IR dump after bufferization")
    end = ir.find(_DUMP_HEADER, start + len(_COMPILED_DUMP))
    return actual, expected, ir[start : end if end >= 0 else len(ir)]


def _assert_fused(actual, expected, reference, ir):
    diff = np.abs(actual[0].astype(np.int64) - reference.astype(np.int64))
    assert diff.max() <= 1, f"codes differ from the float result by {diff.max()}"
    assert (diff != 0).mean() <= 0.005, (
        f"{(diff != 0).mean():.4f} of the codes differ from the float result"
    )
    ort = np.abs(actual[0].astype(np.int64) - expected[0].astype(np.int64))
    info = np.iinfo(reference.dtype)
    ort_tolerance = max(1, (int(info.max) - int(info.min)) // 1000)
    assert ort.max() <= ort_tolerance, f"codes differ from ORT by {ort.max()}"
    assert "qdq_input_scale" in ir, "not fused"
    assert "hip.dequantize_linear" not in ir, "the dequantize is still there"
    assert "hip.quantize_linear" not in ir, "the quantize is still there"


def _check(model_runner, monkeypatch, storage, shape, groups):
    channels = shape[1]
    gamma = _RNG.uniform(0.5, 1.5, channels).astype(np.float32)
    beta = _RNG.uniform(-0.5, 0.5, channels).astype(np.float32)
    codes = _codes(storage, shape)
    model = _model(storage, shape, groups, gamma, beta)
    actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])
    _assert_fused(actual, expected, _reference(codes, groups, gamma, beta), ir)


# (shape, groups): a group of 64 * 64 * 4 = 16384 elements takes the split
# reduction, the smaller ones one block per group.
_GROUP_SHAPES = [
    pytest.param([2, 8, 5, 7], 4, id="fused_small"),
    pytest.param([1, 32, 16, 16], 8, id="fused_1024"),
    pytest.param([1, 32, 64, 64], 8, id="split_16384"),
    pytest.param([2, 16, 96, 96], 2, id="split_73728"),
    pytest.param([1, 12, 50, 9], 3, id="odd_plane"),
]
# An instance norm of large planes runs on the group norm kernels with one
# channel per group.
_INSTANCE_SHAPES = [
    pytest.param([2, 6, 9, 11], id="small"),
    pytest.param([1, 16, 40, 40], id="plane_1600"),
    pytest.param([1, 8, 160, 160], id="plane_25600"),
]


class TestQdqGroupNorm:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("shape,groups", _GROUP_SHAPES)
    def test_group_norm(self, model_runner, monkeypatch, storage, shape, groups):
        _check(model_runner, monkeypatch, storage, shape, groups)

    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("shape", _INSTANCE_SHAPES)
    def test_instance_norm(self, model_runner, monkeypatch, storage, shape):
        _check(model_runner, monkeypatch, storage, shape, None)


def _batch_norm_model(storage, shape, gamma, beta, mean, var):
    (s0, z0), (s1, z1) = _PARAMS[storage]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node(
            "BatchNormalization",
            ["f", "gamma", "beta", "mean", "var"],
            ["n"],
            epsilon=_EPSILON,
        ),
        helper.make_node("QuantizeLinear", ["n", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], shape)],
        initializers=[
            _scalar("s0", s0, np.float32),
            _scalar("z0", z0, storage),
            _scalar("s1", s1, np.float32),
            _scalar("z1", z1, storage),
            numpy_helper.from_array(gamma, "gamma"),
            numpy_helper.from_array(beta, "beta"),
            numpy_helper.from_array(mean, "mean"),
            numpy_helper.from_array(var, "var"),
        ],
        opset=21,
    )


class TestQdqBatchNorm:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize(
        "shape",
        [[2, 6, 9, 11], [1, 64, 40, 40], [4, 16, 300]],
        ids=["small", "plane_1600", "rank3"],
    )
    def test_batch_norm(self, model_runner, monkeypatch, storage, shape):
        (s0, z0), (s1, z1) = _PARAMS[storage]
        info = np.iinfo(storage)
        channels = shape[1]
        # The dequantized input spans about half_range around its centre; the
        # running statistics bring a channel to roughly unit variance.
        half_range = (float(info.max) - float(info.min)) / 2 * s0
        centre = ((info.max + info.min) / 2 - z0) * s0
        gamma = _RNG.uniform(0.5, 1.5, channels).astype(np.float32)
        beta = _RNG.uniform(-0.5, 0.5, channels).astype(np.float32)
        mean = (centre + _RNG.uniform(-0.2, 0.2, channels) * half_range).astype(
            np.float32
        )
        var = (_RNG.uniform(0.2, 0.5, channels) * half_range**2).astype(np.float32)
        codes = _codes(storage, shape)
        model = _batch_norm_model(storage, shape, gamma, beta, mean, var)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])

        x = (codes.astype(np.float64) - z0) * np.float64(np.float32(s0))
        bshape = [1, channels] + [1] * (x.ndim - 2)

        def f64(v):
            return v.astype(np.float64).reshape(bshape)

        y = (x - f64(mean)) / np.sqrt(f64(var) + np.float64(np.float32(_EPSILON)))
        y = y * f64(gamma) + f64(beta)
        q = np.rint(y / np.float64(np.float32(s1))) + z1
        reference = np.clip(q, info.min, info.max).astype(storage)
        _assert_fused(actual, expected, reference, ir)
