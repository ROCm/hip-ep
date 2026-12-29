#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A LayerNormalization between a DequantizeLinear and a QuantizeLinear.

hip-fusion-transform moves the two into the layer norm kernel
(QdqKernelIo.pdll): hip.layer_norm then reads and writes the quantized codes,
while scale and bias stay fp32. The hidden sizes below reach the row kernel
(the row in registers, at one and at several wavefronts per row) and the
block kernel (a hidden size that is not a whole number of 16-byte chunks).

The residual form, Add of two dequantized tensors then LayerNormalization,
becomes hip.skip_layer_norm with both addends as codes, each dequantized with
its own parameters.

The outputs are compared with the chain computed in float64, where a code may
differ by one at a rounding boundary of the fp32 kernel, and more loosely with
ORT CPU. The compiled IR is checked for the two ops.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(613)
_DUMP_HEADER = "// -----// IR Dump After"
_COMPILED_DUMP = _DUMP_HEADER + " OneShotBufferizePass"
_ONNX_TYPE = {
    np.uint8: TensorProto.UINT8,
    np.int8: TensorProto.INT8,
    np.uint16: TensorProto.UINT16,
    np.int16: TensorProto.INT16,
}
# (input scale, input zero point), (output scale, output zero point). A
# normalized row has unit variance before scale and bias, so the output scale
# spreads about +-4 over the codes and the tails saturate.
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


def _model(storage, shape, gamma, beta):
    (s0, z0), (s1, z1) = _PARAMS[storage]
    inits = [
        _scalar("s0", s0, np.float32),
        _scalar("z0", z0, storage),
        _scalar("s1", s1, np.float32),
        _scalar("z1", z1, storage),
        numpy_helper.from_array(gamma, "gamma"),
    ]
    norm_inputs = ["f", "gamma"]
    if beta is not None:
        inits.append(numpy_helper.from_array(beta, "beta"))
        norm_inputs.append("beta")
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node(
            "LayerNormalization", norm_inputs, ["n"], axis=-1, epsilon=_EPSILON
        ),
        helper.make_node("QuantizeLinear", ["n", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], shape)],
        initializers=inits,
        opset=21,
    )


def _codes(storage, shape):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=shape, dtype=np.int64)
    # A row of one code, whose variance is zero.
    x.reshape(-1, shape[-1])[0] = (info.min + info.max) // 2
    return x.astype(storage)


def _reference(codes, gamma, beta):
    """Q(LayerNorm(DQ(codes))) over the last axis, in float64."""
    (s0, z0), (s1, z1) = _PARAMS[codes.dtype.type]
    info = np.iinfo(codes.dtype)
    x = (codes.astype(np.float64) - z0) * np.float64(np.float32(s0))
    d = x - x.mean(axis=-1, keepdims=True)
    y = d / np.sqrt(
        (d * d).mean(axis=-1, keepdims=True) + np.float64(np.float32(_EPSILON))
    )
    y = y * gamma.astype(np.float64)
    if beta is not None:
        y = y + beta.astype(np.float64)
    q = np.rint(y / np.float64(np.float32(s1))) + z1
    return np.clip(q, info.min, info.max).astype(codes.dtype)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-layer-norm-") as dump_dir:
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
    assert ort.max() <= 1, f"codes differ from ORT by {ort.max()}"
    assert "qdq_input_scale" in ir, "not fused"
    assert "hip.dequantize_linear" not in ir, "the dequantize is still there"
    assert "hip.quantize_linear" not in ir, "the quantize is still there"


_SHAPES = [
    pytest.param([2, 197, 768], id="row_768"),
    pytest.param([3, 5, 64], id="row_64"),
    pytest.param([1, 8, 4096], id="row_4096"),
    pytest.param([4, 1000], id="hidden_1000"),
    pytest.param([3, 5, 77], id="block_77"),
]


class TestQdqLayerNorm:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("with_bias", [True, False], ids=["bias", "no_bias"])
    @pytest.mark.parametrize("shape", _SHAPES)
    def test_layer_norm(self, model_runner, monkeypatch, storage, with_bias, shape):
        hidden = shape[-1]
        gamma = _RNG.uniform(0.5, 1.5, hidden).astype(np.float32)
        beta = _RNG.uniform(-0.5, 0.5, hidden).astype(np.float32) if with_bias else None
        codes = _codes(storage, shape)
        model = _model(storage, shape, gamma, beta)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])
        _assert_fused(actual, expected, _reference(codes, gamma, beta), ir)


# The skip's input parameters, different from the input's.
_SKIP = {
    np.uint8: (0.03, 120),
    np.int8: (0.04, 5),
    np.uint16: (0.0003, 29000),
    np.int16: (0.0015, 300),
}


def _residual_model(storage, shape, gamma, beta):
    (s0, z0), (s1, z1) = _PARAMS[storage]
    s2, z2 = _SKIP[storage]
    inits = [
        _scalar("s0", s0, np.float32),
        _scalar("z0", z0, storage),
        _scalar("s2", s2, np.float32),
        _scalar("z2", z2, storage),
        _scalar("s1", s1, np.float32),
        _scalar("z1", z1, storage),
        numpy_helper.from_array(gamma, "gamma"),
        numpy_helper.from_array(beta, "beta"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["fx"]),
        helper.make_node("DequantizeLinear", ["k", "s2", "z2"], ["fk"]),
        helper.make_node("Add", ["fx", "fk"], ["t"]),
        helper.make_node(
            "LayerNormalization",
            ["t", "gamma", "beta"],
            ["n"],
            axis=-1,
            epsilon=_EPSILON,
        ),
        helper.make_node("QuantizeLinear", ["n", "s1", "z1"], ["y"]),
    ]
    tp = _ONNX_TYPE[storage]
    return make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info("x", tp, shape),
            helper.make_tensor_value_info("k", tp, shape),
        ],
        [helper.make_tensor_value_info("y", tp, shape)],
        initializers=inits,
        opset=21,
    )


def _residual_reference(x_codes, k_codes, gamma, beta):
    (s0, z0), (s1, z1) = _PARAMS[x_codes.dtype.type]
    s2, z2 = _SKIP[x_codes.dtype.type]
    info = np.iinfo(x_codes.dtype)
    t = (x_codes.astype(np.float64) - z0) * np.float64(np.float32(s0)) + (
        k_codes.astype(np.float64) - z2
    ) * np.float64(np.float32(s2))
    d = t - t.mean(axis=-1, keepdims=True)
    y = d / np.sqrt(
        (d * d).mean(axis=-1, keepdims=True) + np.float64(np.float32(_EPSILON))
    )
    y = y * gamma.astype(np.float64) + beta.astype(np.float64)
    q = np.rint(y / np.float64(np.float32(s1))) + z1
    return np.clip(q, info.min, info.max).astype(x_codes.dtype)


class TestQdqResidualLayerNorm:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("shape", _SHAPES)
    def test_residual(self, model_runner, monkeypatch, storage, shape):
        hidden = shape[-1]
        gamma = _RNG.uniform(0.5, 1.5, hidden).astype(np.float32)
        beta = _RNG.uniform(-0.5, 0.5, hidden).astype(np.float32)
        x = _codes(storage, shape)
        k = _codes(storage, shape)
        model = _residual_model(storage, shape, gamma, beta)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x, k])
        _assert_fused(actual, expected, _residual_reference(x, k, gamma, beta), ir)
        assert "hip.skip_layer_norm" in ir, "not the residual form"
