#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""DequantizeLinear -> Softmax -> QuantizeLinear,
DequantizeLinear(skip) -> Add -> LayerNormalization -> [QuantizeLinear] and
DequantizeLinear -> LayerNormalization -> [QuantizeLinear].

hip-fusion-transform folds the Q/DQ pair into hip.qsoftmax, the Q/DQ around a
skip layer norm into hip.qskip_layer_norm and those around a layer norm into
hip.qlayer_norm, so the 8-bit tensors are read and written once. The kernels compute exactly what the separate kernels do; against
ORT CPU the codes can still differ by one, because CPU computes the softmax
with expf and the layer norm with a different summation order, which moves a
value across a rounding boundary of the quantize.

The softmax widths sit on each side of the runtime's launch shapes (a wave per
row for exact vector widths and for up to three values per lane, a block per
row up to 8192 and 32768, and widths that are not a multiple of 4). The layer
norm hidden sizes cover one wave per row up to the widest group.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(31)
# With HIPDNN_EP_ROCMLIR the chain is outlined differently (a small model's whole
# chain can become one rocMLIR kernel), so the fusion is checked only without it.
_ROCMLIR = os.environ.get("HIPDNN_EP_ROCMLIR", "0") not in ("", "0")
_DUMP_HEADER = "// -----// IR Dump After"
# Bufferization runs after hip-fusion-transform and always changes the module.
_COMPILED_DUMP = _DUMP_HEADER + " OneShotBufferizePass"
_ONNX_TYPE = {np.int8: TensorProto.INT8, np.uint8: TensorProto.UINT8}


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _codes(shape, dtype):
    info = np.iinfo(dtype)
    x = _RNG.integers(info.min, info.max + 1, size=shape).astype(dtype)
    x.reshape(-1)[:2] = [info.min, info.max]
    return x


def _compiled_ir(model_runner, monkeypatch, model, inputs):
    with tempfile.TemporaryDirectory(prefix="qdq-softmax-norm-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(model, inputs)
        if _ROCMLIR:
            return actual, expected, None
        dumps = sorted(Path(dump_dir).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    start = ir.find(_COMPILED_DUMP)
    if start < 0:
        pytest.fail("no IR dump after bufferization")
    end = ir.find(_DUMP_HEADER, start + len(_COMPILED_DUMP))
    return actual, expected, ir[start : end if end >= 0 else len(ir)]


def _assert_sum(actual, expected):
    """The fp32 residual sum: exact, except that a rocMLIR kernel may fuse the
    dequantize into the add."""
    if _ROCMLIR:
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-6)
    else:
        np.testing.assert_array_equal(actual, expected)


def _assert_codes(actual, expected, tolerance=1):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    diff = np.abs(actual.astype(np.int64) - expected.astype(np.int64))
    assert diff.max() <= tolerance, f"codes differ by {diff.max()}"
    # A systematic error would move many codes, rounding noise a handful.
    assert (diff != 0).mean() < 0.01, f"{(diff != 0).mean():.2%} of the codes differ"


def _softmax_model(shape, in_type, out_type, in_params, out_params):
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "si", "zi"], ["f"]),
        helper.make_node("Softmax", ["f"], ["p"], axis=-1),
        helper.make_node("QuantizeLinear", ["p", "so", "zo"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[in_type], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[out_type], shape)],
        initializers=[
            _scalar("si", in_params[0], np.float32),
            _scalar("zi", in_params[1], in_type),
            _scalar("so", out_params[0], np.float32),
            _scalar("zo", out_params[1], out_type),
        ],
        opset=21,
    )


class TestQSoftmax:
    @pytest.mark.parametrize(
        "cols",
        [16, 64, 96, 100, 128, 256, 512, 1000, 1024, 4096, 8192, 12000, 20000],
    )
    def test_widths(self, model_runner, monkeypatch, cols):
        model = _softmax_model(
            [3, 17, cols], np.int8, np.int8, (0.21, -3), (1 / 256, -128)
        )
        x = _codes([3, 17, cols], np.int8)
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.qsoftmax" in ir, "the softmax was not fused"
            assert "hip.dequantize_linear" not in ir and "hip.quantize_linear" not in ir
        _assert_codes(actual[0], expected[0])

    @pytest.mark.parametrize(
        "in_type,out_type,in_params,out_params",
        [
            (np.uint8, np.uint8, (0.1, 120), (1 / 255, 0)),
            (np.uint8, np.int8, (0.08, 100), (0.0123, -100)),
            (np.int8, np.uint8, (0.33, 5), (1 / 200, 7)),
        ],
        ids=["u8_u8", "u8_i8", "i8_u8"],
    )
    def test_signedness(
        self, model_runner, monkeypatch, in_type, out_type, in_params, out_params
    ):
        shape = [2, 9, 512]
        model = _softmax_model(shape, in_type, out_type, in_params, out_params)
        x = _codes(shape, in_type)
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.qsoftmax" in ir
        _assert_codes(actual[0], expected[0])

    def test_wider_than_the_kernel_is_not_fused(self, model_runner, monkeypatch):
        shape = [2, 40000]
        model = _softmax_model(shape, np.int8, np.int8, (0.2, 0), (1 / 256, -128))
        x = _codes(shape, np.int8)
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.qsoftmax" not in ir
        _assert_codes(actual[0], expected[0])


def _skip_norm_model(hidden, with_quantize, dtype, zps):
    rows = 53
    shape = [1, rows, hidden]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "si", "zi"], ["d"]),
        helper.make_node("Add", ["r", "d"], ["s"]),
        helper.make_node(
            "LayerNormalization", ["s", "g", "b"], ["n"], axis=-1, epsilon=1e-6
        ),
    ]
    outputs = [helper.make_tensor_value_info("s", TensorProto.FLOAT, shape)]
    inits = [
        _scalar("si", 0.043, np.float32),
        _scalar("zi", zps[0], dtype),
        numpy_helper.from_array(_RNG.normal(1, 0.2, hidden).astype(np.float32), "g"),
        numpy_helper.from_array(_RNG.normal(0, 0.1, hidden).astype(np.float32), "b"),
    ]
    if with_quantize:
        nodes.append(helper.make_node("QuantizeLinear", ["n", "so", "zo"], ["y"]))
        outputs.append(helper.make_tensor_value_info("y", _ONNX_TYPE[dtype], shape))
        inits += [_scalar("so", 0.061, np.float32), _scalar("zo", zps[1], dtype)]
    else:
        outputs.append(helper.make_tensor_value_info("n", TensorProto.FLOAT, shape))
    model = make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info("r", TensorProto.FLOAT, shape),
            helper.make_tensor_value_info("x", _ONNX_TYPE[dtype], shape),
        ],
        outputs,
        initializers=inits,
        opset=21,
    )
    feeds = [_RNG.normal(0, 3, shape).astype(np.float32), _codes(shape, dtype)]
    return model, feeds


class TestQSkipLayerNorm:
    @pytest.mark.parametrize("hidden", [128, 144, 288, 576, 1152, 4096, 8192, 16384])
    def test_quantized_output(self, model_runner, monkeypatch, hidden):
        model, feeds = _skip_norm_model(hidden, True, np.int8, (3, -5))
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, feeds)
        if ir is not None:
            assert "hip.qskip_layer_norm" in ir, "the layer norm was not fused"
            assert "hip.dequantize_linear" not in ir and "hip.quantize_linear" not in ir
        _assert_sum(actual[0], expected[0])
        _assert_codes(actual[1], expected[1])

    def test_unsigned(self, model_runner, monkeypatch):
        model, feeds = _skip_norm_model(576, True, np.uint8, (100, 128))
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, feeds)
        if ir is not None:
            assert "hip.qskip_layer_norm" in ir
        _assert_sum(actual[0], expected[0])
        _assert_codes(actual[1], expected[1])

    @pytest.mark.parametrize("hidden", [128, 1152])
    def test_float_output(self, model_runner, monkeypatch, hidden):
        """No quantize behind the norm: only the dequantize is folded."""
        model, feeds = _skip_norm_model(hidden, False, np.int8, (-4, 0))
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, feeds)
        if ir is not None:
            assert "hip.qskip_layer_norm" in ir
            assert "hip.dequantize_linear" not in ir
        _assert_sum(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], atol=2e-5, rtol=1e-4)

    def test_odd_hidden_is_not_fused(self, model_runner, monkeypatch):
        model, feeds = _skip_norm_model(130, True, np.int8, (3, -5))
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, feeds)
        if ir is not None:
            assert "hip.qskip_layer_norm" not in ir
        _assert_codes(actual[1], expected[1])


def _layer_norm_model(hidden, with_quantize, dtype, zps):
    shape = [1, 53, hidden]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "si", "zi"], ["d"]),
        helper.make_node(
            "LayerNormalization", ["d", "g", "b"], ["n"], axis=-1, epsilon=1e-6
        ),
    ]
    inits = [
        _scalar("si", 0.043, np.float32),
        _scalar("zi", zps[0], dtype),
        numpy_helper.from_array(_RNG.normal(1, 0.2, hidden).astype(np.float32), "g"),
        numpy_helper.from_array(_RNG.normal(0, 0.1, hidden).astype(np.float32), "b"),
    ]
    if with_quantize:
        nodes.append(helper.make_node("QuantizeLinear", ["n", "so", "zo"], ["y"]))
        out = helper.make_tensor_value_info("y", _ONNX_TYPE[dtype], shape)
        inits += [_scalar("so", 0.061, np.float32), _scalar("zo", zps[1], dtype)]
    else:
        out = helper.make_tensor_value_info("n", TensorProto.FLOAT, shape)
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[dtype], shape)],
        [out],
        initializers=inits,
        opset=21,
    )
    return model, [_codes(shape, dtype)]


class TestQLayerNorm:
    @pytest.mark.parametrize("hidden", [128, 576, 1536, 4096, 16384])
    def test_quantized_output(self, model_runner, monkeypatch, hidden):
        model, feeds = _layer_norm_model(hidden, True, np.int8, (3, -5))
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, feeds)
        if ir is not None:
            assert "hip.qlayer_norm" in ir, "the layer norm was not fused"
            assert "hip.dequantize_linear" not in ir and "hip.quantize_linear" not in ir
        _assert_codes(actual[0], expected[0])

    def test_unsigned(self, model_runner, monkeypatch):
        model, feeds = _layer_norm_model(576, True, np.uint8, (100, 128))
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, feeds)
        if ir is not None:
            assert "hip.qlayer_norm" in ir
        _assert_codes(actual[0], expected[0])

    def test_float_output(self, model_runner, monkeypatch):
        model, feeds = _layer_norm_model(1152, False, np.int8, (-4, 0))
        actual, expected, ir = _compiled_ir(model_runner, monkeypatch, model, feeds)
        if ir is not None:
            assert "hip.qlayer_norm" in ir
            assert "hip.dequantize_linear" not in ir
        np.testing.assert_allclose(actual[0], expected[0], atol=2e-5, rtol=1e-4)
