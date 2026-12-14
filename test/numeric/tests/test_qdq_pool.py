#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""An AveragePool, MaxPool or LpPool between a DequantizeLinear and a
QuantizeLinear.

hip-fusion-transform moves the two into the pool kernel (QdqKernelIo.pdll):
hip.pool then reads and writes the quantized codes, dequantizing the elements
of a window and quantizing its result in registers. The two ends have
different parameters. The windows below reach each pool kernel (the 2x2 and
3x3 small-window kernels, the aligned 2x2 one, the wide-window kernel and the
per-output one).

The outputs are compared with the chain computed in float64, where a code may
differ by one at a rounding boundary of the fp32 kernel, and more loosely with
ORT CPU, which runs an 8-bit average pool in integers. The compiled IR is
checked for the two ops.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(431)
_DUMP_HEADER = "// -----// IR Dump After"
_COMPILED_DUMP = _DUMP_HEADER + " OneShotBufferizePass"
_ONNX_TYPE = {
    np.uint8: TensorProto.UINT8,
    np.int8: TensorProto.INT8,
    np.uint16: TensorProto.UINT16,
    np.int16: TensorProto.INT16,
}
# (input scale, input zero point), (output scale, output zero point). The
# output scale is finer than the input's and not a simple ratio of it, so the
# results spread over the codes, saturate at the ends and avoid ties.
_PARAMS = {
    np.uint8: ((0.02, 128), (0.02 * 0.7310586, 121)),
    np.int8: ((0.05, -7), (0.05 * 0.7310586, 3)),
    np.uint16: ((0.0002, 30000), (0.0002 * 0.7310586, 31000)),
    np.int16: ((0.001, 0), (0.001 * 0.7310586, -900)),
}
_STORAGES = [np.uint8, np.int8, np.uint16, np.int16]
_IDS = ["ui8", "i8", "ui16", "i16"]


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _out_hw(size, kernel, stride, pad):
    return (size + 2 * pad - kernel) // stride + 1


def _model(storage, shape, op, kernel, stride, pad, attrs):
    (s0, z0), (s1, z1) = _PARAMS[storage]
    n, c, h, w = shape
    out_shape = [n, c, _out_hw(h, kernel, stride, pad), _out_hw(w, kernel, stride, pad)]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node(
            op,
            ["f"],
            ["p"],
            kernel_shape=[kernel, kernel],
            strides=[stride, stride],
            pads=[pad] * 4,
            **attrs,
        ),
        helper.make_node("QuantizeLinear", ["p", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], out_shape)],
        initializers=[
            _scalar("s0", s0, np.float32),
            _scalar("z0", z0, storage),
            _scalar("s1", s1, np.float32),
            _scalar("z1", z1, storage),
        ],
        opset=21,
    )


def _codes(storage, shape):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=shape, dtype=np.int64)
    # A plane of one code at each end of the range.
    x[0, 0] = info.min
    x[0, 1] = info.max
    return x.astype(storage)


def _reference(codes, op, kernel, stride, pad, include_pad):
    """Q(pool(DQ(codes))) in float64, floor mode."""
    (s0, z0), (s1, z1) = _PARAMS[codes.dtype.type]
    info = np.iinfo(codes.dtype)
    x = (codes.astype(np.float64) - z0) * np.float64(np.float32(s0))
    n, c, h, w = x.shape
    oh, ow = _out_hw(h, kernel, stride, pad), _out_hw(w, kernel, stride, pad)
    y = np.empty((n, c, oh, ow))
    for i in range(oh):
        for j in range(ow):
            r0, c0 = i * stride - pad, j * stride - pad
            win = x[
                :,
                :,
                max(r0, 0) : min(r0 + kernel, h),
                max(c0, 0) : min(c0 + kernel, w),
            ].reshape(n, c, -1)
            if op == "MaxPool":
                y[:, :, i, j] = win.max(axis=-1)
            elif op == "LpPool":
                y[:, :, i, j] = np.sqrt((win * win).sum(axis=-1))
            else:
                count = kernel * kernel if include_pad else win.shape[-1]
                y[:, :, i, j] = win.sum(axis=-1) / count
    q = np.rint(y / np.float64(np.float32(s1))) + z1
    return np.clip(q, info.min, info.max).astype(codes.dtype)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-pool-") as dump_dir:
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


# (shape, kernel, stride, pad): the pool kernel each takes.
_WINDOWS = [
    pytest.param([2, 6, 17, 20], 3, 2, 1, id="k3s2_padded"),
    pytest.param([2, 6, 17, 20], 3, 1, 0, id="k3s1"),
    pytest.param([2, 6, 17, 20], 2, 1, 0, id="k2s1"),
    pytest.param([1, 8, 32, 64], 2, 2, 0, id="k2s2_aligned"),
    pytest.param([2, 6, 17, 20], 5, 1, 2, id="k5_padded"),
    pytest.param([1, 3, 40, 44], 9, 4, 0, id="k9_wide"),
]


class TestQdqPool:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("include_pad", [0, 1], ids=["valid", "with_pad"])
    @pytest.mark.parametrize("shape,kernel,stride,pad", _WINDOWS)
    def test_average(
        self,
        model_runner,
        monkeypatch,
        storage,
        include_pad,
        shape,
        kernel,
        stride,
        pad,
    ):
        codes = _codes(storage, shape)
        model = _model(
            storage,
            shape,
            "AveragePool",
            kernel,
            stride,
            pad,
            {"count_include_pad": include_pad},
        )
        actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])
        reference = _reference(codes, "AveragePool", kernel, stride, pad, include_pad)
        _assert_fused(actual, expected, reference, ir)

    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("shape,kernel,stride,pad", _WINDOWS)
    def test_max(self, model_runner, monkeypatch, storage, shape, kernel, stride, pad):
        """The two ends differ, so the pair cannot simply be dropped."""
        codes = _codes(storage, shape)
        model = _model(storage, shape, "MaxPool", kernel, stride, pad, {})
        actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])
        reference = _reference(codes, "MaxPool", kernel, stride, pad, 0)
        _assert_fused(actual, expected, reference, ir)

    @pytest.mark.parametrize("storage", [np.uint8, np.int16], ids=["ui8", "i16"])
    def test_lp(self, model_runner, monkeypatch, storage):
        shape, kernel, stride, pad = [2, 6, 17, 20], 3, 2, 0
        codes = _codes(storage, shape)
        model = _model(storage, shape, "LpPool", kernel, stride, pad, {"p": 2})
        actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])
        reference = _reference(codes, "LpPool", kernel, stride, pad, 0)
        _assert_fused(actual, expected, reference, ir)
