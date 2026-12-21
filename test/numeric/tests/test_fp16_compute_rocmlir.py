#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Opt-in fp16 compute (HIPDNN_EP_ROCMLIR_PRECISION=fp16) for fp32 models.

With rocMLIR on, the onnx-fp16-compute pass runs an fp32 graph's Conv, MatMul
and Gemm in f16 behind casts and keeps the activations between them in f16;
Softmax stays f32; graph inputs and outputs stay f32. The reference is the ORT
CPU EP running the same fp32 model, so the tolerance is that of an fp16 network
rather than of an fp32 one. Each case also checks that f16 reached the compiled
IR (the pre-fusion dump) with the option on and did not with it off.

A QDQ model with an fp32 tail (an int8 conv followed by two big fp32 convs) is
converted only in its fp32 part: the int8 conv keeps its integer path and the
tail runs in f16.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes
from framework.rocmlir import rocmlir_path_active


class _RocMlirSession:
    """Runs a model on the EP and the reference, with the IR the rocMLIR fusion
    reads dumped to ``<root>/pre-fusion<n>/``."""

    def __init__(self, model_runner, monkeypatch, root):
        self._runner = model_runner
        self._monkeypatch = monkeypatch
        self._root = root
        self._runs = 0

    def run_sample(self, model, feeds):
        self._runs += 1
        dump = self._root / f"pre-fusion{self._runs}"
        self._monkeypatch.setenv("HIPDNN_EP_ROCMLIR_PRE_FUSION_DUMP", str(dump))
        return self._runner.run_sample(model, feeds)


@pytest.fixture
def rocmlir_session(model_runner, monkeypatch, request, tmp_path):
    """A session with the rocMLIR path on; skipped when the EP cannot run it."""
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    if not rocmlir_path_active(
        request.config.getoption("--ep-dll"), request.config.getoption("--ep-option")
    ):
        pytest.skip("the EP was built without ENABLE_ROCMLIRTRITON or has rocmlir off")
    return _RocMlirSession(model_runner, monkeypatch, tmp_path)


def _conv_net(seed=3):
    """Conv-Relu-Conv-Add-Relu, global average pool, Gemm: all fp32."""
    rng = np.random.default_rng(seed)

    def w(*shape, scale):
        return numpy_helper.from_array(
            rng.uniform(-scale, scale, shape).astype(np.float32),
            f"w{len(shape)}_{shape[0]}_{shape[1]}",
        )

    w1, w2 = w(16, 8, 3, 3, scale=0.2), w(16, 16, 3, 3, scale=0.15)
    wg = w(10, 16, scale=0.3)
    b1 = numpy_helper.from_array(rng.uniform(-0.1, 0.1, 16).astype(np.float32), "b1")
    bg = numpy_helper.from_array(rng.uniform(-0.1, 0.1, 10).astype(np.float32), "bg")
    conv = dict(kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
    nodes = [
        helper.make_node("Conv", ["x", w1.name, "b1"], ["c1"], **conv),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", w2.name], ["c2"], **conv),
        helper.make_node("Add", ["c2", "r1"], ["a"]),
        helper.make_node("Relu", ["a"], ["r2"]),
        helper.make_node("GlobalAveragePool", ["r2"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"]),
        helper.make_node("Gemm", ["f", wg.name, "bg"], ["y"], transB=1),
    ]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 16, 16])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])
    return make_model_from_nodes(
        nodes, [x], [y], initializers=[w1, w2, wg, b1, bg], opset=13
    )


def _attention(seed=5):
    """x @ Wq, x @ Wk, softmax(q @ k^T), @ x: Softmax is an f32 island."""
    rng = np.random.default_rng(seed)
    wq = numpy_helper.from_array(
        rng.uniform(-0.3, 0.3, [32, 32]).astype(np.float32), "wq"
    )
    wk = numpy_helper.from_array(
        rng.uniform(-0.3, 0.3, [32, 32]).astype(np.float32), "wk"
    )
    nodes = [
        helper.make_node("MatMul", ["x", "wq"], ["q"]),
        helper.make_node("MatMul", ["x", "wk"], ["k"]),
        helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["q", "kt"], ["s"]),
        helper.make_node("Softmax", ["s"], ["p"], axis=-1),
        helper.make_node("MatMul", ["p", "x"], ["y"]),
    ]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 24, 32])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 24, 32])
    return make_model_from_nodes(nodes, [x], [y], initializers=[wq, wk], opset=13)


def _pre_fusion_ir(tmp_path):
    dumps = sorted(tmp_path.glob("pre-fusion*/*.mlir"))
    assert dumps, "the rocMLIR fusion wrote no pre-fusion dump"
    return dumps[-1].read_text(encoding="utf-8", errors="replace")


@pytest.mark.parametrize(
    "make_model,x_shape",
    [(_conv_net, [1, 8, 16, 16]), (_attention, [1, 24, 32])],
    ids=["conv_net", "attention_softmax_island"],
)
class TestFp16Compute:
    def test_on(self, rocmlir_session, monkeypatch, tmp_path, make_model, x_shape):
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_PRECISION", "fp16")
        x = np.random.default_rng(1).uniform(-1.0, 1.0, x_shape).astype(np.float32)
        actual, expected = rocmlir_session.run_sample(make_model(), [x])
        assert all(a.dtype == np.float32 for a in actual), "graph outputs stay f32"
        assert "xf16" in _pre_fusion_ir(tmp_path), "fp16 compute did not run"
        compare_outputs(actual, expected, atol=5e-2, rtol=5e-2, cos_threshold=0.999)

    def test_off_is_fp32(
        self, rocmlir_session, monkeypatch, tmp_path, make_model, x_shape
    ):
        monkeypatch.delenv("HIPDNN_EP_ROCMLIR_PRECISION", raising=False)
        x = np.random.default_rng(1).uniform(-1.0, 1.0, x_shape).astype(np.float32)
        actual, expected = rocmlir_session.run_sample(make_model(), [x])
        assert "xf16" not in _pre_fusion_ir(tmp_path), (
            "f16 appeared with the option off"
        )
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4, cos_threshold=0.99999)


def _qdq_with_fp32_tail(seed=7):
    """x -> Q -> DQ -> Conv(DQ(int8 w)) -> Q -> DQ -> Relu -> Conv -> Relu -> Conv (fp32)."""
    rng = np.random.default_rng(seed)
    c = 128
    w8 = numpy_helper.from_array(
        rng.integers(-20, 20, (c, c, 1, 1)).astype(np.int8), "w8"
    )
    wf1 = numpy_helper.from_array(
        rng.uniform(-0.03, 0.03, (c, c, 3, 3)).astype(np.float32), "wf1"
    )
    wf2 = numpy_helper.from_array(
        rng.uniform(-0.03, 0.03, (c, c, 3, 3)).astype(np.float32), "wf2"
    )
    consts = [
        numpy_helper.from_array(np.float32(0.05), "sx"),
        numpy_helper.from_array(np.int8(0), "zx"),
        numpy_helper.from_array(np.float32(0.01), "sw"),
        numpy_helper.from_array(np.int8(0), "zw"),
    ]
    conv3 = dict(kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "sx", "zx"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "sx", "zx"], ["xdq"]),
        helper.make_node("DequantizeLinear", ["w8", "sw", "zw"], ["wdq"]),
        helper.make_node("Conv", ["xdq", "wdq"], ["c0"], kernel_shape=[1, 1]),
        helper.make_node("QuantizeLinear", ["c0", "sx", "zx"], ["c0q"]),
        helper.make_node("DequantizeLinear", ["c0q", "sx", "zx"], ["c0dq"]),
        helper.make_node("Relu", ["c0dq"], ["r0"]),
        helper.make_node("Conv", ["r0", "wf1"], ["c1"], **conv3),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "wf2"], ["y"], **conv3),
    ]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c, 64, 64])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, c, 64, 64])
    return make_model_from_nodes(
        nodes, [x], [y], initializers=[w8, wf1, wf2, *consts], opset=13
    )


class TestFp16ComputeQdq:
    def test_on_converts_only_the_fp32_tail(
        self, rocmlir_session, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_PRECISION", "fp16")
        x = np.random.default_rng(1).uniform(-2.0, 2.0, [1, 128, 64, 64])
        x = x.astype(np.float32)
        actual, expected = rocmlir_session.run_sample(_qdq_with_fp32_tail(), [x])
        assert all(a.dtype == np.float32 for a in actual), "graph outputs stay f32"
        ir = _pre_fusion_ir(tmp_path)
        assert "xf16" in ir, "the fp32 tail did not run in f16"
        assert "xi8" in ir, "the int8 path is gone"
        compare_outputs(actual, expected, atol=1e-1, rtol=5e-2, cos_threshold=0.999)

    def test_off_is_fp32(self, rocmlir_session, monkeypatch, tmp_path):
        monkeypatch.delenv("HIPDNN_EP_ROCMLIR_PRECISION", raising=False)
        x = np.random.default_rng(1).uniform(-2.0, 2.0, [1, 128, 64, 64])
        x = x.astype(np.float32)
        actual, expected = rocmlir_session.run_sample(_qdq_with_fp32_tail(), [x])
        assert "xf16" not in _pre_fusion_ir(tmp_path), (
            "f16 appeared with the option off"
        )
        compare_outputs(actual, expected, atol=1e-1, rtol=5e-2, cos_threshold=0.999)
