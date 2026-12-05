#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric verification for the ONNX Gemm op with a broadcast C.

Y = alpha * A' * B' + beta * C, where C is unidirectionally broadcast to
[M, N]. A C that is not [M, N] is first copied into the output on the device,
and hipBLASLt then applies beta to it in place. A, B and C are runtime inputs
so nothing constant-folds.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

M, K, N = 6, 32, 10


def _gemm_node(inputs, output, alpha, beta, trans_b):
    return helper.make_node(
        "Gemm", inputs, [output], alpha=alpha, beta=beta, transB=trans_b
    )


def _gemm_io(c_shape: list[int], trans_b: int, tp: int):
    b_shape = [N, K] if trans_b else [K, N]
    inputs = [
        helper.make_tensor_value_info(name, tp, shape)
        for name, shape in (("A", [M, K]), ("B", b_shape), ("C", c_shape))
    ]
    return inputs, [helper.make_tensor_value_info("Y", tp, [M, N])]


def _make_gemm_model(
    c_shape: list[int], alpha: float, beta: float, trans_b: int, dtype=np.float32
):
    inputs, outputs = _gemm_io(c_shape, trans_b, np_to_onnx_type(dtype))
    node = _gemm_node(["A", "B", "C"], "Y", alpha, beta, trans_b)
    return make_model_from_nodes([node], inputs, outputs)


def _make_cast_reference_model(
    c_shape: list[int], alpha: float, beta: float, trans_b: int, dtype
):
    """Gemm in f32 behind Casts: the exact result, narrowed to dtype once."""
    tp = np_to_onnx_type(dtype)
    inputs, outputs = _gemm_io(c_shape, trans_b, tp)
    nodes = [
        helper.make_node("Cast", [x], [f"{x}32"], to=TensorProto.FLOAT)
        for x in ("A", "B", "C")
    ]
    nodes.append(_gemm_node(["A32", "B32", "C32"], "Y32", alpha, beta, trans_b))
    nodes.append(helper.make_node("Cast", ["Y32"], ["Y"], to=tp))
    return make_model_from_nodes(nodes, inputs, outputs)


def _ulp(x: np.ndarray, dtype) -> np.ndarray:
    info = np.finfo(dtype)
    exponent = np.floor(np.log2(np.maximum(np.abs(x), float(info.tiny))))
    return np.exp2(exponent - info.nmant)


class TestGemm:
    @pytest.mark.parametrize(
        "c_shape",
        [[N], [1, N], [M, 1], [1, 1], [M, N]],
        ids=["row", "row2d", "col", "scalar", "full"],
    )
    @pytest.mark.parametrize("beta", [1.0, 0.5, -2.0, 0.0])
    def test_gemm_broadcast_c(self, model_runner, c_shape, beta):
        model = _make_gemm_model(c_shape, alpha=0.75, beta=beta, trans_b=1)
        rng = np.random.default_rng(901)
        a = rng.uniform(-1, 1, [M, K]).astype(np.float32)
        b = rng.uniform(-1, 1, [N, K]).astype(np.float32)
        c = rng.uniform(-4, 4, c_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [a, b, c], reference="cpu")
        compare_outputs(actual, expected, atol=1e-3)

    # f16 only: the importer reads ONNX bf16 tensors as f32, so a model cannot
    # reach the bf16 Gemm path.
    @pytest.mark.parametrize(
        "c_shape",
        [[N], [M, 1], [1, 1], [M, N]],
        ids=["row", "col", "scalar", "full"],
    )
    def test_gemm_broadcast_c_f16(self, model_runner, c_shape):
        dtype = np.float16
        alpha, beta = 0.75, 0.3
        model = _make_gemm_model(c_shape, alpha, beta, trans_b=1, dtype=dtype)
        reference = _make_cast_reference_model(c_shape, alpha, beta, 1, dtype)
        rng = np.random.default_rng(902)
        # Multiples of 1/8 keep alpha * A * B exact in f32, so the only
        # rounding before the final narrowing is in applying beta to C. A
        # dominant C term keeps the result sensitive to that rounding.
        a = (rng.integers(-4, 5, [M, K]) / 8).astype(dtype)
        b = (rng.integers(-4, 5, [N, K]) / 8).astype(dtype)
        c = (rng.uniform(2, 4, c_shape) * rng.choice([-1, 1], c_shape)).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [a, b, c], reference="cpu", reference_model=reference
        )
        act = actual[0].astype(np.float64)
        exp = expected[0].astype(np.float64)
        assert np.all(np.abs(act - exp) <= _ulp(exp, dtype))
        # Narrowing beta * C to dtype before the matmul rounds twice and
        # moves a large share of elements by one ulp. Applying beta at f32
        # compute precision differs from the reference only at rare ties.
        mismatched = int(np.count_nonzero(act != exp))
        assert mismatched <= act.size // 30, f"{mismatched}/{act.size} differ"
