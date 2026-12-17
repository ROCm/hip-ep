#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric coverage for Mul(broadcast) + ReduceSum (hip.mul_reduce_sum).

A product that one ReduceSum reads becomes a single weighted-sum kernel, and
per-level tensors concatenated along the reduced axis are read in place. The
sum order differs from the unfused kernels' (one thread sums in index order),
so f32 is compared with a small tolerance and f16 with the rounding of its
inputs. Shapes cover rows the kernel reads with 16-byte loads (8 f32, 8 or 16
f16) and rows it cannot (7, 5), outer-axis reductions, and broadcast weights.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_DTYPES = [
    pytest.param(TensorProto.FLOAT, np.float32, 1e-5, id="f32"),
    pytest.param(TensorProto.FLOAT16, np.float16, 2e-2, id="f16"),
]


def _const(name, array):
    return numpy_helper.from_array(np.asarray(array), name=name)


def _weighted_sum_model(x_shape, w_shape, axis, onnx_dtype):
    out_shape = [d for i, d in enumerate(x_shape) if i != axis]
    nodes = [
        helper.make_node("Mul", ["x", "w"], ["p"]),
        helper.make_node("ReduceSum", ["p", "axes"], ["y"], keepdims=0),
    ]
    return make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info("x", onnx_dtype, x_shape),
            helper.make_tensor_value_info("w", onnx_dtype, w_shape),
        ],
        [helper.make_tensor_value_info("y", onnx_dtype, out_shape)],
        initializers=[_const("axes", np.array([axis], np.int64))],
    )


def _joined_levels_model(batch, heads, queries, levels, points, onnx_dtype):
    """Per-level samples joined along an extra axis, flattened, weighted, summed."""
    inputs = [
        helper.make_tensor_value_info(
            f"s{i}", onnx_dtype, [batch * heads, 32, queries, 1, points]
        )
        for i in range(levels)
    ]
    inputs.append(
        helper.make_tensor_value_info(
            "w", onnx_dtype, [batch * heads, 1, queries, levels * points]
        )
    )
    nodes = [
        helper.make_node("Concat", [f"s{i}" for i in range(levels)], ["j"], axis=3),
        helper.make_node("Reshape", ["j", "shape"], ["x"]),
        helper.make_node("Mul", ["x", "w"], ["p"]),
        helper.make_node("ReduceSum", ["p", "axes"], ["y"], keepdims=0),
    ]
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info("y", onnx_dtype, [batch * heads, 32, queries])],
        initializers=[
            _const(
                "shape",
                np.array([batch * heads, 32, queries, levels * points], np.int64),
            ),
            _const("axes", np.array([-1], np.int64)),
        ],
    )


def _masked_sum_model(shape, onnx_dtype, np_dtype, reshaped):
    """Sum of a weighted value over axis 0 where it is non-zero, and the count.

    The mask is Cast(Greater(Abs(product), 0)); the sum is of product * mask.
    """
    c, h, q, k = shape
    w_shape = [c, 1, q, k]
    out_shape = [h, q, k]
    nodes = [helper.make_node("Mul", ["x", "w"], ["m"])]
    value = "m"
    if reshaped:
        nodes.append(helper.make_node("Reshape", ["m", "flat"], ["m3"]))
        value = "m3"
    nodes += [
        helper.make_node("Abs", [value], ["ab"]),
        helper.make_node("Greater", ["ab", "zero"], ["gt"]),
        helper.make_node("Cast", ["gt"], ["mask"], to=onnx_dtype),
        helper.make_node("Mul", [value, "mask"], ["y"]),
        helper.make_node("ReduceSum", ["y", "axes"], ["num"], keepdims=0),
        helper.make_node("ReduceSum", ["mask", "axes"], ["den"], keepdims=0),
        helper.make_node("Add", ["den", "eps"], ["den1"]),
        helper.make_node("Div", ["num", "den1"], ["mean"]),
    ]
    out_dims = [h, q * k] if reshaped else out_shape
    outputs = [
        helper.make_tensor_value_info(name, onnx_dtype, out_dims)
        for name in ("num", "den", "mean")
    ]
    return make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info("x", onnx_dtype, shape),
            helper.make_tensor_value_info("w", onnx_dtype, w_shape),
        ],
        outputs,
        initializers=[
            _const("axes", np.array([0], np.int64)),
            _const("zero", np.array(0.0, np_dtype)),
            _const("eps", np.array(1e-5, np_dtype)),
            _const("flat", np.array([c, h, q * k], np.int64)),
        ],
    )


class TestMulReduceSum:
    @pytest.mark.parametrize("onnx_dtype,np_dtype,atol", _DTYPES)
    @pytest.mark.parametrize(
        "x_shape,w_shape,axis",
        [
            pytest.param([2, 8, 100, 8], [2, 1, 100, 8], 3, id="broadcast-heads-8"),
            pytest.param([2, 8, 100, 16], [2, 1, 100, 16], 3, id="broadcast-heads-16"),
            pytest.param([2, 8, 101, 7], [2, 1, 101, 7], 3, id="broadcast-heads-7"),
            pytest.param([3, 4, 33, 5], [1, 4, 33, 5], 3, id="broadcast-batch-5"),
            pytest.param([2, 8, 64, 8], [2, 8, 64, 8], 3, id="equal-shapes"),
            pytest.param([1, 6, 40, 70], [1, 6, 40, 70], 1, id="outer-axis-equal"),
            pytest.param([2, 6, 9, 11], [2, 6, 1, 1], 1, id="outer-axis-bcast-inner"),
            pytest.param([2, 6, 9, 11], [2, 6, 9, 11], 2, id="middle-axis"),
            pytest.param(
                [2, 6, 9, 4], [2, 6, 9, 1], 1, id="outer-axis-two-inner-groups"
            ),
            pytest.param(
                [2, 6, 4, 8], [2, 6, 1, 8], 1, id="outer-axis-bcast-then-matched"
            ),
        ],
    )
    def test_weighted_sum(
        self, model_runner, x_shape, w_shape, axis, onnx_dtype, np_dtype, atol
    ):
        model = _weighted_sum_model(x_shape, w_shape, axis, onnx_dtype)
        rng = np.random.default_rng(7)
        x = rng.standard_normal(x_shape).astype(np_dtype)
        w = rng.random(w_shape).astype(np_dtype)
        actual, expected = model_runner.run_sample(model, [x, w])
        compare_outputs(actual, expected, atol=atol, rtol=atol)

    @pytest.mark.parametrize("onnx_dtype,np_dtype,atol", _DTYPES)
    @pytest.mark.parametrize(
        "levels,points",
        [
            pytest.param(4, 4, id="4-levels-4-points"),
            pytest.param(3, 2, id="3-levels-2-points"),
            pytest.param(4, 3, id="4-levels-3-points"),
        ],
    )
    def test_joined_levels(
        self, model_runner, levels, points, onnx_dtype, np_dtype, atol
    ):
        model = _joined_levels_model(1, 8, 300, levels, points, onnx_dtype)
        rng = np.random.default_rng(11)
        feeds = [
            rng.standard_normal([8, 32, 300, 1, points]).astype(np_dtype)
            for _ in range(levels)
        ]
        feeds.append(rng.random([8, 1, 300, levels * points]).astype(np_dtype))
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=atol, rtol=atol)

    @pytest.mark.parametrize("reshaped", [False, True], ids=["plain", "reshaped"])
    def test_masked_sum_and_count(self, model_runner, reshaped):
        """The masked weighted sum and the count of valid terms, f32.

        Zeros in x and in the weights make the product zero for some of the
        sources at each position, so the count and the mean differ per element.
        """
        shape = [6, 4, 10, 16]
        model = _masked_sum_model(
            shape, TensorProto.FLOAT, np.float32, reshaped=reshaped
        )
        rng = np.random.default_rng(5)
        x = rng.standard_normal(shape).astype(np.float32)
        x[rng.random(shape) < 0.35] = 0.0
        w = rng.random([6, 1, 10, 16]).astype(np.float32)
        w[rng.random(w.shape) < 0.3] = 0.0
        actual, expected = model_runner.run_sample(model, [x, w])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)
