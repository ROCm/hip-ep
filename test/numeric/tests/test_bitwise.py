#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Exact integer bitwise tests against ONNX Runtime CPU."""

import numpy as np
import pytest
from onnx import helper

from framework.onnx_utils import make_model_from_nodes

DTYPES = [
    np.int8,
    np.uint8,
    np.int16,
    np.uint16,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
]


def _make_model(dtype, a_shape, b_shape, out_shape):
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    inputs = [
        helper.make_tensor_value_info("A", elem, a_shape),
        helper.make_tensor_value_info("B", elem, b_shape),
    ]
    nodes = [
        helper.make_node(f"Bitwise{kind}", ["A", "B"], [kind])
        for kind in ("And", "Or", "Xor")
    ]
    nodes.append(helper.make_node("BitwiseNot", ["A"], ["Not"]))
    outputs = [
        helper.make_tensor_value_info(kind, elem, out_shape)
        for kind in ("And", "Or", "Xor")
    ]
    outputs.append(helper.make_tensor_value_info("Not", elem, a_shape))
    return make_model_from_nodes(nodes, inputs, outputs, opset=18)


def _patterns(dtype):
    bits = np.iinfo(dtype).bits
    sign = 1 << (bits - 1)
    unsigned = np.dtype(f"uint{bits}")
    return np.array([0, 1, sign - 1, sign, sign + 1, 2 * sign - 1], unsigned).view(
        dtype
    )


def _assert_exact(model_runner, model, a, b):
    actual, expected = model_runner.run_sample(model, [a, b])
    assert len(actual) == len(expected) == 4
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference, strict=True)


@pytest.fixture(autouse=True)
def strict_offload(monkeypatch):
    monkeypatch.setenv("HIPDNN_EP_STRICT", "1")


@pytest.mark.parametrize("dtype", DTYPES)
def test_bitwise_widths(model_runner, dtype):
    patterns = _patterns(dtype)
    a = patterns.reshape(-1, 1)
    b = patterns[::-1].copy()
    model = _make_model(dtype, [None, 1], [6], [None, 6])
    _assert_exact(model_runner, model, a, b)


@pytest.mark.parametrize(
    "a_shape,b_shape,out_shape",
    [
        ([], [], []),
        ([3, 257], [3, 257], [3, 257]),
        ([2, 1, 3, 1, 1, 1, 1, 1], [4, 1, 5], [2, 1, 3, 1, 1, 4, 1, 5]),
        ([0, 1], [1, 6], [0, 6]),
    ],
)
def test_bitwise_shapes(model_runner, a_shape, b_shape, out_shape):
    dtype = np.int32
    patterns = _patterns(dtype)
    a = np.resize(patterns, a_shape)
    b = np.resize(np.roll(patterns, 2), b_shape)
    model = _make_model(dtype, a_shape, b_shape, out_shape)
    _assert_exact(model_runner, model, a, b)
