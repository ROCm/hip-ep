# SPDX-License-Identifier: MIT
"""Regression checks for integer E2E cases on the non-rocMLIR runtime."""
import numpy as np
import pytest
from onnx import TensorProto as T, helper as h
from framework.onnx_utils import make_model_from_nodes


def info(name, dtype, shape):
    return h.make_tensor_value_info(name, dtype, shape)


@pytest.mark.parametrize("a_shape, a_dims, y_dims", [
    ((2, 2, 300), ["batch", 2, 300], ["batch", 2, 4]),
    ((1, 3, 300), [1, "seq", 300], [1, "seq", 4]),
])
def test_dynamic_matmul_integer_exact(model_runner, a_shape, a_dims, y_dims):
    a = (np.arange(np.prod(a_shape)) % 256).astype(np.uint8).reshape(a_shape)
    b = (np.arange(1200) % 256).astype(np.uint8).view(np.int8).reshape(300, 4)
    inputs = [info("A", T.UINT8, a_dims), info("B", T.INT8, [300, 4])]
    outputs = [info("Y", T.INT32, y_dims)]
    model = make_model_from_nodes(
        [h.make_node("MatMulInteger", ["A", "B"], ["Y"])], inputs, outputs, opset=13
    )
    ref = make_model_from_nodes([
        h.make_node("Cast", ["A"], ["Af"], to=T.FLOAT),
        h.make_node("Cast", ["B"], ["Bf"], to=T.FLOAT),
        h.make_node("MatMul", ["Af", "Bf"], ["Yf"]),
        h.make_node("Cast", ["Yf"], ["Y"], to=T.INT32),
    ], inputs, outputs, opset=13)
    actual, _ = model_runner.run_sample(model, [a, b], reference_model=ref, reference="cpu")
    want = a.astype(np.int32) @ b.astype(np.int32)
    assert actual[0].dtype == np.int32
    np.testing.assert_array_equal(actual[0], want)


@pytest.mark.parametrize("rank", [1, 2])
def test_dynamic_conv_integer_exact(model_runner, rank):
    # All products and sums are exactly representable in float32; use a
    # reference Conv with casts, since ORT CPU may reject mixed uint8/int8.
    spatial = [9] if rank == 1 else [16, 16]
    kernel = [3] if rank == 1 else [16, 16]
    pads = [1, 1] if rank == 1 else [0, 0, 0, 0]
    strides = [1] if rank == 1 else [16, 16]
    ashape = [2, 3] + spatial
    bshape = [2, 3] + kernel
    yshape = ["batch", 2] + ([9] if rank == 1 else [1, 1])
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, ashape, dtype=np.uint8)
    b = rng.integers(-128, 128, bshape, dtype=np.int16).astype(np.int8)
    attrs = dict(kernel_shape=kernel, pads=pads, strides=strides)
    inputs = [info("A", T.UINT8, ["batch", 3] + spatial),
              info("B", T.INT8, bshape)]
    outputs = [info("Y", T.INT32, yshape)]
    model = make_model_from_nodes(
        [h.make_node("ConvInteger", ["A", "B"], ["Y"], **attrs)],
        inputs, outputs, opset=13
    )
    ref = make_model_from_nodes([
        h.make_node("Cast", ["A"], ["Af"], to=T.FLOAT),
        h.make_node("Cast", ["B"], ["Bf"], to=T.FLOAT),
        h.make_node("Conv", ["Af", "Bf"], ["Yf"], **attrs),
        h.make_node("Cast", ["Yf"], ["Y"], to=T.INT32),
    ], inputs, outputs, opset=13)
    actual, expected = model_runner.run_sample(
        model, [a, b], reference_model=ref, reference="cpu"
    )
    assert actual[0].dtype == np.int32
    np.testing.assert_array_equal(actual[0], expected[0])


def test_gather_nd_valid_indices(model_runner):
    data = np.array([[1, 2], [3, 4]], dtype=np.float32)
    indices = np.array([[0, 0], [-1, -1]], dtype=np.int64)
    model = make_model_from_nodes(
        [h.make_node("GatherND", ["A", "I"], ["Y"])],
        [info("A", T.FLOAT, [2, 2]), info("I", T.INT64, [2, 2])],
        [info("Y", T.FLOAT, [2])], opset=13
    )
    actual, _ = model_runner.run_sample(model, [data, indices], reference="cpu")
    np.testing.assert_array_equal(actual[0], np.array([1, 4], dtype=np.float32))


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_cumsum_runtime_axis(model_runner, axis):
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    idx = np.array(axis, dtype=np.int64)
    model = make_model_from_nodes(
        [h.make_node("CumSum", ["A", "axis"], ["Y"])],
        [info("A", T.FLOAT, [3, 4]), info("axis", T.INT64, [])],
        [info("Y", T.FLOAT, [3, 4])], opset=13
    )
    actual, _ = model_runner.run_sample(model, [data, idx], reference="cpu")
    np.testing.assert_array_equal(actual[0], np.cumsum(data, axis=axis))
