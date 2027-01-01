#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Pointwise ops that run together in one rocMLIR kernel without an anchor.

The results must equal ONNX Runtime CPU. On the rocMLIR path the tests also
read back that the ops are in one kernel and that the kernel compiled.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper
from onnxruntime.capi.onnxruntime_pybind11_state import Fail

from framework.onnx_utils import make_model_from_nodes


def _model(nodes, feeds, outputs, initializers, out_shape):
    """Every output has the shape `out_shape`, or else the one that all inputs
    broadcast to."""

    def info(name, dtype, shape):
        elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
        return helper.make_tensor_value_info(name, elem, shape)

    if out_shape is None:
        out_shape = np.broadcast_shapes(*(value.shape for value in feeds.values()))
    return make_model_from_nodes(
        nodes,
        [info(name, value.dtype, value.shape) for name, value in feeds.items()],
        [info(name, dtype, out_shape) for name, dtype in outputs.items()],
        initializers=[
            numpy_helper.from_array(np.array(value, np.int64), name)
            for name, value in initializers.items()
        ],
        opset=18,
    )


def _check(
    model_runner,
    fusion,
    nodes,
    feeds,
    outputs,
    left=0,
    initializers=None,
    out_shape=None,
):
    """Exact results, one kernel, and `left` HIP ops outside it."""
    if not fusion.active:
        pytest.skip("tests the kernels of the rocMLIR path")
    fusion.start()
    actual, expected = model_runner.run_sample(
        _model(nodes, feeds, outputs, initializers or {}, out_shape),
        list(feeds.values()),
    )
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, e, strict=True)
    compiles = fusion.compiles()
    assert len(compiles) == 1
    for compiled in compiles:
        assert not compiled.fallbacks
        hip_ops = {
            op: count
            for op, count in compiled.host_ops.items()
            if op.startswith("hip.") and op not in ("hip.constant", "hip.rocmlir")
        }
        assert sum(hip_ops.values()) == left, hip_ops
        assert len(compiled.kernels) == 1


@pytest.mark.parametrize("shape", [(1,), (35,), (5, 7), (2, 3, 4, 5)], ids=str)
@pytest.mark.parametrize(
    "dtype", [np.int32, np.float32, np.float16], ids=lambda t: t.__name__
)
def test_neg(model_runner, rocmlir_fusion, dtype, shape):
    """A rank-1 Neg compiles like the other ranks, and keeps the sign of 0."""
    rng = np.random.default_rng(1)
    a = rng.integers(-9, 9, shape).astype(dtype)
    b = rng.integers(-9, 9, shape).astype(dtype)
    if dtype == np.int32:
        a.flat[0] = np.iinfo(np.int32).min
    nodes = [
        helper.make_node("Neg", ["a"], ["y"]),
        helper.make_node("Sub", ["y", "b"], ["z"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"a": a, "b": b},
        {"y": dtype, "z": dtype},
    )


# The smallest and the largest fp32 subnormal, and one between them.
SUBNORMAL = [1.4e-45, 1e-40, 1.1754942e-38]
SPECIAL = {
    np.float32: [0.0, -0.0, 1.0, -1.0, np.nan, np.inf, -np.inf, 2e-38, 3.5]
    + SUBNORMAL
    + [-value for value in SUBNORMAL],
    np.float16: [0.0, -0.0, 1.0, -1.0, np.nan, np.inf, -np.inf, 6e-8, 3.5],
    np.int32: [0, 1, -1, 7, 256, 2**31 - 1, -(2**31)],
    np.int16: [0, 1, -1, 7, 256, 2**15 - 1, -(2**15)],
    np.int8: [0, 1, -1, 7, 127, -128],
    np.uint8: [0, 1, 7, 127, 128, 255],
    np.uint16: [0, 1, 7, 32767, 32768, 65535],
}


def _pairs(dtype):
    values = np.array(SPECIAL[dtype], dtype)
    n = len(values)
    return np.repeat(values, n), np.tile(values, n)


COMPARES = ["Less", "Greater", "Equal", "LessOrEqual", "GreaterOrEqual"]


@pytest.mark.parametrize("dtype", SPECIAL, ids=lambda t: t.__name__)
@pytest.mark.parametrize("op", COMPARES)
def test_compare(model_runner, rocmlir_fusion, op, dtype):
    """A compare with NaN, infinities and the ends of the integer range. The
    mask is a model output and a Where condition."""
    a, b = _pairs(dtype)
    if op.endswith("OrEqual") and np.dtype(dtype).kind == "f":
        # The ONNX conversion makes `not (b < a)` of it, which is true for a NaN.
        keep = ~(np.isnan(a) | np.isnan(b))
        a, b = a[keep], b[keep]
    c = np.arange(len(a), dtype=np.float32)
    nodes = [
        helper.make_node(op, ["a", "b"], ["p"]),
        helper.make_node("Where", ["p", "c", "d"], ["z"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"a": a, "b": b, "c": c, "d": -c},
        {"p": np.bool_, "z": np.float32},
    )


@pytest.mark.parametrize("op", ["And", "Or", "Xor"])
def test_logical(model_runner, rocmlir_fusion, op):
    """Two computed masks, and a mask that is a model input."""
    a, b = _pairs(np.float32)
    m = np.arange(len(a)) % 3 == 0
    nodes = [
        helper.make_node("Less", ["a", "b"], ["p"]),
        helper.make_node("Equal", ["a", "b"], ["q"]),
        helper.make_node(op, ["p", "q"], ["r"]),
        helper.make_node(op, ["r", "m"], ["s"]),
        helper.make_node("Not", ["s"], ["t"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"a": a, "b": b, "m": m},
        {"r": np.bool_, "s": np.bool_, "t": np.bool_},
    )


@pytest.mark.parametrize("op", ["And", "Or", "Xor"])
def test_mask_also_condition(model_runner, rocmlir_fusion, op):
    """A BOOL input that a logical op and a Where condition read."""
    c = np.arange(24, dtype=np.float32).reshape(4, 6)
    m = c % 2 == 0
    n = c % 3 == 0
    nodes = [
        helper.make_node(op, ["m", "n"], ["p"]),
        helper.make_node("Where", ["m", "c", "d"], ["y"]),
        helper.make_node("Where", ["p", "y", "d"], ["z"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"m": m, "n": n, "c": c, "d": -c},
        {"z": np.float32},
    )


# uint8 is left out: it has the type of BOOL in the importer, so the cast of a
# uint8 to BOOL is dropped before the fusion.
@pytest.mark.parametrize(
    "dtype", [t for t in SPECIAL if t is not np.uint8], ids=lambda t: t.__name__
)
def test_cast(model_runner, rocmlir_fusion, dtype):
    """A cast to BOOL is x != 0 (a NaN is true), a cast from BOOL is 0 or 1."""
    a, b = _pairs(dtype)
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    bool_ = helper.np_dtype_to_tensor_dtype(np.dtype(np.bool_))
    nodes = [
        helper.make_node("Cast", ["a"], ["p"], to=bool_),
        helper.make_node("Cast", ["b"], ["q"], to=bool_),
        helper.make_node("And", ["p", "q"], ["r"]),
        helper.make_node("Cast", ["r"], ["z"], to=elem),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"a": a, "b": b},
        {"p": np.bool_, "r": np.bool_, "z": dtype},
    )


@pytest.mark.parametrize(
    "a_shape,b_shape,m_shape",
    [
        ((5, 7), (), (7,)),
        ((5, 7), (5, 1), (1, 1)),
        ((5, 1), (1, 7), (5, 7)),
        ((2, 3, 4, 5), (4, 1), (3, 1, 1)),
        ((1,), (1,), ()),
    ],
    ids=str,
)
def test_broadcast(model_runner, rocmlir_fusion, a_shape, b_shape, m_shape):
    rng = np.random.default_rng(2)
    out = np.broadcast_shapes(a_shape, b_shape, m_shape)
    a = rng.integers(-2, 3, a_shape).astype(np.float32)
    b = np.asarray(rng.integers(-2, 3, b_shape), np.float32)
    m = np.asarray(rng.integers(0, 2, m_shape), np.bool_)
    c = rng.random(out, np.float32)
    nodes = [
        helper.make_node("Less", ["a", "b"], ["p"]),
        helper.make_node("Or", ["p", "m"], ["q"]),
        helper.make_node("Where", ["q", "c", "a"], ["z"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"a": a, "b": b, "m": m, "c": c},
        {"z": np.float32},
    )


@pytest.mark.parametrize("conditions", ["x", "y", "xy"])
@pytest.mark.parametrize("op", ["Equal", "Less", "Greater"])
def test_uint8_compare_also_condition(
    model_runner, rocmlir_fusion, capfd, op, conditions
):
    """Real uint8 data that a compare and a Where condition read.

    A cast of a uint8 to BOOL is dropped as a cast to the same type, so the
    Where reads the uint8 itself. In a kernel the condition is i8, where 200 is
    -56. An Equal widens both sides without a sign. A Less stays a HIP op, which
    has no uint8 kernel: the run fails, but it must not give wrong values."""
    values = np.array([0, 1, 127, 128, 200, 255], np.uint8)
    x, y = np.repeat(values, len(values)), np.tile(values, len(values))
    c = np.arange(1, len(x) + 1, dtype=np.float32)
    bool_ = helper.np_dtype_to_tensor_dtype(np.dtype(np.bool_))
    nodes = [helper.make_node(op, ["x", "y"], ["p"])]
    last = "c"
    for name in conditions:
        nodes += [
            helper.make_node("Cast", [name], [f"m{name}"], to=bool_),
            helper.make_node("Where", [f"m{name}", last, "d"], [f"w{name}"]),
        ]
        last = f"w{name}"
    nodes.append(helper.make_node("Where", ["p", last, "d"], ["z"]))
    arguments = (
        model_runner,
        rocmlir_fusion,
        nodes,
        {"x": x, "y": y, "c": c, "d": -c},
        {"p": np.bool_, "z": np.float32},
    )
    if op == "Equal":
        _check(*arguments)
        return
    try:
        _check(*arguments, left=1)
    except Fail:
        # Any other failure is an error.
        assert "wrap_less: unsupported input data_type=ui8" in capfd.readouterr().err
        pytest.xfail("hip.less has no uint8 kernel")


@pytest.mark.parametrize("before", ["Add", "Mul"])
@pytest.mark.parametrize("op", ["Equal", "Less", "Greater", "Cast"])
def test_subnormal_result(model_runner, rocmlir_fusion, op, before):
    """An fp32 subnormal that the kernel computes counts in the mask after it."""
    a, b = _pairs(np.float32)
    finite = np.isfinite(a) & np.isfinite(b)
    a, b = a[finite], b[finite]
    if before == "Mul":
        # The product of a normal number and 2^-20 or so is subnormal.
        b = np.where(np.arange(len(b)) % 2 == 0, np.float32(2**-20), b)
        a = np.where(np.arange(len(a)) % 4 == 0, np.float32(2**-120), a)
    zero = np.zeros_like(a)
    bool_ = helper.np_dtype_to_tensor_dtype(np.dtype(np.bool_))
    mask = (
        helper.make_node("Cast", ["s"], ["p"], to=bool_)
        if op == "Cast"
        else helper.make_node(op, ["s", "zero"], ["p"])
    )
    nodes = [
        helper.make_node(before, ["a", "b"], ["s"]),
        mask,
        helper.make_node("Where", ["p", "c", "d"], ["z"]),
    ]
    c = np.arange(1, len(a) + 1, dtype=np.float32)
    feeds = {"a": a, "b": b, "c": c, "d": -c}
    if op != "Cast":
        feeds["zero"] = zero
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        feeds,
        {"s": np.float32, "p": np.bool_, "z": np.float32},
    )


@pytest.mark.parametrize("op", ["And", "Or", "Not", "Equal"])
def test_sliced_mask(model_runner, rocmlir_fusion, op):
    """The kernel reads a mask through a slice, which it absorbs."""
    rng = np.random.default_rng(3)
    m = rng.integers(0, 2, (6, 8)).astype(np.bool_)
    a = rng.random((3, 8), np.float32)
    b = rng.random((3, 8), np.float32)
    second = [] if op == "Not" else ["p"]
    nodes = [
        helper.make_node("Slice", ["m", "begin", "end"], ["s"]),
        helper.make_node("Less", ["a", "b"], ["p"]),
        helper.make_node(op, ["s", *second], ["q"]),
        helper.make_node("And", ["q", "p"], ["r"]),
        helper.make_node("Where", ["r", "a", "b"], ["z"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"m": m, "a": a, "b": b},
        {"z": np.float32},
        initializers={"begin": [2, 0], "end": [5, 8]},
        out_shape=a.shape,
    )


def test_computed_broadcast(model_runner, rocmlir_fusion):
    """The kernel computes a smaller value and broadcasts it into a compare."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(5, 7)).astype(np.float32)
    y = rng.normal(size=(5, 7)).astype(np.float32)
    b = rng.normal(size=(5, 1)).astype(np.float32)
    c = rng.normal(size=(5, 1)).astype(np.float32)
    nodes = [
        helper.make_node("Less", ["x", "y"], ["p"]),
        helper.make_node("Sub", ["b", "c"], ["n"]),
        helper.make_node("Neg", ["n"], ["k"]),
        helper.make_node("Less", ["k", "x"], ["q"]),
        helper.make_node("And", ["p", "q"], ["r"]),
        helper.make_node("Where", ["r", "x", "y"], ["z"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"x": x, "y": y, "b": b, "c": c},
        {"z": np.float32},
    )
