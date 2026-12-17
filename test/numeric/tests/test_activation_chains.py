#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Activations written out as elementwise chains, which hip-fusion-transform
recomposes into one kernel (hip.swish or hip.gelu): the fused kernel must
compute what the chain computes.

The quantized cases requantize every intermediate to uint16. The fused kernel
skips that rounding, so the tolerance allows for it: each dropped rounding is
at most half a step of its scale, and the result is rounded to its own grid.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_TENSOR_PROTO = {
    np.float16: TensorProto.FLOAT16,
    np.float32: TensorProto.FLOAT,
}


def _const(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _run(model_runner, nodes, inits, shape, dtype, lo=-6.0, hi=6.0, seed=11, opset=17):
    tp = _TENSOR_PROTO[dtype]
    X = helper.make_tensor_value_info("X", tp, shape)
    Y = helper.make_tensor_value_info("Y", tp, shape)
    model = make_model_from_nodes(nodes, [X], [Y], initializers=inits, opset=opset)
    x = np.random.default_rng(seed).uniform(lo, hi, shape).astype(dtype)
    return model_runner.run_sample(model, [x])


def _tolerance(dtype):
    return (
        dict(atol=2e-3, rtol=2e-3)
        if dtype == np.float16
        else dict(atol=1e-5, rtol=1e-5)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("swap", [False, True])
def test_silu_chain(model_runner, dtype, swap):
    """x * sigmoid(x), either operand order."""
    nodes = [
        helper.make_node("Sigmoid", ["X"], ["s"]),
        helper.make_node("Mul", ["s", "X"] if swap else ["X", "s"], ["Y"]),
    ]
    actual, expected = _run(model_runner, nodes, [], [4, 257], dtype)
    compare_outputs(actual, expected, **_tolerance(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("alpha", [1.702, 0.5])
def test_swish_chain(model_runner, dtype, alpha):
    """x * sigmoid(alpha * x); 1.702 is a written-out QuickGelu."""
    nodes = [
        helper.make_node("Mul", ["X", "alpha"], ["a"]),
        helper.make_node("Sigmoid", ["a"], ["s"]),
        helper.make_node("Mul", ["X", "s"], ["Y"]),
    ]
    inits = [_const("alpha", alpha, dtype)]
    actual, expected = _run(model_runner, nodes, inits, [3, 50, 64], dtype)
    compare_outputs(actual, expected, **_tolerance(dtype))


def test_gated_silu_chain(model_runner):
    """silu(x) * up is left to the SwiGLU fusion; the result must not change."""
    tp = TensorProto.FLOAT
    X = helper.make_tensor_value_info("X", tp, [8, 64])
    U = helper.make_tensor_value_info("U", tp, [8, 64])
    Y = helper.make_tensor_value_info("Y", tp, [8, 64])
    nodes = [
        helper.make_node("Sigmoid", ["X"], ["s"]),
        helper.make_node("Mul", ["X", "s"], ["g"]),
        helper.make_node("Mul", ["g", "U"], ["Y"]),
    ]
    model = make_model_from_nodes(nodes, [X, U], [Y])
    rng = np.random.default_rng(5)
    x = rng.uniform(-6, 6, [8, 64]).astype(np.float32)
    u = rng.uniform(-2, 2, [8, 64]).astype(np.float32)
    actual, expected = model_runner.run_sample(model, [x, u])
    compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_gelu_tanh_distributed_chain(model_runner, dtype):
    """x * (0.5 * tanh(sqrt(2/pi) * (x + 0.044715 * x^3)) + 0.5)."""
    nodes = [
        helper.make_node("Pow", ["X", "three"], ["x3"]),
        helper.make_node("Mul", ["x3", "cubic"], ["c"]),
        helper.make_node("Add", ["X", "c"], ["s"]),
        helper.make_node("Mul", ["s", "k"], ["t"]),
        helper.make_node("Tanh", ["t"], ["th"]),
        helper.make_node("Mul", ["th", "half"], ["ht"]),
        helper.make_node("Add", ["ht", "half"], ["p"]),
        helper.make_node("Mul", ["X", "p"], ["Y"]),
    ]
    inits = [
        _const("three", 3.0, dtype),
        _const("cubic", 0.044715, dtype),
        _const("k", 0.7978845608, dtype),
        _const("half", 0.5, dtype),
    ]
    actual, expected = _run(model_runner, nodes, inits, [6, 128], dtype, -4.0, 4.0)
    compare_outputs(actual, expected, **_tolerance(dtype))


def _qdq(nodes, inits, src, dst, scale, zero_point, tag):
    """dst = DQ(Q(src)) with one uint16 scale and zero point."""
    inits += [
        _const(f"{tag}_s", scale, np.float32),
        _const(f"{tag}_z", zero_point, np.uint16),
    ]
    nodes += [
        helper.make_node("QuantizeLinear", [src, f"{tag}_s", f"{tag}_z"], [f"{tag}_q"]),
        helper.make_node(
            "DequantizeLinear", [f"{tag}_q", f"{tag}_s", f"{tag}_z"], [dst]
        ),
    ]


def test_silu_chain_qdq(model_runner):
    """A uint16 QDQ SiLU: x and the sigmoid are requantized, as an exporter
    writes it, and x is dequantized once per consumer."""
    nodes, inits = [], []
    x_s, s_s, y_s = 2.0e-4, 1.0 / 65535, 3.0e-4
    inits += [_const("x_s", x_s, np.float32), _const("x_z", 32768, np.uint16)]
    nodes += [
        helper.make_node("QuantizeLinear", ["X", "x_s", "x_z"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "x_s", "x_z"], ["x0"]),
        helper.make_node("DequantizeLinear", ["xq", "x_s", "x_z"], ["x1"]),
        helper.make_node("Sigmoid", ["x0"], ["s"]),
    ]
    _qdq(nodes, inits, "s", "sd", s_s, 0, "sig")
    nodes.append(helper.make_node("Mul", ["x1", "sd"], ["m"]))
    _qdq(nodes, inits, "m", "Y", y_s, 32768, "out")
    # uint16 QuantizeLinear / DequantizeLinear need opset 21.
    actual, expected = _run(model_runner, nodes, inits, [2, 300], np.float32, opset=21)
    # The dropped sigmoid rounding moves the product by at most
    # |x| * s_s / 2, and the output rounding can then land one step apart.
    atol = 6.0 * s_s / 2 + y_s * 1.01
    compare_outputs(actual, expected, atol=atol, rtol=0)


def test_gelu_erf_chain_qdq(model_runner):
    """A uint16 QDQ erf GELU with every intermediate requantized."""
    nodes, inits = [], []
    x_s = 2.0e-4
    inits += [
        _const("x_s", x_s, np.float32),
        _const("x_z", 32768, np.uint16),
        _const("sqrt2", 1.4142135624, np.float32),
        _const("one", 1.0, np.float32),
        _const("half", 0.5, np.float32),
    ]
    nodes += [
        helper.make_node("QuantizeLinear", ["X", "x_s", "x_z"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "x_s", "x_z"], ["x0"]),
        helper.make_node("DequantizeLinear", ["xq", "x_s", "x_z"], ["x1"]),
        helper.make_node("Div", ["x0", "sqrt2"], ["d"]),
    ]
    # Every grid covers its value range for |x| <= 6, so no requantization
    # saturates: m = x * (1 + erf) reaches 12, the output 6.
    steps = {"d": 1.5e-4, "e": 3.1e-5, "p": 3.1e-5, "m": 4.0e-4, "Y": 2.0e-4}
    _qdq(nodes, inits, "d", "dd", steps["d"], 32768, "d")
    nodes.append(helper.make_node("Erf", ["dd"], ["e"]))
    _qdq(nodes, inits, "e", "ed", steps["e"], 32768, "e")
    nodes.append(helper.make_node("Add", ["ed", "one"], ["p"]))
    _qdq(nodes, inits, "p", "pd", steps["p"], 0, "p")
    nodes.append(helper.make_node("Mul", ["x1", "pd"], ["m"]))
    _qdq(nodes, inits, "m", "md", steps["m"], 32768, "m")
    nodes.append(helper.make_node("Mul", ["md", "half"], ["h"]))
    _qdq(nodes, inits, "h", "Y", steps["Y"], 32768, "out")
    # uint16 QuantizeLinear / DequantizeLinear need opset 21.
    actual, expected = _run(model_runner, nodes, inits, [2, 300], np.float32, opset=21)
    # Propagate each dropped half step to the output (|x| <= 6, erf' <= 1.13),
    # then allow one output step.
    atol = (
        0.5
        * (
            6 * 0.5 * 1.13 * steps["d"]
            + 6 * 0.5 * (steps["e"] + steps["p"])
            + 0.5 * steps["m"]
        )
        + steps["Y"] * 1.01
    )
    compare_outputs(actual, expected, atol=atol, rtol=0)
