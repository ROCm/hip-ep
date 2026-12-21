#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A unary elementwise op between a Transpose and its inverse.

hip-fusion-transform removes both transposes and runs the op on the original
tensor (lib/Dialect/Hip/Transforms/fusion_pattern/transpose_removal/). That is
only correct when the op computes every element from the element at the same
index, so each unary elementwise op the pattern accepts gets a case here. The
inputs are not symmetric in any axis, so a transpose left out where it
belongs, or one that lands on the wrong axes, changes the result.

hip.silu has no ONNX op of its own and is covered by the LIT test only.

The numeric backend sets `session.disable_cpu_ep_fallback=1`, so an op that
fails to compile is a hard failure rather than a CPU run compared with itself.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

MS = helper.make_opsetid("com.microsoft", 1)

# (shape, perm): a 3-cycle, which is not its own inverse, and the NCHW <-> NHWC
# pair of a convolution layout change.
LAYOUTS = [
    pytest.param([2, 6, 10], [1, 2, 0], id="cycle3"),
    pytest.param([2, 3, 5, 4], [0, 2, 3, 1], id="nchw_nhwc"),
]


def _uniform(lo, hi):
    return lambda rng, shape: rng.uniform(lo, hi, shape).astype(np.float32)


def _with_nans(rng, shape):
    x = rng.uniform(-3, 3, shape).astype(np.float32)
    x[rng.random(shape) < 0.3] = np.nan
    return x


def _booleans(rng, shape):
    return rng.integers(0, 2, shape).astype(np.bool_)


def _integers(rng, shape):
    return rng.integers(-1000, 1000, shape).astype(np.int32)


# Each case: op node factory arguments, input dtype, output dtype, tolerance,
# input generator. Domains keep the op defined: Sqrt, Log and Pow take
# positive values, Reciprocal stays away from zero.
F32, F16 = np.float32, np.float16
CASES = {
    "Gelu": dict(attrs={}, opset=20, gen=_uniform(-4, 4)),
    "GeluTanh": dict(
        op="Gelu", attrs={"approximate": "tanh"}, opset=20, gen=_uniform(-4, 4)
    ),
    "FastGelu": dict(attrs={}, domain="com.microsoft", gen=_uniform(-4, 4), atol=1e-4),
    "Swish": dict(attrs={"alpha": 0.5}, opset=24, gen=_uniform(-6, 6)),
    "Sigmoid": dict(attrs={}, gen=_uniform(-6, 6)),
    "Tanh": dict(attrs={}, gen=_uniform(-4, 4)),
    "Softplus": dict(attrs={}, gen=_uniform(-6, 6)),
    "LeakyRelu": dict(attrs={"alpha": 0.2}, gen=_uniform(-4, 4)),
    "Reciprocal": dict(attrs={}, gen=_uniform(0.5, 4)),
    "Sqrt": dict(attrs={}, gen=_uniform(0.01, 9)),
    "Pow": dict(attrs={}, exponent=2.5, gen=_uniform(0.1, 4)),
    "Exp": dict(attrs={}, gen=_uniform(-3, 3)),
    "Log": dict(attrs={}, gen=_uniform(0.01, 9)),
    "Abs": dict(attrs={}, gen=_uniform(-4, 4)),
    "Neg": dict(attrs={}, gen=_uniform(-4, 4)),
    "Sign": dict(attrs={}, gen=_uniform(-4, 4)),
    "Erf": dict(attrs={}, gen=_uniform(-3, 3)),
    "Sin": dict(attrs={}, gen=_uniform(-6, 6)),
    "Cos": dict(attrs={}, gen=_uniform(-6, 6)),
    "Atan": dict(attrs={}, gen=_uniform(-6, 6)),
    "Ceil": dict(attrs={}, gen=_uniform(-4, 4)),
    "Floor": dict(attrs={}, gen=_uniform(-4, 4)),
    "Round": dict(attrs={}, gen=_uniform(-4, 4)),
    "Not": dict(attrs={}, in_dtype=np.bool_, out_dtype=np.bool_, gen=_booleans),
    "BitwiseNot": dict(
        attrs={}, opset=18, in_dtype=np.int32, out_dtype=np.int32, gen=_integers
    ),
    # The two ops below change the element type; the sandwich still closes.
    "IsNaN": dict(attrs={}, opset=20, out_dtype=np.bool_, gen=_with_nans),
    "Cast": dict(
        attrs={"to": TensorProto.FLOAT16},
        out_dtype=np.float16,
        gen=_uniform(-100, 100),
        atol=0.1,
        rtol=1e-3,
    ),
}


def _invert(perm):
    inverse = [0] * len(perm)
    for i, p in enumerate(perm):
        inverse[p] = i
    return inverse


def _make_model(name, case, shape, perm):
    in_dtype = case.get("in_dtype", F32)
    out_dtype = case.get("out_dtype", in_dtype)
    op = case.get("op", name)

    X = helper.make_tensor_value_info("X", np_to_onnx_type(in_dtype), shape)
    Y = helper.make_tensor_value_info("Y", np_to_onnx_type(out_dtype), shape)

    inputs = ["t1"]
    initializers = []
    if "exponent" in case:
        initializers.append(
            numpy_helper.from_array(np.array(case["exponent"], np.float32), "exp")
        )
        inputs.append("exp")
    nodes = [
        helper.make_node("Transpose", ["X"], ["t1"], perm=perm),
        helper.make_node(
            op, inputs, ["g"], domain=case.get("domain", ""), **case["attrs"]
        ),
        helper.make_node("Transpose", ["g"], ["Y"], perm=_invert(perm)),
    ]
    domain = case.get("domain")
    return make_model_from_nodes(
        nodes,
        [X],
        [Y],
        initializers=initializers,
        opset=case.get("opset", 17),
        extra_opsets=[MS] if domain else None,
    )


class TestTransposeElementwiseSandwich:
    @pytest.mark.parametrize("shape,perm", LAYOUTS)
    @pytest.mark.parametrize("name", list(CASES))
    def test_sandwich(self, model_runner, name, shape, perm):
        case = CASES[name]
        model = _make_model(name, case, shape, perm)

        rng = np.random.default_rng(2212)
        x = case["gen"](rng, shape)

        actual, expected = model_runner.run_sample(model, [x])
        exact = case.get("out_dtype") == np.bool_ or "in_dtype" in case
        compare_outputs(
            actual,
            expected,
            atol=0 if exact else case.get("atol", 1e-5),
            rtol=case.get("rtol", 1e-3),
        )
