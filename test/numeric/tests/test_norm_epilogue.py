#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for a Relu, LeakyRelu or residual Add fused into a norm's epilogue.

InstanceNormalization, GroupNormalization and com.microsoft GroupNorm
followed by Relu, LeakyRelu, Add(norm, r), Add(r, norm), Relu(Add(norm, r)) or
LeakyRelu(Add(norm, r)) compile to one hip.group_norm that applies
y = act(norm + r) in its output pass. The shapes reach each kernel path:
register-resident rows (small and large groups), the split reduction, the
scalar fallback for rows that are not 16-byte multiples, and channels-last.

The reference runs on ORT CPU in fp32 (fp16 inputs and parameters are cast up,
the output cast back). The norm itself accumulates in fp32 on both sides, but
the graph under test stores the norm result and the Add's sum as fp16 tensors,
so the reference rounds each of them to fp16 before the next op reads it.
ORT CPU has no GroupNorm kernel, so GroupNorm is spelled as Reshape +
InstanceNormalization + affine there.

A NaN or a -0 reaching the Relu is compared against the same ops left
separate on this backend rather than against ORT CPU: fusing must not change
what the graph returns, whichever result a Relu of NaN has.
"""

import zlib

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_TENSOR_PROTO = {
    np.float16: TensorProto.FLOAT16,
    np.float32: TensorProto.FLOAT,
}
_TOLERANCE = {np.float16: (4e-3, 4e-3), np.float32: (1e-4, 1e-4)}
_EPSILON = 1e-5
_LEAKY_ALPHA = 0.2


def _norm_node(kind, groups, x, out):
    """kind: "in" (InstanceNormalization), "gn" (GroupNormalization-21) or
    "ms_nhwc" (com.microsoft GroupNorm, channels last)."""
    if kind == "in":
        return helper.make_node(
            "InstanceNormalization", [x, "scale", "bias"], [out], epsilon=_EPSILON
        )
    if kind == "gn":
        return helper.make_node(
            "GroupNormalization",
            [x, "scale", "bias"],
            [out],
            num_groups=groups,
            epsilon=_EPSILON,
        )
    return helper.make_node(
        "GroupNorm",
        [x, "scale", "bias"],
        [out],
        domain="com.microsoft",
        groups=groups,
        epsilon=_EPSILON,
        activation=0,
        channels_last=1,
    )


def _reference_norm(kind, groups, shape, x, out):
    """The norm from fp32 ops ORT CPU implements. GroupNorm is Reshape to
    (N, G, -1), InstanceNormalization, Reshape back, then the affine;
    channels-last input is transposed around it. Returns (nodes, inits) and
    reads "scale_c" / "bias_c" shaped for NCHW broadcasting."""
    if kind == "in":
        return [
            helper.make_node(
                "InstanceNormalization", [x, "scale", "bias"], [out], epsilon=_EPSILON
            )
        ], []
    rank = len(shape)
    nchw = [shape[0], shape[-1], *shape[1:-1]] if kind == "ms_nhwc" else list(shape)
    inits = [
        numpy_helper.from_array(np.array([0, groups, -1], np.int64), "grouped"),
        numpy_helper.from_array(np.array(nchw, np.int64), "nchw"),
        numpy_helper.from_array(np.ones([groups], np.float32), "ones"),
        numpy_helper.from_array(np.zeros([groups], np.float32), "zeros"),
    ]
    nodes = []
    cur = x
    if kind == "ms_nhwc":
        perm = [0, rank - 1, *range(1, rank - 1)]
        nodes.append(helper.make_node("Transpose", [cur], ["xt"], perm=perm))
        cur = "xt"
    nodes += [
        helper.make_node("Reshape", [cur, "grouped"], ["xg"]),
        helper.make_node(
            "InstanceNormalization", ["xg", "ones", "zeros"], ["ng"], epsilon=_EPSILON
        ),
        helper.make_node("Reshape", ["ng", "nchw"], ["nr"]),
        helper.make_node("Mul", ["nr", "scale_c"], ["scaled"]),
        helper.make_node(
            "Add", ["scaled", "bias_c"], ["affine" if kind == "ms_nhwc" else out]
        ),
    ]
    if kind == "ms_nhwc":
        perm = [0, *range(2, rank), 1]
        nodes.append(helper.make_node("Transpose", ["affine"], [out], perm=perm))
    return nodes, inits


def _epilogue_nodes(epilogue, n, out, stored_as=None):
    """epilogue: "relu", "leaky", "add", "add_swapped", "add_relu" or
    "add_leaky".

    stored_as is the fp16 TensorProto type of the graph under test when these
    are the fp32 reference nodes. The norm result and the Add's sum are then
    cast to it and back before the next op reads them, which is the rounding
    of the tensor the graph under test stores there."""
    nodes = []

    def stored(name):
        if stored_as is None:
            return name
        nodes.append(helper.make_node("Cast", [name], [name + "_t"], to=stored_as))
        nodes.append(
            helper.make_node("Cast", [name + "_t"], [name + "_r"], to=TensorProto.FLOAT)
        )
        return name + "_r"

    cur = stored(n)
    if _uses_residual(epilogue):
        last = epilogue in ("add", "add_swapped")
        operands = ["R", cur] if epilogue == "add_swapped" else [cur, "R"]
        nodes.append(helper.make_node("Add", operands, [out if last else "sum"]))
        if last:
            return nodes
        cur = stored("sum")
    if epilogue.endswith("relu"):
        nodes.append(helper.make_node("Relu", [cur], [out]))
    else:
        nodes.append(helper.make_node("LeakyRelu", [cur], [out], alpha=_LEAKY_ALPHA))
    return nodes


def _uses_residual(epilogue):
    return epilogue.startswith("add")


def _fp16_steps(a, b):
    """The number of fp16 values between the elements of a and b, both finite.
    +0 and -0 are 0 steps apart."""

    def ordinal(x):
        bits = x.view(np.uint16).astype(np.int32)
        return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)

    return np.abs(ordinal(a) - ordinal(b))


def _params(shape, kind, dtype, seed):
    channels = shape[-1] if kind == "ms_nhwc" else shape[1]
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.5, 1.5, [channels]).astype(dtype)
    bias = rng.uniform(-0.5, 0.5, [channels]).astype(dtype)
    return scale, bias


def _model(
    shape,
    kind,
    groups,
    epilogue,
    dtype,
    seed,
    reference=False,
    params=None,
    dynamic=False,
):
    """The fused graph in *dtype*, or (reference=True) the same graph computed
    in fp32 between casts. params is (scale, bias), random when None.

    dynamic declares N and the spatial axes of an NCHW graph as symbols and
    makes X itself the residual: with dynamic types only a residual whose
    extents are proven to be the norm's may fold, and X is the norm's input."""
    tp = _TENSOR_PROTO[dtype]
    scale, bias = params or _params(shape, kind, dtype, seed)
    nodes = []
    x, r = "X", "R"
    if not reference:
        inits = [
            numpy_helper.from_array(scale, "scale"),
            numpy_helper.from_array(bias, "bias"),
        ]
        nodes.append(_norm_node(kind, groups, x, "n"))
    else:
        affine_shape = [scale.size] + [1] * (len(shape) - 2)
        inits = [
            numpy_helper.from_array(scale.astype(np.float32), "scale"),
            numpy_helper.from_array(bias.astype(np.float32), "bias"),
            numpy_helper.from_array(
                scale.astype(np.float32).reshape(affine_shape), "scale_c"
            ),
            numpy_helper.from_array(
                bias.astype(np.float32).reshape(affine_shape), "bias_c"
            ),
        ]
        if dtype != np.float32:
            nodes.append(helper.make_node("Cast", ["X"], ["xf"], to=TensorProto.FLOAT))
            x = "xf"
            if _uses_residual(epilogue) and not dynamic:
                nodes.append(
                    helper.make_node("Cast", ["R"], ["rf"], to=TensorProto.FLOAT)
                )
                r = "rf"
        norm_nodes, norm_inits = _reference_norm(kind, groups, shape, x, "n")
        nodes += norm_nodes
        inits += norm_inits
    if dynamic:
        r = x
    cast_out = reference and dtype != np.float32
    epi = _epilogue_nodes(
        epilogue, "n", "yf" if cast_out else "Y", stored_as=tp if cast_out else None
    )
    for node in epi:
        node.input[:] = [r if name == "R" else name for name in node.input]
    nodes += epi
    if cast_out:
        nodes.append(helper.make_node("Cast", ["yf"], ["Y"], to=tp))

    io_shape = ["N", shape[1], *("HWD"[: len(shape) - 2])] if dynamic else shape
    inputs = [helper.make_tensor_value_info("X", tp, io_shape)]
    if _uses_residual(epilogue) and not dynamic:
        inputs.append(helper.make_tensor_value_info("R", tp, shape))
    extra = (
        [helper.make_opsetid("com.microsoft", 1)]
        if kind == "ms_nhwc" and not reference
        else None
    )
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info("Y", tp, io_shape)],
        initializers=inits,
        opset=21,
        extra_opsets=extra,
    )


# (shape, kind, groups, epilogue, dtype)
_CASES = [
    # register-resident rows, small groups
    ([1, 8, 16, 16], "in", 8, "relu", np.float32),
    ([2, 16, 32, 32], "in", 16, "add", np.float16),
    ([1, 32, 64, 64], "in", 32, "add_relu", np.float32),
    ([2, 64, 32, 32], "gn", 8, "leaky", np.float16),
    ([2, 16, 32, 32], "gn", 4, "add_leaky", np.float16),
    # register-resident rows at the split size (16K elements, many rows)
    ([1, 128, 128, 128], "in", 128, "relu", np.float32),
    ([1, 128, 128, 128], "in", 128, "add_swapped", np.float32),
    # split reduction with the finalize merged into the apply
    ([1, 32, 512, 512], "in", 32, "relu", np.float32),
    ([1, 64, 256, 256], "in", 64, "add_relu", np.float32),
    ([1, 32, 128, 128], "gn", 4, "leaky", np.float32),
    # rows that are not 16-byte multiples: one-block-per-group fallback
    ([1, 8, 7, 7], "in", 8, "relu", np.float32),
    ([2, 6, 9, 9], "in", 6, "add_relu", np.float16),
    # channels last
    ([1, 16, 16, 64], "ms_nhwc", 8, "relu", np.float16),
    ([1, 64, 64, 128], "ms_nhwc", 32, "leaky", np.float32),
]


def _case_id(case):
    shape, kind, groups, epilogue, dtype = case
    dims = "x".join(map(str, shape))
    return f"{np.dtype(dtype).name}-{kind}-{dims}-g{groups}-{epilogue}"


class TestNormEpilogue:
    @pytest.mark.parametrize("case", _CASES, ids=[_case_id(c) for c in _CASES])
    def test_norm_epilogue(self, model_runner, case):
        shape, kind, groups, epilogue, dtype = case
        seed = zlib.crc32(_case_id(case).encode())
        model = _model(shape, kind, groups, epilogue, dtype, seed)
        reference = _model(shape, kind, groups, epilogue, dtype, seed, reference=True)
        rng = np.random.default_rng(seed)
        # A per-channel offset keeps |mean| above the stddev; the epilogue then
        # sees values on both sides of zero after normalization.
        channels = shape[-1] if kind == "ms_nhwc" else shape[1]
        offset_shape = (
            [channels] if kind == "ms_nhwc" else [channels] + [1] * (len(shape) - 2)
        )
        offset = rng.uniform(-3, 3, offset_shape)
        inputs = [(rng.uniform(-1, 1, shape) + offset).astype(dtype)]
        if _uses_residual(epilogue):
            inputs.append(rng.uniform(-1, 1, shape).astype(dtype))
        actual, expected = model_runner.run_sample(
            model, inputs, reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        "epilogue,dtype",
        [("add", np.float32), ("add_relu", np.float16), ("add_leaky", np.float32)],
        ids=["float32-add", "float16-add_relu", "float32-add_leaky"],
    )
    def test_dynamic_shape_residual(self, model_runner, epilogue, dtype):
        """Add(InstanceNormalization(x), x) with symbolic N, H and W. The
        residual is the norm's own input, so its extents are the norm's."""
        shape, kind, groups = [2, 16, 32, 32], "in", 16
        seed = zlib.crc32(f"dynamic-{epilogue}".encode())
        model = _model(shape, kind, groups, epilogue, dtype, seed, dynamic=True)
        reference = _model(
            shape, kind, groups, epilogue, dtype, seed, reference=True, dynamic=True
        )
        rng = np.random.default_rng(seed)
        offset = rng.uniform(-3, 3, [shape[1], 1, 1])
        inputs = [(rng.uniform(-1, 1, shape) + offset).astype(dtype)]
        actual, expected = model_runner.run_sample(
            model, inputs, reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("epilogue", ["add", "add_leaky"])
    def test_residual_of_refined_norm_result(self, model_runner, epilogue):
        """A graph that declares the batch of X as a symbol and annotates the
        norm's result, like the residual, with its static shape. The residual
        then has the type of the norm's result but not of the norm's input,
        and the fused norm takes the two as they are."""
        shape, kind, groups, dtype = [1, 16, 32, 32], "in", 16, np.float32
        seed = zlib.crc32(f"refined-{epilogue}".encode())
        reference = _model(shape, kind, groups, epilogue, dtype, seed, reference=True)
        model = _model(shape, kind, groups, epilogue, dtype, seed)
        batch = model.graph.input[0].type.tensor_type.shape.dim[0]
        batch.ClearField("dim_value")
        batch.dim_param = "N"
        stored = {name for node in model.graph.node for name in node.output} - {"Y"}
        for name in sorted(stored):
            model.graph.value_info.append(
                helper.make_tensor_value_info(name, _TENSOR_PROTO[dtype], shape)
            )
        rng = np.random.default_rng(seed)
        offset = rng.uniform(-3, 3, [shape[1], 1, 1])
        inputs = [
            (rng.uniform(-1, 1, shape) + offset).astype(dtype),
            rng.uniform(-1, 1, shape).astype(dtype),
        ]
        actual, expected = model_runner.run_sample(
            model, inputs, reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    def test_residual_cancels_rounded_norm(self, model_runner):
        """fp16 Add(norm, r) where r cancels the norm as the fp16 tensor holds
        it. The norm is 1000 + 0.1 * z with |z| < 2, which fp16 (spacing 0.5
        at 1000) stores as exactly 1000, so the sum with r = -1000 is 0. An
        epilogue that adds r to the unrounded norm returns 0.1 * z instead."""
        shape, kind, groups, dtype = [2, 16, 32, 32], "in", 16, np.float16
        params = (np.full([16], 0.1, dtype), np.full([16], 1000.0, dtype))
        model = _model(shape, kind, groups, "add", dtype, 0, params=params)
        reference = _model(
            shape, kind, groups, "add", dtype, 0, reference=True, params=params
        )
        rng = np.random.default_rng(1593)
        inputs = [
            rng.uniform(-1, 1, shape).astype(dtype),
            np.full(shape, -1000.0, dtype),
        ]
        actual, expected = model_runner.run_sample(
            model, inputs, reference_model=reference
        )
        assert not np.any(expected[0]), "the reference must cancel exactly"
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        "source,epilogue,dtype",
        [
            ("input_nan", "relu", np.float32),
            ("residual_nan", "add_relu", np.float32),
            ("residual_nan", "add_relu", np.float16),
            ("negative_zero", "add_relu", np.float32),
            ("negative_zero", "add_relu", np.float16),
        ],
        ids=[
            "float32-input_nan",
            "float32-residual_nan",
            "float16-residual_nan",
            "float32-negative_zero",
            "float16-negative_zero",
        ],
    )
    def test_relu_matches_separate_relu(
        self, model_runner, tmp_path, source, epilogue, dtype
    ):
        """The values on which two spellings of Relu can differ: a NaN, from
        the input (the norm of a group that holds one is all NaN) or from the
        residual, and a -0 sum (scale 0 and bias -0 make the norm -0 wherever
        x is below the mean, and r is -0).

        A graph that also returns the norm keeps the Add and the Relu as
        separate ops. The fused graph must return what that graph does at
        every element, the NaN positions and the sign of zero included."""
        shape, kind, groups = [2, 8, 16, 16], "gn", 4
        seed = zlib.crc32(f"{source}-{np.dtype(dtype).name}".encode())
        rng = np.random.default_rng(seed)
        params = None
        x = rng.uniform(-1, 1, shape).astype(dtype)
        r = rng.uniform(-1, 1, shape).astype(dtype)
        if source == "input_nan":
            x[0, 2, 3, 5] = np.nan
        elif source == "residual_nan":
            r[rng.uniform(size=shape) < 0.1] = np.nan
        else:
            params = (np.zeros([shape[1]], dtype), np.full([shape[1]], -0.0, dtype))
            r = np.full(shape, -0.0, dtype)

        fused = _model(shape, kind, groups, epilogue, dtype, seed, params=params)
        separate = onnx.ModelProto()
        separate.CopyFrom(fused)
        separate.graph.output.append(
            helper.make_tensor_value_info("n", _TENSOR_PROTO[dtype], shape)
        )
        inputs = [x, r] if _uses_residual(epilogue) else [x]
        results = []
        for name, model in (("fused", fused), ("separate", separate)):
            path = tmp_path / f"{name}.onnx"
            path.write_bytes(model.SerializeToString())
            results.append(model_runner.backend.run(str(path), inputs)[0])
        actual, expected = results

        atol, rtol = _TOLERANCE[dtype]
        np.testing.assert_allclose(
            actual, expected, rtol=rtol, atol=atol, equal_nan=True
        )
        held = ~np.isnan(expected)
        assert np.array_equal(np.signbit(actual[held]), np.signbit(expected[held]))

    @pytest.mark.parametrize(
        "alpha,scale",
        [(_LEAKY_ALPHA, None), (1e-8, 32000.0)],
        ids=["slope-0.2", "slope-below-f16"],
    )
    def test_leaky_matches_separate_leaky(self, model_runner, tmp_path, alpha, scale):
        """An fp16 LeakyRelu fused into the norm gives what the separate
        hip.leaky_relu kernel gives: the product with the f32 slope, rounded
        once to fp16.

        A slope rounded to fp16 first moves about a sixth of the elements by
        one fp16 step for 0.2. The slope 1e-8 is below the fp16 range, so it
        would return -0 for every negative value. A scale of 32000 puts the
        norm where the product with the f32 slope is still an fp16 value.

        The separate LeakyRelu reads the norm this test reads, so it is held
        to the product bit for bit. The fused kernel computes the norm itself,
        and a norm on an fp16 rounding tie may land one step away from the
        separate one: the fused result may differ by one step on under 1% of
        the elements."""
        shape, kind, groups, dtype = [2, 8, 16, 16], "gn", 4, np.float16
        seed = zlib.crc32(f"leaky-{alpha}".encode())
        params = None
        if scale is not None:
            params = (np.full([shape[1]], scale, dtype), np.zeros([shape[1]], dtype))
        fused = _model(shape, kind, groups, "leaky", dtype, seed, params=params)
        for node in fused.graph.node:
            if node.op_type == "LeakyRelu":
                node.attribute[0].f = alpha
        # Returning the norm too keeps the norm and the LeakyRelu separate ops.
        separate = onnx.ModelProto()
        separate.CopyFrom(fused)
        separate.graph.output.append(
            helper.make_tensor_value_info("n", _TENSOR_PROTO[dtype], shape)
        )
        inputs = [np.random.default_rng(seed).uniform(-1, 1, shape).astype(dtype)]
        results = {}
        for name, model in (("fused", fused), ("separate", separate)):
            path = tmp_path / f"{name}.onnx"
            path.write_bytes(model.SerializeToString())
            results[name] = model_runner.backend.run(str(path), inputs)
        norm = results["separate"][1]
        with np.errstate(under="ignore"):
            negative = (norm.astype(np.float32) * np.float32(alpha)).astype(dtype)
        expected = np.where(norm < 0, negative, norm)
        assert np.any(expected[norm < 0] != 0), "the slope must not round to 0"
        assert np.array_equal(
            results["separate"][0].view(np.uint16), expected.view(np.uint16)
        ), "the separate LeakyRelu is not the f32-slope product"
        steps = _fp16_steps(results["fused"][0], expected)
        assert steps.max() <= 1, "the fused LeakyRelu is not the f32-slope product"
        assert np.count_nonzero(steps) < steps.size // 100
