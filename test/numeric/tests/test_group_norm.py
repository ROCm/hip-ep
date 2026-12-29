#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for com.microsoft GroupNorm.

The kernel reduces groups of at least 16K elements in a split (stats,
finalize, apply) and smaller ones in one block per group. These shapes cover
both paths in both layouts: odd channels per group, G = 1, a group wider
than one thread block, and Stable Diffusion VAE sizes.

ORT CPU has no GroupNorm kernel, so the reference is an equivalent graph of
standard ops computed in fp32: Reshape to (N, G, -1), InstanceNormalization,
Reshape back, then the per-channel affine and the optional SiLU.
"""

import zlib

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import fp64_normalize_last_axis, make_model_from_nodes

_TENSOR_PROTO = {
    np.float16: TensorProto.FLOAT16,
    np.float32: TensorProto.FLOAT,
}

_EPSILON = 1e-5


def _affine(channels: int, dtype, seed: int):
    rng = np.random.default_rng(seed)
    gamma = rng.uniform(0.5, 1.5, [channels]).astype(dtype)
    beta = rng.uniform(-0.5, 0.5, [channels]).astype(dtype)
    return gamma, beta


def _group_affine(groups: int, dtype, seed: int):
    """A scale and a bias per group, as InstanceNormalization takes them."""
    rng = np.random.default_rng(seed + 1)
    scale = rng.uniform(0.5, 2.0, [groups]).astype(dtype)
    bias = rng.uniform(-1.0, 1.0, [groups]).astype(dtype)
    return scale, bias


def _group_norm_model(
    shape, groups, channels_last, activation, dtype, seed, param_dtype=None
):
    channels = shape[-1] if channels_last else shape[1]
    p_dtype = dtype if param_dtype is None else param_dtype
    gamma, beta = _affine(channels, p_dtype, seed)
    tp = _TENSOR_PROTO[dtype]
    node = helper.make_node(
        "GroupNorm",
        ["X", "gamma", "beta"],
        ["Y"],
        domain="com.microsoft",
        groups=groups,
        epsilon=_EPSILON,
        activation=activation,
        channels_last=channels_last,
    )
    return make_model_from_nodes(
        [node],
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("Y", tp, shape)],
        initializers=[
            numpy_helper.from_array(gamma, name="gamma"),
            numpy_helper.from_array(beta, name="beta"),
        ],
        extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
    )


def _reference_model(
    shape,
    groups,
    channels_last,
    activation,
    dtype,
    seed,
    compute=np.float32,
    group_affine=False,
    param_dtype=None,
):
    """The same GroupNorm from ops ORT CPU implements, in *compute* precision
    (fp32 through InstanceNormalization, or fp64 from primitives). With
    *group_affine* the InstanceNormalization scales and shifts each group
    (fp32 only)."""
    rank = len(shape)
    channels = shape[-1] if channels_last else shape[1]
    p_dtype = dtype if param_dtype is None else param_dtype
    gamma, beta = _affine(channels, p_dtype, seed)
    nchw = [shape[0], shape[-1], *shape[1:-1]] if channels_last else list(shape)
    affine_shape = [channels] + [1] * (rank - 2)
    tp = _TENSOR_PROTO[dtype]
    fp64 = compute == np.float64

    inits = [
        numpy_helper.from_array(np.array([0, groups, -1], np.int64), "grouped"),
        numpy_helper.from_array(np.array(nchw, np.int64), "nchw"),
        numpy_helper.from_array(gamma.astype(compute).reshape(affine_shape), "gamma"),
        numpy_helper.from_array(beta.astype(compute).reshape(affine_shape), "beta"),
    ]
    to = TensorProto.DOUBLE if fp64 else TensorProto.FLOAT
    nodes = [helper.make_node("Cast", ["X"], ["xf"], to=to)]
    cur = "xf"
    if channels_last:
        to_first = [0, rank - 1, *range(1, rank - 1)]
        nodes.append(helper.make_node("Transpose", [cur], ["xt"], perm=to_first))
        cur = "xt"
    nodes.append(helper.make_node("Reshape", [cur, "grouped"], ["xg"]))
    if fp64:
        norm_nodes, norm_inits = fp64_normalize_last_axis("xg", "ng", _EPSILON)
        nodes += norm_nodes
        inits += norm_inits
    else:
        scale, bias = np.ones([groups], np.float32), np.zeros([groups], np.float32)
        if group_affine:
            scale, bias = (
                v.astype(np.float32) for v in _group_affine(groups, dtype, seed)
            )
        inits += [
            numpy_helper.from_array(scale, "ones"),
            numpy_helper.from_array(bias, "zeros"),
        ]
        nodes.append(
            helper.make_node(
                "InstanceNormalization",
                ["xg", "ones", "zeros"],
                ["ng"],
                epsilon=_EPSILON,
            )
        )
    nodes += [
        helper.make_node("Reshape", ["ng", "nchw"], ["nr"]),
        helper.make_node("Mul", ["nr", "gamma"], ["scaled"]),
        helper.make_node("Add", ["scaled", "beta"], ["yf"]),
    ]
    cur = "yf"
    if activation:
        nodes += [
            helper.make_node("Sigmoid", [cur], ["sig"]),
            helper.make_node("Mul", [cur, "sig"], ["silu"]),
        ]
        cur = "silu"
    if channels_last:
        to_last = [0, *range(2, rank), 1]
        nodes.append(helper.make_node("Transpose", [cur], ["yl"], perm=to_last))
        cur = "yl"
    nodes.append(helper.make_node("Cast", [cur], ["Y"], to=tp))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("Y", tp, shape)],
        initializers=inits,
    )


def _group_normalization_model(shape, groups, dtype, seed):
    """ONNX GroupNormalization-21 (per-channel scale and bias), NCHW."""
    gamma, beta = _affine(shape[1], dtype, seed)
    tp = _TENSOR_PROTO[dtype]
    node = helper.make_node(
        "GroupNormalization",
        ["X", "scale", "bias"],
        ["Y"],
        num_groups=groups,
        epsilon=_EPSILON,
    )
    return make_model_from_nodes(
        [node],
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("Y", tp, shape)],
        initializers=[
            numpy_helper.from_array(gamma, name="scale"),
            numpy_helper.from_array(beta, name="bias"),
        ],
        opset=21,
    )


def _decomposed_model(shape, groups, activation, dtype, seed, group_affine=False):
    """GroupNorm as exporters without GroupNormalization spell it, in *dtype*:
    Reshape [0, G, -1] -> InstanceNormalization(1, 0) -> Reshape(Shape(X))
    -> Mul gamma -> Add beta (-> x * Sigmoid(x)). With *group_affine* the
    InstanceNormalization has a scale and a bias per group instead of 1 and 0."""
    channels = shape[1]
    gamma, beta = _affine(channels, dtype, seed)
    affine_shape = [channels] + [1] * (len(shape) - 2)
    tp = _TENSOR_PROTO[dtype]
    scale, bias = np.ones([groups], dtype), np.zeros([groups], dtype)
    if group_affine:
        scale, bias = _group_affine(groups, dtype, seed)
    inits = [
        numpy_helper.from_array(np.array([0, groups, -1], np.int64), "grouped"),
        numpy_helper.from_array(scale, "ones"),
        numpy_helper.from_array(bias, "zeros"),
        numpy_helper.from_array(gamma.reshape(affine_shape), "gamma"),
        numpy_helper.from_array(beta.reshape(affine_shape), "beta"),
    ]
    nodes = [
        helper.make_node("Reshape", ["X", "grouped"], ["xg"]),
        helper.make_node(
            "InstanceNormalization", ["xg", "ones", "zeros"], ["ng"], epsilon=_EPSILON
        ),
        helper.make_node("Shape", ["X"], ["xshape"]),
        helper.make_node("Reshape", ["ng", "xshape"], ["nr"]),
        helper.make_node("Mul", ["nr", "gamma"], ["scaled"]),
        helper.make_node("Add", ["scaled", "beta"], ["Y" if not activation else "z"]),
    ]
    if activation:
        nodes += [
            helper.make_node("Sigmoid", ["z"], ["sig"]),
            helper.make_node("Mul", ["z", "sig"], ["Y"]),
        ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("Y", tp, shape)],
        initializers=inits,
    )


def _native_tail_model(shape, groups, activation, dtype, seed, form):
    """onnx.GroupNormalization with the ops that follow it, in *dtype*:

    - "per_group": the opset-18 schema, a scale and a bias per group (ones
      and zeros) -> Mul gamma -> Add beta (-> x * Sigmoid(x));
    - "per_group_affine": the same with other per-group values;
    - "per_channel": opset 21, ones and zeros per channel, then the same tail;
    - "silu": opset 21 with gamma and beta as its scale and bias, then
      x * Sigmoid(x) only.
    """
    channels = shape[1]
    gamma, beta = _affine(channels, dtype, seed)
    affine_shape = [channels] + [1] * (len(shape) - 2)
    tp = _TENSOR_PROTO[dtype]
    per_group = form in ("per_group", "per_group_affine")
    if form == "silu":
        assert activation
        scale, bias = gamma, beta
    elif form == "per_group_affine":
        scale, bias = _group_affine(groups, dtype, seed)
    else:
        length = groups if per_group else channels
        scale, bias = np.ones([length], dtype), np.zeros([length], dtype)
    inits = [
        numpy_helper.from_array(scale, "scale"),
        numpy_helper.from_array(bias, "bias"),
    ]
    nodes = [
        helper.make_node(
            "GroupNormalization",
            ["X", "scale", "bias"],
            ["n"],
            num_groups=groups,
            epsilon=_EPSILON,
        )
    ]
    last = "n"
    if form != "silu":
        inits += [
            numpy_helper.from_array(gamma.reshape(affine_shape), "gamma"),
            numpy_helper.from_array(beta.reshape(affine_shape), "beta"),
        ]
        nodes += [
            helper.make_node("Mul", ["n", "gamma"], ["scaled"]),
            helper.make_node("Add", ["scaled", "beta"], ["z"]),
        ]
        last = "z"
    if activation:
        nodes += [
            helper.make_node("Sigmoid", [last], ["sig"]),
            helper.make_node("Mul", [last, "sig"], ["y"]),
        ]
    nodes[-1].output[0] = "Y"
    # The ONNX checker rejects the opset-18 schema as deprecated, though ONNX
    # Runtime loads it; an extra opset makes the helper skip the checker.
    extra = [helper.make_opsetid("com.microsoft", 1)] if per_group else None
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("Y", tp, shape)],
        initializers=inits,
        opset=18 if per_group else 21,
        extra_opsets=extra,
    )


_TOLERANCE = {np.float16: (4e-3, 4e-3), np.float32: (1e-4, 1e-4)}

# (shape, groups, channels_last, activation, dtype)
_CASES = [
    # small groups: one block per group
    ([1, 8, 4, 4], 4, 0, 0, np.float32),
    ([2, 8, 4, 4], 4, 0, 1, np.float32),
    ([1, 4, 4, 8], 4, 1, 0, np.float32),
    ([1, 8, 4, 4], 2, 0, 1, np.float16),
    ([1, 8, 8, 64], 32, 1, 1, np.float16),
    ([2, 64, 8, 8], 32, 0, 0, np.float16),
    # split reduction, channels last
    ([1, 64, 64, 512], 32, 1, 1, np.float16),
    ([2, 48, 48, 320], 32, 1, 0, np.float16),
    ([1, 64, 64, 40], 8, 1, 1, np.float32),
    ([1, 8, 8, 4096], 1, 1, 0, np.float16),
    # split reduction, channels first
    ([1, 512, 64, 64], 32, 0, 1, np.float16),
    ([2, 128, 31, 31], 1, 0, 0, np.float32),
    ([1, 40, 64, 64], 8, 0, 1, np.float32),
    # Stable Diffusion VAE decoder, fp32 I/O
    ([1, 96, 96, 512], 32, 1, 1, np.float32),
    ([1, 512, 96, 96], 32, 0, 1, np.float32),
]


def _case_id(case):
    shape, groups, channels_last, activation, dtype = case
    layout = "nhwc" if channels_last else "nchw"
    dims = "x".join(map(str, shape))
    return f"{np.dtype(dtype).name}-{layout}-{dims}-g{groups}-silu{activation}"


class TestGroupNorm:
    @pytest.mark.parametrize("case", _CASES, ids=[_case_id(c) for c in _CASES])
    def test_group_norm(self, model_runner, case):
        shape, groups, channels_last, activation, dtype = case
        seed = zlib.crc32(_case_id(case).encode())
        model = _group_norm_model(shape, groups, channels_last, activation, dtype, seed)
        reference = _reference_model(
            shape, groups, channels_last, activation, dtype, seed
        )
        rng = np.random.default_rng(seed)
        # An offset per channel keeps |mean| well above the stddev.
        channels = shape[-1] if channels_last else shape[1]
        offset_shape = (
            [channels] if channels_last else [channels] + [1] * (len(shape) - 2)
        )
        offset = rng.uniform(-3, 3, offset_shape)
        x = (rng.uniform(-1, 1, shape) + offset).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    # com.microsoft GroupNorm with fp16 X and fp32 gamma/beta (as used by
    # FP16 Stable Diffusion UNet/VAE): covers fused/row, split NHWC, and
    # split NCHW paths.
    @pytest.mark.parametrize(
        "case",
        [
            ([1, 8, 4, 4], 2, 0, 1, np.float16),
            ([1, 8, 8, 64], 32, 1, 1, np.float16),
            ([1, 64, 64, 512], 32, 1, 1, np.float16),
            ([1, 512, 64, 64], 32, 0, 1, np.float16),
        ],
        ids=_case_id,
    )
    def test_group_norm_f16_fp32_params(self, model_runner, case):
        shape, groups, channels_last, activation, dtype = case
        seed = zlib.crc32(f"fp32params-{_case_id(case)}".encode())
        model = _group_norm_model(
            shape,
            groups,
            channels_last,
            activation,
            dtype,
            seed,
            param_dtype=np.float32,
        )
        reference = _reference_model(
            shape,
            groups,
            channels_last,
            activation,
            dtype,
            seed,
            param_dtype=np.float32,
        )
        rng = np.random.default_rng(seed)
        channels = shape[-1] if channels_last else shape[1]
        offset_shape = (
            [channels] if channels_last else [channels] + [1] * (len(shape) - 2)
        )
        offset = rng.uniform(-3, 3, offset_shape)
        x = (rng.uniform(-1, 1, shape) + offset).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    # |mean| / stddev near 260 with sparse outliers: E[x^2] - mean^2 in fp32
    # would miss the tolerance by about 7x on these inputs. The reference is
    # fp64, since ORT CPU's fp32 mean of such long rows is itself off by more
    # than the tolerance.
    @pytest.mark.parametrize(
        "case",
        [
            ([2, 64, 8, 8], 32, 0, 0, np.float32),
            ([1, 64, 64, 512], 32, 1, 0, np.float32),
            ([1, 512, 64, 64], 32, 0, 1, np.float32),
        ],
        ids=_case_id,
    )
    def test_group_norm_large_offset(self, model_runner, case):
        shape, groups, channels_last, activation, dtype = case
        seed = zlib.crc32(_case_id(case).encode())
        model = _group_norm_model(shape, groups, channels_last, activation, dtype, seed)
        reference = _reference_model(
            shape, groups, channels_last, activation, dtype, seed, compute=np.float64
        )
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1, 1, shape) + 200.0
        x.flat[::61] += 4.0
        actual, expected = model_runner.run_sample(
            model, [x.astype(dtype)], reference_model=reference
        )
        compare_outputs(actual, expected, atol=2e-4, rtol=2e-4)

    def test_group_norm_outlier_first_partial_mean(self, model_runner):
        shape = [1, 32, 128, 128]
        groups = 32
        seed = zlib.crc32(b"group_norm_outlier_first_partial_mean")
        model = _group_norm_model(shape, groups, 0, 0, np.float32, seed)
        reference = _reference_model(
            shape, groups, 0, 0, np.float32, seed, compute=np.float64
        )
        x = np.zeros(shape, dtype=np.float32)
        x[0, 0, 0, 0] = 1e8
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        compare_outputs(actual, expected, atol=2e-4, rtol=2e-4)

    # ONNX GroupNormalization-21 lowers to the same kernel, NCHW.
    @pytest.mark.parametrize(
        "case",
        [
            ([2, 64, 8, 8], 32, 0, 0, np.float32),
            ([1, 320, 32, 32], 32, 0, 0, np.float16),
            ([1, 128, 128, 128], 32, 0, 0, np.float32),
        ],
        ids=_case_id,
    )
    def test_group_normalization(self, model_runner, case):
        shape, groups, channels_last, activation, dtype = case
        seed = zlib.crc32(_case_id(case).encode())
        model = _group_normalization_model(shape, groups, dtype, seed)
        reference = _reference_model(
            shape, groups, channels_last, activation, dtype, seed
        )
        rng = np.random.default_rng(seed)
        x = (rng.uniform(-1, 1, shape) + 1.5).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    # The exported Reshape + InstanceNormalization + Mul/Add (+ SiLU) chain
    # fuses to one GroupNorm; results must match the unfused reference.
    @pytest.mark.parametrize(
        "case",
        [
            ([2, 64, 8, 8], 32, 0, 1, np.float32),
            ([1, 128, 64, 64], 32, 0, 0, np.float16),
            ([1, 256, 96, 96], 32, 0, 1, np.float16),
        ],
        ids=_case_id,
    )
    def test_group_norm_decomposition(self, model_runner, case):
        shape, groups, channels_last, activation, dtype = case
        seed = zlib.crc32(_case_id(case).encode())
        model = _decomposed_model(shape, groups, activation, dtype, seed)
        reference = _reference_model(
            shape, groups, channels_last, activation, dtype, seed
        )
        rng = np.random.default_rng(seed)
        x = (rng.uniform(-1, 1, shape) + 1.5).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    # The same chain with an InstanceNormalization that scales and shifts each
    # group. The per-group affine is folded into the per-channel scale and
    # bias of the one GroupNorm when gamma and beta are inline constants (the
    # first three cases). Larger initializers reach the compiler by address:
    # then the GroupNorm carries the per-group affine and the Mul/Add stay
    # (fourth case), or, when the per-group scale itself is by address, the
    # chain stays as it is (fifth case).
    @pytest.mark.parametrize(
        "case",
        [
            ([1, 12, 5, 7], 4, 0, 0, np.float32),
            ([2, 24, 8, 8], 4, 0, 1, np.float32),
            ([1, 48, 32, 32], 16, 0, 1, np.float16),
            ([1, 128, 64, 64], 32, 0, 0, np.float16),
            ([2, 64, 8, 8], 32, 0, 1, np.float32),
        ],
        ids=_case_id,
    )
    def test_group_norm_decomposition_group_affine(self, model_runner, case):
        shape, groups, channels_last, activation, dtype = case
        seed = zlib.crc32(_case_id(case).encode())
        model = _decomposed_model(
            shape, groups, activation, dtype, seed, group_affine=True
        )
        reference = _reference_model(
            shape, groups, channels_last, activation, dtype, seed, group_affine=True
        )
        rng = np.random.default_rng(seed)
        x = (rng.uniform(-1, 1, shape) + 1.5).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    # onnx.GroupNormalization with the per-channel Mul and Add and the SiLU
    # that follow it is one GroupNorm. The opset-18 schema (a scale and a
    # bias per group) has no other conversion, so those models compile only
    # through the fusion. With ones and zeros the gamma and beta may reach
    # the compiler by address (third case); other per-group values are folded
    # into inline gamma and beta (fourth and fifth). The opset-21 schema
    # joins the tail the same way (sixth), and with a scale and bias of its
    # own takes the SiLU alone (seventh).
    @pytest.mark.parametrize(
        "case,form",
        [
            (([1, 8, 16, 16], 4, 0, 1, np.float32), "per_group"),
            (([2, 32, 8, 8], 8, 0, 0, np.float16), "per_group"),
            (([1, 128, 32, 32], 32, 0, 1, np.float16), "per_group"),
            (([1, 12, 5, 7], 4, 0, 0, np.float32), "per_group_affine"),
            (([2, 24, 8, 8], 4, 0, 1, np.float32), "per_group_affine"),
            (([1, 16, 12, 12], 4, 0, 1, np.float16), "per_channel"),
            (([1, 320, 32, 32], 32, 0, 1, np.float16), "silu"),
        ],
        ids=lambda v: v if isinstance(v, str) else _case_id(v),
    )
    def test_group_normalization_tail(self, model_runner, case, form):
        shape, groups, channels_last, activation, dtype = case
        seed = zlib.crc32(_case_id(case).encode())
        model = _native_tail_model(shape, groups, activation, dtype, seed, form)
        reference = _reference_model(
            shape,
            groups,
            channels_last,
            activation,
            dtype,
            seed,
            group_affine=form == "per_group_affine",
        )
        rng = np.random.default_rng(seed)
        x = (rng.uniform(-1, 1, shape) + 1.5).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        atol, rtol = _TOLERANCE[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)
