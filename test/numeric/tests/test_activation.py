#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for activation / unary operations: Sigmoid, Tanh, Sqrt, Reciprocal,
Softplus, Swish, com.microsoft QuickGelu, and fused SwiGLU."""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

SEQ_LENS = [1, 128]
INTERMEDIATE = 14336

# Shapes used by the chunk_opt prefill/decode models.  Sqrt/Reciprocal
# are paired with the per-head L2-norm chain (16 heads) and Softplus is
# used in the 32-channel gating chain.
CHUNK_OPT_SEQ_LENS = [1, 128]
CHUNK_OPT_HEADS = 16
CHUNK_OPT_GATE_CH = 32


def _make_unary_model(op_type: str, dtype, shape: list[int], opset: int = 17, **attrs):
    """Build a single-input unary ONNX model."""
    tp = np_to_onnx_type(dtype)
    X = helper.make_tensor_value_info("X", tp, shape)
    Y = helper.make_tensor_value_info("Y", tp, shape)
    node = helper.make_node(op_type, ["X"], ["Y"], **attrs)
    return make_model_from_nodes([node], [X], [Y], opset=opset)


class TestSigmoid:
    @pytest.mark.parametrize(
        "dtype,shape",
        [
            (np.float16, [1, 10]),
            (np.float16, [4, 256]),
        ],
    )
    def test_sigmoid(self, model_runner, dtype, shape):
        model = _make_unary_model("Sigmoid", dtype, shape)

        rng = np.random.default_rng(42)
        x = rng.uniform(-5, 5, shape).astype(dtype)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_sigmoid_llama_shape(self, model_runner, seq_len):
        """Sigmoid with shapes matching Llama MLP gate activation."""
        shape = [1, seq_len, INTERMEDIATE]
        model = _make_unary_model("Sigmoid", np.float16, shape)

        rng = np.random.default_rng(42)
        x = rng.uniform(-5, 5, shape).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)


class TestTanh:
    @pytest.mark.parametrize(
        "dtype,shape",
        [
            (np.float16, [1, 10]),
            (np.float16, [4, 256]),
        ],
    )
    def test_tanh(self, model_runner, dtype, shape):
        model = _make_unary_model("Tanh", dtype, shape)

        rng = np.random.default_rng(42)
        x = rng.uniform(-5, 5, shape).astype(dtype)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)


class TestSqrt:
    """Sqrt as used in the per-head L2-norm chain of chunk_opt models:
    Sqrt(SumSq + eps) -> per-head scale.  Operates on strictly positive
    fp16 inputs, so we sample from a positive distribution to mirror the
    runtime input domain."""

    @pytest.mark.parametrize(
        "dtype,shape",
        [
            (np.float16, [1, 10]),
            (np.float32, [4, 256]),
        ],
    )
    def test_sqrt(self, model_runner, dtype, shape):
        model = _make_unary_model("Sqrt", dtype, shape)

        rng = np.random.default_rng(7)
        # Strictly positive to match Sqrt's mathematical domain.
        x = rng.uniform(1e-3, 10.0, shape).astype(dtype)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize("seq_len", CHUNK_OPT_SEQ_LENS)
    def test_sqrt_chunk_opt_l2norm_shape(self, model_runner, seq_len):
        """fp16 Sqrt over the per-head L2-norm tensor: [1, S, 16, 1].

        Driven by chunk_opt prefill/decode (60 occurrences each).
        """
        shape = [1, seq_len, CHUNK_OPT_HEADS, 1]
        model = _make_unary_model("Sqrt", np.float16, shape)

        rng = np.random.default_rng(11)
        # Magnitudes resembling SumSq + eps over a hidden dim of ~128.
        x = rng.uniform(0.1, 50.0, shape).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-2)


class TestReciprocal:
    """Reciprocal as used downstream of Sqrt in the L2-norm chain:
    1 / Sqrt(SumSq + eps).  Inputs are strictly positive fp16."""

    @pytest.mark.parametrize(
        "dtype,shape",
        [
            (np.float16, [1, 10]),
            (np.float32, [4, 256]),
        ],
    )
    def test_reciprocal(self, model_runner, dtype, shape):
        model = _make_unary_model("Reciprocal", dtype, shape)

        rng = np.random.default_rng(13)
        # Stay clear of zero to avoid Inf/NaN that would defeat allclose.
        x = rng.uniform(0.1, 10.0, shape).astype(dtype)
        sign = rng.choice([-1.0, 1.0], shape).astype(dtype)
        x = x * sign

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize("seq_len", CHUNK_OPT_SEQ_LENS)
    def test_reciprocal_chunk_opt_l2norm_shape(self, model_runner, seq_len):
        """fp16 Reciprocal over the per-head L2-norm scale: [1, S, 16, 1].

        Driven by chunk_opt prefill/decode (60 occurrences each).
        """
        shape = [1, seq_len, CHUNK_OPT_HEADS, 1]
        model = _make_unary_model("Reciprocal", np.float16, shape)

        rng = np.random.default_rng(17)
        # Positive only: the actual runtime feeds Sqrt(...) here.
        x = rng.uniform(0.5, 20.0, shape).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        # fp16 Reciprocal has visible relative error for small inputs;
        # relax atol slightly while keeping rtol tight.
        compare_outputs(actual, expected, atol=5e-3, rtol=1e-2)


class TestSoftplus:
    """Softplus(x) = ln(1 + exp(x)).  Used in the 32-channel gating
    chain of chunk_opt models (30 occurrences per graph)."""

    @pytest.mark.parametrize(
        "dtype,shape",
        [
            (np.float32, [1, 10]),
            (np.float32, [4, 256]),
            (np.float16, [1, 10]),
            (np.float16, [4, 256]),
        ],
    )
    def test_softplus(self, model_runner, dtype, shape):
        model = _make_unary_model("Softplus", dtype, shape)

        rng = np.random.default_rng(19)
        x = rng.uniform(-5, 5, shape).astype(dtype)

        actual, expected = model_runner.run_sample(model, [x])
        atol = 1e-3 if dtype == np.float16 else 1e-4
        compare_outputs(actual, expected, atol=atol)

    @pytest.mark.parametrize("seq_len", CHUNK_OPT_SEQ_LENS)
    def test_softplus_chunk_opt_gate_shape(self, model_runner, seq_len):
        """fp32 Softplus over the gating tensor: [1, S, 32].

        Driven by chunk_opt prefill/decode (30 occurrences each).
        """
        shape = [1, seq_len, CHUNK_OPT_GATE_CH]
        model = _make_unary_model("Softplus", np.float32, shape)

        rng = np.random.default_rng(23)
        x = rng.uniform(-5, 5, shape).astype(np.float32)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-4)


class TestSwish:
    """Swish(x) = x * sigmoid(alpha * x), introduced in ONNX opset 24."""

    @pytest.mark.parametrize(
        "dtype,alpha,atol,rtol",
        [
            (np.float16, None, 2e-3, 2e-3),
            (np.float16, 0.5, 2e-3, 2e-3),
            (np.float32, -0.25, 1e-5, 1e-5),
            (np.float64, 2.0, 1e-12, 1e-12),
        ],
    )
    def test_swish(self, model_runner, dtype, alpha, atol, rtol):
        attrs = {} if alpha is None else {"alpha": alpha}
        model = _make_unary_model("Swish", dtype, [4, 17], opset=24, **attrs)

        rng = np.random.default_rng(29)
        x = rng.uniform(-8, 8, [4, 17]).astype(dtype)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=atol, rtol=rtol)


class TestHardSwish:
    """HardSwish(x) = x * max(0, min(1, x/6 + 0.5)), the MobileNetV3 h-swish
    gate. ONNX opset 14. The inputs span both clamp regions: below -3 the gate
    is 0, above 3 it is 1."""

    @pytest.mark.parametrize("shape", [[1, 16, 14, 14], [4, 17]])
    def test_hard_swish_f32(self, model_runner, shape):
        model = _make_unary_model("HardSwish", np.float32, shape, opset=14)

        rng = np.random.default_rng(37)
        x = rng.uniform(-8, 8, shape).astype(np.float32)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("shape", [[1, 16, 14, 14], [4, 17]])
    def test_hard_swish_in_graph_f32(self, model_runner, shape):
        """HardSwish fed by an Add and feeding a Mul, the shape it takes inside
        a MobileNetV3 block. The single-node cases above do not exercise this:
        a lone HardSwish takes a path that already worked, while a multi-node
        graph only partitions onto the EP once HardSwish has a lowering."""
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, shape)
        B = helper.make_tensor_value_info("B", TensorProto.FLOAT, shape)
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, shape)
        nodes = [
            helper.make_node("Add", ["X", "B"], ["a"]),
            helper.make_node("HardSwish", ["a"], ["b"]),
            helper.make_node("Mul", ["b", "X"], ["Y"]),
        ]
        model = make_model_from_nodes(nodes, [X, B], [Y], opset=14)

        rng = np.random.default_rng(43)
        x = rng.uniform(-8, 8, shape).astype(np.float32)
        b = rng.uniform(-2, 2, shape).astype(np.float32)

        actual, expected = model_runner.run_sample(model, [x, b])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    def test_hard_swish_f16(self, model_runner):
        """The reference widens to f32 and casts back. ORT CPU's HardSwish
        kernel is float-only, so an f16 graph has no CPU reference of its own."""
        shape = [1, 16, 14, 14]
        model = _make_unary_model("HardSwish", np.float16, shape, opset=14)

        to_f32 = helper.make_node("Cast", ["X"], ["x32"], to=TensorProto.FLOAT)
        swish = helper.make_node("HardSwish", ["x32"], ["y32"])
        to_f16 = helper.make_node("Cast", ["y32"], ["Y"], to=TensorProto.FLOAT16)
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT16, shape)
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, shape)
        reference = make_model_from_nodes([to_f32, swish, to_f16], [X], [Y], opset=14)

        rng = np.random.default_rng(41)
        x = rng.uniform(-8, 8, shape).astype(np.float16)

        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        compare_outputs(actual, expected, atol=1e-3, rtol=4e-3)


class TestElu:
    """Elu(x) = x for x >= 0, alpha * (exp(x) - 1) otherwise (alpha default 1.0).

    The range reaches x = 12 so exp(x) overflows f16 (65504): the result must
    still be x, because exp is only selected for x < 0.
    """

    @pytest.mark.parametrize(
        "dtype,alpha,atol,rtol",
        [
            (np.float16, None, 2e-3, 2e-3),
            (np.float16, 0.5, 2e-3, 2e-3),
            (np.float32, None, 1e-5, 1e-5),
            (np.float32, 1.7, 1e-5, 1e-5),
        ],
    )
    def test_elu(self, model_runner, dtype, alpha, atol, rtol):
        attrs = {} if alpha is None else {"alpha": alpha}
        model = _make_unary_model("Elu", dtype, [4, 17], **attrs)

        rng = np.random.default_rng(31)
        x = rng.uniform(-8, 12, [4, 17]).astype(dtype)
        x[0, :3] = 0.0  # x == 0 takes the x branch: 0, not alpha * (1 - 1)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    def test_elu_f16_near_zero_and_large_alpha(self, model_runner):
        """f16 negative branch runs in f32 so near-zero negative inputs do not
        round exp(x) to 1 (returning 0) and an f32 alpha beyond f16 max does
        not round to inf when the final product fits in f16."""
        near_zero = np.array(
            [[-1e-4, -2e-4, -5e-4, -1e-3, -2e-3, 0.0, 1e-4, 12.0]],
            dtype=np.float16,
        )
        model_default = _make_unary_model("Elu", np.float16, list(near_zero.shape))
        actual, expected = model_runner.run_sample(model_default, [near_zero])
        compare_outputs(actual, expected, atol=1e-6, rtol=2e-3)

        large_alpha_x = np.array(
            [[-1e-4, -2e-4, -5e-4, -1e-3, -5e-3, -0.1, 0.0, 1.0]],
            dtype=np.float16,
        )
        model_large_alpha = _make_unary_model(
            "Elu", np.float16, list(large_alpha_x.shape), alpha=1e5
        )
        actual, expected = model_runner.run_sample(model_large_alpha, [large_alpha_x])
        compare_outputs(actual, expected, atol=1e-1, rtol=2e-3)

    @pytest.mark.parametrize("alpha", [1.0, 1e8], ids=["alpha1", "alpha1e8"])
    def test_elu_f32_near_zero_expm1_reference(self, model_runner, alpha):
        """f32 near-zero negative inputs must not suffer exp(x) - 1 cancellation
        (e.g. exp(-1e-8) rounding to 1 and giving 0 with alpha = 1e8). Compare
        against an independent float64 expm1 reference."""
        x = np.array(
            [
                [
                    -np.finfo(np.float32).smallest_subnormal,
                    -1e-20,
                    -1e-12,
                    -1e-8,
                    -2e-8,
                    -1e-7,
                    -1e-5,
                    -0.5,
                    0.0,
                    1e-8,
                    12.0,
                ]
            ],
            dtype=np.float32,
        )
        model = _make_unary_model("Elu", np.float32, list(x.shape), alpha=alpha)
        actual, _ = model_runner.run_sample(model, [x])
        x64 = x.astype(np.float64)
        expected = np.where(x64 < 0.0, alpha * np.expm1(x64), x64).astype(np.float32)
        compare_outputs(actual, [expected], atol=0.0, rtol=1e-5)


def _make_quick_gelu_model(dtype, shape: list[int], alpha=None):
    """com.microsoft.QuickGelu: y = x * sigmoid(alpha * x), alpha default 1.702."""
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("X", tp, shape)
    y = helper.make_tensor_value_info("Y", tp, shape)
    attrs = {} if alpha is None else {"alpha": float(alpha)}
    node = helper.make_node("QuickGelu", ["X"], ["Y"], domain="com.microsoft", **attrs)
    return make_model_from_nodes(
        [node], [x], [y], extra_opsets=[helper.make_opsetid("com.microsoft", 1)]
    )


class TestMicrosoftQuickGelu:
    """com.microsoft.QuickGelu lowers to hip.swish."""

    @pytest.mark.parametrize(
        "dtype,alpha,atol,rtol",
        [
            (np.float16, None, 2e-3, 2e-3),
            (np.float16, 1.702, 2e-3, 2e-3),
            (np.float32, 0.5, 1e-5, 1e-5),
        ],
    )
    def test_quick_gelu(self, model_runner, dtype, alpha, atol, rtol):
        model = _make_quick_gelu_model(dtype, [4, 17], alpha)
        rng = np.random.default_rng(31)
        x = rng.uniform(-8, 8, [4, 17]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=atol, rtol=rtol)


class TestSwiGluFusion:
    """Llama export pattern: (gate * sigmoid(gate)) * up."""

    @pytest.mark.parametrize(
        "dtype,shape,atol,rtol",
        [
            (np.float16, [2, 17], 3e-3, 3e-3),
            (np.float32, [2, 17], 1e-5, 1e-5),
            (np.float32, [2, 16], 1e-5, 1e-5),
            (np.float16, [1, 1, INTERMEDIATE], 3e-3, 3e-3),
        ],
    )
    def test_swiglu_export_pattern(self, model_runner, dtype, shape, atol, rtol):
        tp = np_to_onnx_type(dtype)
        gate_info = helper.make_tensor_value_info("gate", tp, shape)
        up_info = helper.make_tensor_value_info("up", tp, shape)
        output_info = helper.make_tensor_value_info("output", tp, shape)
        nodes = [
            helper.make_node("Sigmoid", ["gate"], ["sigmoid"]),
            helper.make_node("Mul", ["gate", "sigmoid"], ["activated"]),
            helper.make_node("Mul", ["activated", "up"], ["output"]),
        ]
        model = make_model_from_nodes(nodes, [gate_info, up_info], [output_info])
        # ONNX 1.19+ emits IR v14, while the current ORT release accepts v13.
        model.ir_version = min(model.ir_version, 13)

        rng = np.random.default_rng(31)
        gate = rng.uniform(-8, 8, shape).astype(dtype)
        up = rng.uniform(-3, 3, shape).astype(dtype)

        actual, expected = model_runner.run_sample(model, [gate, up])
        compare_outputs(actual, expected, atol=atol, rtol=rtol)
