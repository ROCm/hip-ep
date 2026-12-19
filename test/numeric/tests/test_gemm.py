#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric verification for the Gemm op (fp16 and fp32, constant weight, with
or without C), and for MatMul + Add, which ORT fuses into a Gemm.

No bf16 case: the MorphiZen importer maps ONNX BFLOAT16 to f32
(onnxElementTypeToMlirElementType), so a bf16 Gemm fails to compile before it
reaches wrap_gemm."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_gemm_model(row_counts: list[int], k: int, n: int):
    """Gemm nodes over one constant weight [K, N] and bias [N], one per row count."""
    tp = TensorProto.FLOAT16
    rng = np.random.default_rng(123)
    w = numpy_helper.from_array(
        rng.uniform(-0.5, 0.5, [k, n]).astype(np.float16), name="W"
    )
    b = numpy_helper.from_array(rng.uniform(-1, 1, [n]).astype(np.float16), name="B")
    inputs, outputs, nodes = [], [], []
    for i, m in enumerate(row_counts):
        inputs.append(helper.make_tensor_value_info(f"X{i}", tp, [m, k]))
        outputs.append(helper.make_tensor_value_info(f"Y{i}", tp, [m, n]))
        nodes.append(helper.make_node("Gemm", [f"X{i}", "W", "B"], [f"Y{i}"]))
    return make_model_from_nodes(nodes, inputs, outputs, initializers=[w, b])


def _linear_params(k: int, n: int, trans_b: bool = False):
    """Constant fp16 weight ([K, N], or [N, K] for transB=1) and bias [N]."""
    rng = np.random.default_rng(123)
    w = rng.uniform(-0.5, 0.5, [n, k] if trans_b else [k, n]).astype(np.float16)
    b = rng.uniform(-1, 1, [n]).astype(np.float16)
    return [numpy_helper.from_array(w, name="W"), numpy_helper.from_array(b, name="B")]


def _make_linear_gemm_model(m: int, k: int, n: int, trans_b: bool):
    """Gemm over X [M, K] with a [K, N] weight, or with [N, K] and transB=1 as
    nn.Linear exports on a 2-D input."""
    tp = TensorProto.FLOAT16
    X = helper.make_tensor_value_info("X", tp, [m, k])
    Y = helper.make_tensor_value_info("Y", tp, [m, n])
    node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"], transB=int(trans_b))
    return make_model_from_nodes(
        [node], [X], [Y], initializers=_linear_params(k, n, trans_b)
    )


def _make_matmul_add_model(m: int, k: int, n: int):
    """MatMul + Add of the bias over X [1, M, K], as nn.Linear exports on a 3-D input."""
    tp = TensorProto.FLOAT16
    X = helper.make_tensor_value_info("X", tp, [1, m, k])
    Y = helper.make_tensor_value_info("Y", tp, [1, m, n])
    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["XW"]),
        helper.make_node("Add", ["XW", "B"], ["Y"]),
    ]
    return make_model_from_nodes(nodes, [X], [Y], initializers=_linear_params(k, n))


C_SHAPES = {
    "bias": lambda m, n: [n],
    "full": lambda m, n: [m, n],
    "col": lambda m, n: [m, 1],
    "scalar": lambda m, n: [1, 1],
}


def _make_gemm_variant_model(m, k, n, dtype, c_mode, alpha, beta, trans_a):
    """Gemm over X ([K, M] with transA=1) and a constant weight [K, N], with no C
    (c_mode "none") or a constant C of C_SHAPES[c_mode]."""
    tp = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    rng = np.random.default_rng(123)
    inits = [
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, [k, n]).astype(dtype), name="W")
    ]
    inputs = ["X", "W"]
    if c_mode != "none":
        c = rng.uniform(-1, 1, C_SHAPES[c_mode](m, n)).astype(dtype)
        inits.append(numpy_helper.from_array(c, name="C"))
        inputs.append("C")
    X = helper.make_tensor_value_info("X", tp, [k, m] if trans_a else [m, k])
    Y = helper.make_tensor_value_info("Y", tp, [m, n])
    node = helper.make_node(
        "Gemm", inputs, ["Y"], alpha=alpha, beta=beta, transA=int(trans_a)
    )
    return make_model_from_nodes([node], [X], [Y], initializers=inits)


class TestGemm:
    @pytest.mark.parametrize("k,n", [(256, 384), (1152, 1024)], ids=["small", "wide"])
    def test_gemm_one_weight_several_m(self, model_runner, k, n):
        """One weight at several M in one session.

        The algo of the first M is benchmarked. An M within
        HIPDNN_EP_GEMM_FAMILY_REUSE_MAX_RATIO (4) of a benchmarked one takes
        its algo over (96, 200 and 256 from 64); one further away is
        benchmarked itself (1024 and 3).
        """
        row_counts = [64, 96, 200, 256, 1024, 3]
        model = _make_gemm_model(row_counts, k, n)

        rng = np.random.default_rng(42)
        xs = [rng.uniform(-1, 1, [m, k]).astype(np.float16) for m in row_counts]

        actual, expected = model_runner.run_sample(model, xs, reference="cpu")
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize(
        "m,k,n,trans_b",
        [
            (4352, 3072, 12288, False),  # FLUX.1 MLP up-projection
            (2048, 6144, 1536, False),  # SD3-ControlNet at 512x512
            (7296, 4304, 1152, True),  # vision projection, weight stored [N, K]
        ],
        ids=["flux1_mlp", "sd3_controlnet", "vision_proj"],
    )
    def test_gemm_transformer_shapes(self, model_runner, m, k, n, trans_b):
        """Transformer-sized Gemms, the shapes hipBLASLt's shape-ranked
        candidates were added for (enumerateGemmAlgos in gemm.cpp)."""
        model = _make_linear_gemm_model(m, k, n, trans_b)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [m, k]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)

    def test_matmul_add_fused_into_gemm(self, model_runner):
        """MatMul + Add of a bias on [1, M, K], a FLUX.1 attention projection.

        ORT's default graph optimizations fuse the pair into a Gemm before the
        EP sees the graph, so it takes the Gemm path, as transformer Linear
        layers do in real models. A bare MatMul (test_matmul.py) does not.
        """
        m, k, n = 4352, 3072, 3072
        model = _make_matmul_add_model(m, k, n)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [1, m, k]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize(
        "dtype,c_mode,alpha,beta,trans_a,n",
        [
            (np.float32, "bias", 1.0, 1.0, False, 640),
            (np.float32, "none", 1.0, 1.0, False, 704),
            (np.float32, "col", 1.0, 1.0, False, 768),
            (np.float16, "none", 1.0, 1.0, False, 832),
            (np.float16, "full", 1.0, 0.5, False, 896),
            (np.float16, "col", 1.0, 1.0, False, 960),
            (np.float16, "scalar", 1.0, 1.0, False, 1024),
            (np.float16, "bias", 1.0, 0.5, False, 1088),
            (np.float16, "bias", 0.5, 1.0, True, 1152),
        ],
        ids=[
            "f32_bias",
            "f32_no_c",
            "f32_col_c",
            "f16_no_c",
            "f16_full_c_beta",
            "f16_col_c",
            "f16_scalar_c",
            "f16_bias_beta",
            "f16_alpha_trans_a",
        ],
    )
    def test_gemm_c_and_type_paths(
        self, model_runner, dtype, c_mode, alpha, beta, trans_a, n
    ):
        """wrap_gemm's paths besides the fp16 bias epilogue: fp32; no C; a full
        [M, N] C, which hipBLASLt scales by beta itself; a C that is broadcast
        into the output first ([M, 1], [1, 1], or a bias with beta != 1); and
        alpha != 1 with transA.

        Each case has its own N, so none takes over another's algo and every
        one goes through the candidate selection.
        """
        m, k = 512, 1024
        model = _make_gemm_variant_model(m, k, n, dtype, c_mode, alpha, beta, trans_a)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [k, m] if trans_a else [m, k]).astype(dtype)

        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        tol = 1e-4 if dtype == np.float32 else 1e-3
        compare_outputs(actual, expected, atol=tol, rtol=tol)
