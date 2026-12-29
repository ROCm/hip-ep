#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric verification for the Gemm op.

fp16 with a constant weight and bias, and fp32 with dynamic result extents.
"""

import re

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_gemm_model(row_counts: list[int], k: int, n: int, seed: int = 123):
    """Gemm nodes over one constant weight [K, N] and bias [N], one per row count."""
    tp = TensorProto.FLOAT16
    rng = np.random.default_rng(seed)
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


def _make_dynamic_gemm_model(a_shape, b_shape, y_shape, trans_a, trans_b, bias_n):
    """One fp32 Gemm whose A and B are graph inputs, so either can be dynamic.

    ``bias_n`` is the length of a constant bias, or None for no bias.
    """
    tp = TensorProto.FLOAT
    inputs = [
        helper.make_tensor_value_info("A", tp, a_shape),
        helper.make_tensor_value_info("B", tp, b_shape),
    ]
    names, initializers = ["A", "B"], []
    if bias_n is not None:
        bias = np.random.default_rng(5).uniform(-1, 1, [bias_n]).astype(np.float32)
        initializers.append(numpy_helper.from_array(bias, name="C"))
        names.append("C")
    node = helper.make_node("Gemm", names, ["Y"], transA=trans_a, transB=trans_b)
    output = helper.make_tensor_value_info("Y", tp, y_shape)
    return make_model_from_nodes([node], inputs, [output], initializers=initializers)


class TestGemm:
    # Each case gives the run-time A and B shapes. The result is
    # [rows(A'), columns(B')], so its dynamic extent has to be read from the
    # operand and dim that carry it: A's dim 1 under transA, and B for the
    # columns. Every case runs with the extent both below and above K, so a
    # destination sized from A's dim at the same position is wrong either way.
    @pytest.mark.parametrize(
        "a_decl,b_decl,y_decl,trans_a,trans_b,bias_n,a_shape,b_shape",
        [
            ([5, "m"], [5, 3], ["m", 3], 1, 0, 3, (5, 2), (5, 3)),
            ([5, "m"], [5, 3], ["m", 3], 1, 0, 3, (5, 9), (5, 3)),
            ([4, 6], [6, "n"], [4, "n"], 0, 0, None, (4, 6), (6, 3)),
            ([4, 6], [6, "n"], [4, "n"], 0, 0, None, (4, 6), (6, 8)),
            (["m", 6], ["n", 6], ["m", "n"], 0, 1, None, (2, 6), (3, 6)),
            (["m", 6], ["n", 6], ["m", "n"], 0, 1, None, (9, 6), (8, 6)),
        ],
        ids=[
            "transA_rows_below_k",
            "transA_rows_above_k",
            "columns_below_k",
            "columns_above_k",
            "transB_rows_columns_below_k",
            "transB_rows_columns_above_k",
        ],
    )
    def test_gemm_dynamic_extents(
        self,
        model_runner,
        a_decl,
        b_decl,
        y_decl,
        trans_a,
        trans_b,
        bias_n,
        a_shape,
        b_shape,
    ):
        model = _make_dynamic_gemm_model(
            a_decl, b_decl, y_decl, trans_a, trans_b, bias_n
        )
        rng = np.random.default_rng(11)
        a = rng.uniform(-1, 1, a_shape).astype(np.float32)
        b = rng.uniform(-1, 1, b_shape).astype(np.float32)

        actual, expected = model_runner.run_sample(model, [a, b])
        rows = a_shape[1] if trans_a else a_shape[0]
        columns = b_shape[0] if trans_b else b_shape[1]
        assert actual[0].shape == (rows, columns)
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-4)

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

    def test_gemm_lut_row(self, model_runner, monkeypatch, capfd):
        """An SD 1.5 row of the committed wrap_gemm LUT.

        The tables are lib/Runtime/Kernels/hip/autotune/hipblaslt_gemm/lut.

        On a GPU and hipBLASLt build a table was measured on, the problem
        takes the table's algo ("[GEMM_LUT] hit") and matches the CPU. With
        HIPDNN_EP_GEMM_LUT=0 it is selected as before: no lookup, same result.
        Skips where no table applies. The switches are read once per compiled
        model, so the second run uses another model (another weight seed).
        """
        m, k, n = 8192, 320, 320
        monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
        monkeypatch.setenv("HIPDNN_EP_GEMM_LUT_LOG", "1")
        rng = np.random.default_rng(7)
        x = rng.uniform(-1, 1, [m, k]).astype(np.float16)

        capfd.readouterr()
        actual, expected = model_runner.run_sample(
            _make_gemm_model([m], k, n), [x], name="gemm_lut_row_on", reference="cpu"
        )
        err = capfd.readouterr().err
        if "table of" not in err:
            pytest.skip(
                "no wrap_gemm LUT applies to this GPU and hipBLASLt: "
                + (re.findall(r"\[GEMM_LUT\].*", err) or ["no [GEMM_LUT] line"])[0]
            )
        assert re.search(
            rf"\[GEMM_LUT\] hit M={m} N={n} K={k} transA=0 transB=0 typeCode=0 bias=1 ",
            err,
        ), err
        compare_outputs(actual, expected, atol=1e-3)

        monkeypatch.setenv("HIPDNN_EP_GEMM_LUT", "0")
        capfd.readouterr()
        actual, expected = model_runner.run_sample(
            _make_gemm_model([m], k, n, seed=321),
            [x],
            name="gemm_lut_row_off",
            reference="cpu",
        )
        err = capfd.readouterr().err
        assert "[GEMM_LUT]" not in err, err
        compare_outputs(actual, expected, atol=1e-3)
