#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""ONNX Gemm numeric coverage for the custom dense runtime entry."""

import re

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("trans_a,trans_b", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("bias", ["none", "scalar", "row", "column", "matrix"])
def test_gemm_transpose_bias(model_runner, dtype, trans_a, trans_b, bias):
    """Alpha/beta and every legal C broadcast survive both transpose flags."""
    m, n, k = 19, 21, 37
    a_shape = [k, m] if trans_a else [m, k]
    b_shape = [n, k] if trans_b else [k, n]
    elem_type = TensorProto.FLOAT16 if dtype == np.float16 else TensorProto.FLOAT
    rng = np.random.default_rng(519)
    a = rng.uniform(-0.25, 0.25, a_shape).astype(dtype)
    b = rng.uniform(-0.25, 0.25, b_shape).astype(dtype)
    inputs = ["A", "B"]
    initializers = [numpy_helper.from_array(b, name="B")]
    if bias != "none":
        c_shape = {"scalar": [], "row": [n], "column": [m, 1], "matrix": [m, n]}[bias]
        c = np.asarray(rng.uniform(-0.25, 0.25, c_shape), dtype=dtype)
        initializers.append(numpy_helper.from_array(c, name="C"))
        inputs.append("C")
    node = helper.make_node(
        "Gemm", inputs, ["Y"], transA=trans_a, transB=trans_b, alpha=0.75, beta=0.25
    )
    model = make_model_from_nodes(
        [node],
        [helper.make_tensor_value_info("A", elem_type, a_shape)],
        [helper.make_tensor_value_info("Y", elem_type, [m, n])],
        initializers=initializers,
    )
    actual, expected = model_runner.run_sample(model, [a], reference="cpu")
    compare_outputs(actual, expected, atol=1e-3 if dtype == np.float16 else 1e-5)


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
