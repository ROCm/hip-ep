#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric verification for the Gemm op (fp16, constant weight and bias)."""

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
