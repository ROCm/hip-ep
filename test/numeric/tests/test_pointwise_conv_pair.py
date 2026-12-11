#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Two Convs with nothing between them, one of them 1x1, merged into one.

hip-fold-pointwise-conv-pair multiplies the 1x1 filter into the other one at
compile time and carries its bias through
(lib/Dialect/Hip/Transforms/FoldPointwiseConvPair.cpp). The cases are a 3x3 Conv
followed by a narrowing 1x1, a 1x1 followed by an unpadded 3x3, a bias-free
1x1 followed by a padded 3x3, and a 1x1 with a bias followed by a padded
3x3, which stays two convolutions (its padding would see the bias).

The merge reads only inline or file-backed filters, and the filters here are
above the importer's default 127-byte inline threshold. Run with
`--ep-option XLNX_model_clone_external_data_threshold=1073741824` (or the
`XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD` environment variable) to exercise
the merge; without it the same graphs check the unmerged path.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(43)


def _model(dtype, shape, mid, out, k1, k2, pad1, pad2, bias1, bias2):
    """Conv(k1, pad1, bias1) -> Conv(k2, pad2, bias2), channels
    shape[1] -> mid -> out."""
    tp = np_to_onnx_type(dtype)
    n, c, h, w = shape
    inits = [
        numpy_helper.from_array(
            _RNG.uniform(-0.3, 0.3, [mid, c, k1, k1]).astype(dtype), "W1"
        ),
        numpy_helper.from_array(
            _RNG.uniform(-0.3, 0.3, [out, mid, k2, k2]).astype(dtype), "W2"
        ),
    ]
    in1, in2 = ["X", "W1"], ["T", "W2"]
    if bias1:
        inits.append(
            numpy_helper.from_array(_RNG.uniform(-0.5, 0.5, [mid]).astype(dtype), "B1")
        )
        in1.append("B1")
    if bias2:
        inits.append(
            numpy_helper.from_array(_RNG.uniform(-0.5, 0.5, [out]).astype(dtype), "B2")
        )
        in2.append("B2")
    nodes = [
        helper.make_node("Conv", in1, ["T"], kernel_shape=[k1, k1], pads=[pad1] * 4),
        helper.make_node("Conv", in2, ["Y"], kernel_shape=[k2, k2], pads=[pad2] * 4),
    ]
    h2 = h + 2 * pad1 - k1 + 1 + 2 * pad2 - k2 + 1
    w2 = w + 2 * pad1 - k1 + 1 + 2 * pad2 - k2 + 1
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("Y", tp, [n, out, h2, w2])],
        initializers=inits,
        opset=13,
    )


CASES = [
    # 3x3 (32 -> 64, pad 1) then 1x1 (64 -> 8): merged.
    pytest.param([1, 32, 20, 20], 64, 8, 3, 1, 1, 0, True, True, id="kxk_then_1x1"),
    # 1x1 (16 -> 64) then 3x3 (64 -> 8) without padding: merged.
    pytest.param([2, 16, 18, 18], 64, 8, 1, 3, 0, 0, True, True, id="1x1_then_kxk"),
    # A bias-free 1x1 then a padded 3x3: merged.
    pytest.param(
        [1, 16, 16, 16], 64, 8, 1, 3, 0, 1, False, True, id="1x1_no_bias_then_padded"
    ),
    # A 1x1 with a bias then a padded 3x3: kept.
    pytest.param(
        [1, 16, 16, 16], 64, 8, 1, 3, 0, 1, True, False, id="1x1_bias_then_padded"
    ),
]


class TestPointwiseConvPair:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("shape,mid,out,k1,k2,pad1,pad2,bias1,bias2", CASES)
    def test_pair(
        self, model_runner, dtype, shape, mid, out, k1, k2, pad1, pad2, bias1, bias2
    ):
        model = _model(dtype, shape, mid, out, k1, k2, pad1, pad2, bias1, bias2)
        x = _RNG.uniform(-1.0, 1.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        tol = 1e-4 if dtype == np.float32 else 3e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)
