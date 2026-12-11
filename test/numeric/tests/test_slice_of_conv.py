#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Slice of a Conv result, folded into the Conv.

hip-fold-slice-into-conv makes the convolution compute only the outputs the
slice reads (lib/Dialect/Hip/Transforms/FoldSliceIntoConv.cpp): an output-channel
slice slices the filter and bias, a spatial crop convolves a crop of the
input with recomputed pads, and a step joins the stride. A crop that keeps
most of the outputs stays as written.

A channel slice reads the filter at compile time, and the filters here are
above the importer's default 127-byte inline threshold. Run with
`--ep-option XLNX_model_clone_external_data_threshold=1073741824` (or the
`XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD` environment variable) to exercise
the channel slices; the spatial cases fold either way.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(35)


def _model(dtype, shape, out_channels, kernel, pad, starts, ends, steps):
    """Conv(kernel, pad, bias) -> Slice(starts, ends, steps) on axes 1, 2, 3."""
    tp = np_to_onnx_type(dtype)
    n, c, h, w = shape
    inits = [
        numpy_helper.from_array(
            _RNG.uniform(-0.3, 0.3, [out_channels, c, kernel, kernel]).astype(dtype),
            "W",
        ),
        numpy_helper.from_array(
            _RNG.uniform(-0.5, 0.5, [out_channels]).astype(dtype), "B"
        ),
        numpy_helper.from_array(np.array(starts, np.int64), "starts"),
        numpy_helper.from_array(np.array(ends, np.int64), "ends"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array(steps, np.int64), "steps"),
    ]
    nodes = [
        helper.make_node(
            "Conv",
            ["X", "W", "B"],
            ["Y"],
            kernel_shape=[kernel, kernel],
            pads=[pad] * 4,
        ),
        helper.make_node("Slice", ["Y", "starts", "ends", "axes", "steps"], ["S"]),
    ]
    full = [out_channels, h + 2 * pad - kernel + 1, w + 2 * pad - kernel + 1]
    out = [n] + [
        len(range(s, min(e, f), t)) for s, e, f, t in zip(starts, ends, full, steps)
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("S", tp, out)],
        initializers=inits,
        opset=13,
    )


CASES = [
    # Output channels 3, 5, ..., 17 of 24.
    pytest.param(
        [1, 8, 12, 12], 24, 3, 1, [3, 0, 0], [18, 12, 12], [2, 1, 1], id="channels"
    ),
    # A quarter of the output positions, off-center.
    pytest.param([2, 4, 32, 24], 8, 3, 1, [0, 5, 0], [8, 21, 12], [1, 1, 1], id="crop"),
    # Every second position: the step joins the stride.
    pytest.param(
        [1, 4, 30, 30], 8, 3, 1, [0, 0, 1], [8, 30, 30], [1, 2, 2], id="strided"
    ),
    # Channels and a crop at the border of a 5x5 conv.
    pytest.param(
        [1, 6, 20, 20],
        16,
        5,
        2,
        [4, 12, 0],
        [12, 20, 10],
        [1, 1, 1],
        id="channels_and_crop",
    ),
    # Most of the outputs: kept as written.
    pytest.param(
        [1, 4, 16, 16], 8, 3, 1, [0, 1, 1], [8, 15, 15], [1, 1, 1], id="small_crop"
    ),
]


class TestSliceOfConv:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("shape,out_channels,kernel,pad,starts,ends,steps", CASES)
    def test_slice(
        self, model_runner, dtype, shape, out_channels, kernel, pad, starts, ends, steps
    ):
        model = _model(dtype, shape, out_channels, kernel, pad, starts, ends, steps)
        x = _RNG.uniform(-1.0, 1.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        tol = 1e-4 if dtype == np.float32 else 2e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)
