#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A space-to-depth in front of a Conv, folded into the Conv's filter.

hip-fold-space-to-depth-into-conv turns Conv(k, s, p) of a block-r
space-to-depth of x into a Conv of x with kernel r*k, stride r*s and pads
r*p, the filter taps moved to the phase that each input channel reads
(lib/Dialect/Hip/Transforms/FoldSpaceToDepthIntoConv.cpp). The cases are a
YOLOv5 Focus layer (four strided Slices and a Concat), an ONNX SpaceToDepth,
the phases in another order, and a block of 4.

The fold reads only inline or file-backed filters, and the filters here are
above the importer's default 127-byte inline threshold. Run with
`--ep-option XLNX_model_clone_external_data_threshold=1073741824` (or the
`XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD` environment variable) to exercise
the fold; without it the same graphs check the unfolded path.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(44)

# The phase (row, column offset) of each slice of a YOLOv5 Focus layer.
FOCUS_ORDER = [(0, 0), (1, 0), (0, 1), (1, 1)]


def _model(dtype, shape, out_channels, kernel, stride, pad, form, block, order):
    """Conv(kernel, stride, pad, bias) of a block-`block` space-to-depth of x,
    written as strided Slices and a Concat in `order` ("slices") or as an
    ONNX SpaceToDepth ("op")."""
    tp = np_to_onnx_type(dtype)
    n, c, h, w = shape
    in_channels = c * block * block
    inits = [
        numpy_helper.from_array(
            _RNG.uniform(-0.3, 0.3, [out_channels, in_channels, kernel, kernel]).astype(
                dtype
            ),
            "W",
        ),
        numpy_helper.from_array(
            _RNG.uniform(-0.5, 0.5, [out_channels]).astype(dtype), "B"
        ),
    ]
    nodes = []
    if form == "op":
        nodes.append(helper.make_node("SpaceToDepth", ["X"], ["S"], blocksize=block))
    else:
        inits += [
            numpy_helper.from_array(np.array([h, w], np.int64), "ends"),
            numpy_helper.from_array(np.array([2, 3], np.int64), "axes"),
            numpy_helper.from_array(np.array([block, block], np.int64), "steps"),
        ]
        names = []
        for i, (dy, dx) in enumerate(order):
            inits.append(
                numpy_helper.from_array(np.array([dy, dx], np.int64), f"start{i}")
            )
            nodes.append(
                helper.make_node(
                    "Slice", ["X", f"start{i}", "ends", "axes", "steps"], [f"P{i}"]
                )
            )
            names.append(f"P{i}")
        nodes.append(helper.make_node("Concat", names, ["S"], axis=1))
    nodes.append(
        helper.make_node(
            "Conv",
            ["S", "W", "B"],
            ["Y"],
            kernel_shape=[kernel, kernel],
            strides=[stride, stride],
            pads=[pad] * 4,
        )
    )
    oh = (h // block + 2 * pad - kernel) // stride + 1
    ow = (w // block + 2 * pad - kernel) // stride + 1
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", tp, shape)],
        [helper.make_tensor_value_info("Y", tp, [n, out_channels, oh, ow])],
        initializers=inits,
        opset=13,
    )


CASES = [
    # YOLOv5 Focus: 3 channels, 3x3 conv with pad 1 (a 6x6 / 2 conv of x).
    pytest.param([1, 3, 64, 64], 32, 3, 1, 1, "slices", 2, FOCUS_ORDER, id="focus"),
    # The phases in another order, a batch of two and a stride of 2.
    pytest.param(
        [2, 4, 32, 48],
        16,
        3,
        2,
        1,
        "slices",
        2,
        [(1, 1), (0, 0), (0, 1), (1, 0)],
        id="reordered_stride2",
    ),
    # ONNX SpaceToDepth, block 2 and block 4.
    pytest.param([1, 3, 40, 40], 24, 3, 1, 1, "op", 2, None, id="space_to_depth"),
    pytest.param([1, 2, 32, 32], 8, 1, 1, 0, "op", 4, None, id="space_to_depth_b4"),
]


class TestSpaceToDepthConv:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize(
        "shape,out_channels,kernel,stride,pad,form,block,order", CASES
    )
    def test_conv(
        self,
        model_runner,
        dtype,
        shape,
        out_channels,
        kernel,
        stride,
        pad,
        form,
        block,
        order,
    ):
        model = _model(
            dtype, shape, out_channels, kernel, stride, pad, form, block, order
        )
        x = _RNG.uniform(-1.0, 1.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        tol = 1e-4 if dtype == np.float32 else 2e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)
