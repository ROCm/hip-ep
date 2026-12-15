#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for the Conv operation, focused on grouped / depthwise convolution.

The MIOpen weight descriptor must use the per-group input-channel count
(input_c / group), not input_c. For group == 1 the two are equal, but for
grouped (1 < group < C) and depthwise (group == C) convolutions, using input_c
describes the wrong filter shape and produces silently incorrect results. These
tests exercise all three regimes against the ORT CPU reference.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_conv_model(
    in_c: int,
    out_c: int,
    group: int,
    k: int = 3,
    spatial: int = 8,
    seed: int = 7,
    batch: int = 1,
    width: int | None = None,
):
    """Build an fp16 2D Conv model with weight+bias initializers.

    input:   [batch, in_c, spatial, width] f16  (width defaults to spatial)
    weights: [out_c, in_c // group, k, k] f16  (initializer)
    bias:    [out_c] f16                        (initializer)
    output:  [batch, out_c, spatial, width] f16 (stride 1, pad k//2 keeps size)
    """
    assert in_c % group == 0 and out_c % group == 0
    pad = k // 2
    width = spatial if width is None else width

    inp = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT16, [batch, in_c, spatial, width]
    )
    out = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT16, [batch, out_c, spatial, width]
    )

    rng = np.random.default_rng(seed)
    w = rng.uniform(-0.1, 0.1, [out_c, in_c // group, k, k]).astype(np.float16)
    b = rng.uniform(-0.1, 0.1, [out_c]).astype(np.float16)
    w_init = numpy_helper.from_array(w, name="weight")
    b_init = numpy_helper.from_array(b, name="bias")

    node = helper.make_node(
        "Conv",
        ["input", "weight", "bias"],
        ["output"],
        group=group,
        kernel_shape=[k, k],
        strides=[1, 1],
        pads=[pad, pad, pad, pad],
        dilations=[1, 1],
    )
    return make_model_from_nodes([node], [inp], [out], initializers=[w_init, b_init])


class TestConv:
    @pytest.mark.parametrize(
        "in_c,out_c,group",
        [
            (4, 8, 1),  # standard conv (group=1: input_c/group == input_c)
            (8, 16, 2),  # grouped conv (intermediate group)
            (8, 16, 4),  # grouped conv (intermediate group)
            (8, 8, 8),  # depthwise conv (group == channels)
            (16, 16, 16),  # depthwise conv
        ],
    )
    def test_conv_grouped(self, model_runner, in_c, out_c, group):
        """Conv across group regimes; weights are [out_c, in_c/group, k, k].

        Regression guard: using input_c instead of input_c/group for the MIOpen
        weight descriptor yields uncorrelated output (cosine ~0) for group > 1.
        """
        model = _make_conv_model(in_c, out_c, group)

        rng = np.random.default_rng(123)
        x = rng.uniform(-1.0, 1.0, [1, in_c, 8, 8]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "batch,in_c,out_c,height,width",
        [
            (2, 128, 128, 8, 8),  # two images per 8x8 tile
            (1, 128, 128, 8, 8),  # one image, an 8x8 tile of its own
            (1, 128, 1280, 8, 8),  # one image, SD-turbo's 8x8 channel count
            (2, 128, 64, 20, 8),  # 8x8 tiles down the map, ragged last row
            (1, 128, 96, 24, 8),  # one image, three 8x8 tiles down the map
            (2, 128, 64, 4, 8),  # map shorter than the 8x8 tile
            (3, 256, 200, 8, 8),  # odd batch, ragged output-channel block
            (2, 256, 128, 16, 16),  # one 16x16 tile
            (1, 128, 136, 24, 24),  # 16x8 tiles, ragged rows
            (2, 160, 96, 40, 40),  # 16x8 tiles, 40 not a multiple of 16
            (2, 128, 64, 8, 48),  # 16x16 tile taller than the map
            (1, 128, 64, 20, 64),  # ragged 8x32 strips
        ],
    )
    def test_conv3x3_window(self, model_runner, batch, in_c, out_c, height, width):
        """3x3 same-size convs on the specialised window kernel's tile shapes."""
        model = _make_conv_model(
            in_c, out_c, 1, spatial=height, batch=batch, width=width
        )

        rng = np.random.default_rng(123)
        x = rng.uniform(-1.0, 1.0, [batch, in_c, height, width]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_conv3d_temporal(self, model_runner):
        """Rank-5 NCDHW conv: depth kernel 3, spatial kernel 1x1, pad 1 on D.

        Output depth stays 6:
        (6 + 1 + 1 - (3 - 1) - 1) / 1 + 1 = 6.
        """
        depth, height, width = 6, 4, 4
        channels = 4
        inp = helper.make_tensor_value_info(
            "input", TensorProto.FLOAT16, [1, channels, depth, height, width]
        )
        out = helper.make_tensor_value_info(
            "output", TensorProto.FLOAT16, [1, channels, depth, height, width]
        )
        rng = np.random.default_rng(7)
        w = rng.uniform(-0.1, 0.1, [channels, channels, 3, 1, 1]).astype(np.float16)
        b = rng.uniform(-0.1, 0.1, [channels]).astype(np.float16)
        node = helper.make_node(
            "Conv",
            ["input", "weight", "bias"],
            ["output"],
            group=1,
            kernel_shape=[3, 1, 1],
            strides=[1, 1, 1],
            pads=[1, 0, 0, 1, 0, 0],
            dilations=[1, 1, 1],
        )
        model = make_model_from_nodes(
            [node],
            [inp],
            [out],
            initializers=[
                numpy_helper.from_array(w, name="weight"),
                numpy_helper.from_array(b, name="bias"),
            ],
        )
        x = rng.uniform(-1.0, 1.0, [1, channels, depth, height, width]).astype(
            np.float16
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)
