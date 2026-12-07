#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""DynamicQuantizeLinear and ConvInteger.

A reduction of at most 258 accumulates in f32, which is exact for an 8-bit
dot product. A longer reduction accumulates in i32.
"""

from __future__ import annotations

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _conv_integer(x, w, x_zp, w_zp, *, stride=1, pad=0, group=1):
    x_shape = list(x.shape)
    w_shape = list(w.shape)
    out_h = (x_shape[2] + pad + pad - w_shape[2]) // stride + 1
    out_w = (x_shape[3] + pad + pad - w_shape[3]) // stride + 1
    out_shape = [x_shape[0], w_shape[0], out_h, out_w]
    x_dtype = TensorProto.INT8 if x.dtype == np.int8 else TensorProto.UINT8
    x_info = helper.make_tensor_value_info("x", x_dtype, x_shape)
    y_info = helper.make_tensor_value_info("y", TensorProto.INT32, out_shape)
    node = helper.make_node(
        "ConvInteger",
        ["x", "w", "x_zp", "w_zp"],
        ["y"],
        kernel_shape=[w_shape[2], w_shape[3]],
        strides=[stride, stride],
        pads=[pad, pad, pad, pad],
        dilations=[1, 1],
        group=group,
        auto_pad="NOTSET",
    )
    inits = [
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(np.asarray(x_zp, dtype=x.dtype), "x_zp"),
        numpy_helper.from_array(np.asarray(w_zp, dtype=w.dtype), "w_zp"),
    ]
    return make_model_from_nodes(
        [node], [x_info], [y_info], initializers=inits, opset=13
    )


def _conv_integer_1d(x, w, x_zp, w_zp, *, stride=1, pad=0, group=1):
    x_shape = list(x.shape)
    w_shape = list(w.shape)
    out_l = (x_shape[2] + pad + pad - w_shape[2]) // stride + 1
    out_shape = [x_shape[0], w_shape[0], out_l]
    x_dtype = TensorProto.INT8 if x.dtype == np.int8 else TensorProto.UINT8
    x_info = helper.make_tensor_value_info("x", x_dtype, x_shape)
    y_info = helper.make_tensor_value_info("y", TensorProto.INT32, out_shape)
    node = helper.make_node(
        "ConvInteger",
        ["x", "w", "x_zp", "w_zp"],
        ["y"],
        kernel_shape=[w_shape[2]],
        strides=[stride],
        pads=[pad, pad],
        dilations=[1],
        group=group,
        auto_pad="NOTSET",
    )
    inits = [
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(np.asarray(x_zp, dtype=x.dtype), "x_zp"),
        numpy_helper.from_array(np.asarray(w_zp, dtype=w.dtype), "w_zp"),
    ]
    return make_model_from_nodes(
        [node], [x_info], [y_info], initializers=inits, opset=13
    )


class TestDynamicQuantizeLinear:
    def test_range_through_zero(self, model_runner):
        x = np.array([[[[-1.0, 0.0], [1.0, 2.0]]]], dtype=np.float32)
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))
        outputs = [
            helper.make_tensor_value_info("y", TensorProto.UINT8, list(x.shape)),
            helper.make_tensor_value_info("y_scale", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("y_zero_point", TensorProto.UINT8, []),
        ]
        node = helper.make_node(
            "DynamicQuantizeLinear", ["x"], ["y", "y_scale", "y_zero_point"]
        )
        model = make_model_from_nodes([node], [x_info], outputs, opset=13)
        actual, expected = model_runner.run_sample(model, [x])
        actual[1:] = [
            np.asarray(a).reshape(np.asarray(e).shape)
            for a, e in zip(actual[1:], expected[1:])
        ]
        compare_outputs(actual, expected, atol=1e-6, rtol=0)

    def test_all_zero_input(self, model_runner):
        x = np.zeros((1, 1, 2, 2), dtype=np.float32)
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))
        outputs = [
            helper.make_tensor_value_info("y", TensorProto.UINT8, list(x.shape)),
            helper.make_tensor_value_info("y_scale", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("y_zero_point", TensorProto.UINT8, []),
        ]
        node = helper.make_node(
            "DynamicQuantizeLinear", ["x"], ["y", "y_scale", "y_zero_point"]
        )
        model = make_model_from_nodes([node], [x_info], outputs, opset=13)
        actual, expected = model_runner.run_sample(model, [x])
        # A scalar graph output comes back as a length-1 vector from the CPU
        # reference and as a rank-0 tensor from the EP. The value is the same.
        actual = [
            np.asarray(a).reshape(np.asarray(e).shape) for a, e in zip(actual, expected)
        ]
        compare_outputs(actual, expected, atol=0, rtol=0)
        assert float(np.asarray(actual[1]).reshape(-1)[0]) == 1.0
        assert int(np.asarray(actual[2]).reshape(-1)[0]) == 0
        assert np.all(np.asarray(actual[0]) == 0)

    # Activation-sized inputs. The scale must be (max - min) / 255 rounded once
    # and y must be round(x / scale) exactly as the reference computes them: a
    # multiply by the reciprocal moves some elements to the neighbouring step,
    # and in a quantized network every such step feeds the next layer.
    @staticmethod
    def _check_exact(model_runner, x, relu=False):
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))
        outputs = [
            helper.make_tensor_value_info("y", TensorProto.UINT8, list(x.shape)),
            helper.make_tensor_value_info("y_scale", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("y_zero_point", TensorProto.UINT8, []),
        ]
        nodes = []
        src = "x"
        if relu:
            nodes.append(helper.make_node("Relu", ["x"], ["r"]))
            src = "r"
        nodes.append(
            helper.make_node(
                "DynamicQuantizeLinear", [src], ["y", "y_scale", "y_zero_point"]
            )
        )
        model = make_model_from_nodes(nodes, [x_info], outputs, opset=13)
        actual, expected = model_runner.run_sample(model, [x])
        scale = np.asarray(actual[1]).reshape(-1)[0]
        assert scale == np.asarray(expected[1]).reshape(-1)[0]
        assert int(np.asarray(actual[2]).reshape(-1)[0]) == int(
            np.asarray(expected[2]).reshape(-1)[0]
        )
        diff = np.asarray(actual[0]).astype(np.int32) - np.asarray(expected[0]).astype(
            np.int32
        )
        assert np.count_nonzero(diff) == 0, (
            f"{np.count_nonzero(diff)} of {diff.size} elements differ"
        )

    def test_exact_range_through_zero(self, model_runner):
        rng = np.random.default_rng(1301)
        x = (rng.standard_normal((1, 64, 35, 35)) * 3.0 + 1.0).astype(np.float32)
        self._check_exact(model_runner, x)

    def test_exact_zero_point_above_127(self, model_runner):
        rng = np.random.default_rng(1302)
        x = rng.uniform(-3.0, 1.0, (1, 32, 17, 17)).astype(np.float32)
        self._check_exact(model_runner, x)

    def test_exact_after_relu(self, model_runner):
        # A Relu output takes the non-negative lowering: no min reduction and a
        # constant zero point.
        rng = np.random.default_rng(1303)
        x = (rng.standard_normal((1, 192, 35, 35)) * 2.5).astype(np.float32)
        self._check_exact(model_runner, x, relu=True)

    def test_exact_after_relu_many_spans(self, model_runner):
        # Spans whose quotient by 255 rounds differently from span * (1 / 255).
        for seed, amp in ((7, 6.37), (8, 0.913), (9, 41.3)):
            rng = np.random.default_rng(seed)
            x = (rng.standard_normal((1, 16, 33, 33)) * amp).astype(np.float32)
            self._check_exact(model_runner, x, relu=True)


class TestConvInteger:
    def test_1d(self, model_runner):
        x = np.arange(1, 1 + 2 * 9, dtype=np.uint8).reshape(1, 2, 9)
        w = np.array(
            [[[1, 2, 3], [3, 2, 1]], [[2, 1, 0], [1, 0, 2]]],
            dtype=np.int8,
        )
        model = _conv_integer_1d(x, w, np.uint8(1), np.int8(1), pad=1)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_scalar_zero_points(self, model_runner):
        x = np.full((1, 1, 2, 2), 10, dtype=np.uint8)
        w = np.full((1, 1, 1, 1), 3, dtype=np.uint8)
        model = _conv_integer(x, w, 1, 2)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_per_channel_weight_zero_point(self, model_runner):
        x = np.full((1, 1, 2, 2), 10, dtype=np.uint8)
        w = np.full((2, 1, 1, 1), 5, dtype=np.uint8)
        model = _conv_integer(x, w, 0, np.array([1, 2], dtype=np.uint8))
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_stride2(self, model_runner):
        x = np.full((1, 1, 4, 4), 2, dtype=np.uint8)
        w = np.full((1, 1, 3, 3), 1, dtype=np.uint8)
        model = _conv_integer(x, w, 0, 0, stride=2)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_int8(self, model_runner):
        x = np.full((1, 1, 2, 2), 2, dtype=np.int8)
        w = np.full((1, 1, 1, 1), 3, dtype=np.int8)
        model = _conv_integer(x, w, np.int8(0), np.int8(0))
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_wide_channels(self, model_runner):
        x = np.full((1, 259, 1, 1), 255, dtype=np.uint8)
        w = np.full((1, 259, 1, 1), 255, dtype=np.uint8)
        model = _conv_integer(x, w, np.uint8(0), np.uint8(0))
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)
        assert int(np.asarray(actual[0]).reshape(-1)[0]) == 16841475

    def test_wide_grouped_padded(self, model_runner):
        # (C/group)*kH*kW = 29*3*3 = 261, so this takes the i32 kernel.
        # Stride, pad, and two groups make a wrong spatial or group index
        # change the result. Values differ by batch, channel, and position.
        n, cin, h, w = 2, 58, 5, 5
        cout, cin_g, kh, kw = 4, 29, 3, 3
        group, stride, pad = 2, 2, 1
        x = np.empty((n, cin, h, w), dtype=np.uint8)
        for c in range(cin):
            for ih in range(h):
                for iw in range(w):
                    x[0, c, ih, iw] = (c + 3 * ih + 5 * iw) % 37
                    x[1, c, ih, iw] = (c + 7 * ih + iw) % 41
        weight = np.empty((cout, cin_g, kh, kw), dtype=np.uint8)
        for oc in range(cout):
            for ic in range(cin_g):
                for khi in range(kh):
                    for kwi in range(kw):
                        weight[oc, ic, khi, kwi] = (
                            oc + 2 * ic + 3 * khi + 5 * kwi
                        ) % 23
        model = _conv_integer(
            x,
            weight,
            np.uint8(0),
            np.uint8(0),
            stride=stride,
            pad=pad,
            group=group,
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

        got = np.asarray(actual[0])
        cout_per_group = cout // group

        def cell(batch, oc, oh, ow):
            acc = 0
            ic_base = (oc // cout_per_group) * cin_g
            for ic in range(cin_g):
                for khi in range(kh):
                    ih = oh * stride - pad + khi
                    if ih < 0 or ih >= h:
                        continue
                    for kwi in range(kw):
                        iw = ow * stride - pad + kwi
                        if iw < 0 or iw >= w:
                            continue
                        acc += int(x[batch, ic_base + ic, ih, iw]) * int(
                            weight[oc, ic, khi, kwi]
                        )
            return acc

        # Padded corner, an interior point, the other group, and the other batch.
        for batch, oc, oh, ow in (
            (0, 0, 0, 0),
            (0, 1, 1, 2),
            (0, 3, 2, 1),
            (1, 2, 0, 2),
        ):
            assert int(got[batch, oc, oh, ow]) == cell(batch, oc, oh, ow)

    # Constant weights with nonzero zero points take the folded lowering on the
    # rocMLIR path: one quant_conv, a one-channel window-sum quant_conv for the
    # weight zero point, and a compile-time correction for the input zero point
    # that varies at the padded borders. Values differ by channel and position.
    @staticmethod
    def _pattern(shape, mod, a, b, c, d, dtype=np.uint8):
        out = np.empty(shape, dtype=dtype)
        for idx in np.ndindex(*shape):
            out[idx] = (a * idx[0] + b * idx[1] + c * idx[2] + d * idx[3]) % mod
        return out

    def test_padded_nonzero_zero_points(self, model_runner):
        x = self._pattern((1, 3, 7, 6), 251, 1, 37, 11, 23)
        w = self._pattern((4, 3, 3, 3), 241, 53, 29, 7, 13)
        model = _conv_integer(x, w, np.uint8(13), np.uint8(117), pad=1)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_padded_stride2_ragged_borders(self, model_runner):
        x = self._pattern((1, 2, 8, 9), 256, 1, 91, 17, 5)
        w = self._pattern((3, 2, 3, 3), 256, 71, 19, 3, 31)
        model = _conv_integer(x, w, np.uint8(200), np.uint8(3), stride=2, pad=1)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_dynamic_quantize_then_padded_conv(self, model_runner):
        # The input zero point is a runtime value (DynamicQuantizeLinear).
        x = np.linspace(-1.5, 2.5, 3 * 9 * 9, dtype=np.float32).reshape(1, 3, 9, 9)
        w = self._pattern((5, 3, 3, 3), 233, 41, 17, 5, 11)
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))
        y_info = helper.make_tensor_value_info("y", TensorProto.INT32, [1, 5, 9, 9])
        nodes = [
            helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "zp"]),
            helper.make_node(
                "ConvInteger",
                ["q", "w", "zp", "w_zp"],
                ["y"],
                kernel_shape=[3, 3],
                strides=[1, 1],
                pads=[1, 1, 1, 1],
                dilations=[1, 1],
                group=1,
            ),
        ]
        inits = [
            numpy_helper.from_array(w, "w"),
            numpy_helper.from_array(np.asarray(120, dtype=np.uint8), "w_zp"),
        ]
        model = make_model_from_nodes(
            nodes, [x_info], [y_info], initializers=inits, opset=13
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_relu_dynamic_quantize_then_convs(self, model_runner):
        # A Relu output quantized by DynamicQuantizeLinear has zero point 0:
        # the input zero-point correction is a compile-time constant, the
        # quantized bytes feed both convolutions unchanged, and the integer
        # results must match the reference exactly. The two convs (padded 3x3
        # and 1x1) share the quantized input, as parallel branches do.
        rng = np.random.default_rng(1310)
        x = (rng.standard_normal((1, 24, 13, 13)) * 2.0).astype(np.float32)
        w3 = self._pattern((16, 24, 3, 3), 251, 37, 11, 5, 3)
        w1 = self._pattern((8, 24, 1, 1), 239, 13, 29, 0, 0)
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))
        outputs = [
            helper.make_tensor_value_info("y3", TensorProto.INT32, [1, 16, 13, 13]),
            helper.make_tensor_value_info("y1", TensorProto.INT32, [1, 8, 13, 13]),
        ]
        nodes = [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("DynamicQuantizeLinear", ["r"], ["q", "s", "zp"]),
            helper.make_node(
                "ConvInteger",
                ["q", "w3", "zp", "w3_zp"],
                ["y3"],
                kernel_shape=[3, 3],
                strides=[1, 1],
                pads=[1, 1, 1, 1],
                dilations=[1, 1],
                group=1,
            ),
            helper.make_node(
                "ConvInteger",
                ["q", "w1", "zp", "w1_zp"],
                ["y1"],
                kernel_shape=[1, 1],
                strides=[1, 1],
                pads=[0, 0, 0, 0],
                dilations=[1, 1],
                group=1,
            ),
        ]
        inits = [
            numpy_helper.from_array(w3, "w3"),
            numpy_helper.from_array(np.asarray(109, dtype=np.uint8), "w3_zp"),
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(np.asarray(141, dtype=np.uint8), "w1_zp"),
        ]
        model = make_model_from_nodes(
            nodes, [x_info], outputs, initializers=inits, opset=13
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_dequant_epilogue_rounds_like_cpu(self, model_runner):
        # ConvInteger -> Cast -> Mul(scale) -> Add(bias) -> Relu, as a quantized
        # network dequantizes every layer. Mul and Add each round (ONNX); an FMA
        # of the two rounds about a quarter of these outputs to the neighbouring
        # float, which a following DynamicQuantizeLinear can turn into a
        # different step. The rocMLIR kernel must not contract them.
        rng = np.random.default_rng(1320)
        x = rng.integers(0, 256, (1, 64, 17, 17), dtype=np.uint8)
        w = rng.integers(0, 256, (96, 64, 3, 3), dtype=np.uint8)
        bias = (rng.standard_normal((1, 96, 1, 1)) * 3).astype(np.float32)
        nodes = [
            helper.make_node(
                "ConvInteger",
                ["x", "w", "x_zp", "w_zp"],
                ["c"],
                kernel_shape=[3, 3],
                strides=[1, 1],
                pads=[1, 1, 1, 1],
                dilations=[1, 1],
                group=1,
            ),
            helper.make_node("Cast", ["c"], ["f"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["f", "s"], ["m"]),
            helper.make_node("Add", ["m", "b"], ["a"]),
            helper.make_node("Relu", ["a"], ["y"]),
        ]
        inits = [
            numpy_helper.from_array(w, "w"),
            numpy_helper.from_array(np.asarray(0, dtype=np.uint8), "x_zp"),
            numpy_helper.from_array(np.asarray(117, dtype=np.uint8), "w_zp"),
            numpy_helper.from_array(np.asarray(0.00731, dtype=np.float32), "s"),
            numpy_helper.from_array(bias, "b"),
        ]
        x_info = helper.make_tensor_value_info("x", TensorProto.UINT8, list(x.shape))
        y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 96, 17, 17])
        model = make_model_from_nodes(
            nodes, [x_info], [y_info], initializers=inits, opset=13
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)
