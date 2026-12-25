#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""DynamicQuantizeLinear, high-rank Q/DQ and ConvInteger.

A reduction of at most 258 accumulates in f32, which is exact for an 8-bit
dot product. A longer reduction accumulates in i32.

A static ConvInteger lowers to hip.quant_conv, which only the rocMLIR flow
compiles, so TestConvInteger runs there (the rocmlir_flow fixture).
"""

from __future__ import annotations

import numpy as np
import pytest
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


class TestHighRankQdq:
    @pytest.mark.parametrize(
        "shape,axis,block_size",
        [
            ((1,) + (2,) * 8, 0, 0),
            ((2,) * 9, -2, 0),
            ((2,) * 4 + (7,) + (2,) * 4, 4, 3),
            ((1,) * 8 + (8,), -1, 8),
        ],
    )
    def test_parameter_index(self, model_runner, shape, axis, block_size):
        # A length-one scale is per-tensor. The other cases exercise a
        # per-axis scale and a partial last block with nontrivial strides
        # on both sides of the axis. Vary the parameters across the tensor.
        params = [shape[axis]]
        if block_size:
            params = list(shape)
            params[axis] = (shape[axis] + block_size - 1) // block_size
        x = (np.arange(np.prod(shape), dtype=np.float32) % 17 - 8).reshape(shape)
        x *= 0.26
        i = np.arange(np.prod(params)).reshape(params)
        s = np.exp2(i % 4 - 3).astype(np.float32)
        z = (i % 13 + 100).astype(np.uint8)
        inputs = [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, list(shape)),
            helper.make_tensor_value_info("s", TensorProto.FLOAT, params),
            helper.make_tensor_value_info("z", TensorProto.UINT8, params),
        ]
        attrs = {"axis": axis, "block_size": block_size}
        nodes = [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], **attrs),
            helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"], **attrs),
        ]
        outputs = [
            helper.make_tensor_value_info("q", TensorProto.UINT8, list(shape)),
            helper.make_tensor_value_info("y", TensorProto.FLOAT, list(shape)),
        ]
        model = make_model_from_nodes(nodes, inputs, outputs, opset=21)
        actual, expected = model_runner.run_sample(model, [x, s, z])
        compare_outputs(actual, expected, atol=0, rtol=0)


class TestDynamicQuantizeLinear:
    @pytest.mark.parametrize(
        "prefix_shape,dequantize",
        [((2, 3), False), ((2,) * 8, False), ((2,) * 8, True)],
    )
    def test_refined_reshape_input(self, model_runner, prefix_shape, dequantize):
        # Reshape recovers the final extent while the quantized output still
        # has a symbolic dimension there. Rank nine also exercises the
        # per-tensor path beyond the kernel's coordinate array capacity.
        prefix = [f"d{i}" for i in range(len(prefix_shape))]
        x = np.arange(np.prod(prefix_shape) * 8, dtype=np.float32) % 18 - 7
        x = x.reshape(*prefix_shape, 2, 4)
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [*prefix, 2, 4])
        outputs = [
            helper.make_tensor_value_info("y", TensorProto.UINT8, [*prefix, "K"]),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("zp", TensorProto.UINT8, []),
        ]
        nodes = [
            helper.make_node("Shape", ["x"], ["dims"]),
            helper.make_node("Gather", ["dims", "indices"], ["prefix"]),
            helper.make_node("Concat", ["prefix", "width"], ["target"], axis=0),
            helper.make_node("Reshape", ["x", "target"], ["flat"]),
            helper.make_node("DynamicQuantizeLinear", ["flat"], ["y", "scale", "zp"]),
        ]
        if dequantize:
            nodes.append(
                helper.make_node("DequantizeLinear", ["y", "scale", "zp"], ["f"])
            )
            outputs.append(
                helper.make_tensor_value_info("f", TensorProto.FLOAT, [*prefix, "K"])
            )
        inits = [
            numpy_helper.from_array(np.arange(len(prefix), dtype=np.int64), "indices"),
            numpy_helper.from_array(np.array([8], np.int64), "width"),
        ]
        model = make_model_from_nodes(nodes, [x_info], outputs, initializers=inits)
        actual, expected = model_runner.run_sample(model, [x])
        actual[1:3] = [
            np.asarray(a).reshape(np.asarray(e).shape)
            for a, e in zip(actual[1:3], expected[1:3])
        ]
        compare_outputs(actual, expected, atol=1e-6, rtol=0)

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


@pytest.mark.usefixtures("rocmlir_flow")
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
