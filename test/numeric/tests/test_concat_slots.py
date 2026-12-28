#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric checks for channel concats written in place (hip-forward-concat-slots).

A batch-1 channel concat lets the producers write straight into the concat
buffer, readers of a concat input read the concat buffer, and a dense block
(each concat repeats the previous one's inputs and appends one more) shares
one buffer for the whole block. Batch 2 makes every slot strided, so the
same graphs keep their copies and act as the baseline.

The rewrite only applies when the convs go through rocMLIR, so run with
HIPDNN_EP_ROCMLIR=1; without it the same graphs check the MIOpen path.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_DTYPES = [np.float32, np.float16]
_TOL = {np.float32: 1e-3, np.float16: 2e-2}


class _Graph:
    def __init__(self, dtype, seed):
        self.dtype = dtype
        self.rng = np.random.default_rng(seed)
        self.nodes = []
        self.inits = []

    def conv(self, x, in_c, out_c, k=3, relu=False):
        name = f"t{len(self.nodes)}"
        bound = 1.0 / np.sqrt(in_c * k * k)
        w = self.rng.uniform(-bound, bound, [out_c, in_c, k, k]).astype(self.dtype)
        b = self.rng.uniform(-0.1, 0.1, [out_c]).astype(self.dtype)
        self.inits += [
            numpy_helper.from_array(w, name=f"{name}_w"),
            numpy_helper.from_array(b, name=f"{name}_b"),
        ]
        pad = k // 2
        self.nodes.append(
            helper.make_node(
                "Conv",
                [x, f"{name}_w", f"{name}_b"],
                [name],
                kernel_shape=[k, k],
                pads=[pad] * 4,
            )
        )
        if not relu:
            return name
        return self.op("Relu", [name])

    def op(self, op_type, inputs, **attrs):
        name = f"t{len(self.nodes)}"
        self.nodes.append(helper.make_node(op_type, inputs, [name], **attrs))
        return name

    def const(self, value):
        name = f"c{len(self.inits)}"
        self.inits.append(numpy_helper.from_array(np.asarray(value), name=name))
        return name

    def model(self, inputs, outputs):
        tp = np_to_onnx_type(self.dtype)
        ins = [helper.make_tensor_value_info(n, tp, s) for n, s in inputs]
        outs = [helper.make_tensor_value_info(n, tp, s) for n, s in outputs]
        return make_model_from_nodes(self.nodes, ins, outs, initializers=self.inits)


def _rename_output(g, old, new):
    for node in g.nodes:
        node.output[:] = [new if o == old else o for o in node.output]
        node.input[:] = [new if i == old else i for i in node.input]


def _dense_block_model(dtype, batch, nf=8, gc=4, spatial=16, seed=3):
    """ESRGAN-style residual dense block.

    x  = conv(input)
    c1 = relu(conv([x]))           c2 = relu(conv([x, c1]))
    c3 = relu(conv([x, c1, c2]))   c4 = relu(conv([x, c1, c2, c3]))
    y  = conv([x, c1, c2, c3, c4]) * 0.2 + x
    """
    g = _Graph(dtype, seed)
    x = g.conv("input", nf, nf)
    feats = [x]
    channels = nf
    for _ in range(4):
        src = feats[0] if len(feats) == 1 else g.op("Concat", feats, axis=1)
        feats.append(g.conv(src, channels, gc, relu=True))
        channels += gc
    cat = g.op("Concat", feats, axis=1)
    y = g.conv(cat, channels, nf)
    scaled = g.op("Mul", [y, g.const(np.array(0.2, dtype=dtype))])
    out = g.op("Add", [scaled, x])
    _rename_output(g, out, "output")
    shape = [batch, nf, spatial, spatial]
    return g.model([("input", shape)], [("output", shape)])


def _resize_slot_model(dtype, c=4, spatial=8, seed=5):
    """concat([resize(a), conv(b)]) read by a conv, with a skip reader of conv(b)."""
    g = _Graph(dtype, seed)
    up = g.op(
        "Resize",
        ["a", "", g.const(np.array([1, 1, 2, 2], dtype=np.float32))],
        mode="nearest",
    )
    side = g.conv("b", c, c)
    cat = g.op("Concat", [up, side], axis=1)
    y = g.conv(cat, 2 * c, c)
    skip = g.op("Add", [side, "b"])
    _rename_output(g, y, "output")
    _rename_output(g, skip, "skip")
    big = [1, c, 2 * spatial, 2 * spatial]
    return g.model(
        [("a", [1, c, spatial, spatial]), ("b", big)],
        [("output", big), ("skip", big)],
    )


def _concat_output_model(dtype, c=4, spatial=16, seed=9):
    """The concat itself is a graph output, and one input is read again later."""
    g = _Graph(dtype, seed)
    left = g.conv("input", c, c, relu=True)
    right = g.conv("input", c, c)
    cat = g.op("Concat", [left, right], axis=1)
    tail = g.conv(left, c, c)
    _rename_output(g, cat, "concat")
    _rename_output(g, tail, "tail")
    shape = [1, c, spatial, spatial]
    return g.model(
        [("input", shape)],
        [("concat", [1, 2 * c, spatial, spatial]), ("tail", shape)],
    )


def _misaligned_slot_model(dtype, c=4, lead=5, side=3, spatial=15, seed=19):
    """concat([conv -> 5 ch, conv -> 3 ch]) on 15x15, with a skip reader.

    The second slot starts 5 * 225 elements in: byte 2250 for fp16 and 4500
    for fp32, neither a multiple of 16, so that input keeps its copy.
    """
    g = _Graph(dtype, seed)
    first = g.conv("input", c, lead, relu=True)
    second = g.conv("input", c, side)
    cat = g.op("Concat", [first, second], axis=1)
    y = g.conv(cat, lead + side, c)
    skip = g.op("Add", [second, g.const(np.array(1.0, dtype=dtype))])
    _rename_output(g, y, "output")
    _rename_output(g, skip, "skip")
    shape = [1, c, spatial, spatial]
    return g.model(
        [("input", shape)],
        [("output", shape), ("skip", [1, side, spatial, spatial])],
    )


def _cropped_upsample_model(dtype, c=8, height=6, width=7, levels=2, seed=37):
    """A thf-gnet style decoder: ConvTranspose k=4, s=2, pads 1 into a concat.

    up    = leaky(ConvTranspose(deep, k=4, s=2, p=1))   [1, c, 2h, 2w]
    out   = leaky(conv(concat([up, skip])))

    The ConvTranspose becomes a depth-to-space conv over [h + 1, w + 1] whose
    output drops a one-pixel border before the concat; the kernel stores the
    cropped result straight into its slot. Two levels chain the pattern, and
    the odd width puts the crop off any vector boundary.
    """
    g = _Graph(dtype, seed)
    skips = []
    x = "input"
    for level in range(levels):
        x = g.conv(x, c, c)
        x = g.op("LeakyRelu", [x], alpha=0.2)
        skips.append(x)
        x = g.op("MaxPool", [x], kernel_shape=[2, 2], strides=[2, 2])
    deep = g.op("LeakyRelu", [g.conv(x, c, c)], alpha=0.2)
    for level in reversed(range(levels)):
        name = f"t{len(g.nodes)}"
        bound = 1.0 / np.sqrt(c * 16)
        w = g.rng.uniform(-bound, bound, [c, c, 4, 4]).astype(dtype)
        b = g.rng.uniform(-0.1, 0.1, [c]).astype(dtype)
        g.inits += [
            numpy_helper.from_array(w, name=f"{name}_w"),
            numpy_helper.from_array(b, name=f"{name}_b"),
        ]
        g.nodes.append(
            helper.make_node(
                "ConvTranspose",
                [deep, f"{name}_w", f"{name}_b"],
                [name],
                kernel_shape=[4, 4],
                strides=[2, 2],
                pads=[1, 1, 1, 1],
            )
        )
        up = g.op("LeakyRelu", [name], alpha=0.2)
        cat = g.op("Concat", [up, skips[level]], axis=1)
        deep = g.op("LeakyRelu", [g.conv(cat, 2 * c, c)], alpha=0.2)
    _rename_output(g, deep, "out")
    side = 2**levels
    return g.model(
        [("input", [1, c, height * side, width * side])],
        [("out", [1, c, height * side, width * side])],
    )


def _slice(g, x, starts, ends, axes):
    return g.op(
        "Slice",
        [
            x,
            g.const(np.array(starts, dtype=np.int64)),
            g.const(np.array(ends, dtype=np.int64)),
            g.const(np.array(axes, dtype=np.int64)),
        ],
    )


def _split_k_crop_model(dtype, rows=64, depth=2048, cols=32, extra=16, seed=43):
    """A split-K matmul whose cropped result fills a concat slot.

    [1, rows, depth] x [depth, cols]: cols <= 64 and depth >= 16 * cols, so
    the matmul relies on split-K. The bias add is a split-K epilogue op; the
    crop of one column on each side joins the kernel after it.
    """
    g = _Graph(dtype, seed)
    bound = 1.0 / np.sqrt(depth)
    w = g.const(g.rng.uniform(-bound, bound, [depth, cols]).astype(dtype))
    b = g.const(g.rng.uniform(-0.1, 0.1, [cols]).astype(dtype))
    y = g.op("Add", [g.op("MatMul", ["input", w]), b])
    crop = _slice(g, y, [1], [cols - 1], [2])
    cat = g.op("Concat", [crop, "skip"], axis=1)
    out = g.op("Relu", [cat])
    _rename_output(g, out, "out")
    return g.model(
        [("input", [1, rows, depth]), ("skip", [1, extra, cols - 2])],
        [("out", [1, rows + extra, cols - 2])],
    )


def _nhwc_crop_model(dtype, c=8, height=10, width=13, seed=47):
    """A channels-last conv whose cropped NHWC result fills a concat slot.

    NHWC input -> transpose -> conv -> leaky -> transpose to NHWC -> crop one
    pixel of border -> concat with an NHWC skip on the channel axis -> conv.
    """
    g = _Graph(dtype, seed)
    x = g.op("Transpose", ["input"], perm=[0, 3, 1, 2])
    y = g.op("LeakyRelu", [g.conv(x, c, c)], alpha=0.2)
    y = g.op("Transpose", [y], perm=[0, 2, 3, 1])
    crop = _slice(g, y, [1, 1], [height - 1, width - 1], [1, 2])
    cat = g.op("Concat", [crop, "skip"], axis=3)
    z = g.op("Transpose", [cat], perm=[0, 3, 1, 2])
    out = g.op("LeakyRelu", [g.conv(z, 2 * c, c)], alpha=0.2)
    _rename_output(g, out, "out")
    return g.model(
        [("input", [1, height, width, c]), ("skip", [1, height - 2, width - 2, c])],
        [("out", [1, c, height - 2, width - 2])],
    )


class TestConcatSlots:
    @pytest.mark.parametrize("dtype", _DTYPES, ids=["fp32", "fp16"])
    def test_cropped_upsample(self, model_runner, dtype):
        """A cropped ConvTranspose (k=4, s=2, p=1) writes its concat slot."""
        model = _cropped_upsample_model(dtype)
        x = np.random.default_rng(41).uniform(-1, 1, [1, 8, 24, 28]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        tol = _TOL[dtype]
        compare_outputs(actual, expected, atol=tol, rtol=tol, cos_threshold=0.9999)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=["fp32", "fp16"])
    def test_split_k_crop(self, model_runner, dtype):
        """A split-K matmul with a crop in its epilogue writes its slot."""
        model = _split_k_crop_model(dtype)
        rng = np.random.default_rng(53)
        x = rng.uniform(-1, 1, [1, 64, 2048]).astype(dtype)
        skip = rng.uniform(-1, 1, [1, 16, 30]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x, skip], reference="cpu")
        tol = _TOL[dtype]
        compare_outputs(actual, expected, atol=tol, rtol=tol, cos_threshold=0.9999)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=["fp32", "fp16"])
    def test_nhwc_crop(self, model_runner, dtype):
        """A channels-last conv with a crop in its epilogue writes its slot."""
        model = _nhwc_crop_model(dtype)
        rng = np.random.default_rng(59)
        x = rng.uniform(-1, 1, [1, 10, 13, 8]).astype(dtype)
        skip = rng.uniform(-1, 1, [1, 8, 11, 8]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x, skip], reference="cpu")
        tol = _TOL[dtype]
        compare_outputs(actual, expected, atol=tol, rtol=tol, cos_threshold=0.9999)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=["fp32", "fp16"])
    @pytest.mark.parametrize("batch", [1, 2], ids=["packed", "strided"])
    def test_dense_block(self, model_runner, dtype, batch):
        """Batch 1 shares one buffer across the block; batch 2 keeps copies."""
        model = _dense_block_model(dtype, batch)
        x = np.random.default_rng(11).uniform(-1, 1, [batch, 8, 16, 16]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        tol = _TOL[dtype]
        compare_outputs(actual, expected, atol=tol, rtol=tol, cos_threshold=0.9999)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=["fp32", "fp16"])
    def test_resize_into_slot(self, model_runner, dtype):
        model = _resize_slot_model(dtype)
        rng = np.random.default_rng(13)
        a = rng.uniform(-1, 1, [1, 4, 8, 8]).astype(dtype)
        b = rng.uniform(-1, 1, [1, 4, 16, 16]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [a, b], reference="cpu")
        tol = _TOL[dtype]
        compare_outputs(actual, expected, atol=tol, rtol=tol, cos_threshold=0.9999)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=["fp32", "fp16"])
    def test_concat_is_output(self, model_runner, dtype):
        model = _concat_output_model(dtype)
        x = np.random.default_rng(17).uniform(-1, 1, [1, 4, 16, 16]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        tol = _TOL[dtype]
        compare_outputs(actual, expected, atol=tol, rtol=tol, cos_threshold=0.9999)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=["fp32", "fp16"])
    def test_misaligned_slot(self, model_runner, dtype):
        """A slot off a 16-byte boundary keeps its copy."""
        model = _misaligned_slot_model(dtype)
        x = np.random.default_rng(23).uniform(-1, 1, [1, 4, 15, 15]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        tol = _TOL[dtype]
        compare_outputs(actual, expected, atol=tol, rtol=tol, cos_threshold=0.9999)
