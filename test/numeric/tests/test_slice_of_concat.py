#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Slice or Split that reads back operands of a Concat.

hip-fold-extract-slices reads such a slice from the operand
(lib/Dialect/Hip/Transforms/FoldExtractSlices.cpp). Slices that read from two
operands stay slices of the concatenation.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(577)


def _shape(base, axis, extent):
    shape = list(base)
    shape[axis] = extent
    return shape


def _concat_slice_model(dtype, base, axis, extents, begin, end, *, compute, tail):
    """Slice(Concat(operands), begin:end on `axis`).

    `compute` puts a Neg in front of every operand, so the operands are computed
    values and not graph inputs. `tail` puts an Abs behind the Slice, so its
    reader is an op and not the graph output.
    """
    tp = np_to_onnx_type(dtype)
    rank = len(base)
    inputs, nodes, parts = [], [], []
    for i, extent in enumerate(extents):
        inputs.append(
            helper.make_tensor_value_info(f"x{i}", tp, _shape(base, axis, extent))
        )
        if compute:
            nodes.append(helper.make_node("Neg", [f"x{i}"], [f"n{i}"]))
            parts.append(f"n{i}")
        else:
            parts.append(f"x{i}")
    inits = [
        numpy_helper.from_array(np.array([begin], np.int64), "starts"),
        numpy_helper.from_array(np.array([end], np.int64), "ends"),
        numpy_helper.from_array(np.array([axis], np.int64), "axes"),
    ]
    nodes.append(helper.make_node("Concat", parts, ["cat"], axis=axis))
    nodes.append(helper.make_node("Slice", ["cat", "starts", "ends", "axes"], ["s"]))
    out = "s"
    if tail:
        nodes.append(helper.make_node("Abs", ["s"], ["y"]))
        out = "y"
    out_shape = _shape(base, axis % rank, end - begin)
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info(out, tp, out_shape)],
        initializers=inits,
        opset=18,
    )


def _inputs(dtype, base, axis, extents):
    return [
        _RNG.uniform(-2.0, 2.0, _shape(base, axis, extent)).astype(dtype)
        for extent in extents
    ]


class TestSliceOfConcat:
    @pytest.mark.parametrize("operand", [0, 1, 2])
    @pytest.mark.parametrize("compute", [True, False])
    @pytest.mark.parametrize("tail", [True, False])
    def test_one_operand(self, model_runner, operand, compute, tail):
        base, axis, extents = [2, 0, 4, 4], 1, [8, 16, 8]
        begin = sum(extents[:operand])
        end = begin + extents[operand]
        model = _concat_slice_model(
            np.float32, base, axis, extents, begin, end, compute=compute, tail=tail
        )
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, base, axis, extents)
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("axis", [0, 2, -1])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_axis(self, model_runner, axis, dtype):
        base, extents = [3, 5, 6], [2, 4]
        model = _concat_slice_model(
            dtype, base, axis, extents, 2, 6, compute=True, tail=True
        )
        actual, expected = model_runner.run_sample(
            model, _inputs(dtype, base, axis, extents)
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "begin,end",
        [(10, 20), (8, 12), (20, 24), (0, 4), (26, 32)],
        ids=["inside_b", "start_of_b", "end_of_b", "start_of_a", "end_of_c"],
    )
    def test_inside_one_operand(self, model_runner, begin, end):
        """The Slice reads a part of one operand."""
        base, axis, extents = [2, 0, 4, 4], 1, [8, 16, 8]
        model = _concat_slice_model(
            np.float32, base, axis, extents, begin, end, compute=True, tail=True
        )
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, base, axis, extents)
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "begin,end",
        [(4, 12), (0, 32), (7, 9), (8, 25)],
        ids=["a_and_b", "all", "one_of_each", "b_and_c"],
    )
    def test_across_operands(self, model_runner, begin, end):
        """The Slice reads from two or three operands and stays a Slice."""
        base, axis, extents = [2, 0, 4, 4], 1, [8, 16, 8]
        model = _concat_slice_model(
            np.float32, base, axis, extents, begin, end, compute=True, tail=True
        )
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, base, axis, extents)
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("keep_concat", [True, False])
    def test_split_undoes_concat(self, model_runner, keep_concat):
        """Split returns the operands; the Concat may be an output as well."""
        tp = np_to_onnx_type(np.float32)
        shapes = [[1, 2, 512], [1, 2, 128], [1, 2, 64]]
        nodes = [
            helper.make_node("Neg", [f"x{i}"], [f"n{i}"]) for i in range(len(shapes))
        ]
        nodes.append(helper.make_node("Concat", ["n0", "n1", "n2"], ["cat"], axis=-1))
        nodes.append(
            helper.make_node("Split", ["cat", "sizes"], ["p0", "p1", "p2"], axis=-1)
        )
        nodes += [
            helper.make_node("Abs", [f"p{i}"], [f"y{i}"]) for i in range(len(shapes))
        ]
        outputs = [
            helper.make_tensor_value_info(f"y{i}", tp, s) for i, s in enumerate(shapes)
        ]
        if keep_concat:
            outputs.append(helper.make_tensor_value_info("cat", tp, [1, 2, 704]))
        model = make_model_from_nodes(
            nodes,
            [
                helper.make_tensor_value_info(f"x{i}", tp, s)
                for i, s in enumerate(shapes)
            ],
            outputs,
            initializers=[
                numpy_helper.from_array(np.array([512, 128, 64], np.int64), "sizes")
            ],
            opset=18,
        )
        feeds = [_RNG.uniform(-2.0, 2.0, s).astype(np.float32) for s in shapes]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)
