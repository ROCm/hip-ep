#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A ReduceSum or ReduceMean of an elementwise product.

hip-fuse-reduce-of-product turns a Mul read only by a ReduceSum or ReduceMean
into hip.reduce_product, whose kernel reads the two operands and writes the
reduced tensor without the product tensor in between. A square (Mul(x, x),
ReduceSumSquare, Pow(x, 2)) is the same op with one value twice. The run
lengths below reach both kernels: a thread per output element for short runs,
a block per output element for long ones.

The reference computes the same graph in fp32 (the fused kernel accumulates
in fp32, where the two ops round an f16 product first). The compiled IR is
checked for the fused op.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(1741)
_DUMP_HEADER = "// -----// IR Dump After"
_COMPILED_DUMP = _DUMP_HEADER + " OneShotBufferizePass"
_TOL = {np.float32: 1e-4, np.float16: 1e-2}


def _reduced_shape(shape, axes, keepdims):
    rank = len(shape)
    reduced = {a % rank for a in axes}
    return [
        1 if i in reduced else shape[i]
        for i in range(rank)
        if keepdims or i not in reduced
    ]


def _nodes(kind, reduce, axes, keepdims, a, b, dst):
    """The product of `a` and `b` (or the square of `a`) and its reduction."""
    inits = [numpy_helper.from_array(np.array(axes, np.int64), "axes")]
    if kind == "sum_square":
        return [
            helper.make_node("ReduceSumSquare", [a, "axes"], [dst], keepdims=keepdims)
        ], inits
    if kind == "pow":
        inits.append(numpy_helper.from_array(np.array(2.0, np.float32), "two"))
        product = helper.make_node("Pow", [a, "two"], ["p"])
    else:
        product = helper.make_node("Mul", [a, b], ["p"])
    return [
        product,
        helper.make_node(reduce, ["p", "axes"], [dst], keepdims=keepdims),
    ], inits


def _model(kind, reduce, dtype, a_shape, b_shape, axes, keepdims, in_f32):
    """`in_f32` builds the reference: the same graph between casts."""
    tp = np_to_onnx_type(dtype)
    two = b_shape is not None
    full = list(np.broadcast_shapes(tuple(a_shape), tuple(b_shape))) if two else a_shape
    out_shape = _reduced_shape(full, axes, keepdims)
    a, b, dst = ("af", "bf", "yf") if in_f32 else ("a", "b", "y")
    nodes, inits = _nodes(kind, reduce, axes, keepdims, a, b, dst)
    if in_f32:
        casts = [helper.make_node("Cast", ["a"], ["af"], to=TensorProto.FLOAT)]
        if two:
            casts.append(helper.make_node("Cast", ["b"], ["bf"], to=TensorProto.FLOAT))
        nodes = casts + nodes + [helper.make_node("Cast", ["yf"], ["y"], to=tp)]
    inputs = [helper.make_tensor_value_info("a", tp, a_shape)]
    if two:
        inputs.append(helper.make_tensor_value_info("b", tp, b_shape))
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info("y", tp, out_shape)],
        initializers=inits,
        opset=18,
    )


def _run(
    model_runner, monkeypatch, kind, reduce, dtype, a_shape, b_shape, axes, keepdims
):
    inputs = [_RNG.uniform(-1.5, 1.5, a_shape).astype(dtype)]
    if b_shape is not None:
        inputs.append(_RNG.uniform(-1.5, 1.5, b_shape).astype(dtype))
    with tempfile.TemporaryDirectory(prefix="reduce-product-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(
            _model(kind, reduce, dtype, a_shape, b_shape, axes, keepdims, False),
            inputs,
            reference_model=_model(
                kind, reduce, dtype, a_shape, b_shape, axes, keepdims, True
            ),
        )
        dumps = sorted(Path(dump_dir).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    start = ir.find(_COMPILED_DUMP)
    if start < 0:
        pytest.fail("no IR dump after bufferization")
    end = ir.find(_DUMP_HEADER, start + len(_COMPILED_DUMP))
    compare_outputs(actual, expected, atol=_TOL[dtype], rtol=_TOL[dtype])
    return ir[start : end if end >= 0 else len(ir)]


# (a shape, b shape, axes): the kernel the run length takes, and how the
# operands broadcast.
_PRODUCTS = [
    pytest.param([1, 2, 32, 32, 32], [1, 2, 1, 32, 32], [1], id="blend_run_2"),
    pytest.param([1, 64, 24, 24], [1, 64, 24, 24], [1], id="channels_run_64"),
    pytest.param([4, 197, 768], [4, 197, 768], [-1], id="rows_run_768"),
    pytest.param([2, 8, 16, 16], [2, 8, 16, 16], [2, 3], id="planes_run_256"),
    pytest.param([4, 300], [4, 1], [1], id="rhs_broadcast_along_run"),
    pytest.param([2, 3, 5, 70], [70], [-1], id="rhs_lower_rank"),
    pytest.param([3, 1, 40], [1, 6, 40], [2], id="both_broadcast_kept_axes"),
    pytest.param([2, 5, 1, 9], [2, 5, 1, 9], [2, 3], id="unit_axis_in_run"),
]


class TestReduceProduct:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["f32", "f16"])
    @pytest.mark.parametrize("keepdims", [1, 0], ids=["keep", "drop"])
    @pytest.mark.parametrize("a_shape,b_shape,axes", _PRODUCTS)
    def test_sum(
        self, model_runner, monkeypatch, dtype, keepdims, a_shape, b_shape, axes
    ):
        ir = _run(
            model_runner,
            monkeypatch,
            "mul",
            "ReduceSum",
            dtype,
            a_shape,
            b_shape,
            axes,
            keepdims,
        )
        assert "hip.reduce_product" in ir, "not fused"
        assert "hip.mul" not in ir, "the product is still written"

    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["f32", "f16"])
    @pytest.mark.parametrize("a_shape,b_shape,axes", _PRODUCTS[:4])
    def test_mean(self, model_runner, monkeypatch, dtype, a_shape, b_shape, axes):
        ir = _run(
            model_runner,
            monkeypatch,
            "mul",
            "ReduceMean",
            dtype,
            a_shape,
            b_shape,
            axes,
            1,
        )
        assert "hip.reduce_product" in ir, "not fused"

    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["f32", "f16"])
    @pytest.mark.parametrize("kind", ["sum_square", "pow"])
    @pytest.mark.parametrize(
        "shape,axes",
        [([1, 64, 96, 96], [-1]), ([1, 256, 16, 16], [1]), ([3, 7, 500], [2])],
        ids=["last_run_96", "channels_run_256", "rows_run_500"],
    )
    def test_square(self, model_runner, monkeypatch, dtype, kind, shape, axes):
        ir = _run(
            model_runner, monkeypatch, kind, "ReduceSum", dtype, shape, None, axes, 1
        )
        assert "hip.reduce_product" in ir, "not fused"


class TestProductKept:
    def test_axes_apart(self, model_runner, monkeypatch):
        """Axes that are not adjacent are reduced one run at a time; only the
        first of those reductions reads the product."""
        _run(
            model_runner,
            monkeypatch,
            "mul",
            "ReduceSum",
            np.float32,
            [4, 8, 16],
            [4, 8, 16],
            [0, 2],
            0,
        )
