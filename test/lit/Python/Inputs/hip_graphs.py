#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tensor-level HIP graphs shared by the Python lit tests.

Each builder returns a module whose @main_graph takes !hip.context first and
uses HIP DPS ops on tensors with tensor.empty destinations. The module carries
the graph I/O metadata from hip_mlir.compiler.record_graph_io_metadata, so it
is the input hip-tensor-to-llvm-pipeline and hip_mlir.compiler.compile accept.
"""

import math

import numpy as np

import hip_mlir.extras.types as T
from hip_mlir.compiler import record_graph_io_metadata
from hip_mlir.dialects import arith, func, tensor
from hip_mlir.dialects.hip import (
    AddOp,
    ConstantOp,
    ContextType,
    GeluOp,
    MatmulOp,
    MulOp,
    NotOp,
    TransposeOp,
)
from hip_mlir.ir import (
    ArrayAttr,
    DenseElementsAttr,
    DictAttr,
    InsertionPoint,
    Module,
    RankedTensorType,
    ShapedType,
    StringAttr,
)

M, K, N = 2, 3, 4
BIAS = (np.arange(N, dtype=np.float32) - 1.5) * 0.5


def _empty(shape, element_type):
    return tensor.EmptyOp(list(shape), element_type).result


def _main_graph(module, inputs, results, body):
    """Adds @main_graph(ctx, inputs...) -> results and its graph I/O metadata.

    inputs is a list of (name, type). body(ctx, *args) returns the results.
    """
    with InsertionPoint(module.body):
        graph = func.FuncOp(
            "main_graph", ([ContextType.get(), *(t for _, t in inputs)], results)
        )
        graph.arg_attrs = ArrayAttr.get(
            [DictAttr.get({})]
            + [DictAttr.get({"onnx.name": StringAttr.get(n)}) for n, _ in inputs]
        )
        with InsertionPoint(graph.add_entry_block()):
            func.ReturnOp(body(*graph.arguments))
    record_graph_io_metadata(module)


def build_mlp(batch=M) -> Module:
    """transpose(gelu(x @ w + BIAS)) for x of shape (batch, K).

    BIAS is a hip.constant row that hip.add broadcasts over the rows. With
    batch=None the leading extent of x is dynamic, and each destination takes
    it from tensor.dim of x, as convert-onnx-to-hip does.
    """
    f32 = T.f32()
    rows = ShapedType.get_dynamic_size() if batch is None else batch
    hidden = T.tensor(rows, N, f32)
    output = T.tensor(N, rows, f32)
    bias_type = T.tensor(N, f32)

    def body(ctx, x, w):
        if batch is None:
            extent = tensor.dim(x, arith.ConstantOp.create_index(0).result)
        else:
            extent = batch
        value = DenseElementsAttr.get(BIAS, type=bias_type)
        bias = ConstantOp(bias_type, value=value).result
        mm = MatmulOp(ctx, x, w, _empty((extent, N), f32), results=[hidden]).result
        biased = AddOp(ctx, mm, bias, _empty((extent, N), f32), results=[hidden]).result
        gelu = GeluOp(ctx, biased, _empty((extent, N), f32), results=[hidden]).result
        transpose = TransposeOp(
            ctx, gelu, _empty((N, extent), f32), [1, 0], results=[output]
        )
        return [transpose.result]

    module = Module.create()
    inputs = [("x", T.tensor(rows, K, f32)), ("w", T.tensor(K, N, f32))]
    _main_graph(module, inputs, [output], body)
    return module


def mlp_reference(x, w):
    """build_mlp computed with numpy. hip.gelu defaults to the exact erf form."""
    h = x.astype(np.float64) @ w.astype(np.float64) + BIAS
    erf = np.vectorize(math.erf)
    return (0.5 * h * (1.0 + erf(h / math.sqrt(2.0)))).T.astype(np.float32)


def build_logical_not(count=6) -> Module:
    """not(mask) on a bool vector, so both graph I/O tensors are i1."""
    mask = T.tensor(count, T.bool())

    def body(ctx, x):
        return [NotOp(ctx, x, _empty((count,), T.bool()), results=[mask]).result]

    module = Module.create()
    _main_graph(module, [("mask", mask)], [mask], body)
    return module


def build_scale(count=4) -> Module:
    """x * s for a vector x and a 0-d tensor s that hip.mul broadcasts."""
    f32 = T.f32()
    vector = T.tensor(count, f32)

    def body(ctx, x, s):
        return [MulOp(ctx, x, s, _empty((count,), f32), results=[vector]).result]

    module = Module.create()
    scalar = RankedTensorType.get([], f32)
    _main_graph(module, [("x", vector), ("s", scalar)], [vector], body)
    return module
