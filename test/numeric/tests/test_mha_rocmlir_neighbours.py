#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""What the rocMLIR attention kernel takes from around a MultiHeadAttention.

The attention anchor plans its kernel like a convolution or a matmul anchor:
it reads the views on its operands in place, takes the pointwise ops that
only it reads on the query, key and value as a prologue, and takes the views
and pointwise ops on its result as an epilogue. A projection MatMul before or
after the operation is an anchor of its own, and the two kernels share the
ops between them by the rule of any two anchors: a view goes to the kernel
that reads it, a pointwise op to the kernel that produces its input. The Q, K
and V projections of one activation are one merged projection kernel, whose
result the attention kernel reads through three slices.

Each graph of ``GRAPHS`` asserts, from the fusion report, which HIP ops the
attention kernel holds and that none of them is left on the host, and
compares the result with ONNX Runtime CPU. The reference is the same graph in
f32: each float input is rounded to the tested type first, and the result is
rounded to it.

On the default path (rocMLIR off) the HIP runtime kernel runs the operation.
It takes f16 only, and no projection bias, mask or attention bias; a graph
outside that is an expected failure there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

F16 = np.dtype(np.float16)
F32 = np.dtype(np.float32)
DTYPES = {"f16": F16, "f32": F32}

# One unit in the last place of f16 for values in [1, 2) is 2^-10; a graph
# here chains a few f16 ops, so the limit allows a few units of each.
_TOLERANCE = {
    F32: dict(atol=1e-4, rtol=1e-4, cos_threshold=0.99999),
    F16: dict(atol=1e-2, rtol=1e-2, cos_threshold=0.9999),
}

_ATTENTION = "hip.multi_head_attention"
# A MatMul is a hip.matmul, and a MatMul + Add of constants a hip.gemm.
_PROJECTIONS = ("hip.matmul", "hip.gemm")
_MS_OPSET = [helper.make_opsetid("com.microsoft", 1)]

# Batch, queries (and keys), heads, head size, hidden size.
B, S, N, H = 2, 8, 4, 16
D = N * H


class Builder:
    """Collects one model. `io` is the tested float type: the type of the
    float graph inputs and outputs. `compute` is the type the nodes run in:
    `io` for the model under test, f32 for the reference."""

    def __init__(self, io: np.dtype, compute: np.dtype):
        self.io = io
        self.compute = compute
        self.nodes: list = []
        self.initializers: list = []
        self.inputs: list = []
        self.outputs: list = []
        self.feeds: list[np.ndarray] = []
        self._rng = np.random.default_rng(11)
        self._names = 0

    def _name(self, stem: str) -> str:
        self._names += 1
        return f"{stem}_{self._names}"

    def node(self, op: str, inputs: list[str], domain: str = "", **attributes) -> str:
        result = self._name(op.lower())
        self.nodes.append(
            helper.make_node(op, inputs, [result], domain=domain, **attributes)
        )
        return result

    def cast(self, value: str, to: np.dtype) -> str:
        return self.node("Cast", [value], to=np_to_onnx_type(to))

    def floats(self, shape: list[int], bound: float = 1.0) -> str:
        """A float graph input, as a value of the compute type."""
        array = self._rng.uniform(-bound, bound, shape).astype(self.io)
        name = self._graph_input(array)
        return name if self.compute == self.io else self.cast(name, self.compute)

    def integers(self, array: np.ndarray) -> str:
        """An int32 graph input."""
        return self._graph_input(array.astype(np.int32))

    def _graph_input(self, array: np.ndarray) -> str:
        name = self._name("input")
        self.inputs.append(
            helper.make_tensor_value_info(
                name, np_to_onnx_type(array.dtype), list(array.shape)
            )
        )
        self.feeds.append(array)
        return name

    def weight(self, shape: list[int], bound: float = 0.3) -> str:
        """A float initializer, rounded to the tested type."""
        array = self._rng.uniform(-bound, bound, shape).astype(self.io)
        name = self._name("weight")
        self.initializers.append(
            numpy_helper.from_array(array.astype(self.compute), name)
        )
        return name

    def uint8s(self, shape: list[int]) -> str:
        """A uint8 graph input."""
        return self._graph_input(self._rng.integers(0, 256, shape).astype(np.uint8))

    def scalar(self, value, dtype) -> str:
        name = self._name("scalar")
        self.initializers.append(numpy_helper.from_array(np.array(value, dtype), name))
        return name

    def int64s(self, values: list[int]) -> str:
        name = self._name("shape")
        self.initializers.append(
            numpy_helper.from_array(np.array(values, np.int64), name)
        )
        return name

    def attention(self, query: str, key: str, value: str, *more: str, **attributes):
        """MultiHeadAttention(query, key, value, bias, key_padding_mask,
        attention_bias); `more` holds the optional inputs, "" for an absent
        one."""
        inputs = [query, key, value, *more]
        while not inputs[-1]:
            inputs.pop()
        return self.node(
            "MultiHeadAttention",
            inputs,
            domain="com.microsoft",
            num_heads=N,
            **attributes,
        )

    def output(self, value: str, shape: list[int], held: np.dtype | None = None):
        """Makes `value` a graph output. `held` is the type the model under
        test gives it; None for the tested float type."""
        held = held or self.io
        # The reference computes a float value in f32 whatever the model under
        # test holds, so only the reference needs the rounding cast.
        if self.compute != self.io:
            value = self.cast(value, held)
        name = self._name("output")
        self.nodes.append(helper.make_node("Identity", [value], [name]))
        self.outputs.append(
            helper.make_tensor_value_info(name, np_to_onnx_type(held), shape)
        )

    def model(self):
        return make_model_from_nodes(
            self.nodes,
            self.inputs,
            self.outputs,
            initializers=self.initializers,
            extra_opsets=_MS_OPSET,
        )


@dataclass(frozen=True)
class Graph:
    """One graph around a MultiHeadAttention and where its ops must land."""

    build: Callable[[Builder], None]
    # HIP ops the attention kernel holds besides the operation, with counts.
    in_attention_kernel: dict[str, int] = field(default_factory=dict)
    # How many kernels a projection (a matmul or a gemm) anchors.
    projection_kernels: int = 0
    # The HIP runtime kernel does not run the operation of this graph, which
    # matters only on the default path: the rocMLIR path takes every
    # operation the kernel supports.
    runtime_gap: str | None = None
    # The float types the graph exists in.
    dtypes: tuple[np.dtype, ...] = (F16, F32)
    # Limits of the comparison; None: those of the float type.
    tolerance: dict | None = None


def _query_key_value(g: Builder) -> tuple[str, str, str]:
    return g.floats([B, S, D]), g.floats([B, S, D]), g.floats([B, S, D])


def _views_on_inputs(g: Builder):
    """Q through a transpose, K through a reshape, V through a slice."""
    query = g.node("Transpose", [g.floats([S, B, D])], perm=[1, 0, 2])
    key = g.node("Reshape", [g.floats([B, S, N, H]), g.int64s([B, S, D])])
    value = g.node(
        "Slice",
        [g.floats([B, S, 2 * D]), g.int64s([D]), g.int64s([2 * D]), g.int64s([2])],
    )
    g.output(g.attention(query, key, value), [B, S, D])


def _pointwise_on_inputs(g: Builder):
    """A unary op on Q and on V, and an add of two tensors on K."""
    query = g.node("Neg", [g.floats([B, S, D])])
    key = g.node("Add", [g.floats([B, S, D]), g.floats([B, S, D])])
    value = g.node("Sigmoid", [g.floats([B, S, D])])
    g.output(g.attention(query, key, value), [B, S, D])


def _view_on_output(g: Builder):
    result = g.attention(*_query_key_value(g))
    g.output(g.node("Transpose", [result], perm=[1, 0, 2]), [S, B, D])


def _residual_add(g: Builder):
    result = g.attention(*_query_key_value(g))
    g.output(g.node("Add", [result, g.floats([B, S, D])]), [B, S, D])


def _broadcast_bias_add(g: Builder):
    result = g.attention(*_query_key_value(g))
    g.output(g.node("Add", [result, g.floats([D])]), [B, S, D])


def _activation(g: Builder):
    """x * sigmoid(x): the epilogue reads the kernel value twice."""
    result = g.attention(*_query_key_value(g))
    gate = g.node("Sigmoid", [result])
    g.output(g.node("Mul", [result, gate]), [B, S, D])


def _cast_of_output(g: Builder):
    """The result in the other float type."""
    other = F32 if g.io == F16 else F16
    result = g.attention(*_query_key_value(g))
    g.output(g.cast(result, other), [B, S, D], held=other)


def _view_then_pointwise_on_output(g: Builder):
    result = g.attention(*_query_key_value(g))
    moved = g.node("Transpose", [result], perm=[1, 0, 2])
    g.output(g.node("Add", [g.node("Neg", [moved]), g.floats([S, B, D])]), [S, B, D])


def _two_results(g: Builder):
    """The attention result and its epilogue are both graph outputs."""
    result = g.attention(*_query_key_value(g))
    g.output(result, [B, S, D])
    g.output(g.node("Add", [g.node("Neg", [result]), g.floats([B, S, D])]), [B, S, D])


def _views_on_side_inputs(g: Builder):
    """The projection bias, the key mask and the attention bias through a
    view each."""
    bias = g.node("Reshape", [g.floats([3, D], bound=0.5), g.int64s([3 * D])])
    flags = np.random.default_rng(3).integers(0, 2, size=[S, B])
    flags[0, :] = 1
    mask = g.node("Transpose", [g.integers(flags)], perm=[1, 0])
    attention_bias = g.node(
        "Transpose", [g.floats([S, S, 1, N], bound=2.0)], perm=[2, 3, 0, 1]
    )
    g.output(g.attention(*_query_key_value(g), bias, mask, attention_bias), [B, S, D])


def _view_on_lengths(g: Builder):
    lengths = g.node("Reshape", [g.integers(np.array([[S], [3]])), g.int64s([B])])
    g.output(g.attention(*_query_key_value(g), "", lengths), [B, S, D])


def _dequantized_inputs(g: Builder):
    """Q, K and V are dequantized uint8 tensors: the kernel loads the bytes."""
    query, key, value = (
        g.node(
            "DequantizeLinear",
            [g.uint8s([B, S, D]), g.scalar(0.02, np.float32), g.scalar(128, np.uint8)],
        )
        for _ in range(3)
    )
    g.output(g.attention(query, key, value), [B, S, D])


def _quantized_output(g: Builder):
    """The result is quantized to uint8: the kernel stores the bytes."""
    result = g.attention(*_query_key_value(g))
    quantized = g.node(
        "QuantizeLinear",
        [result, g.scalar(0.01, np.float32), g.scalar(128, np.uint8)],
    )
    g.output(quantized, [B, S, D], held=np.dtype(np.uint8))


def _projection(g: Builder, source: str, bias: bool = True) -> str:
    result = g.node("MatMul", [source, g.weight([D, D])])
    return g.node("Add", [result, g.weight([D])]) if bias else result


def _encoder_block(g: Builder):
    """The block ONNX Runtime's attention fusion leaves: Q, K and V are
    MatMuls of one activation, their biases are the operation's projection
    bias, the key lengths mask the padding, and the result goes through the
    output projection MatMul + Add and the residual Add."""
    hidden = g.floats([B, S, D])
    query, key, value = (_projection(g, hidden, bias=False) for _ in range(3))
    lengths = g.integers(np.array([S, 5]))
    result = g.attention(query, key, value, g.weight([3 * D]), lengths)
    g.output(g.node("Add", [_projection(g, result), hidden]), [B, S, D])


def _projection_block(g: Builder):
    """Projection MatMul + Add into Q, K and V, and the output projection
    MatMul + Add with the residual Add after the operation."""
    hidden = g.floats([B, S, D])
    result = g.attention(*(_projection(g, hidden) for _ in range(3)))
    g.output(g.node("Add", [_projection(g, result), hidden]), [B, S, D])


def _scaled_projection_block(g: Builder):
    """The projection block with a scalar scale on Q and a scalar divisor on
    K, each applied by that projection alone (the attention scale of an
    exporter, say)."""
    hidden = g.floats([B, S, D])
    query = g.node("Mul", [_projection(g, hidden), g.scalar(0.35, g.compute)])
    key = g.node("Div", [_projection(g, hidden), g.scalar(3.0, g.compute)])
    result = g.attention(query, key, _projection(g, hidden))
    g.output(g.node("Add", [_projection(g, result), hidden]), [B, S, D])


def _sequence_first_block(g: Builder):
    """The same block on [S, B, D] activations: a transpose between each
    projection and the operation."""
    hidden = g.floats([S, B, D])
    query, key, value = (
        g.node("Transpose", [_projection(g, hidden)], perm=[1, 0, 2]) for _ in range(3)
    )
    result = g.node("Transpose", [g.attention(query, key, value)], perm=[1, 0, 2])
    g.output(g.node("Add", [_projection(g, result), hidden]), [S, B, D])


GRAPHS = {
    "views_on_inputs": Graph(
        _views_on_inputs,
        in_attention_kernel={"hip.transpose": 1, "tensor.extract_slice": 1},
    ),
    "pointwise_on_inputs": Graph(
        _pointwise_on_inputs,
        in_attention_kernel={"hip.neg": 1, "hip.add": 1, "hip.sigmoid": 1},
    ),
    "view_on_output": Graph(_view_on_output, in_attention_kernel={"hip.transpose": 1}),
    "residual_add": Graph(_residual_add, in_attention_kernel={"hip.add": 1}),
    "broadcast_bias_add": Graph(
        _broadcast_bias_add, in_attention_kernel={"hip.add": 1}
    ),
    "activation": Graph(
        _activation, in_attention_kernel={"hip.sigmoid": 1, "hip.mul": 1}
    ),
    "cast_of_output": Graph(_cast_of_output, in_attention_kernel={"hip.cast": 1}),
    "view_then_pointwise_on_output": Graph(
        _view_then_pointwise_on_output,
        in_attention_kernel={"hip.transpose": 1, "hip.neg": 1, "hip.add": 1},
    ),
    "two_results": Graph(
        _two_results, in_attention_kernel={"hip.neg": 1, "hip.add": 1}
    ),
    "views_on_side_inputs": Graph(
        _views_on_side_inputs,
        in_attention_kernel={"hip.transpose": 2},
        runtime_gap="projection bias, key_padding_mask and attention_bias",
    ),
    "dequantized_inputs": Graph(
        _dequantized_inputs,
        in_attention_kernel={"hip.dequantize_linear": 3},
        dtypes=(F32,),
    ),
    # A value at a rounding boundary may land on either side.
    "quantized_output": Graph(
        _quantized_output,
        in_attention_kernel={"hip.quantize_linear": 1},
        dtypes=(F32,),
        tolerance=dict(atol=1.0, rtol=0.0, cos_threshold=0.999),
    ),
    "view_on_lengths": Graph(_view_on_lengths, runtime_gap="key_padding_mask"),
    # The Q, K and V projections of one activation merge into one projection
    # kernel, and the attention kernel reads its three operands as slices of
    # that kernel's result. The output projection takes the Adds after it.
    "encoder_block": Graph(
        _encoder_block,
        in_attention_kernel={"tensor.extract_slice": 3},
        projection_kernels=2,
        runtime_gap="projection bias and key_padding_mask",
    ),
    # Each projection has its bias (a gemm); the merged one has all three.
    "projection_block": Graph(
        _projection_block,
        in_attention_kernel={"tensor.extract_slice": 3},
        projection_kernels=2,
    ),
    # The scale of Q and the divisor of K are folded into their columns of
    # the merged projection weights and biases: the attention kernel reads
    # plain slices and recomputes no pointwise op on a reload.
    "scaled_projection_block": Graph(
        _scaled_projection_block,
        in_attention_kernel={"tensor.extract_slice": 3},
        projection_kernels=2,
    ),
    # The attention kernel reads the three slices and the three transposes
    # before it; the output projection reads the transpose after it.
    "sequence_first_block": Graph(
        _sequence_first_block,
        in_attention_kernel={"hip.transpose": 3, "tensor.extract_slice": 3},
        projection_kernels=2,
    ),
}

# Ops of a kernel that compute nothing.
_BOOKKEEPING = {"tensor.empty", "ub.poison", "hip.constant", "arith.constant"}
# Ops that no graph here leaves on the host.
_NEVER_ON_HOST = [
    _ATTENTION,
    *_PROJECTIONS,
    "hip.transpose",
    "hip.neg",
    "hip.add",
    "hip.sigmoid",
    "hip.mul",
    "hip.div",
    "hip.cast",
    "tensor.extract_slice",
    "hip.dequantize_linear",
    "hip.quantize_linear",
]


def _computing(ops: dict[str, int]) -> dict[str, int]:
    return {
        op: count
        for op, count in ops.items()
        if op not in _BOOKKEEPING
        and not op.startswith("tensor.collapse")
        and not op.startswith("tensor.expand")
    }


def _assert_placement(graph: Graph, fusion):
    for compiled in fusion.compiles():
        assert not compiled.fallbacks, (
            f"rocMLIR failed to compile a kernel: {compiled.fallbacks}"
        )
        attention = compiled.kernels_anchored_on(_ATTENTION)
        assert len(attention) == 1, (
            f"expected one rocMLIR attention kernel, the fusion report shows "
            f"{len(attention)}; host ops {compiled.host_ops}"
        )
        expected = {_ATTENTION: 1, **graph.in_attention_kernel}
        assert _computing(attention[0]["ops"]) == expected, (
            f"the attention kernel holds {attention[0]['ops']}"
        )
        projections = [
            kernel
            for anchor in _PROJECTIONS
            for kernel in compiled.kernels_anchored_on(anchor)
        ]
        assert len(projections) == graph.projection_kernels, (
            f"expected {graph.projection_kernels} projection kernels, the "
            f"fusion report shows "
            f"{[(k['name'], k.get('anchor')) for k in compiled.kernels]}"
        )
        on_host = {op: compiled.host_ops.get(op, 0) for op in _NEVER_ON_HOST}
        assert not any(on_host.values()), f"left on the host: {on_host}"


_CASES = [
    pytest.param(graph, dtype, id=f"{name}-{dtype_name}")
    for name, graph in GRAPHS.items()
    for dtype_name, dtype in DTYPES.items()
    if dtype in graph.dtypes
]


@pytest.mark.parametrize("graph,dtype", _CASES)
def test_attention_kernel_neighbours(model_runner, rocmlir_fusion, graph, dtype):
    """The attention kernel holds the ops the graph names, and the result
    matches ONNX Runtime CPU."""
    # Every operation the kernel supports is taken, on any shape.
    rocmlir_fusion.default_attention_choice()
    tested = Builder(dtype, dtype)
    graph.build(tested)
    reference = Builder(dtype, F32)
    graph.build(reference)

    def run():
        rocmlir_fusion.start()
        actual, expected = model_runner.run_sample(
            tested.model(),
            tested.feeds,
            reference="cpu",
            reference_model=reference.model(),
        )
        compare_outputs(actual, expected, **(graph.tolerance or _TOLERANCE[dtype]))

    if rocmlir_fusion.active:
        run()
        _assert_placement(graph, rocmlir_fusion)
        return

    # The HIP runtime kernel runs the operation.
    gap = graph.runtime_gap or ("only f16" if dtype != F16 else None)
    try:
        run()
    except Exception as error:
        if gap is None:
            raise
        pytest.xfail(
            f"the HIP runtime kernel does not run this graph ({gap}): "
            f"{type(error).__name__}"
        )
    assert gap is None, (
        f"the HIP runtime kernel ran a graph recorded as unsupported ({gap})"
    )
