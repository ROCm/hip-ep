#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Converts a small torch module to HIP IR, compiles it, and runs it on the GPU.

The steps:
  1. Capture the module with torch.export. Dimensions declared dynamic become
     symbolic sizes (s0, s1, ...) in the graph's tensor shapes, and a size that
     depends on the values becomes an unbacked symbol (u0).
  2. Lower each ATen node to HIP ops with the hip_mlir Python op classes. While
     lowering, every tensor carries its dimensions as Python ints (static) or
     index SSA values (dynamic), so destination tensors are sized in the graph.
     The result is checked against the shapes torch recorded.
  3. Compile the module with hip_mlir.compiler and run it with hip_mlir.runtime.
  4. Compare the result with torch.

Three models show the shape cases:
  mlp      Linear -> GELU -> Linear + residual -> tanh on a 2-D input.
  flatten  A 3-D input is flattened to (B*S, H), goes through Linear and GELU
           and is reshaped back. The sizes come from x.shape[i] and integer
           arithmetic, which lower to tensor.dim and arith ops.
  nonzero  torch.nonzero(x). The output extent depends on the values, so the
           lowering scans the input, reads the count back with a synchronized
           hip.readback_dim and slices the result to the real size.

--dynamic-dims declares the listed dims of every graph input dynamic to
torch.export, so one compiled artifact runs at many shapes.

Supported nodes are float32: aten.linear, add, sub, mul, gelu, silu, sigmoid,
tanh, reshape/view that merge or split the leading dims, nonzero, and sym_size
plus + - * // on sizes. The runtime asserts that export adds for symbolic sizes
are not emitted. Anything else raises NotImplementedError.

Setup (see docs/python_bindings.md): build with --enable_python_bindings, then
  - put <build_dir>/python_packages (or <install_dir>/python_packages) on
    PYTHONPATH;
  - put the HIP runtime directory (amdhip64_*.dll) on PATH on Windows;
  - install torch (the CPU build is enough: pip install torch).

    python torch_export_to_hip.py --print-ir
    python torch_export_to_hip.py --model flatten --dynamic-dims 0,1
    python torch_export_to_hip.py --model nonzero --dynamic-dims 0 --print-torch-graph
"""

from __future__ import annotations

import argparse
import inspect
import operator
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import fx, nn
from torch.export import Dim as ExportDim
from torch.export import ExportedProgram, export

import hip_mlir.extras.types as T
from hip_mlir import compiler, runtime
from hip_mlir.dialects import arith, func, tensor
from hip_mlir.dialects.hip import (
    AddOp,
    ConstantOp,
    ContextType,
    GeluOp,
    MatmulOp,
    MulOp,
    NonZeroOp,
    ReadbackDimOp,
    SigmoidOp,
    SubOp,
    SwishOp,
    TanhOp,
    TransposeOp,
)
from hip_mlir.ir import (
    ArrayAttr,
    Context,
    DenseElementsAttr,
    DictAttr,
    FunctionType,
    InsertionPoint,
    Location,
    Module,
    RankedTensorType,
    ShapedType,
    StringAttr,
    TypeAttr,
    Value,
)

# A tensor extent: a Python int when it is known while lowering, else the index
# SSA value that computes it in the graph.
Extent = int | Value

DYNAMIC = ShapedType.get_dynamic_size()
# ONNX tensor element type codes that hip.nonzero takes in input_data_type.
_NONZERO_FLOAT32 = 0

aten = torch.ops.aten


class ResidualMLP(nn.Module):
    """Linear -> GELU -> Linear, added back to the input, then tanh."""

    def __init__(self, features: int = 8, hidden: int = 16):
        super().__init__()
        self.up = nn.Linear(features, hidden)
        self.down = nn.Linear(hidden, features)

    def forward(self, x):
        h = F.gelu(self.up(x))
        return torch.tanh(self.down(h) + x)


class FlattenMLP(nn.Module):
    """Flattens (B, S, H) to (B*S, H), applies Linear and GELU, and restores it."""

    def __init__(self, features: int = 8):
        super().__init__()
        self.proj = nn.Linear(features, features)

    def forward(self, x):
        batch, seq, features = x.shape[0], x.shape[1], x.shape[2]
        flat = x.reshape(batch * seq, features)
        return F.gelu(self.proj(flat)).reshape(batch, seq, features)


class NonZeroIndices(nn.Module):
    """The (N, rank) indices of the non-zero elements; N depends on the values."""

    def forward(self, x):
        return torch.nonzero(x)


def _sparse_input(shape: tuple[int, ...]) -> torch.Tensor:
    """A random tensor with about half of its elements zero."""
    values = torch.randn(shape)
    return torch.where(torch.rand(shape) < 0.5, torch.zeros_like(values), values)


# name -> (module factory, example input shape, input generator)
_MODELS = {
    "mlp": (ResidualMLP, (4, 8), torch.randn),
    "flatten": (FlattenMLP, (2, 3, 8), torch.randn),
    "nonzero": (NonZeroIndices, (3, 4), _sparse_input),
}

# Ops that take their tensor operands in order and write one destination.
_ELEMENTWISE_OPS = {
    aten.add.Tensor: AddOp,
    aten.sub.Tensor: SubOp,
    aten.mul.Tensor: MulOp,
    aten.sigmoid.default: SigmoidOp,
    aten.tanh.default: TanhOp,
}

# Integer arithmetic on sizes: operator -> (arith builder, fold of two ints).
_SIZE_OPS = {
    operator.add: (arith.addi, operator.add),
    operator.sub: (arith.subi, operator.sub),
    operator.mul: (arith.muli, operator.mul),
    operator.floordiv: (arith.floordivsi, operator.floordiv),
}

# Export guards its symbolic sizes with `size >= 0`-style runtime asserts and
# range constraints, which differ between torch versions. They only restate
# facts the lowering already relies on, so they are skipped.
_PREDICATES = {operator.ge, operator.gt, operator.le, operator.lt, operator.eq}
_ASSERTS = {
    aten._assert_scalar.default,
    aten.sym_constrain_range.default,
    aten.sym_constrain_range_for_size.default,
}


def _tensor_type(dims: list[Extent], element_type=None) -> RankedTensorType:
    shape = [dim if isinstance(dim, int) else DYNAMIC for dim in dims]
    return T.tensor(*shape, element_type or T.f32())


def _index(dim: Extent) -> Value:
    if isinstance(dim, int):
        return arith.ConstantOp.create_index(dim).result
    return dim


def _size_arith(op, lhs: Extent, rhs: Extent) -> Extent:
    """Folds integer arithmetic on two static sizes, else emits it in the graph."""
    build, fold = _SIZE_OPS[op]
    if isinstance(lhs, int) and isinstance(rhs, int):
        return fold(lhs, rhs)
    return build(_index(lhs), _index(rhs))


def _is_symbolic(extent) -> bool:
    return isinstance(extent, torch.SymInt)


class _Lowering:
    """Emits the HIP ops for one exported graph, one node at a time.

    values maps a tensor node to its tensor SSA value and a size node (a
    sym_size or arithmetic on sizes) to an Extent. dims maps a tensor node to
    the extents of its dimensions. weights holds the parameters export lifted
    out of the module.
    """

    def __init__(self, ctx: Value, weights: dict[fx.Node, np.ndarray]):
        self.ctx = ctx
        self.weights = weights
        self.values: dict[fx.Node, object] = {}
        self.dims: dict[fx.Node, list[Extent]] = {}

    def add_input(self, node: fx.Node, argument: Value):
        self.values[node] = argument
        self.dims[node] = [
            tensor.dim(argument, _index(i)) if _is_symbolic(extent) else extent
            for i, extent in enumerate(node.meta["val"].shape)
        ]

    def emit(self, node: fx.Node):
        if node.target in _ASSERTS:
            return
        if not isinstance(node.meta.get("val"), torch.Tensor):
            self.values[node] = self._emit_size(node)
            return
        value, dims = self._emit_tensor(node)
        self._check_against_torch(node, dims)
        self.values[node] = value
        self.dims[node] = dims

    @staticmethod
    def _check_against_torch(node: fx.Node, dims: list[Extent]):
        """Fails when the lowering's shape disagrees with the one torch recorded."""
        shape = node.meta["val"].shape
        if len(dims) != len(shape) or any(
            isinstance(ours, int) == _is_symbolic(theirs)
            or (isinstance(ours, int) and ours != theirs)
            for ours, theirs in zip(dims, shape)
        ):
            raise ValueError(
                f"{node.format_node()}: lowered shape "
                f"{[d if isinstance(d, int) else '?' for d in dims]} does not match "
                f"torch's {list(shape)}"
            )

    # ---- sizes: sym_size and arithmetic on sizes ----

    def _arg(self, arg):
        return self.values[arg] if isinstance(arg, fx.Node) else arg

    def _emit_size(self, node: fx.Node):
        if node.target is aten.sym_size.int:
            tensor_node, dim = node.args
            return self.dims[tensor_node][dim]
        if node.target in _SIZE_OPS:
            return _size_arith(node.target, *(self._arg(arg) for arg in node.args))
        if node.target in _PREDICATES:
            return None
        raise NotImplementedError(f"{node.format_node()}: unsupported size node")

    # ---- tensors ----

    def _emit_tensor(self, node: fx.Node):
        target = node.target
        if target in (aten.reshape.default, aten.view.default):
            return self._reshape(node)
        if target is aten.nonzero.default:
            return self._nonzero(node.args[0])
        if target is aten.linear.default:
            return self._linear(node)

        tensors = [arg for arg in node.args if isinstance(arg, fx.Node)]
        if not tensors or len(tensors) != len(node.args):
            raise NotImplementedError(
                f"{node.format_node()}: only tensor operands are supported"
            )
        if node.kwargs.get("alpha", 1) != 1:
            raise NotImplementedError(f"{node.format_node()}: alpha is not supported")
        dims = self._merge_dims([self.dims[arg] for arg in tensors])
        result_type = _tensor_type(dims)
        args = [self.values[arg] for arg in tensors]
        if target in _ELEMENTWISE_OPS:
            op = _ELEMENTWISE_OPS[target](
                self.ctx, *args, self._empty(dims), results=[result_type]
            )
        elif target is aten.silu.default:
            # silu(x) = x * sigmoid(x) is swish with alpha 1. hip.silu has no
            # runtime kernel on the default pipeline, and hip.swish does.
            op = SwishOp([result_type], self.ctx, *args, self._empty(dims), alpha=1.0)
        elif target is aten.gelu.default:
            op = GeluOp(
                self.ctx,
                *args,
                self._empty(dims),
                approximate=node.kwargs.get("approximate", "none"),
                results=[result_type],
            )
        else:
            raise NotImplementedError(f"{node.format_node()}: no HIP lowering")
        return op.result, dims

    @staticmethod
    def _merge_dims(operand_dims: list[list[Extent]]) -> list[Extent]:
        """The extents of an elementwise result: same rank, static where known."""
        first = operand_dims[0]
        for other in operand_dims[1:]:
            if len(other) != len(first):
                raise NotImplementedError("operands of different rank")
        return [
            next((d for d in extents if isinstance(d, int)), extents[0])
            for extents in zip(*operand_dims)
        ]

    def _empty(self, dims: list[Extent], element_type=None) -> Value:
        # Static extents are attributes and dynamic ones are operands.
        return tensor.EmptyOp(dims, element_type or T.f32()).result

    def _constant(self, array: np.ndarray) -> Value:
        array = np.ascontiguousarray(array, dtype=np.float32)
        tensor_type = T.tensor(*array.shape, T.f32())
        value = DenseElementsAttr.get(array, type=tensor_type)
        return ConstantOp(tensor_type, value=value).result

    def _weight(self, node: fx.Node, arg) -> np.ndarray:
        if arg not in self.weights:
            raise NotImplementedError(
                f"{node.format_node()}: the weight must be a module parameter"
            )
        return self.weights[arg]

    def _linear(self, node: fx.Node):
        """x @ W^T + b. The weight is stored as (in, out), so no transpose runs."""
        operand, weight_node, *bias_node = node.args
        weight = self._weight(node, weight_node).T
        dims = [*self.dims[operand][:-1], weight.shape[1]]
        result_type = _tensor_type(dims)
        matmul = MatmulOp(
            self.ctx,
            self.values[operand],
            self._constant(weight),
            self._empty(dims),
            results=[result_type],
        )
        if not bias_node or bias_node[0] is None:
            return matmul.result, dims
        added = AddOp(
            self.ctx,
            matmul.result,
            self._constant(self._weight(node, bias_node[0])),
            self._empty(dims),
            results=[result_type],
        )
        return added.result, dims

    def _reshape(self, node: fx.Node):
        """Merges or splits the leading dims, which tensor.collapse_shape and
        tensor.expand_shape express without moving data.

        The target extents come from the call's arguments, so they can be sizes
        computed in the graph. A -1 is only resolved when torch recorded a
        static extent for it.
        """
        operand, entries = node.args
        shape = node.meta["val"].shape
        target = []
        for entry, recorded in zip(entries, shape):
            if entry == -1:
                if _is_symbolic(recorded):
                    raise NotImplementedError(
                        f"{node.format_node()}: pass explicit sizes instead of -1"
                    )
                entry = int(recorded)
            target.append(self._arg(entry))
        source = self.dims[operand]
        if len(target) == len(source):
            raise NotImplementedError(
                f"{node.format_node()}: reshape must change the rank"
            )
        merging = len(target) < len(source)
        longer, shorter = (source, target) if merging else (target, source)
        lead = len(longer) - len(shorter) + 1
        for kept, other in zip(longer[lead:], shorter[1:]):
            if isinstance(kept, int) and isinstance(other, int) and kept != other:
                raise ValueError(f"{node.format_node()}: trailing dims differ")
        reassociation = [list(range(lead))] + [
            [index] for index in range(lead, len(longer))
        ]
        result_type = _tensor_type(target)
        if merging:
            op = tensor.CollapseShapeOp(
                result_type, self.values[operand], reassociation
            )
        else:
            op = tensor.ExpandShapeOp(
                result_type,
                self.values[operand],
                reassociation,
                [dim for dim in target if not isinstance(dim, int)],
                [dim if isinstance(dim, int) else DYNAMIC for dim in target],
            )
        return op.result, target

    def _nonzero(self, operand: fx.Node):
        """torch.nonzero(x): the (N, rank) indices of the non-zero elements.

        N is only known once a kernel has scanned x. The destination is
        allocated for the upper bound, numel(x), the kernel writes the real
        count to a device scalar, and hip.readback_dim synchronizes and reads it
        back so the result can be sliced to its real size. A bare tensor.extract
        of that scalar would race with the kernel.
        """
        if operand.meta["val"].dtype != torch.float32:
            raise NotImplementedError("torch.nonzero: only float32 is supported")
        source = self.dims[operand]
        rank = len(source)
        capacity: Extent = 1
        for extent in source:
            capacity = _size_arith(operator.mul, capacity, extent)

        indices_type = _tensor_type([rank, DYNAMIC], T.i64())
        count_type = RankedTensorType.get([], T.i32())
        nonzero = NonZeroOp(
            [indices_type, count_type],
            self.ctx,
            self.values[operand],
            # An operand keeps the extent dynamic even when the capacity folded
            # to a constant, as the DPS result type `?` requires.
            tensor.EmptyOp([rank, _index(capacity)], T.i64()).result,
            tensor.EmptyOp([], T.i32()).result,
            _NONZERO_FLOAT32,
        )
        indices, count = nonzero.results
        n = ReadbackDimOp(self.ctx, count).dim
        kept = tensor.ExtractSliceOp(
            indices_type,
            indices,
            [],
            [n],
            [],
            [0, 0],
            [rank, DYNAMIC],
            [1, 1],
        ).result
        # ONNX NonZero is (rank, N) and torch.nonzero is (N, rank).
        dims = [n, rank]
        transposed = TransposeOp(
            self.ctx,
            kept,
            self._empty(dims, T.i64()),
            [1, 0],
            results=[_tensor_type(dims, T.i64())],
        )
        return transposed.result, dims


def export_model(
    model: nn.Module, example_inputs: tuple, dynamic_dims=()
) -> ExportedProgram:
    """Captures model with torch.export.

    dynamic_dims lists the dims of every input that accept any size. The same
    dim index of every input shares one symbol, so a batch dim stays equal.
    """
    symbols = {dim: ExportDim(f"dim{dim}", min=1) for dim in sorted(dynamic_dims)}
    dynamic_shapes = None
    if symbols:
        names = list(inspect.signature(model.forward).parameters)
        dynamic_shapes = {
            name: {dim: symbol for dim, symbol in symbols.items() if dim < x.dim()}
            for name, x in zip(names, example_inputs)
        }
    return export(model, example_inputs, dynamic_shapes=dynamic_shapes)


def describe_graph(program: ExportedProgram) -> str:
    """One line per node with the shape torch recorded for it."""
    lines = []
    for node in program.graph.nodes:
        value = node.meta.get("val")
        shape = list(value.shape) if isinstance(value, torch.Tensor) else value
        lines.append(f"{node.op:13s} {str(node.target):34s} {node.name:18s} {shape}")
    if program.range_constraints:
        lines.append(f"range constraints: {dict(program.range_constraints)}")
    return "\n".join(lines)


def _lifted_tensors(program: ExportedProgram) -> dict[str, torch.Tensor]:
    """The parameters, buffers and constants export turned into placeholders."""
    signature = program.graph_signature
    lifted = {}
    for name, target in signature.inputs_to_parameters.items():
        lifted[name] = program.state_dict[target]
    for name, target in signature.inputs_to_buffers.items():
        lifted[name] = program.state_dict.get(target, program.constants.get(target))
    for name, target in signature.inputs_to_lifted_tensor_constants.items():
        lifted[name] = program.constants[target]
    return lifted


def build_hip_module(program: ExportedProgram) -> Module:
    """Returns HIP tensor IR for an exported program, with no parameter inputs.

    Call it inside a hip_mlir Context. Symbolic extents of the graph inputs
    become `?`. The parameters become hip.constant ops.
    """
    nodes = list(program.graph.nodes)
    user_inputs = set(program.graph_signature.user_inputs)
    lifted = _lifted_tensors(program)
    placeholders = [n for n in nodes if n.op == "placeholder" and n.name in user_inputs]
    output_node = next(n for n in nodes if n.op == "output")
    outputs = list(output_node.args[0])

    def input_type(node: fx.Node) -> RankedTensorType:
        value = node.meta["val"]
        if value.dtype != torch.float32:
            raise NotImplementedError(f"{node.name}: only float32 inputs")
        return T.tensor(
            *(DYNAMIC if _is_symbolic(extent) else extent for extent in value.shape),
            T.f32(),
        )

    module = Module.create()
    with InsertionPoint(module.body):
        input_types = [input_type(n) for n in placeholders]
        # The result types are only known after lowering, so they are set below.
        graph = func.FuncOp("main_graph", ([ContextType.get(), *input_types], []))
        graph.arg_attrs = ArrayAttr.get(
            [DictAttr.get({})]
            + [
                DictAttr.get({"onnx.name": StringAttr.get(n.name)})
                for n in placeholders
            ]
        )
        with InsertionPoint(graph.add_entry_block()):
            ctx, *arguments = graph.arguments
            weights = {
                node: lifted[node.name].detach().numpy()
                for node in nodes
                if node.name in lifted
            }
            lowering = _Lowering(ctx, weights)
            for node, argument in zip(placeholders, arguments):
                lowering.add_input(node, argument)
            for node in nodes:
                if node.op == "call_function":
                    lowering.emit(node)
                elif node.op not in ("placeholder", "output"):
                    raise NotImplementedError(f"unsupported fx node: {node.op}")
            results = [lowering.values[n] for n in outputs]
            func.ReturnOp(results)
        graph.attributes["function_type"] = TypeAttr.get(
            FunctionType.get(
                [ContextType.get(), *input_types], [value.type for value in results]
            )
        )
    compiler.record_graph_io_metadata(module)
    return module


def _input_shapes(
    example: tuple[int, ...], dynamic_dims: set[int]
) -> list[tuple[int, ...]]:
    """The example shape, then shapes that differ from it in the dynamic dims."""
    shapes = [example]
    sizes = [1, 2, 5, 7, 16, 33]
    for step in range(len(sizes)):
        shape = list(example)
        for position, dim in enumerate(sorted(dynamic_dims)):
            shape[dim] = sizes[(step + position) % len(sizes)]
        if tuple(shape) not in shapes:
            shapes.append(tuple(shape))
    return shapes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(_MODELS), default="mlp")
    parser.add_argument(
        "--dynamic-dims",
        default="",
        help="comma-separated input dims that accept any size, e.g. 0 or 0,1",
    )
    parser.add_argument(
        "--print-torch-graph",
        action="store_true",
        help="print the exported torch graph with its symbolic shapes",
    )
    parser.add_argument("--print-ir", action="store_true", help="print the HIP IR")
    parser.add_argument(
        "--gpu-tensors",
        action="store_true",
        help="pass torch GPU tensors in place and let torch allocate the "
        "outputs (needs a GPU build of torch)",
    )
    args = parser.parse_args()
    dynamic_dims = {int(d) for d in args.dynamic_dims.split(",") if d}

    torch.manual_seed(0)
    factory, example_shape, make_input = _MODELS[args.model]
    model = factory().eval()
    example = make_input(example_shape)
    shapes = _input_shapes(example_shape, dynamic_dims)

    allocated: list[tuple[int, ...]] = []

    def allocate(shape, dtype):
        allocated.append(shape)
        return torch.empty(shape, dtype=getattr(torch, dtype.name), device="cuda")

    program = export_model(model, (example,), dynamic_dims)
    if args.print_torch_graph:
        print(describe_graph(program))

    with Context(), Location.unknown():
        module = build_hip_module(program)
        module.operation.verify()
        if args.print_ir:
            print(module)

        with tempfile.TemporaryDirectory() as scratch:
            artifact = compiler.compile(module, Path(scratch) / f"{args.model}.bc")
            hip_model = runtime.Model(artifact)
            print(
                f"graph input {hip_model.inputs[0].shape} -> "
                f"output {hip_model.outputs[0].shape}"
            )
            ok = True
            for shape in shapes:
                inputs = example if shape == example_shape else make_input(shape)
                with torch.no_grad():
                    expected = model(inputs)
                if args.gpu_tensors:
                    torch.cuda.synchronize()
                    (hip_out,) = hip_model.run(inputs.cuda(), allocator=allocate)
                    torch.cuda.synchronize()
                    hip_out = hip_out.cpu().numpy()
                else:
                    (hip_out,) = hip_model.run(inputs.numpy())
                expected = expected.numpy()
                matches = hip_out.shape == expected.shape and (
                    np.array_equal(hip_out, expected)
                    if expected.dtype.kind in "iu"
                    else np.allclose(hip_out, expected, rtol=1e-4, atol=1e-5)
                )
                ok &= bool(matches)
                print(
                    f"input {shape} -> output {hip_out.shape}: "
                    f"{'ok' if matches else 'MISMATCH'}"
                )
            if args.gpu_tensors:
                print(f"shapes the torch allocator was asked for: {allocated}")

    if not ok:
        print("MISMATCH between HIP and torch results", file=sys.stderr)
        return 1
    print("OK: the HIP result matches torch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
