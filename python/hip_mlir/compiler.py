#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Compiles hip_mlir modules into per-model artifacts in this process.

compile() runs the pipeline and backend the Execution Provider uses, so the
module can hold ONNX IR or HIP tensor IR written with hip_mlir.dialects.hip.
The artifact can be run with hip_mlir.runtime.

record_graph_io_metadata() stamps the graph I/O metadata that
hip-tensor-to-llvm-pipeline expects on HIP tensor IR.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .dialects.hip import ContextType
from .ir import (
    ArrayAttr,
    DenseI64ArrayAttr,
    F16Type,
    F32Type,
    F64Type,
    FloatType,
    FunctionType,
    IntegerAttr,
    IntegerType,
    Module,
    RankedTensorType,
    SymbolTable,
    Type,
    TypeAttr,
)

__all__ = ["Artifact", "compile", "numpy_dtype", "record_graph_io_metadata"]


@dataclass(frozen=True)
class Artifact:
    """A compiled artifact and the numpy dtypes of its graph outputs.

    The artifact's metadata records only shapes and element sizes, so the
    dtypes are taken from @main_graph when the module is compiled.
    """

    path: str
    output_dtypes: tuple[np.dtype, ...]


def numpy_dtype(element_type: Type) -> np.dtype:
    """Returns the numpy dtype that stores elements of element_type."""
    if isinstance(element_type, F16Type):
        return np.dtype(np.float16)
    if isinstance(element_type, F32Type):
        return np.dtype(np.float32)
    if isinstance(element_type, F64Type):
        return np.dtype(np.float64)
    if isinstance(element_type, IntegerType):
        width = element_type.width
        if width == 1:
            return np.dtype(np.bool_)
        if width in (8, 16, 32, 64):
            kind = "u" if element_type.is_unsigned else "i"
            return np.dtype(f"{kind}{width // 8}")
    raise TypeError(f"no numpy dtype stores {element_type}")


def _main_graph_type(module: Module) -> FunctionType:
    try:
        graph = SymbolTable(module.operation)["main_graph"]
    except KeyError:
        raise ValueError("the module has no @main_graph function") from None
    return FunctionType(TypeAttr(graph.attributes["function_type"]).value)


def _graph_output_dtypes(module: Module) -> tuple[np.dtype, ...]:
    return tuple(
        numpy_dtype(RankedTensorType(result).element_type)
        for result in _main_graph_type(module).results
    )


def _graph_io_entries(types, kind: str) -> list[tuple[list[int], int]]:
    entries = []
    for graph_type in types:
        if isinstance(graph_type, ContextType):
            continue
        if not isinstance(graph_type, RankedTensorType):
            raise TypeError(f"non-tensor {kind} type in @main_graph: {graph_type}")
        element_type = graph_type.element_type
        if not isinstance(element_type, (IntegerType, FloatType)):
            raise TypeError(
                f"unsupported element type in @main_graph {kind}: {element_type}"
            )
        entries.append((graph_type.shape, (element_type.width + 7) // 8))
    return entries


def record_graph_io_metadata(module: Module) -> None:
    """Stamps the graph I/O metadata of @main_graph on module.

    Sets the module attributes hipdnn.{input,output}_{count,shapes,
    element_sizes}, which hip-generate-interface and the HIP-to-LLVM lowering
    read. convert-onnx-to-hip records them for ONNX input, and this follows
    the same rules: !hip.context arguments are skipped, dynamic extents keep
    ShapedType.get_dynamic_size(), and element sizes round up to whole bytes,
    so i1 is 1.

        @main_graph(!hip.context, tensor<?x3xf32>) -> tensor<6xi1>
          hipdnn.input_count = 1, hipdnn.input_element_sizes = array<i64: 4>,
          hipdnn.input_shapes = [array<i64: -9223372036854775808, 3>],
          hipdnn.output_count = 1, hipdnn.output_element_sizes = array<i64: 1>,
          hipdnn.output_shapes = [array<i64: 6>]

    Call it once @main_graph has its final signature. Raises TypeError for an
    argument or result that is not a ranked int or float tensor, without
    changing module.
    """
    function_type = _main_graph_type(module)
    entries = {
        "input": _graph_io_entries(function_type.inputs, "input"),
        "output": _graph_io_entries(function_type.results, "output"),
    }
    i64 = IntegerType.get_signless(64)
    attributes = module.operation.attributes
    for kind, kind_entries in entries.items():
        attributes[f"hipdnn.{kind}_count"] = IntegerAttr.get(i64, len(kind_entries))
        attributes[f"hipdnn.{kind}_shapes"] = ArrayAttr.get(
            [DenseI64ArrayAttr.get(shape) for shape, _ in kind_entries]
        )
        attributes[f"hipdnn.{kind}_element_sizes"] = DenseI64ArrayAttr.get(
            [size for _, size in kind_entries]
        )


def compile(
    module: Module,
    output_path: str | os.PathLike,
    *,
    native: bool = False,
    opt_level: int = 2,
) -> Artifact:
    """Compiles module into an artifact at output_path.

    The artifact is LLVM bitcode (.bc) unless native is set, which produces a
    .dll or .so. module is not modified. Constants are written next to the
    artifact as <name>.constants.bin, where <name> is the module's sym_name or
    else the stem of output_path. Raises RuntimeError when compilation fails;
    MLIR diagnostics are printed to stderr.
    """
    from ._mlir_libs import _hipCompiler

    output_dtypes = _graph_output_dtypes(module)
    path = os.path.abspath(os.fspath(output_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _hipCompiler.compile_module(module, path, native=native, opt_level=opt_level)
    return Artifact(path, output_dtypes)
