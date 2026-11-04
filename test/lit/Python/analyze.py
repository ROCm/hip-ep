#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

# Build a HIP module with the Python op classes, then inspect it with
# hip_mlir.ir.
#
# RUN: %python %s | FileCheck %s
# REQUIRES: hip_python

import hip_mlir.extras.types as T
from hip_mlir.dialects.func import FuncOp, ReturnOp
from hip_mlir.dialects.hip import ContextType, GatherNDOp, NonZeroOp
from hip_mlir.ir import (
    Context,
    InsertionPoint,
    IntegerAttr,
    Location,
    MemRefType,
    Module,
    ShapedType,
)

DEVICE_SPACE = 1
S = ShapedType.get_dynamic_size()


def run(f):
    print("\nTEST:", f.__name__)
    with Context(), Location.unknown():
        f()
    return f


def build_module() -> Module:
    module = Module.create()
    hip_ctx = ContextType.get()
    # T.memref without sizes builds an unranked memref.
    count = MemRefType.get(
        [], T.i32(), memory_space=IntegerAttr.get(T.i64(), DEVICE_SPACE)
    )
    with InsertionPoint(module.body):

        def nonzero_body(func):
            ctx_arg, inp, out, count_arg = func.arguments
            NonZeroOp([], ctx_arg, inp, out, count_arg, 5)
            ReturnOp([])

        FuncOp(
            "nonzero_static_bool",
            (
                [
                    hip_ctx,
                    T.memref(3, 4, T.bool(), memory_space=DEVICE_SPACE),
                    T.memref(2, S, T.i64(), memory_space=DEVICE_SPACE),
                    count,
                ],
                [],
            ),
            visibility="public",
            body_builder=nonzero_body,
        )

        def gather_body(func):
            ctx_arg, data, indices, output = func.arguments
            GatherNDOp(ctx_arg, data, indices, output, batch_dims=1)
            ReturnOp([])

        FuncOp(
            "gather_nd_batched",
            (
                [
                    hip_ctx,
                    T.memref(2, 3, 4, T.f32(), memory_space=DEVICE_SPACE),
                    T.memref(2, 2, 1, T.i64(), memory_space=DEVICE_SPACE),
                    T.memref(2, 2, 4, T.f32(), memory_space=DEVICE_SPACE),
                ],
                [],
            ),
            visibility="public",
            body_builder=gather_body,
        )
    return module


def funcs(module) -> list[FuncOp]:
    return [op for op in module.body.operations if isinstance(op, FuncOp)]


def walk(op, visit) -> None:
    visit(op)
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                walk(child, visit)


# CHECK-LABEL: TEST: testFunctionsAndOpCounts
@run
def testFunctionsAndOpCounts():
    module = build_module()
    # CHECK: FUNCS nonzero_static_bool gather_nd_batched
    print("FUNCS", " ".join(f.name.value for f in funcs(module)))

    counts: dict[str, int] = {}

    def tally(op) -> None:
        name = op.operation.name
        counts[name] = counts.get(name, 0) + 1

    walk(module.operation, tally)
    # CHECK: COUNT func.func 2
    # CHECK: COUNT hip.nonzero 1
    # CHECK: COUNT hip.gather_nd 1
    for name in ("func.func", "hip.nonzero", "hip.gather_nd"):
        print("COUNT", name, counts[name])


# CHECK-LABEL: TEST: testNonZeroSignature
@run
def testNonZeroSignature():
    module = build_module()
    args = funcs(module)[0].arguments
    # CHECK: ARG !hip.context
    # CHECK: ARG memref<3x4xi1, 1>
    # CHECK: ARG memref<2x?xi64, 1>
    # CHECK: ARG memref<i32, 1>
    for arg in args:
        print("ARG", arg.type)
    # Traversal returns the registered ContextType subclass, not Type.
    # CHECK: CTX_TYPE ContextType(!hip.context)
    print("CTX_TYPE", repr(args[0].type))
    # CHECK: CTX_ISA True
    print("CTX_ISA", ContextType.isinstance(args[0].type))
    # CHECK: CTX_ISA_MEMREF False
    print("CTX_ISA_MEMREF", ContextType.isinstance(args[1].type))


# CHECK-LABEL: TEST: testOpAccessors
@run
def testOpAccessors():
    module = build_module()
    nonzero_func, gather_func = funcs(module)
    # CHECK: BODY hip.nonzero
    # CHECK: IN i1
    # CHECK: DTYPE 5
    # CHECK: BODY func.return
    for op in nonzero_func.entry_block.operations:
        print("BODY", op.operation.name)
        if isinstance(op, NonZeroOp):
            print("IN", MemRefType(op.x.type).element_type)
            print("DTYPE", int(IntegerAttr(op.input_data_type)))

    gather = next(
        op for op in gather_func.entry_block.operations if isinstance(op, GatherNDOp)
    )
    # CHECK: GATHER_ELEMENT f32
    print("GATHER_ELEMENT", MemRefType(gather.data.type).element_type)
    # CHECK: GATHER_INDEX i64
    print("GATHER_INDEX", MemRefType(gather.indices.type).element_type)
    # CHECK: BATCH 1 : i64
    print("BATCH", gather.batch_dims)
    # CHECK: HAS_DTYPE False
    print("HAS_DTYPE", "input_data_type" in gather.attributes)
