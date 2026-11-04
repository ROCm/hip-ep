#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

# Build hip.nonzero with the TableGen Python op class, print it, and lower it.
# The printed text is the dialect assembly, produced by the op's printer.
#
# RUN: %python %s | FileCheck %s
# REQUIRES: hip_python

import hip_mlir.extras.types as T
from hip_mlir.dialects.func import FuncOp, ReturnOp
from hip_mlir.dialects.hip import ContextType, NonZeroOp
from hip_mlir.ir import (
    Context,
    InsertionPoint,
    IntegerAttr,
    Location,
    MemRefType,
    Module,
    ShapedType,
)
from hip_mlir.passmanager import PassManager

DEVICE_SPACE = 1
S = ShapedType.get_dynamic_size()


def run(f):
    print("\nTEST:", f.__name__)
    with Context(), Location.unknown():
        f()
    return f


def build_nonzero() -> Module:
    """Construct the module with FuncOp and NonZeroOp. No IR text is parsed."""
    module = Module.create()
    # T.memref without sizes builds an unranked memref.
    count = MemRefType.get(
        [], T.i32(), memory_space=IntegerAttr.get(T.i64(), DEVICE_SPACE)
    )
    with InsertionPoint(module.body):

        def body(func):
            ctx_arg, inp, out, count_arg = func.arguments
            NonZeroOp([], ctx_arg, inp, out, count_arg, 5)
            ReturnOp([])

        FuncOp(
            "nonzero_static_bool",
            (
                [
                    ContextType.get(),
                    T.memref(3, 4, T.bool(), memory_space=DEVICE_SPACE),
                    T.memref(2, S, T.i64(), memory_space=DEVICE_SPACE),
                    count,
                ],
                [],
            ),
            visibility="public",
            body_builder=body,
        )
    return module


# CHECK-LABEL: TEST: testNonZeroBuild
@run
def testNonZeroBuild():
    module = build_nonzero()
    func = module.body.operations[0]
    nonzero = next(
        op for op in func.entry_block.operations if isinstance(op, NonZeroOp)
    )
    # CHECK: BOUND hip.nonzero 5
    print("BOUND", nonzero.OPERATION_NAME, int(IntegerAttr(nonzero.input_data_type)))
    # CHECK: func.func public @nonzero_static_bool
    # CHECK-SAME: !hip.context
    # CHECK: hip.nonzero
    # CHECK-SAME: memref<3x4xi1, 1>
    # CHECK-SAME: input_data_type = 5
    print(module)


# CHECK-LABEL: TEST: testNonZeroLower
@run
def testNonZeroLower():
    module = build_nonzero()
    PassManager.parse("builtin.module(convert-hip-to-llvm)").run(module.operation)
    # CHECK: llvm.call @wrap_nonzero
    # CHECK-NOT: hip.nonzero
    print(module)
