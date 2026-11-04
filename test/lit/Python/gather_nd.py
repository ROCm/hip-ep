#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

# Build hip.gather_nd with the TableGen Python op class, print it, and lower it.
#
# RUN: %python %s | FileCheck %s
# REQUIRES: hip_python

import hip_mlir.extras.types as T
from hip_mlir.dialects.func import FuncOp, ReturnOp
from hip_mlir.dialects.hip import ContextType, GatherNDOp
from hip_mlir.ir import Context, InsertionPoint, Location, Module
from hip_mlir.passmanager import PassManager

DEVICE_SPACE = 1


def run(f):
    print("\nTEST:", f.__name__)
    with Context(), Location.unknown():
        f()
    return f


def build_gather_nd() -> Module:
    module = Module.create()
    with InsertionPoint(module.body):

        def body(func):
            ctx_arg, data, indices, output = func.arguments
            GatherNDOp(ctx_arg, data, indices, output)
            ReturnOp([])

        FuncOp(
            "gather_nd_default",
            (
                [
                    ContextType.get(),
                    T.memref(2, 2, T.f32(), memory_space=DEVICE_SPACE),
                    T.memref(2, 2, T.i64(), memory_space=DEVICE_SPACE),
                    T.memref(2, T.f32(), memory_space=DEVICE_SPACE),
                ],
                [],
            ),
            visibility="public",
            body_builder=body,
        )
    return module


# CHECK-LABEL: TEST: testGatherNDBuild
@run
def testGatherNDBuild():
    # CHECK: func.func public @gather_nd_default
    # CHECK: hip.gather_nd
    # CHECK-SAME: memref<2x2xf32, 1>
    # CHECK-SAME: memref<2x2xi64, 1>
    print(build_gather_nd())


# CHECK-LABEL: TEST: testGatherNDLower
@run
def testGatherNDLower():
    module = build_gather_nd()
    PassManager.parse("builtin.module(convert-hip-to-llvm)").run(module.operation)
    # CHECK: llvm.call @wrap_gather_nd
    # CHECK-NOT: hip.gather_nd
    print(module)
