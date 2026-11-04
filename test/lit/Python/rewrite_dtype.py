#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

# Build two hip.nonzero ops with the Python API, then rewrite input_data_type
# with hip_mlir.rewrite. Printing the module shows the edited assembly. The
# edited module still lowers through PassManager.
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
    StringAttr,
)
from hip_mlir.passmanager import PassManager
from hip_mlir.rewrite import RewritePatternSet, apply_patterns_and_fold_greedily

DEVICE_SPACE = 1
S = ShapedType.get_dynamic_size()

# Runtime dtype code selected from the input element type. The built ops
# intentionally carry different values so the rewrite is visible.
ELEMENT_TO_DTYPE = {"i1": 9, "f32": 1}


def run(f):
    print("\nTEST:", f.__name__)
    with Context(), Location.unknown():
        f()
    return f


def add_nonzero(name, input_type, output_rank, dtype) -> None:
    # T.memref without sizes builds an unranked memref.
    count = MemRefType.get(
        [], T.i32(), memory_space=IntegerAttr.get(T.i64(), DEVICE_SPACE)
    )

    def body(func):
        ctx_arg, inp, out, count_arg = func.arguments
        NonZeroOp([], ctx_arg, inp, out, count_arg, dtype)
        ReturnOp([])

    FuncOp(
        name,
        (
            [
                ContextType.get(),
                input_type,
                T.memref(output_rank, S, T.i64(), memory_space=DEVICE_SPACE),
                count,
            ],
            [],
        ),
        visibility="public",
        body_builder=body,
    )


def build_module() -> Module:
    module = Module.create()
    with InsertionPoint(module.body):
        add_nonzero(
            "nonzero_static_bool",
            T.memref(3, 4, T.bool(), memory_space=DEVICE_SPACE),
            2,
            5,
        )
        add_nonzero(
            "nonzero_static_f32",
            T.memref(2, 3, 4, T.f32(), memory_space=DEVICE_SPACE),
            3,
            0,
        )
    return module


def rewrite_dtypes(module) -> list[str]:
    """Apply the dtype pattern and return one log line per rewritten op."""
    log: list[str] = []

    def rewrite_nonzero(op, rewriter) -> bool | None:
        """Return None when the pattern applies, True when it does not match."""
        del rewriter
        element = str(MemRefType(op.operands[1].type).element_type)
        new = ELEMENT_TO_DTYPE[element]
        old = int(IntegerAttr(op.attributes["input_data_type"]))
        if old == new:
            return True
        op.attributes["input_data_type"] = IntegerAttr.get(T.i64(), new)
        name = StringAttr(op.operation.parent.attributes["sym_name"]).value
        log.append(f"{name} {element} {old} -> {new}")
        return None

    patterns = RewritePatternSet()
    patterns.add("hip.nonzero", rewrite_nonzero)
    apply_patterns_and_fold_greedily(module, patterns.freeze())
    return log


# CHECK-LABEL: TEST: testRewriteDtype
@run
def testRewriteDtype():
    module = build_module()
    # CHECK-DAG: REWRITE nonzero_static_bool i1 5 -> 9
    # CHECK-DAG: REWRITE nonzero_static_f32 f32 0 -> 1
    for line in rewrite_dtypes(module):
        print("REWRITE", line)
    # CHECK: func.func public @nonzero_static_bool
    # CHECK: input_data_type = 9 : i64
    # CHECK: func.func public @nonzero_static_f32
    # CHECK: input_data_type = 1 : i64
    print(module)


# CHECK-LABEL: TEST: testLowerRewritten
@run
def testLowerRewritten():
    module = build_module()
    rewrite_dtypes(module)
    PassManager.parse("builtin.module(convert-hip-to-llvm)").run(module.operation)
    # CHECK: llvm.call @wrap_nonzero
    # CHECK: llvm.call @wrap_nonzero
    # CHECK-NOT: hip.nonzero
    print(module)
