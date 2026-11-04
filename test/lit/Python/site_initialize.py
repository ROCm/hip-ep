#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

# Importing hip_mlir.ir runs hip_mlir._mlir_libs._site_initialize_0, which
# registers the HIP dialect and passes and disables multithreading for new
# contexts. hip_mlir is self-contained: the upstream mlir package is not used.
#
# RUN: %python %s | FileCheck %s
# REQUIRES: hip_python

import sys

from hip_mlir.ir import (
    Context,
    InsertionPoint,
    Location,
    MLIRError,
    Module,
    Operation,
    ThreadPool,
)
from hip_mlir.passmanager import PassManager


def run(f):
    print("\nTEST:", f.__name__)
    with Context(), Location.unknown():
        f()
    return f


# CHECK-LABEL: TEST: testOwnPackage
@run
def testOwnPackage():
    # CHECK: CAPSULE <capsule object "hip_mlir.ir.Context._CAPIPtr"
    print("CAPSULE", Context.current._CAPIPtr)
    # CHECK: UPSTREAM_MLIR_IMPORTED False
    print("UPSTREAM_MLIR_IMPORTED", "mlir" in sys.modules)


# CHECK-LABEL: TEST: testHipRegistered
@run
def testHipRegistered():
    # CHECK: OP True
    print("OP", Context.current.is_registered_operation("hip.nonzero"))
    # CHECK: PASS builtin.module(convert-hip-to-llvm
    print("PASS", PassManager.parse("builtin.module(convert-hip-to-llvm)"))


# CHECK-LABEL: TEST: testUnknownHipOpRejected
@run
def testUnknownHipOpRejected():
    module = Module.create()
    with InsertionPoint(module.body):
        Operation.create("hip.not_an_op")
    try:
        module.operation.verify()
    except MLIRError as e:
        # CHECK: unregistered operation 'hip.not_an_op' found in dialect ('hip')
        # CHECK-SAME: does not allow unknown operations
        print(e)


# CHECK-LABEL: TEST: testMultithreadingDisabled
@run
def testMultithreadingDisabled():
    # Context rejects an explicit thread pool once a site initializer has set
    # disable_multithreading.
    try:
        Context(thread_pool=ThreadPool())
    except ValueError as e:
        # CHECK: disable_multithreading flag is True
        print(e)
