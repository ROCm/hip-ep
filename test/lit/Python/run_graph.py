#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

# Compile tensor-level HIP graphs with hip_mlir.compiler, run them on the GPU
# with hip_mlir.runtime, and compare the outputs with numpy. One graph has a
# dynamic batch extent.
#
# RUN: rm -rf %t && mkdir -p %t
# RUN: %python %s %t | FileCheck %s
# REQUIRES: hip_python, hip_gpu

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Inputs"))

from hip_graphs import (  # noqa: E402
    build_logical_not,
    build_mlp,
    build_scale,
    mlp_reference,
)

from hip_mlir import compiler, runtime  # noqa: E402
from hip_mlir.ir import Context, Location  # noqa: E402

OUTPUT_DIR = sys.argv[1]


def run(f):
    print("\nTEST:", f.__name__)
    with Context(), Location.unknown():
        f()
    return f


# CHECK-LABEL: TEST: testMlp
@run
def testMlp():
    artifact = compiler.compile(build_mlp(), os.path.join(OUTPUT_DIR, "mlp.bc"))
    model = runtime.Model(artifact)
    # CHECK: inputs: [((2, 3), 4), ((3, 4), 4)]
    print("inputs:", [(info.shape, info.element_size) for info in model.inputs])
    # One loaded model runs any number of times.
    rng = np.random.default_rng(0)
    for trial in range(2):
        x = rng.standard_normal((2, 3), dtype=np.float32)
        w = rng.standard_normal((3, 4), dtype=np.float32)
        (output,) = model.run(x, w)
        matches = np.allclose(output, mlp_reference(x, w), rtol=1e-3, atol=1e-4)
        # CHECK: run 0: (4, 2) float32 True
        # CHECK: run 1: (4, 2) float32 True
        print(f"run {trial}:", output.shape, output.dtype, matches)


# One model with a dynamic batch runs every batch size; the output takes the
# shape the graph computes for that run.
# CHECK-LABEL: TEST: testDynamicBatch
@run
def testDynamicBatch():
    artifact = compiler.compile(
        build_mlp(batch=None), os.path.join(OUTPUT_DIR, "mlp_dynamic.bc")
    )
    model = runtime.Model(artifact)
    # CHECK: inputs: [((None, 3), 4), ((3, 4), 4)]
    print("inputs:", [(info.shape, info.element_size) for info in model.inputs])
    # CHECK: outputs: [((4, None), 4)]
    print("outputs:", [(info.shape, info.element_size) for info in model.outputs])
    rng = np.random.default_rng(1)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    for batch in (1, 5, 2):
        x = rng.standard_normal((batch, 3), dtype=np.float32)
        (output,) = model.run(x, w)
        matches = np.allclose(output, mlp_reference(x, w), rtol=1e-3, atol=1e-4)
        # CHECK: batch 1: (4, 1) True
        # CHECK: batch 5: (4, 5) True
        # CHECK: batch 2: (4, 2) True
        print(f"batch {batch}:", output.shape, matches)
    # Only the dynamic extent may vary.
    try:
        model.run(np.zeros((2, 5), np.float32), w)
    except ValueError as error:
        # CHECK: ValueError: input 0 has shape (2, 5), the graph expects (None, 3)
        print("ValueError:", error)


# CHECK-LABEL: TEST: testLogicalNot
@run
def testLogicalNot():
    artifact = compiler.compile(build_logical_not(), os.path.join(OUTPUT_DIR, "not.bc"))
    mask = np.array([True, False, False, True, True, False])
    (output,) = runtime.run(artifact, mask)
    # CHECK: [False, True, True, False, False, True] bool
    print(output.tolist(), output.dtype)


# A 0-d input has an empty shape (its metadata entry has no "shape" at all).
# CHECK-LABEL: TEST: testScalarInput
@run
def testScalarInput():
    artifact = compiler.compile(build_scale(), os.path.join(OUTPUT_DIR, "scale.bc"))
    model = runtime.Model(artifact)
    # CHECK: inputs: [((4,), 4), ((), 4)]
    print("inputs:", [(info.shape, info.element_size) for info in model.inputs])
    x = np.arange(4, dtype=np.float32)
    (output,) = model.run(x, np.array(2.5, np.float32))
    # CHECK: [0.0, 2.5, 5.0, 7.5]
    print(output.tolist())
