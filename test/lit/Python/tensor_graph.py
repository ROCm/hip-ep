#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

# Build tensor-level HIP graphs with the TableGen op classes, with static and
# dynamic batch extents, lower them with hip-tensor-to-llvm-pipeline and
# hipdnn-pipeline, and compile them in this process with hip_mlir.compiler.
# None of it needs a GPU.
#
# RUN: rm -rf %t && mkdir -p %t
# RUN: %python %s %t | FileCheck %s
# REQUIRES: hip_python

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Inputs"))

from hip_graphs import build_logical_not, build_mlp  # noqa: E402

from hip_mlir import compiler  # noqa: E402
from hip_mlir.ir import Context, Location, MLIRError, Module  # noqa: E402
from hip_mlir.passmanager import PassManager  # noqa: E402

OUTPUT_DIR = sys.argv[1]
GRAPH_IO_KEYS = [
    f"hipdnn.{kind}_{field}"
    for kind in ("input", "output")
    for field in ("count", "shapes", "element_sizes")
]


def strip_graph_io_metadata(module):
    """Removes the metadata the builders stamp and returns it as strings."""
    attributes = module.operation.attributes
    metadata = {key: str(attributes[key]) for key in GRAPH_IO_KEYS}
    for key in GRAPH_IO_KEYS:
        del attributes[key]
    return metadata


def run(f):
    print("\nTEST:", f.__name__)
    with Context(), Location.unknown():
        f()
    return f


# CHECK-LABEL: TEST: testBuild
@run
def testBuild():
    # CHECK: module attributes {hipdnn.input_count = 2 : i64, hipdnn.input_element_sizes = array<i64: 4, 4>, hipdnn.input_shapes = [array<i64: 2, 3>, array<i64: 3, 4>], hipdnn.output_count = 1 : i64, hipdnn.output_element_sizes = array<i64: 4>, hipdnn.output_shapes = [array<i64: 4, 2>]}
    # CHECK: func.func @main_graph(%{{.*}}: !hip.context, %{{.*}}: tensor<2x3xf32> {onnx.name = "x"}, %{{.*}}: tensor<3x4xf32> {onnx.name = "w"}) -> tensor<4x2xf32>
    # CHECK: hip.constant
    # CHECK: hip.matmul
    # CHECK: hip.add
    # CHECK: hip.gelu
    # CHECK: hip.transpose{{.*}}perm = [1, 0]
    print(build_mlp())


# A dynamic batch reaches every destination through tensor.dim of x.
# CHECK-LABEL: TEST: testBuildDynamic
@run
def testBuildDynamic():
    # CHECK: module attributes {hipdnn.input_count = 2 : i64, hipdnn.input_element_sizes = array<i64: 4, 4>, hipdnn.input_shapes = [array<i64: -9223372036854775808, 3>, array<i64: 3, 4>], hipdnn.output_count = 1 : i64, hipdnn.output_element_sizes = array<i64: 4>, hipdnn.output_shapes = [array<i64: 4, -9223372036854775808>]}
    # CHECK: func.func @main_graph(%{{.*}}: !hip.context, [[X:%[a-z0-9]+]]: tensor<?x3xf32> {onnx.name = "x"}, %{{.*}}: tensor<3x4xf32> {onnx.name = "w"}) -> tensor<4x?xf32>
    # CHECK: [[DIM:%[a-z0-9]+]] = tensor.dim [[X]], %{{.*}} : tensor<?x3xf32>
    # CHECK: tensor.empty([[DIM]]) : tensor<?x4xf32>
    # CHECK: hip.matmul
    # CHECK: hip.add{{.*}}tensor<?x4xf32>, tensor<4xf32>
    # CHECK: hip.gelu
    # CHECK: tensor.empty([[DIM]]) : tensor<4x?xf32>
    # CHECK: hip.transpose
    print(build_mlp(batch=None))


# i1 graph I/O occupies one byte per element.
# CHECK-LABEL: TEST: testGraphIOMetadata
@run
def testGraphIOMetadata():
    attributes = build_logical_not().operation.attributes
    # CHECK: inputs: 1 array<i64: 1> [array<i64: 6>]
    print(
        "inputs:",
        attributes["hipdnn.input_count"].value,
        attributes["hipdnn.input_element_sizes"],
        attributes["hipdnn.input_shapes"],
    )
    # CHECK: outputs: 1 array<i64: 1> [array<i64: 6>]
    print(
        "outputs:",
        attributes["hipdnn.output_count"].value,
        attributes["hipdnn.output_element_sizes"],
        attributes["hipdnn.output_shapes"],
    )


# record_graph_io_metadata records what convert-onnx-to-hip records for the
# same signature, including dynamic extents and i1.
# CHECK-LABEL: TEST: testGraphIOMetadataMatchesOnnxToHip
@run
def testGraphIOMetadataMatchesOnnxToHip():
    graphs = [
        ("mlp", build_mlp),
        ("dynamic mlp", lambda: build_mlp(batch=None)),
        ("logical not", build_logical_not),
    ]
    for name, build in graphs:
        module = build()
        recorded = strip_graph_io_metadata(module)
        PassManager.parse("builtin.module(convert-onnx-to-hip)").run(module.operation)
        converted = {
            key: str(module.operation.attributes[key]) for key in GRAPH_IO_KEYS
        }
        # CHECK: mlp: True
        # CHECK: dynamic mlp: True
        # CHECK: logical not: True
        print(f"{name}:", recorded == converted)


# CHECK-LABEL: TEST: testGraphIOMetadataRejectsUnranked
@run
def testGraphIOMetadataRejectsUnranked():
    module = Module.parse(
        "func.func @main_graph(%x: tensor<*xf32>) -> tensor<*xf32> {\n"
        "  return %x : tensor<*xf32>\n"
        "}"
    )
    try:
        compiler.record_graph_io_metadata(module)
    except TypeError as error:
        # CHECK: TypeError: non-tensor input type in @main_graph: tensor<*xf32>
        print("TypeError:", error)
    # CHECK: metadata written: False
    print("metadata written:", "hipdnn.input_count" in module.operation.attributes)


# hip-tensor-to-llvm-pipeline has no ONNX head to record the metadata, so a
# module without it fails to lower.
# CHECK-LABEL: TEST: testLowerWithoutMetadata
@run
def testLowerWithoutMetadata():
    module = build_mlp()
    strip_graph_io_metadata(module)
    try:
        PassManager.parse("builtin.module(hip-tensor-to-llvm-pipeline)").run(
            module.operation
        )
    except MLIRError:
        # CHECK: lowering failed with MLIRError
        print("lowering failed with MLIRError")


# hipdnn-pipeline accepts the same input because its ONNX head has nothing to
# convert.
# CHECK-LABEL: TEST: testLowerToLLVM
@run
def testLowerToLLVM():
    for pipeline in ("hip-tensor-to-llvm-pipeline", "hipdnn-pipeline"):
        module = build_mlp()
        PassManager.parse(f"builtin.module({pipeline})").run(module.operation)
        print("pipeline:", pipeline)
        print(module)
    # CHECK: pipeline: hip-tensor-to-llvm-pipeline
    # CHECK: hipdnn.input_element_sizes = array<i64: 4, 4>
    # CHECK-SAME: hipdnn.output_shapes = [array<i64: 4, 2>]
    # CHECK-NOT: hip.matmul
    # CHECK: llvm.func @inference_compute
    # CHECK: pipeline: hipdnn-pipeline
    # CHECK: hipdnn.input_element_sizes = array<i64: 4, 4>
    # CHECK-NOT: hip.matmul
    # CHECK: llvm.func @inference_compute


# The metadata keeps the dynamic extent as kDynamic, and the output is still
# allocated in the graph, with the shape it computes at run time.
# CHECK-LABEL: TEST: testLowerDynamic
@run
def testLowerDynamic():
    module = build_mlp(batch=None)
    PassManager.parse("builtin.module(hip-tensor-to-llvm-pipeline)").run(
        module.operation
    )
    attributes = module.operation.attributes
    # CHECK: input shapes: [array<i64: -9223372036854775808, 3>, array<i64: 3, 4>]
    print("input shapes:", attributes["hipdnn.input_shapes"])
    # CHECK: output shapes: [array<i64: 4, -9223372036854775808>]
    print("output shapes:", attributes["hipdnn.output_shapes"])
    # CHECK: allocates output: True
    print("allocates output:", "llvm.call @hipdnn_ep_alloc_output" in str(module))


# CHECK-LABEL: TEST: testCompile
@run
def testCompile():
    module = build_mlp()
    artifact = compiler.compile(module, os.path.join(OUTPUT_DIR, "mlp.bc"))
    # CHECK: artifact: mlp.bc True
    print(
        "artifact:",
        os.path.basename(artifact.path),
        os.path.getsize(artifact.path) > 0,
    )
    # The bias constant goes to a file named after the artifact.
    # CHECK: constants: True
    print("constants:", os.path.isfile(os.path.join(OUTPUT_DIR, "mlp.constants.bin")))
    # CHECK: output dtypes: ['float32']
    print("output dtypes:", [str(dtype) for dtype in artifact.output_dtypes])
    # The compiler worked on a copy.
    # CHECK: module unchanged: True
    print("module unchanged:", "hip.matmul" in str(module))

    dynamic = compiler.compile(
        build_mlp(batch=None), os.path.join(OUTPUT_DIR, "mlp_dynamic.bc")
    )
    # CHECK: dynamic artifact: mlp_dynamic.bc True ['float32']
    print(
        "dynamic artifact:",
        os.path.basename(dynamic.path),
        os.path.getsize(dynamic.path) > 0,
        [str(dtype) for dtype in dynamic.output_dtypes],
    )


# CHECK-LABEL: TEST: testCompileWithoutMainGraph
@run
def testCompileWithoutMainGraph():
    try:
        compiler.compile(Module.create(), os.path.join(OUTPUT_DIR, "empty.bc"))
    except ValueError as error:
        # CHECK: ValueError: the module has no @main_graph function
        print("ValueError:", error)
