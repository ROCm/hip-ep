// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s

// Binary einsum with a run-time batch through the full pipeline. The einsum
// result arrives unranked, so --hip-infer-loop-body-shapes has to give it a
// rank before the lowering can turn it into
//   transpose / reshape + hip.matmul -> wrap_hipblasLtMatmul
// and the graph output is sized from the batch read at run time.
//
// CHECK: module attributes {
// CHECK-SAME: hipdnn.input_count = 2
// CHECK-SAME: hipdnn.output_count = 1
// CHECK: llvm.func @wrap_hipblasLtMatmul
// CHECK: llvm.func @inference_init
// CHECK: llvm.func @inference_compute
// CHECK: llvm.func @inference_cleanup
// CHECK: llvm.func @inference_get_metadata_json
// CHECK-NOT: onnx.Einsum
// CHECK-NOT: onnx.Relu
module {
  func.func @main_graph(%arg0: tensor<?x3x4x5xf16> {onnx.name = "A"}, %arg1: tensor<3x6x5xf16> {onnx.name = "B"}) -> (tensor<?x3x4x6xf16> {onnx.name = "Y"}) {
    %0 = "onnx.Einsum"(%arg0, %arg1) {equation = "bhwc,hkc->bhwk", onnx_node_name = "einsum_node"} : (tensor<?x3x4x5xf16>, tensor<3x6x5xf16>) -> tensor<*xf16>
    %1 = "onnx.Relu"(%0) {onnx_node_name = "relu_node"} : (tensor<*xf16>) -> tensor<?x3x4x6xf16>
    "onnx.Return"(%1) : (tensor<?x3x4x6xf16>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
