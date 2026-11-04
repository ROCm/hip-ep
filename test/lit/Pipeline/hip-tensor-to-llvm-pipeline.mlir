// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// hip-tensor-to-llvm-pipeline: HIP tensor IR written without ONNX ops, lowered
// to the LLVM dialect with the C interface.
//
// The input is what the hip_mlir Python op builders produce:
// - a @main_graph that takes !hip.context first, with HIP DPS ops on tensors
//   and tensor.empty destinations;
// - the graph I/O metadata that hip_mlir.compiler.record_graph_io_metadata
//   stamps on the module. The pipeline has no ONNX head, so it needs it.
//
// hipdnn-pipeline accepts the same input. Its ONNX head has nothing to
// convert, and convert-onnx-to-hip records the same metadata again.
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt %s --hip-tensor-to-llvm-pipeline --verify-each \
// RUN:   | FileCheck %s --implicit-check-not=hip.matmul \
// RUN:       --implicit-check-not=hip.gelu --implicit-check-not=hip.transpose
// RUN: hip-mlir-opt %s --hipdnn-pipeline \
// RUN:   | FileCheck %s --implicit-check-not=hip.matmul \
// RUN:       --implicit-check-not=hip.gelu --implicit-check-not=hip.transpose

// CHECK-LABEL: module attributes {
// CHECK-SAME: hipdnn.input_count = 2 : i64
// CHECK-SAME: hipdnn.input_element_sizes = array<i64: 4, 4>
// CHECK-SAME: hipdnn.input_shapes = [array<i64: 2, 3>, array<i64: 3, 4>]
// CHECK-SAME: hipdnn.output_count = 1 : i64
// CHECK-SAME: hipdnn.output_element_sizes = array<i64: 4>
// CHECK-SAME: hipdnn.output_shapes = [array<i64: 4, 2>]

// Each HIP op becomes its runtime call, in graph order. The output buffer is
// allocated in-graph, before the transpose that writes it.
// CHECK-LABEL: llvm.func private @main_graph_internal(
// CHECK: llvm.call @wrap_hipblasLtMatmul(
// CHECK: llvm.call @wrap_gelu(
// CHECK: llvm.call @hipdnn_ep_alloc_output(
// CHECK: llvm.call @wrap_transpose(

// The C-ABI entry point is emitted.
// CHECK-LABEL: llvm.func @inference_compute(

module attributes {hipdnn.input_count = 2 : i64, hipdnn.input_element_sizes = array<i64: 4, 4>, hipdnn.input_shapes = [array<i64: 2, 3>, array<i64: 3, 4>], hipdnn.output_count = 1 : i64, hipdnn.output_element_sizes = array<i64: 4>, hipdnn.output_shapes = [array<i64: 4, 2>]} {
  func.func @main_graph(%arg0: !hip.context, %arg1: tensor<2x3xf32> {onnx.name = "x"}, %arg2: tensor<3x4xf32> {onnx.name = "w"}) -> tensor<4x2xf32> {
    %0 = tensor.empty() : tensor<2x4xf32>
    %1 = hip.matmul(%arg0) ins(%arg1, %arg2 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%0 : tensor<2x4xf32>) : tensor<2x4xf32>
    %2 = tensor.empty() : tensor<2x4xf32>
    %3 = hip.gelu(%arg0) ins(%1 : tensor<2x4xf32>) outs(%2 : tensor<2x4xf32>) : tensor<2x4xf32>
    %4 = tensor.empty() : tensor<4x2xf32>
    %5 = hip.transpose(%arg0) ins(%3 : tensor<2x4xf32>) outs(%4 : tensor<4x2xf32>) {perm = [1, 0]} : tensor<4x2xf32>
    return %5 : tensor<4x2xf32>
  }
}
