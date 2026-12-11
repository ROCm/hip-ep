// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --onnx-to-hip-pipeline --verify-each --split-input-file %s | FileCheck %s

// What this file tests: hip-fold-extract-slices
// (lib/Dialect/Hip/Transforms/FoldExtractSlices.cpp) where
// buildOnnxToHipPipelineHead runs it, through the buffer passes of the tail.
//
// The fold hands the reader of a Slice the Concat operand the Slice read. An
// operand can be a graph input, which a graph output must not alias.

// Slice reads the middle operand of a Concat nothing else reads: the two other
// operands are not computed, and nothing is copied into or out of a
// concatenation.
// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %{{[^:, ]+}}: memref<2x8x4x4xf32>, %[[B:[^:, ]+]]: memref<2x16x4x4xf32>, %{{[^:, ]+}}: memref<2x8x4x4xf32>)
// CHECK-NOT:     memref.copy
// CHECK-NOT:     memref.subview
// CHECK:         hip.sigmoid(%[[CTX]]) ins(%[[B]] : memref<2x16x4x4xf32>) outs(%[[S:.*]] : memref<2x16x4x4xf32>)
// CHECK-NOT:     hip.sigmoid
// CHECK-NOT:     memref.copy
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<2x16x4x4xf32>
// CHECK:         hip.tanh(%[[CTX]]) ins(%[[S]] : memref<2x16x4x4xf32>) outs(%[[OUT]] : memref<2x16x4x4xf32>)
// CHECK-NOT:     memref.copy
// CHECK:         return %[[OUT]]
module {
  func.func @main_graph(%a: tensor<2x8x4x4xf32>, %b: tensor<2x16x4x4xf32>, %c: tensor<2x8x4x4xf32>) -> tensor<2x16x4x4xf32> {
    %a1 = "onnx.Sigmoid"(%a) : (tensor<2x8x4x4xf32>) -> tensor<2x8x4x4xf32>
    %b1 = "onnx.Sigmoid"(%b) : (tensor<2x16x4x4xf32>) -> tensor<2x16x4x4xf32>
    %c1 = "onnx.Sigmoid"(%c) : (tensor<2x8x4x4xf32>) -> tensor<2x8x4x4xf32>
    %cat = "onnx.Concat"(%a1, %b1, %c1) {axis = 1 : si64} : (tensor<2x8x4x4xf32>, tensor<2x16x4x4xf32>, tensor<2x8x4x4xf32>) -> tensor<2x32x4x4xf32>
    %starts = "onnx.Constant"() {value = dense<[8]> : tensor<1xi64>} : () -> tensor<1xi64>
    %ends = "onnx.Constant"() {value = dense<[24]> : tensor<1xi64>} : () -> tensor<1xi64>
    %axes = "onnx.Constant"() {value = dense<[1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %s = "onnx.Slice"(%cat, %starts, %ends, %axes) : (tensor<2x32x4x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2x16x4x4xf32>
    %y = "onnx.Tanh"(%s) : (tensor<2x16x4x4xf32>) -> tensor<2x16x4x4xf32>
    return %y : tensor<2x16x4x4xf32>
  }
}

// -----

// The Slice is a graph output and the operand it reads is a graph input: the
// output is a runtime-owned buffer with a copy of the input, not the input.
// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %{{[^:, ]+}}: memref<2x8xf32>, %[[B:[^:, ]+]]: memref<2x16xf32>)
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<2x16xf32>
// CHECK:         memref.copy %[[B]], %[[OUT]]
// CHECK:         return %[[OUT]]
module {
  func.func @main_graph(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>) -> tensor<2x16xf32> {
    %cat = "onnx.Concat"(%a, %b) {axis = 1 : si64} : (tensor<2x8xf32>, tensor<2x16xf32>) -> tensor<2x24xf32>
    %starts = "onnx.Constant"() {value = dense<[8]> : tensor<1xi64>} : () -> tensor<1xi64>
    %ends = "onnx.Constant"() {value = dense<[24]> : tensor<1xi64>} : () -> tensor<1xi64>
    %axes = "onnx.Constant"() {value = dense<[1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %s = "onnx.Slice"(%cat, %starts, %ends, %axes) : (tensor<2x24xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2x16xf32>
    return %s : tensor<2x16xf32>
  }
}
