// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --onnx-to-hip-pipeline --verify-each %s | FileCheck %s

// What this file tests: hip-hoist-pointwise-over-upsample
// (lib/Dialect/Hip/Transforms/HoistPointwiseOverUpsample.cpp) where
// buildOnnxToHipPipelineHead runs it, through the buffer passes of the tail.
//
// Add(Resize(a), Resize(b)) with nearest resizes: the add runs on the two
// graph inputs into a pooled buffer of the input size, and the one resize
// writes the graph output.

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: memref<1x8x4x4xf32>, %[[B:[^:, ]+]]: memref<1x8x4x4xf32>)
// CHECK-NOT:     hip.resize
// CHECK:         hip.add(%[[CTX]]) ins(%[[A]], %[[B]] : memref<1x8x4x4xf32>, memref<1x8x4x4xf32>) outs(%[[S:.*]] : memref<1x8x4x4xf32>)
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<1x8x8x8xf32>
// CHECK:         hip.resize(%[[CTX]]) ins(%[[S]] : memref<1x8x4x4xf32>) outs(%[[OUT]] : memref<1x8x8x8xf32>)
// CHECK-NOT:     hip.resize
// CHECK:         return %[[OUT]]
module {
  func.func @main_graph(%a: tensor<1x8x4x4xf32>, %b: tensor<1x8x4x4xf32>) -> tensor<1x8x8x8xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %ra = "onnx.Resize"(%a, %roi, %scales) {mode = "nearest", coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x8x8xf32>
    %rb = "onnx.Resize"(%b, %roi, %scales) {mode = "nearest", coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x8x8xf32>
    %y = "onnx.Add"(%ra, %rb) : (tensor<1x8x8x8xf32>, tensor<1x8x8x8xf32>) -> tensor<1x8x8x8xf32>
    return %y : tensor<1x8x8x8xf32>
  }
}
