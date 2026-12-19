// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --onnx-to-hip-pipeline --verify-each %s | FileCheck %s

// What this file tests: the default flow (buildOnnxToHipPipeline) runs
// hip-hoist-pointwise-over-upsample behind the shared head with broadcasts
// taken, which the head itself leaves to the rocMLIR flow.
//
// Mul(Expand(a), 2): the multiply runs on the per-channel input and the
// broadcast writes the graph output.

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: memref<1x8x1x1xf32>)
// CHECK:         hip.mul(%[[CTX]]) ins(%[[A]], %{{.*}} : memref<1x8x1x1xf32>, {{.*}}) outs(%[[M:.*]] : memref<1x8x1x1xf32>)
// CHECK:         hip.expand(%[[CTX]]) ins(%[[M]],
// CHECK:         return
module {
  func.func @main_graph(%a: tensor<1x8x1x1xf32>) -> tensor<1x8x16x16xf32> {
    %shape = "onnx.Constant"() {value = dense<[1, 8, 16, 16]> : tensor<4xi64>} : () -> tensor<4xi64>
    %two = "onnx.Constant"() {value = dense<2.0> : tensor<f32>} : () -> tensor<f32>
    %x = "onnx.Expand"(%a, %shape) : (tensor<1x8x1x1xf32>, tensor<4xi64>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Mul"(%x, %two) : (tensor<1x8x16x16xf32>, tensor<f32>) -> tensor<1x8x16x16xf32>
    return %y : tensor<1x8x16x16xf32>
  }
}
