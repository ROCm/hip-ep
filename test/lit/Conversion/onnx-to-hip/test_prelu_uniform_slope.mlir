// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// An ONNX PRelu whose constant slope is one value lowers to a hip.prelu that
// the canonicalizer turns into a hip.leaky_relu
// (lib/Dialect/Hip/IR/HipPReluCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @per_channel_uniform
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<1x4x8x8xf32>)
  // CHECK-NEXT: %[[E:.*]] = tensor.empty() : tensor<1x4x8x8xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.leaky_relu(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xf32>) outs(%[[E]] : tensor<1x4x8x8xf32>) {alpha = 2.500000e-01 : f64} : tensor<1x4x8x8xf32>
  // CHECK-NEXT: return %[[Y]]
  func.func @per_channel_uniform(%x: tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32> {
    %slope = "onnx.Constant"() {value = dense<0.25> : tensor<4x1x1xf32>} : () -> tensor<4x1x1xf32>
    %y = "onnx.PRelu"(%x, %slope) : (tensor<1x4x8x8xf32>, tensor<4x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %y : tensor<1x4x8x8xf32>
  }

  // KEEP: a slope per channel.
  // CHECK-LABEL: func.func @per_channel_different
  // CHECK: hip.prelu
  func.func @per_channel_different(%x: tensor<1x2x8x8xf32>) -> tensor<1x2x8x8xf32> {
    %slope = "onnx.Constant"() {value = dense<[[[0.25]], [[0.5]]]> : tensor<2x1x1xf32>} : () -> tensor<2x1x1xf32>
    %y = "onnx.PRelu"(%x, %slope) : (tensor<1x2x8x8xf32>, tensor<2x1x1xf32>) -> tensor<1x2x8x8xf32>
    return %y : tensor<1x2x8x8xf32>
  }
}
