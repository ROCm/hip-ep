// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-decompose-conv-transpose %s | FileCheck %s

// An ONNX ConvTranspose that only copies (one group per channel, stride ==
// kernel, no padding, a filter of ones) becomes a nearest hip.resize
// (CopyingConvTransposeToResize in lib/Dialect/Hip/Transforms/DecomposeConvTranspose.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @upsample_by_two
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<1x4x8x8xf32>)
  // CHECK-NOT: hip.conv_transpose
  // CHECK: hip.resize(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xf32>) outs(%{{.*}} : tensor<1x4x16x16xf32>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x4x16x16xf32>
  func.func @upsample_by_two(%x: tensor<1x4x8x8xf32>) -> tensor<1x4x16x16xf32> {
    %w = "onnx.Constant"() {value = dense<1.0> : tensor<4x1x2x2xf32>} : () -> tensor<4x1x2x2xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.ConvTranspose"(%x, %w, %none) {group = 4 : si64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0], dilations = [1, 1]} : (tensor<1x4x8x8xf32>, tensor<4x1x2x2xf32>, none) -> tensor<1x4x16x16xf32>
    return %y : tensor<1x4x16x16xf32>
  }

  // KEEP: the filter scales by 0.25.
  // CHECK-LABEL: func.func @scaling_filter
  // CHECK-NOT: hip.resize
  // CHECK-NOT: hip.conv_transpose
  // CHECK: hip.conv(
  func.func @scaling_filter(%x: tensor<1x4x8x8xf32>) -> tensor<1x4x16x16xf32> {
    %w = "onnx.Constant"() {value = dense<0.25> : tensor<4x1x2x2xf32>} : () -> tensor<4x1x2x2xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.ConvTranspose"(%x, %w, %none) {group = 4 : si64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0], dilations = [1, 1]} : (tensor<1x4x8x8xf32>, tensor<4x1x2x2xf32>, none) -> tensor<1x4x16x16xf32>
    return %y : tensor<1x4x16x16xf32>
  }
}
