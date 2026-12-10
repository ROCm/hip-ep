// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// An ONNX ReduceSum followed by a Mul with the constant 1 / N becomes one
// hip.reduce_mean after conversion (lib/Dialect/Hip/IR/HipMulCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @spatial_mean
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x256x7x7xf32>)
  // CHECK-NOT: hip.reduce_sum
  // CHECK: hip.reduce_mean(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<8x256x7x7xf32>, tensor<2xi64>) outs(%{{.*}} : tensor<8x256x1x1xf32>) {reduced_axes = array<i64: 2, 3>} : tensor<8x256x1x1xf32>
  // CHECK-NOT: hip.mul
  func.func @spatial_mean(%x: tensor<8x256x7x7xf32>) -> tensor<8x256x1x1xf32> {
    %axes = "onnx.Constant"() {value = dense<[2, 3]> : tensor<2xi64>} : () -> tensor<2xi64>
    %c = "onnx.Constant"() {value = dense<0.0204081628> : tensor<f32>} : () -> tensor<f32>
    %s = "onnx.ReduceSum"(%x, %axes) {keepdims = 1 : si64} : (tensor<8x256x7x7xf32>, tensor<2xi64>) -> tensor<8x256x1x1xf32>
    %y = "onnx.Mul"(%s, %c) : (tensor<8x256x1x1xf32>, tensor<f32>) -> tensor<8x256x1x1xf32>
    return %y : tensor<8x256x1x1xf32>
  }

  // The factor first, a negative axis, no keepdims, f16: 0.0625 is 1 / 16.
  // CHECK-LABEL: func.func @last_axis_f16
  // CHECK-NOT: hip.reduce_sum
  // CHECK: hip.reduce_mean(%{{.*}}) ins(%{{.*}} : tensor<8x16xf16>, tensor<1xi64>) outs(%{{.*}} : tensor<8xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<8xf16>
  // CHECK-NOT: hip.mul
  func.func @last_axis_f16(%x: tensor<8x16xf16>) -> tensor<8xf16> {
    %axes = "onnx.Constant"() {value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %c = "onnx.Constant"() {value = dense<0.0625> : tensor<1xf16>} : () -> tensor<1xf16>
    %s = "onnx.ReduceSum"(%x, %axes) {keepdims = 0 : si64} : (tensor<8x16xf16>, tensor<1xi64>) -> tensor<8xf16>
    %y = "onnx.Mul"(%c, %s) : (tensor<1xf16>, tensor<8xf16>) -> tensor<8xf16>
    return %y : tensor<8xf16>
  }

  // KEEP: the factor is not 1 / N.
  // CHECK-LABEL: func.func @scaled_sum
  // CHECK: hip.reduce_sum
  // CHECK: hip.mul
  func.func @scaled_sum(%x: tensor<8x16xf32>) -> tensor<8x1xf32> {
    %axes = "onnx.Constant"() {value = dense<[1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %c = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %s = "onnx.ReduceSum"(%x, %axes) {keepdims = 1 : si64} : (tensor<8x16xf32>, tensor<1xi64>) -> tensor<8x1xf32>
    %y = "onnx.Mul"(%s, %c) : (tensor<8x1xf32>, tensor<f32>) -> tensor<8x1xf32>
    return %y : tensor<8x1xf32>
  }
}
