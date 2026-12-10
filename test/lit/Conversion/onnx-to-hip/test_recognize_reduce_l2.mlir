// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// The ONNX spellings of an L2 norm that end in Sqrt(ReduceSum(x * x)) after
// conversion become one hip.reduce_l2
// (lib/Dialect/Hip/IR/HipSqrtCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @mul_sum_sqrt
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x512xf32>)
  // CHECK-NOT: hip.mul
  // CHECK-NOT: hip.reduce_sum
  // CHECK: hip.reduce_l2(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<8x512xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<8x1xf32>) {reduced_axes = array<i64: 1>} : tensor<8x1xf32>
  // CHECK-NOT: hip.sqrt
  func.func @mul_sum_sqrt(%x: tensor<8x512xf32>) -> tensor<8x1xf32> {
    %axes = "onnx.Constant"() {value = dense<[1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %q = "onnx.Mul"(%x, %x) : (tensor<8x512xf32>, tensor<8x512xf32>) -> tensor<8x512xf32>
    %s = "onnx.ReduceSum"(%q, %axes) {keepdims = 1 : si64} : (tensor<8x512xf32>, tensor<1xi64>) -> tensor<8x1xf32>
    %y = "onnx.Sqrt"(%s) : (tensor<8x1xf32>) -> tensor<8x1xf32>
    return %y : tensor<8x1xf32>
  }

  // ReduceSumSquare is lowered to a square and a sum.
  // CHECK-LABEL: func.func @sumsquare_sqrt
  // CHECK-NOT: hip.mul
  // CHECK: hip.reduce_l2(%{{.*}}) ins(%{{.*}} : tensor<8x512xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<8xf32>
  // CHECK-NOT: hip.sqrt
  func.func @sumsquare_sqrt(%x: tensor<8x512xf32>) -> tensor<8xf32> {
    %axes = "onnx.Constant"() {value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %s = "onnx.ReduceSumSquare"(%x, %axes) {keepdims = 0 : si64} : (tensor<8x512xf32>, tensor<1xi64>) -> tensor<8xf32>
    %y = "onnx.Sqrt"(%s) : (tensor<8xf32>) -> tensor<8xf32>
    return %y : tensor<8xf32>
  }

  // KEEP: a sum that is not of a square.
  // CHECK-LABEL: func.func @sum_sqrt
  // CHECK: hip.reduce_sum
  // CHECK: hip.sqrt
  func.func @sum_sqrt(%x: tensor<8x512xf32>) -> tensor<8x1xf32> {
    %axes = "onnx.Constant"() {value = dense<[1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %s = "onnx.ReduceSum"(%x, %axes) {keepdims = 1 : si64} : (tensor<8x512xf32>, tensor<1xi64>) -> tensor<8x1xf32>
    %y = "onnx.Sqrt"(%s) : (tensor<8x1xf32>) -> tensor<8x1xf32>
    return %y : tensor<8x1xf32>
  }
}
