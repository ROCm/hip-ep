// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// An ONNX reduction over axes of extent 1 lowers to a HIP reduction that the
// canonicalizer replaces by its input or by a collapse of it
// (lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // A global average pool written as ReduceMean, on a 1x1 feature map.
  // CHECK-LABEL: func.func @mean_keepdims
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<2x8x1x1xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<2x8x1x1xf32>
  func.func @mean_keepdims(%x: tensor<2x8x1x1xf32>) -> tensor<2x8x1x1xf32> {
    %axes = "onnx.Constant"() {value = dense<[2, 3]> : tensor<2xi64>} : () -> tensor<2xi64>
    %r = "onnx.ReduceMean"(%x, %axes) {keepdims = 1 : si64} : (tensor<2x8x1x1xf32>, tensor<2xi64>) -> tensor<2x8x1x1xf32>
    return %r : tensor<2x8x1x1xf32>
  }

  // CHECK-LABEL: func.func @sum_no_keepdims
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<?x8x1x1xf32>)
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0], [1, 2, 3]] : tensor<?x8x1x1xf32> into tensor<?x8xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<?x8xf32>
  func.func @sum_no_keepdims(%x: tensor<?x8x1x1xf32>) -> tensor<?x8xf32> {
    %axes = "onnx.Constant"() {value = dense<[-1, 2]> : tensor<2xi64>} : () -> tensor<2xi64>
    %r = "onnx.ReduceSum"(%x, %axes) {keepdims = 0 : si64} : (tensor<?x8x1x1xf32>, tensor<2xi64>) -> tensor<?x8xf32>
    return %r : tensor<?x8xf32>
  }

  // A real reduction still runs.
  // CHECK-LABEL: func.func @mean_computes
  // CHECK: hip.reduce_mean
  func.func @mean_computes(%x: tensor<2x8x7x7xf32>) -> tensor<2x8x1x1xf32> {
    %axes = "onnx.Constant"() {value = dense<[2, 3]> : tensor<2xi64>} : () -> tensor<2xi64>
    %r = "onnx.ReduceMean"(%x, %axes) {keepdims = 1 : si64} : (tensor<2x8x7x7xf32>, tensor<2xi64>) -> tensor<2x8x1x1xf32>
    return %r : tensor<2x8x1x1xf32>
  }
}
