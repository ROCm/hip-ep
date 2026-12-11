// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

func.func @main_graph(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

 // CHECK-LABEL: func.func @drop_axis(
 // CHECK: hip.reduce_sum
 // CHECK-SAME: keepdims = 0 : i64
func.func @drop_axis(%x: tensor<3x5xi64>, %axis: tensor<i64>) -> tensor<3xi64> {
  %r = "onnx.ReduceSum"(%x, %axis) {keepdims = 0 : si64, noop_with_empty_axes = 0 : si64} : (tensor<3x5xi64>, tensor<i64>) -> tensor<3xi64>
  return %r : tensor<3xi64>
}

 // CHECK-LABEL: func.func @lrn_si64(
 // CHECK: hip.lrn
 // CHECK-SAME: size = 3 : i64
func.func @lrn_si64(%x: tensor<2x8x4xf32>) -> tensor<2x8x4xf32> {
  %r = "onnx.LRN"(%x) {size = 3 : si64} : (tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
  return %r : tensor<2x8x4xf32>
}

 // CHECK-LABEL: func.func @lrn_i64(
 // CHECK: hip.lrn
 // CHECK-SAME: size = 3 : i64
func.func @lrn_i64(%x: tensor<2x8x4xf32>) -> tensor<2x8x4xf32> {
  %r = "onnx.LRN"(%x) {size = 3 : i64} : (tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
  return %r : tensor<2x8x4xf32>
}
