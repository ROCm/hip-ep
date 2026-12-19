// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-infer-loop-body-shapes | FileCheck %s

 // CHECK-LABEL: func.func @indices_shape(
 // CHECK: "onnx.GatherElements"
 // CHECK-SAME: -> tensor<?x1xf32>
func.func @indices_shape(%d: tensor<?x4xf32>, %i: tensor<?x1xi64>) -> tensor<*xf32> {
  %r = "onnx.GatherElements"(%d, %i) {axis = 0 : si64} : (tensor<?x4xf32>, tensor<?x1xi64>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

 // CHECK-LABEL: func.func @unknown_indices(
 // CHECK: "onnx.GatherElements"
 // CHECK-SAME: -> tensor<*xf32>
func.func @unknown_indices(%d: tensor<2x4xf32>, %i: tensor<*xi64>) -> tensor<*xf32> {
  %r = "onnx.GatherElements"(%d, %i) {axis = 0 : si64} : (tensor<2x4xf32>, tensor<*xi64>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

 // CHECK-LABEL: func.func @different_ranks(
 // CHECK: "onnx.GatherElements"
 // CHECK-SAME: -> tensor<*xf32>
func.func @different_ranks(%d: tensor<2x4xf32>, %i: tensor<2xi64>) -> tensor<*xf32> {
  %r = "onnx.GatherElements"(%d, %i) {axis = 0 : si64} : (tensor<2x4xf32>, tensor<2xi64>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}
