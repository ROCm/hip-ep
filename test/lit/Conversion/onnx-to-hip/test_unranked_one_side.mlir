// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

func.func @main_graph(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

// CHECK-LABEL: func.func @unranked_Add_result(
// CHECK: "onnx.Add"
// CHECK-SAME: -> tensor<*xf32>
func.func @unranked_Add_result(%a0: tensor<4xf32>, %a1: tensor<4xf32>) -> tensor<*xf32> {
  %r = "onnx.Add"(%a0, %a1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// CHECK-LABEL: func.func @unranked_Mul_result(
// CHECK: "onnx.Mul"
// CHECK-SAME: -> tensor<*xf32>
func.func @unranked_Mul_result(%a0: tensor<4xf32>, %a1: tensor<4xf32>) -> tensor<*xf32> {
  %r = "onnx.Mul"(%a0, %a1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// CHECK-LABEL: func.func @unranked_Sub_result(
// CHECK: "onnx.Sub"
// CHECK-SAME: -> tensor<*xf32>
func.func @unranked_Sub_result(%a0: tensor<4xf32>, %a1: tensor<4xf32>) -> tensor<*xf32> {
  %r = "onnx.Sub"(%a0, %a1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// CHECK-LABEL: func.func @unranked_Div_result(
// CHECK: "onnx.Div"
// CHECK-SAME: -> tensor<*xf32>
func.func @unranked_Div_result(%a0: tensor<4xf32>, %a1: tensor<4xf32>) -> tensor<*xf32> {
  %r = "onnx.Div"(%a0, %a1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// CHECK-LABEL: func.func @unranked_Neg_result(
// CHECK: "onnx.Neg"
// CHECK-SAME: -> tensor<*xf32>
func.func @unranked_Neg_result(%a0: tensor<4xf32>) -> tensor<*xf32> {
  %r = "onnx.Neg"(%a0) : (tensor<4xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// CHECK-LABEL: func.func @unranked_GatherElements_result(
// CHECK: "onnx.GatherElements"
// CHECK-SAME: -> tensor<*xf32>
func.func @unranked_GatherElements_result(%a0: tensor<4xf32>, %a1: tensor<4xi64>) -> tensor<*xf32> {
  %r = "onnx.GatherElements"(%a0, %a1) {axis = 0 : si64} : (tensor<4xf32>, tensor<4xi64>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// CHECK-LABEL: func.func @unranked_GatherElements_indices(
// CHECK: "onnx.GatherElements"
// CHECK-SAME: -> tensor<4xf32>
func.func @unranked_GatherElements_indices(%a0: tensor<4xf32>, %a1: tensor<*xi64>) -> tensor<4xf32> {
  %r = "onnx.GatherElements"(%a0, %a1) {axis = 0 : si64} : (tensor<4xf32>, tensor<*xi64>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// CHECK-LABEL: func.func @ranked(
// CHECK: hip.gather_elements
func.func @ranked(%x: tensor<2x3xf32>, %i: tensor<2x2xi64>) -> tensor<2x2xf32> {
  %r = "onnx.GatherElements"(%x, %i) {axis = 1 : si64} : (tensor<2x3xf32>, tensor<2x2xi64>) -> tensor<2x2xf32>
  return %r : tensor<2x2xf32>
}
