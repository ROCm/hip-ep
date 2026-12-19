// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s --implicit-check-not=onnx.Bitwise

// The three binary ops broadcast while NOT preserves the shape and element type.
func.func @main_graph(%a: tensor<?x1xi32>, %b: tensor<1x3xi32>) -> tensor<?x3xi32> {
  // CHECK-LABEL: func.func @main_graph
  // CHECK: tensor.dim
  // CHECK: %[[AND_INIT:.*]] = tensor.empty({{.*}}) : tensor<?x3xi32>
  // CHECK-NEXT: %[[AND:.*]] = hip.bitwise_and({{.*}}) ins({{.*}} : tensor<?x1xi32>, tensor<1x3xi32>) outs(%[[AND_INIT]] : tensor<?x3xi32>)
  // CHECK: %[[OR:.*]] = hip.bitwise_or({{.*}}) ins(%[[AND]], {{.*}} : tensor<?x3xi32>, tensor<1x3xi32>)
  // CHECK: %[[XOR:.*]] = hip.bitwise_xor({{.*}}) ins(%[[OR]], {{.*}} : tensor<?x3xi32>, tensor<?x1xi32>)
  // CHECK: hip.bitwise_not({{.*}}) ins(%[[XOR]] : tensor<?x3xi32>)
  %0 = "onnx.BitwiseAnd"(%a, %b) : (tensor<?x1xi32>, tensor<1x3xi32>) -> tensor<?x3xi32>
  %1 = "onnx.BitwiseOr"(%0, %b) : (tensor<?x3xi32>, tensor<1x3xi32>) -> tensor<?x3xi32>
  %2 = "onnx.BitwiseXor"(%1, %a) : (tensor<?x3xi32>, tensor<?x1xi32>) -> tensor<?x3xi32>
  %3 = "onnx.BitwiseNot"(%2) : (tensor<?x3xi32>) -> tensor<?x3xi32>
  return %3 : tensor<?x3xi32>
}

func.func @scalar_ui64(%a: tensor<ui64>) -> tensor<ui64> {
  // CHECK-LABEL: func.func @scalar_ui64
  // CHECK: tensor.empty() : tensor<ui64>
  // CHECK-NEXT: hip.bitwise_not({{.*}}) ins({{.*}} : tensor<ui64>)
  %0 = "onnx.BitwiseNot"(%a) : (tensor<ui64>) -> tensor<ui64>
  return %0 : tensor<ui64>
}
