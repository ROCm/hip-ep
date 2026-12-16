// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

// ============================================================================
// TEST PURPOSE:
// ONNX MatMul follows numpy.matmul: a 1-D A is promoted to [1, K], a 1-D B to
// [K, 1], and the inserted dims are dropped from the result. hip.matmul needs
// rank >= 2 operands, so the conversion expands the vector operand, runs
// hip.matmul on the promoted shapes and collapses the result to the declared
// type. Before this, a 1-D operand left the onnx.MatMul unconverted.
// ============================================================================

module {
  // B is a vector: [2, 8, 16] @ [16] -> [2, 8].
  // CHECK-LABEL: func.func @main_graph
  // CHECK: %[[B2:.*]] = tensor.expand_shape %{{.*}} {{\[\[}}0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<2x8x1xf32>
  // CHECK: %[[M:.*]] = hip.matmul(%{{.*}}) ins(%{{.*}}, %[[B2]] : tensor<2x8x16xf32>, tensor<16x1xf32>) outs(%[[INIT]] : tensor<2x8x1xf32>)
  // CHECK: tensor.collapse_shape %[[M]] {{\[\[}}0], [1, 2]] : tensor<2x8x1xf32> into tensor<2x8xf32>
  // CHECK-NOT: onnx.MatMul
  func.func @main_graph(%a: tensor<2x8x16xf32>, %b: tensor<16xf32>) -> tensor<2x8xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<16xf32>) -> tensor<2x8xf32>
    return %y : tensor<2x8xf32>
  }

  // A is a vector: [16] @ [2, 16, 4] -> [2, 4].
  // CHECK-LABEL: func.func @vector_a
  // CHECK: %[[A2:.*]] = tensor.expand_shape %{{.*}} {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
  // The promoted [1, 16] A is broadcast to B's batch (see test_matmul_batch_broadcast.mlir).
  // CHECK: %[[A3:.*]] = hip.expand(%{{.*}}) ins(%[[A2]], %{{.*}} : tensor<1x16xf32>, tensor<3xi64>) outs(%{{.*}} : tensor<2x1x16xf32>)
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<2x1x4xf32>
  // CHECK: %[[M:.*]] = hip.matmul(%{{.*}}) ins(%[[A3]], %{{.*}} : tensor<2x1x16xf32>, tensor<2x16x4xf32>) outs(%[[INIT]] : tensor<2x1x4xf32>)
  // CHECK: tensor.collapse_shape %[[M]] {{\[\[}}0], [1, 2]] : tensor<2x1x4xf32> into tensor<2x4xf32>
  // CHECK-NOT: onnx.MatMul
  func.func @vector_a(%a: tensor<16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<2x16x4xf32>) -> tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }

  // Both vectors: a dot product with a rank-0 result.
  // CHECK-LABEL: func.func @vector_both
  // CHECK: hip.matmul
  // CHECK-SAME: outs(%{{.*}} : tensor<1x1xf32>)
  // CHECK: tensor.collapse_shape %{{.*}} [] : tensor<1x1xf32> into tensor<f32>
  // CHECK-NOT: onnx.MatMul
  func.func @vector_both(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<f32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<16xf32>) -> tensor<f32>
    return %y : tensor<f32>
  }

  // A dynamic batch survives the promotion.
  // CHECK-LABEL: func.func @vector_b_dynamic_batch
  // CHECK: hip.matmul
  // CHECK-SAME: outs(%{{.*}} : tensor<?x8x1xf32>)
  // CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0], [1, 2]] : tensor<?x8x1xf32> into tensor<?x8xf32>
  func.func @vector_b_dynamic_batch(%a: tensor<?x8x16xf32>, %b: tensor<16xf32>) -> tensor<?x8xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<?x8x16xf32>, tensor<16xf32>) -> tensor<?x8xf32>
    return %y : tensor<?x8xf32>
  }
}
