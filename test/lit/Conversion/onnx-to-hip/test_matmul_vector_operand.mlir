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
  // CHECK-LABEL: func.func @main_graph(%arg0: !hip.context, %arg1: tensor<2x8x16xf32>, %arg2: tensor<16xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[B2:.*]] = tensor.expand_shape %arg2 {{\[\[}}0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x8x1xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[B2]] : tensor<2x8x16xf32>, tensor<16x1xf32>) outs(%[[INIT]] : tensor<2x8x1xf32>) : tensor<2x8x1xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[M]] {{\[\[}}0], [1, 2]] : tensor<2x8x1xf32> into tensor<2x8xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x8xf32>
  func.func @main_graph(%a: tensor<2x8x16xf32>, %b: tensor<16xf32>) -> tensor<2x8xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<16xf32>) -> tensor<2x8xf32>
    return %y : tensor<2x8xf32>
  }

  // A is a vector: [16] @ [2, 16, 4] -> [2, 4].
  // CHECK-LABEL: func.func @vector_a(%arg0: !hip.context, %arg1: tensor<16xf32>, %arg2: tensor<2x16x4xf32>) -> tensor<2x4xf32> {
  // CHECK-NEXT: %[[SHAPE:.*]] = arith.constant dense<[2, 1, 16]> : tensor<3xi64>
  // CHECK-NEXT: %[[A2:.*]] = tensor.expand_shape %arg1 {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
  // CHECK-NEXT: %[[EINIT:.*]] = tensor.empty() : tensor<2x1x16xf32>
  // CHECK-NEXT: %[[A3:.*]] = hip.expand(%arg0) ins(%[[A2]], %[[SHAPE]] : tensor<1x16xf32>, tensor<3xi64>) outs(%[[EINIT]] : tensor<2x1x16xf32>) : tensor<2x1x16xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x1x4xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%[[A3]], %arg2 : tensor<2x1x16xf32>, tensor<2x16x4xf32>) outs(%[[INIT]] : tensor<2x1x4xf32>) : tensor<2x1x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[M]] {{\[\[}}0], [1, 2]] : tensor<2x1x4xf32> into tensor<2x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x4xf32>
  func.func @vector_a(%a: tensor<16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<2x16x4xf32>) -> tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }

  // Both vectors: a dot product with a rank-0 result.
  // CHECK-LABEL: func.func @vector_both(%arg0: !hip.context, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<f32> {
  // CHECK-NEXT: %[[A2:.*]] = tensor.expand_shape %arg1 {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
  // CHECK-NEXT: %[[B2:.*]] = tensor.expand_shape %arg2 {{\[\[}}0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<1x1xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%[[A2]], %[[B2]] : tensor<1x16xf32>, tensor<16x1xf32>) outs(%[[INIT]] : tensor<1x1xf32>) : tensor<1x1xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[M]] [] : tensor<1x1xf32> into tensor<f32>
  // CHECK-NEXT: return %[[Y]] : tensor<f32>
  func.func @vector_both(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<f32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<16xf32>) -> tensor<f32>
    return %y : tensor<f32>
  }

  // A dynamic batch survives the promotion.
  // CHECK-LABEL: func.func @vector_b_dynamic_batch(%arg0: !hip.context, %arg1: tensor<?x8x16xf32>, %arg2: tensor<16xf32>) -> tensor<?x8xf32> {
  // CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
  // CHECK-NEXT: %[[B2:.*]] = tensor.expand_shape %arg2 {{\[\[}}0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
  // CHECK-NEXT: %[[DIM:.*]] = tensor.dim %arg1, %[[C0]] : tensor<?x8x16xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty(%[[DIM]]) : tensor<?x8x1xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[B2]] : tensor<?x8x16xf32>, tensor<16x1xf32>) outs(%[[INIT]] : tensor<?x8x1xf32>) : tensor<?x8x1xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[M]] {{\[\[}}0], [1, 2]] : tensor<?x8x1xf32> into tensor<?x8xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<?x8xf32>
  func.func @vector_b_dynamic_batch(%a: tensor<?x8x16xf32>, %b: tensor<16xf32>) -> tensor<?x8xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<?x8x16xf32>, tensor<16xf32>) -> tensor<?x8xf32>
    return %y : tensor<?x8xf32>
  }

  // Explicit transpose of a non-square matrix A folds into hip.matmul transA.
  // CHECK-LABEL: func.func @vector_b_transposed_matrix(%arg0: !hip.context, %arg1: tensor<16x4xf32>, %arg2: tensor<16xf32>) -> tensor<4xf32> {
  // CHECK-NEXT: %[[B2:.*]] = tensor.expand_shape %arg2 {{\[\[}}0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<4x1xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[B2]] : tensor<16x4xf32>, tensor<16x1xf32>) outs(%[[INIT]] : tensor<4x1xf32>) {transA = 1 : i64} : tensor<4x1xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[M]] {{\[\[}}0, 1]] : tensor<4x1xf32> into tensor<4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<4xf32>
  func.func @vector_b_transposed_matrix(%a: tensor<16x4xf32>, %b: tensor<16xf32>) -> tensor<4xf32> {
    %at = "onnx.Transpose"(%a) {perm = [1, 0]} : (tensor<16x4xf32>) -> tensor<4x16xf32>
    %y = "onnx.MatMul"(%at, %b) : (tensor<4x16xf32>, tensor<16xf32>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }

  // Explicit transpose of a batched non-square matrix B folds into transB.
  // CHECK-LABEL: func.func @vector_a_transposed_matrix(%arg0: !hip.context, %arg1: tensor<16xf32>, %arg2: tensor<2x4x16xf32>) -> tensor<2x4xf32> {
  // CHECK-NEXT: %[[SHAPE:.*]] = arith.constant dense<[2, 1, 16]> : tensor<3xi64>
  // CHECK-NEXT: %[[A2:.*]] = tensor.expand_shape %arg1 {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
  // CHECK-NEXT: %[[EINIT:.*]] = tensor.empty() : tensor<2x1x16xf32>
  // CHECK-NEXT: %[[A3:.*]] = hip.expand(%arg0) ins(%[[A2]], %[[SHAPE]] : tensor<1x16xf32>, tensor<3xi64>) outs(%[[EINIT]] : tensor<2x1x16xf32>) : tensor<2x1x16xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x1x4xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%[[A3]], %arg2 : tensor<2x1x16xf32>, tensor<2x4x16xf32>) outs(%[[INIT]] : tensor<2x1x4xf32>) {transB = 1 : i64} : tensor<2x1x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[M]] {{\[\[}}0], [1, 2]] : tensor<2x1x4xf32> into tensor<2x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x4xf32>
  func.func @vector_a_transposed_matrix(%a: tensor<16xf32>, %b: tensor<2x4x16xf32>) -> tensor<2x4xf32> {
    %bt = "onnx.Transpose"(%b) {perm = [0, 2, 1]} : (tensor<2x4x16xf32>) -> tensor<2x16x4xf32>
    %y = "onnx.MatMul"(%a, %bt) : (tensor<16xf32>, tensor<2x16x4xf32>) -> tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }

  // Declared dynamic result collapses to the inferred static type then casts.
  // CHECK-LABEL: func.func @vector_b_declared_dynamic_result(%arg0: !hip.context, %arg1: tensor<4x64xf32>, %arg2: tensor<64xf32>) -> tensor<?xf32> {
  // CHECK-NEXT: %[[B2:.*]] = tensor.expand_shape %arg2 {{\[\[}}0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<4x1xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[B2]] : tensor<4x64xf32>, tensor<64x1xf32>) outs(%[[INIT]] : tensor<4x1xf32>) : tensor<4x1xf32>
  // CHECK-NEXT: %[[C:.*]] = tensor.collapse_shape %[[M]] {{\[\[}}0, 1]] : tensor<4x1xf32> into tensor<4xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.cast %[[C]] : tensor<4xf32> to tensor<?xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<?xf32>
  func.func @vector_b_declared_dynamic_result(%a: tensor<4x64xf32>, %b: tensor<64xf32>) -> tensor<?xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<4x64xf32>, tensor<64xf32>) -> tensor<?xf32>
    return %y : tensor<?xf32>
  }

  // Vector A against a dynamically batched B declines cleanly without emitting IR.
  // CHECK-LABEL: func.func @vector_a_dynamic_batched_b(%arg0: !hip.context, %arg1: tensor<16xf32>, %arg2: tensor<?x16x4xf32>) -> tensor<?x4xf32> {
  // CHECK-NEXT: %[[Y:.*]] = "onnx.MatMul"(%arg1, %arg2) : (tensor<16xf32>, tensor<?x16x4xf32>) -> tensor<?x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<?x4xf32>
  func.func @vector_a_dynamic_batched_b(%a: tensor<16xf32>, %b: tensor<?x16x4xf32>) -> tensor<?x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<?x16x4xf32>) -> tensor<?x4xf32>
    return %y : tensor<?x4xf32>
  }
}
