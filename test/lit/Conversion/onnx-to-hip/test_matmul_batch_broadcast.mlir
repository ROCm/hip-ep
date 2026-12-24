// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

// ============================================================================
// TEST PURPOSE:
// ONNX MatMul broadcasts its batch dims like numpy. hip.matmul's lowerings only
// broadcast a B whose batch dims are all 1 (zero batch stride on the library
// path, folded into M by HipToTosa). Every other mismatch is materialized
// before hip.matmul (tensor.expand_shape for leading singleton-only padding,
// hip.expand for data-copying broadcasts), so both operands carry the full
// batch shape:
// - an unbatched A against a batched B;
// - batch dims that broadcast in both directions;
// - leading singleton-only padding (including rank >= 9).
// A B with only unit batch dims, equal batches and dynamic batch dims are
// left as they were.
// ============================================================================

module {
  // Unbatched A against a batched B: A is expanded to B's batch.
  // CHECK-LABEL: func.func @main_graph(%arg0: !hip.context, %arg1: tensor<8x16xf32>, %arg2: tensor<2x16x4xf32>) -> tensor<2x8x4xf32> {
  // CHECK-NEXT: %[[SHAPE:.*]] = arith.constant dense<[2, 8, 16]> : tensor<3xi64>
  // CHECK-NEXT: %[[EINIT:.*]] = tensor.empty() : tensor<2x8x16xf32>
  // CHECK-NEXT: %[[A2:.*]] = hip.expand(%arg0) ins(%arg1, %[[SHAPE]] : tensor<8x16xf32>, tensor<3xi64>) outs(%[[EINIT]] : tensor<2x8x16xf32>) : tensor<2x8x16xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x8x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.matmul(%arg0) ins(%[[A2]], %arg2 : tensor<2x8x16xf32>, tensor<2x16x4xf32>) outs(%[[INIT]] : tensor<2x8x4xf32>) : tensor<2x8x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x8x4xf32>
  func.func @main_graph(%a: tensor<8x16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<8x16xf32>, tensor<2x16x4xf32>) -> tensor<2x8x4xf32>
    return %y : tensor<2x8x4xf32>
  }

  // Batch dims that broadcast in both directions: both sides are expanded.
  // CHECK-LABEL: func.func @two_way(%arg0: !hip.context, %arg1: tensor<1x6x1x3x3xf32>, %arg2: tensor<1x1x5x3x1xf32>) -> tensor<1x6x5x3x1xf32> {
  // CHECK-NEXT: %[[BSHAPE:.*]] = arith.constant dense<[1, 6, 5, 3, 1]> : tensor<5xi64>
  // CHECK-NEXT: %[[ASHAPE:.*]] = arith.constant dense<[1, 6, 5, 3, 3]> : tensor<5xi64>
  // CHECK-NEXT: %[[AINIT:.*]] = tensor.empty() : tensor<1x6x5x3x3xf32>
  // CHECK-NEXT: %[[A2:.*]] = hip.expand(%arg0) ins(%arg1, %[[ASHAPE]] : tensor<1x6x1x3x3xf32>, tensor<5xi64>) outs(%[[AINIT]] : tensor<1x6x5x3x3xf32>) : tensor<1x6x5x3x3xf32>
  // CHECK-NEXT: %[[BINIT:.*]] = tensor.empty() : tensor<1x6x5x3x1xf32>
  // CHECK-NEXT: %[[B2:.*]] = hip.expand(%arg0) ins(%arg2, %[[BSHAPE]] : tensor<1x1x5x3x1xf32>, tensor<5xi64>) outs(%[[BINIT]] : tensor<1x6x5x3x1xf32>) : tensor<1x6x5x3x1xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<1x6x5x3x1xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.matmul(%arg0) ins(%[[A2]], %[[B2]] : tensor<1x6x5x3x3xf32>, tensor<1x6x5x3x1xf32>) outs(%[[INIT]] : tensor<1x6x5x3x1xf32>) : tensor<1x6x5x3x1xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<1x6x5x3x1xf32>
  func.func @two_way(%a: tensor<1x6x1x3x3xf32>, %b: tensor<1x1x5x3x1xf32>) -> tensor<1x6x5x3x1xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<1x6x1x3x3xf32>, tensor<1x1x5x3x1xf32>) -> tensor<1x6x5x3x1xf32>
    return %y : tensor<1x6x5x3x1xf32>
  }

  // A B with unit batch dims is a shared matrix: no expand.
  // CHECK-LABEL: func.func @unit_batch_b(%arg0: !hip.context, %arg1: tensor<2x8x16xf32>, %arg2: tensor<1x16x4xf32>) -> tensor<2x8x4xf32> {
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x8x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.matmul(%arg0) ins(%arg1, %arg2 : tensor<2x8x16xf32>, tensor<1x16x4xf32>) outs(%[[INIT]] : tensor<2x8x4xf32>) : tensor<2x8x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x8x4xf32>
  func.func @unit_batch_b(%a: tensor<2x8x16xf32>, %b: tensor<1x16x4xf32>) -> tensor<2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<1x16x4xf32>) -> tensor<2x8x4xf32>
    return %y : tensor<2x8x4xf32>
  }

  // Equal batches: no expand.
  // CHECK-LABEL: func.func @equal_batch(%arg0: !hip.context, %arg1: tensor<2x8x16xf32>, %arg2: tensor<2x16x4xf32>) -> tensor<2x8x4xf32> {
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x8x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.matmul(%arg0) ins(%arg1, %arg2 : tensor<2x8x16xf32>, tensor<2x16x4xf32>) outs(%[[INIT]] : tensor<2x8x4xf32>) : tensor<2x8x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x8x4xf32>
  func.func @equal_batch(%a: tensor<2x8x16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<2x16x4xf32>) -> tensor<2x8x4xf32>
    return %y : tensor<2x8x4xf32>
  }

  // A dynamic batch keeps the old lowering.
  // CHECK-LABEL: func.func @dynamic_batch(%arg0: !hip.context, %arg1: tensor<8x16xf32>, %arg2: tensor<?x16x4xf32>) -> tensor<?x8x4xf32> {
  // CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
  // CHECK-NEXT: %[[DIM:.*]] = tensor.dim %arg2, %[[C0]] : tensor<?x16x4xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty(%[[DIM]]) : tensor<?x8x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.matmul(%arg0) ins(%arg1, %arg2 : tensor<8x16xf32>, tensor<?x16x4xf32>) outs(%[[INIT]] : tensor<?x8x4xf32>) : tensor<?x8x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<?x8x4xf32>
  func.func @dynamic_batch(%a: tensor<8x16xf32>, %b: tensor<?x16x4xf32>) -> tensor<?x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<8x16xf32>, tensor<?x16x4xf32>) -> tensor<?x8x4xf32>
    return %y : tensor<?x8x4xf32>
  }

  // A vector A against a batched B: promoted to [1, K], then expanded.
  // CHECK-LABEL: func.func @vector_a_batched_b(%arg0: !hip.context, %arg1: tensor<16xf32>, %arg2: tensor<2x16x4xf32>) -> tensor<2x4xf32> {
  // CHECK-NEXT: %[[SHAPE:.*]] = arith.constant dense<[2, 1, 16]> : tensor<3xi64>
  // CHECK-NEXT: %[[A2:.*]] = tensor.expand_shape %arg1 {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
  // CHECK-NEXT: %[[EINIT:.*]] = tensor.empty() : tensor<2x1x16xf32>
  // CHECK-NEXT: %[[A3:.*]] = hip.expand(%arg0) ins(%[[A2]], %[[SHAPE]] : tensor<1x16xf32>, tensor<3xi64>) outs(%[[EINIT]] : tensor<2x1x16xf32>) : tensor<2x1x16xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x1x4xf32>
  // CHECK-NEXT: %[[M:.*]] = hip.matmul(%arg0) ins(%[[A3]], %arg2 : tensor<2x1x16xf32>, tensor<2x16x4xf32>) outs(%[[INIT]] : tensor<2x1x4xf32>) : tensor<2x1x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[M]] {{\[\[}}0], [1, 2]] : tensor<2x1x4xf32> into tensor<2x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x4xf32>
  func.func @vector_a_batched_b(%a: tensor<16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<2x16x4xf32>) -> tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }

  // Leading singleton-only padding (even at rank 9) uses tensor.expand_shape,
  // not hip.expand.
  // CHECK-LABEL: func.func @singleton_only_padding_rank9(%arg0: !hip.context, %arg1: tensor<2x8x16xf32>, %arg2: tensor<1x1x1x1x1x1x2x16x4xf32>) -> tensor<1x1x1x1x1x1x2x8x4xf32> {
  // CHECK-NEXT: %[[A2:.*]] = tensor.expand_shape %arg1 {{\[\[}}0, 1, 2, 3, 4, 5, 6], [7], [8]] output_shape [1, 1, 1, 1, 1, 1, 2, 8, 16] : tensor<2x8x16xf32> into tensor<1x1x1x1x1x1x2x8x16xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<1x1x1x1x1x1x2x8x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.matmul(%arg0) ins(%[[A2]], %arg2 : tensor<1x1x1x1x1x1x2x8x16xf32>, tensor<1x1x1x1x1x1x2x16x4xf32>) outs(%[[INIT]] : tensor<1x1x1x1x1x1x2x8x4xf32>) : tensor<1x1x1x1x1x1x2x8x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<1x1x1x1x1x1x2x8x4xf32>
  func.func @singleton_only_padding_rank9(%a: tensor<2x8x16xf32>, %b: tensor<1x1x1x1x1x1x2x16x4xf32>) -> tensor<1x1x1x1x1x1x2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<1x1x1x1x1x1x2x16x4xf32>) -> tensor<1x1x1x1x1x1x2x8x4xf32>
    return %y : tensor<1x1x1x1x1x1x2x8x4xf32>
  }

  // A rank-9 data-copying broadcast whose unit batch dims squeeze to rank <= 8
  // expands at the squeezed rank and unsqueezes back with tensor.expand_shape.
  // CHECK-LABEL: func.func @data_copy_broadcast_rank9_squeezed(%arg0: !hip.context, %arg1: tensor<2x2x8x16xf32>, %arg2: tensor<1x1x1x1x1x2x1x16x4xf32>) -> tensor<1x1x1x1x1x2x2x8x4xf32> {
  // CHECK: tensor.expand_shape %arg1 {{.*}} : tensor<2x2x8x16xf32> into tensor<1x1x1x1x1x2x2x8x16xf32>
  // CHECK: tensor.collapse_shape %arg2 {{.*}} : tensor<1x1x1x1x1x2x1x16x4xf32> into tensor<2x1x16x4xf32>
  // CHECK: hip.expand(%arg0)
  // CHECK: tensor.expand_shape {{.*}} : tensor<2x2x16x4xf32> into tensor<1x1x1x1x1x2x2x16x4xf32>
  // CHECK: hip.matmul(%arg0)
  func.func @data_copy_broadcast_rank9_squeezed(%a: tensor<2x2x8x16xf32>, %b: tensor<1x1x1x1x1x2x1x16x4xf32>) -> tensor<1x1x1x1x1x2x2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x2x8x16xf32>, tensor<1x1x1x1x1x2x1x16x4xf32>) -> tensor<1x1x1x1x1x2x2x8x4xf32>
    return %y : tensor<1x1x1x1x1x2x2x8x4xf32>
  }

  // Vector A against a rank-9 batched B with unit batch dims squeezes to
  // rank-3 hip.expand and unsqueezes back.
  // CHECK-LABEL: func.func @vector_a_rank9_broadcast_squeezed(%arg0: !hip.context, %arg1: tensor<16xf32>, %arg2: tensor<2x1x1x1x1x1x1x16x4xf32>) -> tensor<2x1x1x1x1x1x1x4xf32> {
  // CHECK: tensor.expand_shape %arg1 {{.*}} : tensor<16xf32> into tensor<1x16xf32>
  // CHECK: hip.expand(%arg0)
  // CHECK: tensor.expand_shape {{.*}} : tensor<2x1x16xf32> into tensor<2x1x1x1x1x1x1x1x16xf32>
  // CHECK: hip.matmul(%arg0)
  // CHECK: tensor.collapse_shape {{.*}} : tensor<2x1x1x1x1x1x1x1x4xf32> into tensor<2x1x1x1x1x1x1x4xf32>
  func.func @vector_a_rank9_broadcast_squeezed(%a: tensor<16xf32>, %b: tensor<2x1x1x1x1x1x1x16x4xf32>) -> tensor<2x1x1x1x1x1x1x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<2x1x1x1x1x1x1x16x4xf32>) -> tensor<2x1x1x1x1x1x1x4xf32>
    return %y : tensor<2x1x1x1x1x1x1x4xf32>
  }

  // A data-copying broadcast with > 6 non-unit batch dims still exceeds
  // hip_expand's rank-8 limit after squeezing: decline with no partial IR.
  // CHECK-LABEL: func.func @data_copy_broadcast_rank9_nonunit_declined(%arg0: !hip.context, %arg1: tensor<2x8x16xf32>, %arg2: tensor<2x2x2x2x2x2x1x16x4xf32>) -> tensor<2x2x2x2x2x2x2x8x4xf32> {
  // CHECK-NEXT: %[[Y:.*]] = "onnx.MatMul"(%arg1, %arg2) : (tensor<2x8x16xf32>, tensor<2x2x2x2x2x2x1x16x4xf32>) -> tensor<2x2x2x2x2x2x2x8x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<2x2x2x2x2x2x2x8x4xf32>
  func.func @data_copy_broadcast_rank9_nonunit_declined(%a: tensor<2x8x16xf32>, %b: tensor<2x2x2x2x2x2x1x16x4xf32>) -> tensor<2x2x2x2x2x2x2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<2x2x2x2x2x2x1x16x4xf32>) -> tensor<2x2x2x2x2x2x2x8x4xf32>
    return %y : tensor<2x2x2x2x2x2x2x8x4xf32>
  }
}
