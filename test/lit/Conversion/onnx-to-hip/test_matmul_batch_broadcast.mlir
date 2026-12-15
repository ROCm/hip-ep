// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

// ============================================================================
// TEST PURPOSE:
// ONNX MatMul broadcasts its batch dims like numpy. hip.matmul's lowerings only
// broadcast a B whose batch dims are all 1 (zero batch stride on the library
// path, folded into M by HipToTosa). Every other mismatch is materialized with
// hip.expand before hip.matmul, so both operands carry the full batch shape:
// - an unbatched A against a batched B;
// - batch dims that broadcast in both directions.
// A B with only unit batch dims, equal batches and dynamic batch dims are
// left as they were.
// ============================================================================

module {
  // Unbatched A against a batched B: A is expanded to B's batch.
  // CHECK-LABEL: func.func @main_graph
  // CHECK: %[[SHAPE:.*]] = arith.constant dense<[2, 8, 16]> : tensor<3xi64>
  // CHECK: %[[EINIT:.*]] = tensor.empty() : tensor<2x8x16xf32>
  // CHECK: %[[A2:.*]] = hip.expand(%{{.*}}) ins(%{{.*}}, %[[SHAPE]] : tensor<8x16xf32>, tensor<3xi64>) outs(%[[EINIT]] : tensor<2x8x16xf32>)
  // CHECK: hip.matmul(%{{.*}}) ins(%[[A2]], %{{.*}} : tensor<2x8x16xf32>, tensor<2x16x4xf32>) outs(%{{.*}} : tensor<2x8x4xf32>)
  func.func @main_graph(%a: tensor<8x16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<8x16xf32>, tensor<2x16x4xf32>) -> tensor<2x8x4xf32>
    return %y : tensor<2x8x4xf32>
  }

  // Batch dims that broadcast in both directions: both sides are expanded.
  // CHECK-LABEL: func.func @two_way
  // CHECK: hip.expand{{.*}} outs(%{{.*}} : tensor<1x6x5x3x3xf32>)
  // CHECK: hip.expand{{.*}} outs(%{{.*}} : tensor<1x6x5x3x1xf32>)
  // CHECK: hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x6x5x3x3xf32>, tensor<1x6x5x3x1xf32>) outs(%{{.*}} : tensor<1x6x5x3x1xf32>)
  func.func @two_way(%a: tensor<1x6x1x3x3xf32>, %b: tensor<1x1x5x3x1xf32>) -> tensor<1x6x5x3x1xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<1x6x1x3x3xf32>, tensor<1x1x5x3x1xf32>) -> tensor<1x6x5x3x1xf32>
    return %y : tensor<1x6x5x3x1xf32>
  }

  // A B with unit batch dims is a shared matrix: no expand.
  // CHECK-LABEL: func.func @unit_batch_b
  // CHECK-NOT: hip.expand
  // CHECK: hip.matmul
  func.func @unit_batch_b(%a: tensor<2x8x16xf32>, %b: tensor<1x16x4xf32>) -> tensor<2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<1x16x4xf32>) -> tensor<2x8x4xf32>
    return %y : tensor<2x8x4xf32>
  }

  // Equal batches: no expand.
  // CHECK-LABEL: func.func @equal_batch
  // CHECK-NOT: hip.expand
  // CHECK: hip.matmul
  func.func @equal_batch(%a: tensor<2x8x16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<2x8x16xf32>, tensor<2x16x4xf32>) -> tensor<2x8x4xf32>
    return %y : tensor<2x8x4xf32>
  }

  // A dynamic batch keeps the old lowering.
  // CHECK-LABEL: func.func @dynamic_batch
  // CHECK-NOT: hip.expand
  // CHECK: hip.matmul
  func.func @dynamic_batch(%a: tensor<8x16xf32>, %b: tensor<?x16x4xf32>) -> tensor<?x8x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<8x16xf32>, tensor<?x16x4xf32>) -> tensor<?x8x4xf32>
    return %y : tensor<?x8x4xf32>
  }

  // A vector A against a batched B: promoted to [1, K], then expanded.
  // CHECK-LABEL: func.func @vector_a_batched_b
  // CHECK: tensor.expand_shape
  // CHECK: hip.expand{{.*}} outs(%{{.*}} : tensor<2x1x16xf32>)
  // CHECK: hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x1x16xf32>, tensor<2x16x4xf32>) outs(%{{.*}} : tensor<2x1x4xf32>)
  // CHECK: tensor.collapse_shape
  func.func @vector_a_batched_b(%a: tensor<16xf32>, %b: tensor<2x16x4xf32>) -> tensor<2x4xf32> {
    %y = "onnx.MatMul"(%a, %b) : (tensor<16xf32>, tensor<2x16x4xf32>) -> tensor<2x4xf32>
    return %y : tensor<2x4xf32>
  }
}
