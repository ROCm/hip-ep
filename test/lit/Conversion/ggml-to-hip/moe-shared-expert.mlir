// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A shared expert's output, times the sigmoid of its gate, added to the
// routed experts' weighted sum (Qwen3-Next's and Qwen3.5's mixture of
// experts): the sum's addend.

// RUN: hip-mlir-opt %s --split-input-file --convert-ggml-to-hip | FileCheck %s

// CHECK-LABEL: func.func @gated(
// CHECK-SAME: %[[SHARED:[a-z0-9_]+]]: tensor<1x1x4x3xf32>, %[[GATE:[a-z0-9_]+]]: tensor<1x1x4x1xf32>
// CHECK: %[[SUM:.*]] = hip.kquant_mul_mat_id_weighted_sum_q8_1
// CHECK-SAME: addend(%[[SHARED]] : tensor<1x1x4x3xf32>) addend_gate(%[[GATE]] : tensor<1x1x4x1xf32>)
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.add
// CHECK: return %[[SUM]]
func.func @gated(
    %ctx: !hip.context, %qr: tensor<1x4x2x576xui8>, %q6: tensor<2520xui8>,
    %ids: tensor<1x1x4x2xi32>, %w: tensor<1x1x4x2xf32>,
    %shared: tensor<1x1x4x3xf32>, %gate: tensor<1x1x4x1xf32>)
    -> tensor<1x1x4x3xf32> {
  %e0 = tensor.empty() : tensor<1x1x4x3xf32>
  %sum = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : tensor<1x4x2x576xui8>, tensor<2520xui8>,
        tensor<1x1x4x2xi32>, tensor<1x1x4x2xf32>)
    outs(%e0 : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x1x4x3xf32>
  %e1 = tensor.empty() : tensor<1x1x4x1xf32>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<1x1x4x1xf32>)
    outs(%e1 : tensor<1x1x4x1xf32>) : tensor<1x1x4x1xf32>
  %e2 = tensor.empty() : tensor<1x1x4x3xf32>
  %m = hip.mul(%ctx) ins(%shared, %s : tensor<1x1x4x3xf32>, tensor<1x1x4x1xf32>)
    outs(%e2 : tensor<1x1x4x3xf32>) -> tensor<1x1x4x3xf32>
  %e3 = tensor.empty() : tensor<1x1x4x3xf32>
  %r = hip.add(%ctx) ins(%sum, %m : tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>)
    outs(%e3 : tensor<1x1x4x3xf32>) -> tensor<1x1x4x3xf32>
  return %r : tensor<1x1x4x3xf32>
}

// -----

// A plain addition joins the sum too, an addend without a gate.
// CHECK-LABEL: func.func @plain(
// CHECK: hip.kquant_mul_mat_id_weighted_sum_q8_1
// CHECK-SAME: addend(%{{.*}} : tensor<1x1x4x3xf32>) outs(
// CHECK-NOT: hip.add
func.func @plain(
    %ctx: !hip.context, %qr: tensor<1x4x2x576xui8>, %q6: tensor<2520xui8>,
    %ids: tensor<1x1x4x2xi32>, %w: tensor<1x1x4x2xf32>,
    %shared: tensor<1x1x4x3xf32>) -> tensor<1x1x4x3xf32> {
  %e0 = tensor.empty() : tensor<1x1x4x3xf32>
  %sum = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : tensor<1x4x2x576xui8>, tensor<2520xui8>,
        tensor<1x1x4x2xi32>, tensor<1x1x4x2xf32>)
    outs(%e0 : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x1x4x3xf32>
  %e3 = tensor.empty() : tensor<1x1x4x3xf32>
  %r = hip.add(%ctx) ins(%shared, %sum : tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>)
    outs(%e3 : tensor<1x1x4x3xf32>) -> tensor<1x1x4x3xf32>
  return %r : tensor<1x1x4x3xf32>
}

// -----

// The sum read elsewhere too stays as it is.
// CHECK-LABEL: func.func @shared_sum(
// CHECK: hip.kquant_mul_mat_id_weighted_sum_q8_1
// CHECK-NOT: addend(
// CHECK: hip.add
func.func @shared_sum(
    %ctx: !hip.context, %qr: tensor<1x4x2x576xui8>, %q6: tensor<2520xui8>,
    %ids: tensor<1x1x4x2xi32>, %w: tensor<1x1x4x2xf32>,
    %shared: tensor<1x1x4x3xf32>)
    -> (tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>) {
  %e0 = tensor.empty() : tensor<1x1x4x3xf32>
  %sum = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : tensor<1x4x2x576xui8>, tensor<2520xui8>,
        tensor<1x1x4x2xi32>, tensor<1x1x4x2xf32>)
    outs(%e0 : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x1x4x3xf32>
  %e3 = tensor.empty() : tensor<1x1x4x3xf32>
  %r = hip.add(%ctx) ins(%sum, %shared : tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>)
    outs(%e3 : tensor<1x1x4x3xf32>) -> tensor<1x1x4x3xf32>
  return %r, %sum : tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>
}
