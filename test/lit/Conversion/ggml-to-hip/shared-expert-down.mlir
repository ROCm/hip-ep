// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-ggml-to-hip | FileCheck %s --check-prefix=SHARED-DOWN

// A shared expert's down projection added to the routes' weighted sum: the
// weighted sum makes it.
// SHARED-DOWN-LABEL: func.func @shared_expert_down(
// SHARED-DOWN-NOT: hip.kquant_matmul_q8_1
// SHARED-DOWN: hip.kquant_mul_mat_id_weighted_sum_q8_1
// SHARED-DOWN-SAME: addend_gate(
// SHARED-DOWN-SAME: shared(%arg5, %arg6
// SHARED-DOWN-SAME: shared_format = "q8_0", shared_k = 256 : i64


func.func @shared_expert_down(
    %ctx: !hip.context, %routed: tensor<1x1x3x288xui8>, %w: tensor<147456xui8>,
    %ids: tensor<1x1x1x3xi32>, %weights: tensor<1x1x1x3xf32>,
    %shared: tensor<1x1x1x288xui8>, %ws: tensor<69632xui8>,
    %gate: tensor<1x1x1x1xf32>) -> tensor<1x1x1x256xf32> {
  %e0 = tensor.empty() : tensor<1x1x1x256xf32>
  %down = hip.kquant_matmul_q8_1(%ctx) ins(%shared, %ws : tensor<1x1x1x288xui8>, tensor<69632xui8>)
    outs(%e0 : tensor<1x1x1x256xf32>) {K = 256 : i64, N = 256 : i64, format = "q8_0"} : tensor<1x1x1x256xf32>
  %e1 = tensor.empty() : tensor<1x1x1x256xf32>
  %sum = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx) ins(%routed, %w, %ids, %weights : tensor<1x1x3x288xui8>, tensor<147456xui8>, tensor<1x1x1x3xi32>, tensor<1x1x1x3xf32>)
    addend(%down : tensor<1x1x1x256xf32>) addend_gate(%gate : tensor<1x1x1x1xf32>)
    outs(%e1 : tensor<1x1x1x256xf32>) {K = 256 : i64, N = 256 : i64, expert_count = 4 : i64, format = "q4_k"} : tensor<1x1x1x256xf32>
  return %sum : tensor<1x1x1x256xf32>
}
