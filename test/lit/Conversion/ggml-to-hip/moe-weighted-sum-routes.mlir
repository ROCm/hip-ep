// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A mixture of experts' down products times their routing weights, each
// route's plane read back and the planes added in order, become one
// hip.kquant_mul_mat_id_weighted_sum_q8_1 - for any number of routes a token
// selects (twenty here).

// RUN: hip-mlir-opt %s --convert-ggml-to-hip | FileCheck %s

// CHECK-LABEL: func.func @many_routes(
// CHECK-SAME: %[[Q8:[a-z0-9_]+]]: tensor<1x2x20x576xui8>, %[[PACKED:[a-z0-9_]+]]: tensor<2520xui8>,
// CHECK-SAME: %[[IDS:[a-z0-9_]+]]: tensor<1x1x2x20xi32>, %[[W:[a-z0-9_]+]]: tensor<1x2x20x1xf32>
// CHECK: %[[SUM:.*]] = hip.kquant_mul_mat_id_weighted_sum_q8_1(%{{.*}}) ins(%[[Q8]], %[[PACKED]], %[[IDS]], %{{.*}} : tensor<1x2x20x576xui8>, tensor<2520xui8>, tensor<1x1x2x20xi32>, tensor<1x1x2x20xf32>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x2x3xf32>)
// CHECK-NOT: hip.add
// CHECK-NOT: hip.mul
// CHECK-NOT: tensor.extract_slice
// CHECK: return %[[SUM]]
func.func @many_routes(
    %ctx: !hip.context, %q8: tensor<1x2x20x576xui8>, %packed: tensor<2520xui8>,
    %ids: tensor<1x1x2x20xi32>, %w: tensor<1x2x20x1xf32>)
    -> tensor<1x1x2x3xf32> {
  %e0 = tensor.empty() : tensor<1x2x20x3xf32>
  %down = hip.kquant_mul_mat_id_q8_1(%ctx)
    ins(%q8, %packed, %ids : tensor<1x2x20x576xui8>, tensor<2520xui8>,
        tensor<1x1x2x20xi32>)
    outs(%e0 : tensor<1x2x20x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x2x20x3xf32>
  %e1 = tensor.empty() : tensor<1x2x20x3xf32>
  %weighted = hip.mul(%ctx) ins(%down, %w : tensor<1x2x20x3xf32>, tensor<1x2x20x1xf32>)
    outs(%e1 : tensor<1x2x20x3xf32>) -> tensor<1x2x20x3xf32>
  %s0 = tensor.extract_slice %weighted[0, 0, 0, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p0 = tensor.expand_shape %s0 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s1 = tensor.extract_slice %weighted[0, 0, 1, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p1 = tensor.expand_shape %s1 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s2 = tensor.extract_slice %weighted[0, 0, 2, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p2 = tensor.expand_shape %s2 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s3 = tensor.extract_slice %weighted[0, 0, 3, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p3 = tensor.expand_shape %s3 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s4 = tensor.extract_slice %weighted[0, 0, 4, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p4 = tensor.expand_shape %s4 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s5 = tensor.extract_slice %weighted[0, 0, 5, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p5 = tensor.expand_shape %s5 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s6 = tensor.extract_slice %weighted[0, 0, 6, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p6 = tensor.expand_shape %s6 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s7 = tensor.extract_slice %weighted[0, 0, 7, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p7 = tensor.expand_shape %s7 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s8 = tensor.extract_slice %weighted[0, 0, 8, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p8 = tensor.expand_shape %s8 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s9 = tensor.extract_slice %weighted[0, 0, 9, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p9 = tensor.expand_shape %s9 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s10 = tensor.extract_slice %weighted[0, 0, 10, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p10 = tensor.expand_shape %s10 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s11 = tensor.extract_slice %weighted[0, 0, 11, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p11 = tensor.expand_shape %s11 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s12 = tensor.extract_slice %weighted[0, 0, 12, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p12 = tensor.expand_shape %s12 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s13 = tensor.extract_slice %weighted[0, 0, 13, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p13 = tensor.expand_shape %s13 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s14 = tensor.extract_slice %weighted[0, 0, 14, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p14 = tensor.expand_shape %s14 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s15 = tensor.extract_slice %weighted[0, 0, 15, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p15 = tensor.expand_shape %s15 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s16 = tensor.extract_slice %weighted[0, 0, 16, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p16 = tensor.expand_shape %s16 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s17 = tensor.extract_slice %weighted[0, 0, 17, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p17 = tensor.expand_shape %s17 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s18 = tensor.extract_slice %weighted[0, 0, 18, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p18 = tensor.expand_shape %s18 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %s19 = tensor.extract_slice %weighted[0, 0, 19, 0] [1, 2, 1, 3] [1, 1, 1, 1] : tensor<1x2x20x3xf32> to tensor<2x3xf32>
  %p19 = tensor.expand_shape %s19 [[0, 1, 2], [3]] output_shape [1, 1, 2, 3] : tensor<2x3xf32> into tensor<1x1x2x3xf32>
  %a1e = tensor.empty() : tensor<1x1x2x3xf32>
  %a1 = hip.add(%ctx) ins(%p0, %p1 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a1e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a2e = tensor.empty() : tensor<1x1x2x3xf32>
  %a2 = hip.add(%ctx) ins(%a1, %p2 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a2e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a3e = tensor.empty() : tensor<1x1x2x3xf32>
  %a3 = hip.add(%ctx) ins(%a2, %p3 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a3e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a4e = tensor.empty() : tensor<1x1x2x3xf32>
  %a4 = hip.add(%ctx) ins(%a3, %p4 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a4e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a5e = tensor.empty() : tensor<1x1x2x3xf32>
  %a5 = hip.add(%ctx) ins(%a4, %p5 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a5e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a6e = tensor.empty() : tensor<1x1x2x3xf32>
  %a6 = hip.add(%ctx) ins(%a5, %p6 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a6e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a7e = tensor.empty() : tensor<1x1x2x3xf32>
  %a7 = hip.add(%ctx) ins(%a6, %p7 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a7e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a8e = tensor.empty() : tensor<1x1x2x3xf32>
  %a8 = hip.add(%ctx) ins(%a7, %p8 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a8e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a9e = tensor.empty() : tensor<1x1x2x3xf32>
  %a9 = hip.add(%ctx) ins(%a8, %p9 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a9e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a10e = tensor.empty() : tensor<1x1x2x3xf32>
  %a10 = hip.add(%ctx) ins(%a9, %p10 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a10e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a11e = tensor.empty() : tensor<1x1x2x3xf32>
  %a11 = hip.add(%ctx) ins(%a10, %p11 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a11e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a12e = tensor.empty() : tensor<1x1x2x3xf32>
  %a12 = hip.add(%ctx) ins(%a11, %p12 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a12e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a13e = tensor.empty() : tensor<1x1x2x3xf32>
  %a13 = hip.add(%ctx) ins(%a12, %p13 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a13e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a14e = tensor.empty() : tensor<1x1x2x3xf32>
  %a14 = hip.add(%ctx) ins(%a13, %p14 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a14e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a15e = tensor.empty() : tensor<1x1x2x3xf32>
  %a15 = hip.add(%ctx) ins(%a14, %p15 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a15e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a16e = tensor.empty() : tensor<1x1x2x3xf32>
  %a16 = hip.add(%ctx) ins(%a15, %p16 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a16e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a17e = tensor.empty() : tensor<1x1x2x3xf32>
  %a17 = hip.add(%ctx) ins(%a16, %p17 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a17e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a18e = tensor.empty() : tensor<1x1x2x3xf32>
  %a18 = hip.add(%ctx) ins(%a17, %p18 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a18e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %a19e = tensor.empty() : tensor<1x1x2x3xf32>
  %a19 = hip.add(%ctx) ins(%a18, %p19 : tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>)
    outs(%a19e : tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  return %a19 : tensor<1x1x2x3xf32>
}
