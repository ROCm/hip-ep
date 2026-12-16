// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt --hip-qmoe-next-router %t/chain.mlir | FileCheck %s
// RUN: hip-mlir-opt --hip-qmoe-next-router %t/skip.mlir | FileCheck %s --check-prefix=SKIP

// Each hip.qmoe but the last gets the next one's router on its own input.
// CHECK-LABEL: func.func @chain
// CHECK-SAME:    %[[X0:[a-z0-9]+]]: tensor<?x?x64xf16>, %[[X1:[a-z0-9]+]]: tensor<?x?x64xf16>, %[[X2:[a-z0-9]+]]: tensor<?x?x64xf16>
// CHECK-SAME:    %[[W0:[a-z0-9]+]]: tensor<4x2x16xui8>, %[[W1:[a-z0-9]+]]: tensor<4x2x16xui8>, %[[W2:[a-z0-9]+]]: tensor<4x2x16xui8>
// CHECK-SAME:    %[[S0:[a-z0-9]+]]: tensor<4x2xf16>, %[[S1:[a-z0-9]+]]: tensor<4x2xf16>, %[[S2:[a-z0-9]+]]: tensor<4x2xf16>
// CHECK:       hip.matmul_nbits(%{{.*}}) ins(%[[X0]], %[[W0]], %[[S0]] : {{.*}})
// CHECK:       %[[D0:.*]] = tensor.dim %[[X0]], %{{.*}} : tensor<?x?x64xf16>
// CHECK:       %[[D1:.*]] = tensor.dim %[[X0]], %{{.*}} : tensor<?x?x64xf16>
// CHECK-NEXT:  %[[E0:.*]] = tensor.empty(%[[D0]], %[[D1]]) : tensor<?x?x4xf16>
// CHECK-NEXT:  %[[N0:.*]] = hip.matmul_nbits(%{{.*}}) ins(%[[X0]], %[[W1]], %[[S1]] : {{.*}}) outs(%[[E0]] : tensor<?x?x4xf16>)
// CHECK-NEXT:  %[[C0:.*]] = tensor.collapse_shape %[[N0]] {{\[}}[0, 1], [2]] : tensor<?x?x4xf16> into tensor<?x4xf16>
// CHECK-NEXT:  hip.qmoe(%{{.*}}) ins(%[[X0]], {{.*}}) next_router_probs(%[[C0]] : tensor<?x4xf16>) outs(
// CHECK:       hip.matmul_nbits(%{{.*}}) ins(%[[X1]], %[[W2]], %[[S2]] : {{.*}})
// CHECK:       hip.qmoe(%{{.*}}) ins(%[[X1]], {{.*}}) next_router_probs(
// CHECK:       hip.qmoe(%{{.*}}) ins(%[[X2]], {{.*}}) outs(
// CHECK-NOT:   next_router_probs

// A next op that cannot be offloaded with this one, or whose router_probs is
// not a router reading its input, gets no guess.
// SKIP-LABEL: func.func @skip
// SKIP-NOT:   next_router_probs

//--- chain.mlir
func.func @chain(%ctx: !hip.context,
                 %x0: tensor<?x?x64xf16>, %x1: tensor<?x?x64xf16>,
                 %x2: tensor<?x?x64xf16>,
                 %w0: tensor<4x2x16xui8>, %w1: tensor<4x2x16xui8>,
                 %w2: tensor<4x2x16xui8>,
                 %s0: tensor<4x2xf16>, %s1: tensor<4x2xf16>,
                 %s2: tensor<4x2xf16>,
                 %f1w: tensor<4x64x16xui8>, %f1s: tensor<4x64x2xf16>,
                 %f2w: tensor<4x64x8xui8>, %f2s: tensor<4x64x1xf16>)
    -> (tensor<?x?x64xf16>, tensor<?x?x64xf16>, tensor<?x?x64xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a0 = tensor.dim %x0, %c0 : tensor<?x?x64xf16>
  %b0 = tensor.dim %x0, %c1 : tensor<?x?x64xf16>
  %e0 = tensor.empty(%a0, %b0) : tensor<?x?x4xf16>
  %l0 = hip.matmul_nbits(%ctx) ins(%x0, %w0, %s0 : tensor<?x?x64xf16>, tensor<4x2x16xui8>, tensor<4x2xf16>) outs(%e0 : tensor<?x?x4xf16>) {K = 64 : i64, N = 4 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<?x?x4xf16>
  %r0 = tensor.collapse_shape %l0 [[0, 1], [2]] : tensor<?x?x4xf16> into tensor<?x4xf16>
  %o0 = tensor.empty(%a0, %b0) : tensor<?x?x64xf16>
  %y0 = hip.qmoe(%ctx) ins(%x0, %r0, %f1w, %f1s, %f2w, %f2s : tensor<?x?x64xf16>, tensor<?x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      outs(%o0 : tensor<?x?x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<?x?x64xf16>

  %a1 = tensor.dim %x1, %c0 : tensor<?x?x64xf16>
  %b1 = tensor.dim %x1, %c1 : tensor<?x?x64xf16>
  %e1 = tensor.empty(%a1, %b1) : tensor<?x?x4xf16>
  %l1 = hip.matmul_nbits(%ctx) ins(%x1, %w1, %s1 : tensor<?x?x64xf16>, tensor<4x2x16xui8>, tensor<4x2xf16>) outs(%e1 : tensor<?x?x4xf16>) {K = 64 : i64, N = 4 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<?x?x4xf16>
  %r1 = tensor.collapse_shape %l1 [[0, 1], [2]] : tensor<?x?x4xf16> into tensor<?x4xf16>
  %o1 = tensor.empty(%a1, %b1) : tensor<?x?x64xf16>
  %y1 = hip.qmoe(%ctx) ins(%x1, %r1, %f1w, %f1s, %f2w, %f2s : tensor<?x?x64xf16>, tensor<?x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      outs(%o1 : tensor<?x?x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<?x?x64xf16>

  %a2 = tensor.dim %x2, %c0 : tensor<?x?x64xf16>
  %b2 = tensor.dim %x2, %c1 : tensor<?x?x64xf16>
  %e2 = tensor.empty(%a2, %b2) : tensor<?x?x4xf16>
  %l2 = hip.matmul_nbits(%ctx) ins(%x2, %w2, %s2 : tensor<?x?x64xf16>, tensor<4x2x16xui8>, tensor<4x2xf16>) outs(%e2 : tensor<?x?x4xf16>) {K = 64 : i64, N = 4 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<?x?x4xf16>
  %r2 = tensor.collapse_shape %l2 [[0, 1], [2]] : tensor<?x?x4xf16> into tensor<?x4xf16>
  %o2 = tensor.empty(%a2, %b2) : tensor<?x?x64xf16>
  %y2 = hip.qmoe(%ctx) ins(%x2, %r2, %f1w, %f1s, %f2w, %f2s : tensor<?x?x64xf16>, tensor<?x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      outs(%o2 : tensor<?x?x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<?x?x64xf16>
  return %y0, %y1, %y2 : tensor<?x?x64xf16>, tensor<?x?x64xf16>, tensor<?x?x64xf16>
}

//--- skip.mlir
// The second op takes its router_probs as an argument; the third has zero
// points.
func.func @skip(%ctx: !hip.context,
                %x0: tensor<?x?x64xf16>, %x1: tensor<?x?x64xf16>,
                %x2: tensor<?x?x64xf16>,
                %w2: tensor<4x2x16xui8>, %s2: tensor<4x2xf16>,
                %r0: tensor<?x4xf16>, %r1: tensor<?x4xf16>,
                %f1w: tensor<4x64x16xui8>, %f1s: tensor<4x64x2xf16>,
                %f2w: tensor<4x64x8xui8>, %f2s: tensor<4x64x1xf16>,
                %zp1: tensor<4x64x1xui8>, %zp2: tensor<4x64x1xui8>,
                %o: tensor<?x?x64xf16>)
    -> (tensor<?x?x64xf16>, tensor<?x?x64xf16>, tensor<?x?x64xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %y0 = hip.qmoe(%ctx) ins(%x0, %r0, %f1w, %f1s, %f2w, %f2s : tensor<?x?x64xf16>, tensor<?x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      outs(%o : tensor<?x?x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<?x?x64xf16>

  %y1 = hip.qmoe(%ctx) ins(%x1, %r1, %f1w, %f1s, %f2w, %f2s : tensor<?x?x64xf16>, tensor<?x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      outs(%o : tensor<?x?x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<?x?x64xf16>

  %a2 = tensor.dim %x2, %c0 : tensor<?x?x64xf16>
  %b2 = tensor.dim %x2, %c1 : tensor<?x?x64xf16>
  %e2 = tensor.empty(%a2, %b2) : tensor<?x?x4xf16>
  %l2 = hip.matmul_nbits(%ctx) ins(%x2, %w2, %s2 : tensor<?x?x64xf16>, tensor<4x2x16xui8>, tensor<4x2xf16>) outs(%e2 : tensor<?x?x4xf16>) {K = 64 : i64, N = 4 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<?x?x4xf16>
  %r2 = tensor.collapse_shape %l2 [[0, 1], [2]] : tensor<?x?x4xf16> into tensor<?x4xf16>
  %y2 = hip.qmoe(%ctx) ins(%x2, %r2, %f1w, %f1s, %f2w, %f2s : tensor<?x?x64xf16>, tensor<?x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_zero_points(%zp1 : tensor<4x64x1xui8>) fc2_zero_points(%zp2 : tensor<4x64x1xui8>)
      outs(%o : tensor<?x?x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<?x?x64xf16>
  return %y0, %y1, %y2 : tensor<?x?x64xf16>, tensor<?x?x64xf16>, tensor<?x?x64xf16>
}
