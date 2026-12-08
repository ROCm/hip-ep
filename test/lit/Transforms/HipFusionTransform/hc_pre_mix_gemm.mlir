// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// The hyper-connection pre_mix of mHC text models reads a sigmoid feature gate
// that a 4-bit hip.matmul_nbits produces. hip-fusion-transform folds the pair
// into hip.matmul_nbits_hc_pre_mix so the gate is never stored.

// CHECK-LABEL: func.func @fuse_dynamic
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x?x320xf16>, %[[B:.*]]: tensor<10240x10x16xui8>, %[[S:.*]]: tensor<10240x10xf16>, %[[X:.*]]: tensor<?x?x10240xf16>)
// CHECK-NOT: hip.matmul_nbits(
// CHECK-NOT: hip.hyper_connection_pre_mix
// CHECK: %[[Y:.*]] = hip.matmul_nbits_hc_pre_mix(%[[CTX]]) ins(%[[A]], %[[B]], %[[S]], %[[X]] : tensor<?x?x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>, tensor<?x?x10240xf16>) outs(%{{.*}} : tensor<?x?x2560xf16>)
// CHECK-SAME: K = 320 : i64
// CHECK-SAME: N = 10240 : i64
// CHECK-SAME: bits = 4 : i64
// CHECK-SAME: block_size = 32 : i64
// CHECK-SAME: branches = 4 : i64
// CHECK-SAME: hidden = 2560 : i64
// CHECK-SAME: reduction_scale = 2.500000e-01 : f32
// CHECK-NOT: hip.matmul_nbits(
// CHECK: return %[[Y]], %{{.*}}, %{{.*}} :
func.func @fuse_dynamic(%ctx: !hip.context, %a: tensor<?x?x320xf16>,
                        %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                        %x: tensor<?x?x10240xf16>)
    -> (tensor<?x?x2560xf16>, index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %d0 = tensor.dim %a, %c0 : tensor<?x?x320xf16>
  %d1 = tensor.dim %a, %c1 : tensor<?x?x320xf16>
  %e0 = tensor.empty(%d0, %d1) : tensor<?x?x10240xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>) outs(%e0 : tensor<?x?x10240xf16>) {K = 320 : i64, N = 10240 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 0 : i64} : tensor<?x?x10240xf16>
  %g1 = tensor.dim %g, %c1 : tensor<?x?x10240xf16>
  %g2 = tensor.dim %g, %c2 : tensor<?x?x10240xf16>
  %e1 = tensor.empty(%d0, %d1) : tensor<?x?x2560xf16>
  %y = hip.hyper_connection_pre_mix(%ctx) ins(%x, %g : tensor<?x?x10240xf16>, tensor<?x?x10240xf16>) outs(%e1 : tensor<?x?x2560xf16>) {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature", gate_sigmoid = 1 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<?x?x2560xf16>
  return %y, %g1, %g2 : tensor<?x?x2560xf16>, index, index
}

// -----

// Without the sigmoid the gate is used raw, which the fused kernel does not
// compute.

// CHECK-LABEL: func.func @decline_no_sigmoid
// CHECK: hip.matmul_nbits(
// CHECK: hip.hyper_connection_pre_mix
// CHECK-NOT: hip.matmul_nbits_hc_pre_mix
func.func @decline_no_sigmoid(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                              %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                              %x: tensor<1x8x10240xf16>) -> tensor<1x8x2560xf16> {
  %e0 = tensor.empty() : tensor<1x8x10240xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>) outs(%e0 : tensor<1x8x10240xf16>) {K = 320 : i64, N = 10240 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 0 : i64} : tensor<1x8x10240xf16>
  %e1 = tensor.empty() : tensor<1x8x2560xf16>
  %y = hip.hyper_connection_pre_mix(%ctx) ins(%x, %g : tensor<1x8x10240xf16>, tensor<1x8x10240xf16>) outs(%e1 : tensor<1x8x2560xf16>) {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature", hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y : tensor<1x8x2560xf16>
}

// -----

// A second consumer of the gate would keep the GEMM alive beside the fused op.

// CHECK-LABEL: func.func @decline_gate_reused
// CHECK: hip.matmul_nbits(
// CHECK: hip.hyper_connection_pre_mix
// CHECK-NOT: hip.matmul_nbits_hc_pre_mix
func.func @decline_gate_reused(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                               %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                               %x: tensor<1x8x10240xf16>)
    -> (tensor<1x8x2560xf16>, tensor<1x8x10240xf16>) {
  %e0 = tensor.empty() : tensor<1x8x10240xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>) outs(%e0 : tensor<1x8x10240xf16>) {K = 320 : i64, N = 10240 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 0 : i64} : tensor<1x8x10240xf16>
  %e1 = tensor.empty() : tensor<1x8x2560xf16>
  %y = hip.hyper_connection_pre_mix(%ctx) ins(%x, %g : tensor<1x8x10240xf16>, tensor<1x8x10240xf16>) outs(%e1 : tensor<1x8x2560xf16>) {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature", gate_sigmoid = 1 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y, %g : tensor<1x8x2560xf16>, tensor<1x8x10240xf16>
}

// -----

// Zero points are not read by the fused kernel.

// CHECK-LABEL: func.func @decline_zero_points
// CHECK: hip.matmul_nbits(
// CHECK: hip.hyper_connection_pre_mix
// CHECK-NOT: hip.matmul_nbits_hc_pre_mix
func.func @decline_zero_points(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                               %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                               %zp: tensor<10240x5xui8>,
                               %x: tensor<1x8x10240xf16>) -> tensor<1x8x2560xf16> {
  %e0 = tensor.empty() : tensor<1x8x10240xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>) zero_points(%zp : tensor<10240x5xui8>) outs(%e0 : tensor<1x8x10240xf16>) {K = 320 : i64, N = 10240 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 1 : i64} : tensor<1x8x10240xf16>
  %e1 = tensor.empty() : tensor<1x8x2560xf16>
  %y = hip.hyper_connection_pre_mix(%ctx) ins(%x, %g : tensor<1x8x10240xf16>, tensor<1x8x10240xf16>) outs(%e1 : tensor<1x8x2560xf16>) {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature", gate_sigmoid = 1 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y : tensor<1x8x2560xf16>
}

// -----

// CHECK-LABEL: func.func @decline_different_contexts
// CHECK: hip.matmul_nbits(
// CHECK: hip.hyper_connection_pre_mix
// CHECK-NOT: hip.matmul_nbits_hc_pre_mix
func.func @decline_different_contexts(%ctx: !hip.context, %other: !hip.context, %a: tensor<1x8x320xf16>,
                              %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                              %x: tensor<1x8x10240xf16>) -> tensor<1x8x2560xf16> {
  %e0 = tensor.empty() : tensor<1x8x10240xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>) outs(%e0 : tensor<1x8x10240xf16>) {K = 320 : i64, N = 10240 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 0 : i64} : tensor<1x8x10240xf16>
  %e1 = tensor.empty() : tensor<1x8x2560xf16>
  %y = hip.hyper_connection_pre_mix(%other) ins(%x, %g : tensor<1x8x10240xf16>, tensor<1x8x10240xf16>) outs(%e1 : tensor<1x8x2560xf16>) {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature", gate_sigmoid = 1 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y : tensor<1x8x2560xf16>
}

// -----

// CHECK-LABEL: func.func @decline_row_offset
// CHECK: hip.matmul_nbits(
// CHECK-SAME: row_offset = 8 : i64
// CHECK: hip.hyper_connection_pre_mix
// CHECK-NOT: hip.matmul_nbits_hc_pre_mix
func.func @decline_row_offset(%ctx: !hip.context, %a: tensor<?x?x320xf16>,
                        %b: tensor<10248x10x16xui8>, %s: tensor<10248x10xf16>,
                        %x: tensor<?x?x10240xf16>)
    -> (tensor<?x?x2560xf16>, index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %d0 = tensor.dim %a, %c0 : tensor<?x?x320xf16>
  %d1 = tensor.dim %a, %c1 : tensor<?x?x320xf16>
  %e0 = tensor.empty(%d0, %d1) : tensor<?x?x10240xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x320xf16>, tensor<10248x10x16xui8>, tensor<10248x10xf16>) outs(%e0 : tensor<?x?x10240xf16>) {K = 320 : i64, N = 10240 : i64, row_offset = 8 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 0 : i64} : tensor<?x?x10240xf16>
  %g1 = tensor.dim %g, %c1 : tensor<?x?x10240xf16>
  %g2 = tensor.dim %g, %c2 : tensor<?x?x10240xf16>
  %e1 = tensor.empty(%d0, %d1) : tensor<?x?x2560xf16>
  %y = hip.hyper_connection_pre_mix(%ctx) ins(%x, %g : tensor<?x?x10240xf16>, tensor<?x?x10240xf16>) outs(%e1 : tensor<?x?x2560xf16>) {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature", gate_sigmoid = 1 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<?x?x2560xf16>
  return %y, %g1, %g2 : tensor<?x?x2560xf16>, index, index
}
