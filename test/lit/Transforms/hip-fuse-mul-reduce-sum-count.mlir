// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-fuse-mul-reduce-sum-count --verify-each --split-input-file -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fuse-mul-reduce-sum-count --verify-each --split-input-file -o %t.again
// RUN: diff %t %t.again

// A product, the mask of its non-zero terms, the sum of the product masked by
// it and the sum of the mask become one hip.mul_reduce_sum_count
// (lib/Dialect/Hip/Transforms/fusion_pattern/mul_reduce_sum_count_fusion.cpp).
// The reshapes between the ops only change the shape the reduction is written
// in. Each KEEP case differs in the one fact that stops it.

// CHECK-LABEL: func.func @masked_cameras
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<3x4x5x8xf32>, %[[W:[^:, ]+]]: tensor<3x1x5x8xf32>
// CHECK-NOT: hip.mul(
// CHECK-NOT: hip.abs
// CHECK-NOT: hip.less
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.reduce_sum
// CHECK: %[[F:.*]]:2 = hip.mul_reduce_sum_count(%[[CTX]]) ins(%[[W]], %[[X]] : tensor<3x1x5x8xf32>, tensor<3x4x5x8xf32>) outs(%{{.*}}, %{{.*}} : tensor<4x5x8xf32>, tensor<4x5x8xf32>) {reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>, tensor<4x5x8xf32>
// CHECK: tensor.expand_shape %[[F]]#0 {{\[\[0, 1\], \[2\], \[3\]\]}} {{.*}} : tensor<4x5x8xf32> into tensor<1x4x5x8xf32>
// CHECK: tensor.expand_shape %[[F]]#1 {{\[\[0, 1\], \[2\], \[3\]\]}} {{.*}} : tensor<4x5x8xf32> into tensor<1x4x5x8xf32>
func.func @masked_cameras(%ctx: !hip.context, %x: tensor<3x4x5x8xf32>,
    %w: tensor<3x1x5x8xf32>, %ax: tensor<1xi64>)
    -> (tensor<1x4x5x8xf32>, tensor<1x4x5x8xf32>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x4x5x8xf32>
  %m = hip.mul(%ctx) ins(%x, %w : tensor<3x4x5x8xf32>, tensor<3x1x5x8xf32>)
      outs(%e0 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %mx = tensor.expand_shape %m [[0, 1], [2], [3], [4]] output_shape [1, 3, 4, 5, 8]
      : tensor<3x4x5x8xf32> into tensor<1x3x4x5x8xf32>
  %e1 = tensor.empty() : tensor<1x3x4x5x8xf32>
  %ab = hip.abs(%ctx) ins(%mx : tensor<1x3x4x5x8xf32>)
      outs(%e1 : tensor<1x3x4x5x8xf32>) : tensor<1x3x4x5x8xf32>
  %abc = tensor.collapse_shape %ab [[0], [1], [2], [3, 4]]
      : tensor<1x3x4x5x8xf32> into tensor<1x3x4x40xf32>
  %e2 = tensor.empty() : tensor<1x3x4x40xui8>
  %lt = hip.less(%ctx) ins(%zero, %abc : tensor<f32>, tensor<1x3x4x40xf32>)
      outs(%e2 : tensor<1x3x4x40xui8>) : tensor<1x3x4x40xui8>
  %e3 = tensor.empty() : tensor<1x3x4x40xf32>
  %c = hip.cast(%ctx) ins(%lt : tensor<1x3x4x40xui8>)
      outs(%e3 : tensor<1x3x4x40xf32>) {to = 1 : i64} : tensor<1x3x4x40xf32>
  %mc = tensor.collapse_shape %mx [[0], [1], [2], [3, 4]]
      : tensor<1x3x4x5x8xf32> into tensor<1x3x4x40xf32>
  %e4 = tensor.empty() : tensor<1x3x4x40xf32>
  %y = hip.mul(%ctx) ins(%mc, %c : tensor<1x3x4x40xf32>, tensor<1x3x4x40xf32>)
      outs(%e4 : tensor<1x3x4x40xf32>) -> tensor<1x3x4x40xf32>
  %yx = tensor.expand_shape %y [[0], [1], [2], [3, 4]] output_shape [1, 3, 4, 5, 8]
      : tensor<1x3x4x40xf32> into tensor<1x3x4x5x8xf32>
  %cx = tensor.expand_shape %c [[0], [1], [2], [3, 4]] output_shape [1, 3, 4, 5, 8]
      : tensor<1x3x4x40xf32> into tensor<1x3x4x5x8xf32>
  %o1 = tensor.empty() : tensor<1x4x5x8xf32>
  %num = hip.reduce_sum(%ctx) ins(%yx, %ax : tensor<1x3x4x5x8xf32>, tensor<1xi64>)
      outs(%o1 : tensor<1x4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1x4x5x8xf32>
  %o2 = tensor.empty() : tensor<1x4x5x8xf32>
  %den = hip.reduce_sum(%ctx) ins(%cx, %ax : tensor<1x3x4x5x8xf32>, tensor<1xi64>)
      outs(%o2 : tensor<1x4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1x4x5x8xf32>
  return %num, %den : tensor<1x4x5x8xf32>, tensor<1x4x5x8xf32>
}

// -----

// KEEP: the product is read by something else too.
// CHECK-LABEL: func.func @product_has_another_reader
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum_count
func.func @product_has_another_reader(%ctx: !hip.context, %x: tensor<3x4x5x8xf32>,
    %w: tensor<3x1x5x8xf32>, %ax: tensor<1xi64>)
    -> (tensor<4x5x8xf32>, tensor<4x5x8xf32>, tensor<3x4x5x8xf32>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x4x5x8xf32>
  %m = hip.mul(%ctx) ins(%x, %w : tensor<3x4x5x8xf32>, tensor<3x1x5x8xf32>)
      outs(%e0 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %e1 = tensor.empty() : tensor<3x4x5x8xf32>
  %ab = hip.abs(%ctx) ins(%m : tensor<3x4x5x8xf32>)
      outs(%e1 : tensor<3x4x5x8xf32>) : tensor<3x4x5x8xf32>
  %e2 = tensor.empty() : tensor<3x4x5x8xui8>
  %lt = hip.less(%ctx) ins(%zero, %ab : tensor<f32>, tensor<3x4x5x8xf32>)
      outs(%e2 : tensor<3x4x5x8xui8>) : tensor<3x4x5x8xui8>
  %e3 = tensor.empty() : tensor<3x4x5x8xf32>
  %c = hip.cast(%ctx) ins(%lt : tensor<3x4x5x8xui8>)
      outs(%e3 : tensor<3x4x5x8xf32>) {to = 1 : i64} : tensor<3x4x5x8xf32>
  %e4 = tensor.empty() : tensor<3x4x5x8xf32>
  %y = hip.mul(%ctx) ins(%m, %c : tensor<3x4x5x8xf32>, tensor<3x4x5x8xf32>)
      outs(%e4 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %o1 = tensor.empty() : tensor<4x5x8xf32>
  %num = hip.reduce_sum(%ctx) ins(%y, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o1 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  %o2 = tensor.empty() : tensor<4x5x8xf32>
  %den = hip.reduce_sum(%ctx) ins(%c, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o2 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  return %num, %den, %m : tensor<4x5x8xf32>, tensor<4x5x8xf32>, tensor<3x4x5x8xf32>
}

// -----

// KEEP: the mask is read by something else too.
// CHECK-LABEL: func.func @mask_has_another_reader
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum_count
func.func @mask_has_another_reader(%ctx: !hip.context, %x: tensor<3x4x5x8xf32>,
    %w: tensor<3x1x5x8xf32>, %ax: tensor<1xi64>)
    -> (tensor<4x5x8xf32>, tensor<4x5x8xf32>, tensor<3x4x5x8xf32>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x4x5x8xf32>
  %m = hip.mul(%ctx) ins(%x, %w : tensor<3x4x5x8xf32>, tensor<3x1x5x8xf32>)
      outs(%e0 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %e1 = tensor.empty() : tensor<3x4x5x8xf32>
  %ab = hip.abs(%ctx) ins(%m : tensor<3x4x5x8xf32>)
      outs(%e1 : tensor<3x4x5x8xf32>) : tensor<3x4x5x8xf32>
  %e2 = tensor.empty() : tensor<3x4x5x8xui8>
  %lt = hip.less(%ctx) ins(%zero, %ab : tensor<f32>, tensor<3x4x5x8xf32>)
      outs(%e2 : tensor<3x4x5x8xui8>) : tensor<3x4x5x8xui8>
  %e3 = tensor.empty() : tensor<3x4x5x8xf32>
  %c = hip.cast(%ctx) ins(%lt : tensor<3x4x5x8xui8>)
      outs(%e3 : tensor<3x4x5x8xf32>) {to = 1 : i64} : tensor<3x4x5x8xf32>
  %e4 = tensor.empty() : tensor<3x4x5x8xf32>
  %y = hip.mul(%ctx) ins(%m, %c : tensor<3x4x5x8xf32>, tensor<3x4x5x8xf32>)
      outs(%e4 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %o1 = tensor.empty() : tensor<4x5x8xf32>
  %num = hip.reduce_sum(%ctx) ins(%y, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o1 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  %o2 = tensor.empty() : tensor<4x5x8xf32>
  %den = hip.reduce_sum(%ctx) ins(%c, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o2 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  return %num, %den, %c : tensor<4x5x8xf32>, tensor<4x5x8xf32>, tensor<3x4x5x8xf32>
}

// -----

// KEEP: the threshold is not zero, so the mask is not "non-zero".
// CHECK-LABEL: func.func @threshold_not_zero
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum_count
func.func @threshold_not_zero(%ctx: !hip.context, %x: tensor<3x4x5x8xf32>,
    %w: tensor<3x1x5x8xf32>, %ax: tensor<1xi64>)
    -> (tensor<4x5x8xf32>, tensor<4x5x8xf32>) {
  %half = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x4x5x8xf32>
  %m = hip.mul(%ctx) ins(%x, %w : tensor<3x4x5x8xf32>, tensor<3x1x5x8xf32>)
      outs(%e0 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %e1 = tensor.empty() : tensor<3x4x5x8xf32>
  %ab = hip.abs(%ctx) ins(%m : tensor<3x4x5x8xf32>)
      outs(%e1 : tensor<3x4x5x8xf32>) : tensor<3x4x5x8xf32>
  %e2 = tensor.empty() : tensor<3x4x5x8xui8>
  %lt = hip.less(%ctx) ins(%half, %ab : tensor<f32>, tensor<3x4x5x8xf32>)
      outs(%e2 : tensor<3x4x5x8xui8>) : tensor<3x4x5x8xui8>
  %e3 = tensor.empty() : tensor<3x4x5x8xf32>
  %c = hip.cast(%ctx) ins(%lt : tensor<3x4x5x8xui8>)
      outs(%e3 : tensor<3x4x5x8xf32>) {to = 1 : i64} : tensor<3x4x5x8xf32>
  %e4 = tensor.empty() : tensor<3x4x5x8xf32>
  %y = hip.mul(%ctx) ins(%m, %c : tensor<3x4x5x8xf32>, tensor<3x4x5x8xf32>)
      outs(%e4 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %o1 = tensor.empty() : tensor<4x5x8xf32>
  %num = hip.reduce_sum(%ctx) ins(%y, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o1 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  %o2 = tensor.empty() : tensor<4x5x8xf32>
  %den = hip.reduce_sum(%ctx) ins(%c, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o2 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  return %num, %den : tensor<4x5x8xf32>, tensor<4x5x8xf32>
}

// -----

// KEEP: what is multiplied by the mask is not the product that it was made from.
// CHECK-LABEL: func.func @masks_another_tensor
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum_count
func.func @masks_another_tensor(%ctx: !hip.context, %x: tensor<3x4x5x8xf32>,
    %w: tensor<3x1x5x8xf32>, %other: tensor<3x4x5x8xf32>, %ax: tensor<1xi64>) -> (tensor<4x5x8xf32>, tensor<4x5x8xf32>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x4x5x8xf32>
  %m = hip.mul(%ctx) ins(%x, %w : tensor<3x4x5x8xf32>, tensor<3x1x5x8xf32>)
      outs(%e0 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %e1 = tensor.empty() : tensor<3x4x5x8xf32>
  %ab = hip.abs(%ctx) ins(%m : tensor<3x4x5x8xf32>)
      outs(%e1 : tensor<3x4x5x8xf32>) : tensor<3x4x5x8xf32>
  %e2 = tensor.empty() : tensor<3x4x5x8xui8>
  %lt = hip.less(%ctx) ins(%zero, %ab : tensor<f32>, tensor<3x4x5x8xf32>)
      outs(%e2 : tensor<3x4x5x8xui8>) : tensor<3x4x5x8xui8>
  %e3 = tensor.empty() : tensor<3x4x5x8xf32>
  %c = hip.cast(%ctx) ins(%lt : tensor<3x4x5x8xui8>)
      outs(%e3 : tensor<3x4x5x8xf32>) {to = 1 : i64} : tensor<3x4x5x8xf32>
  %e4 = tensor.empty() : tensor<3x4x5x8xf32>
  %y = hip.mul(%ctx) ins(%other, %c : tensor<3x4x5x8xf32>, tensor<3x4x5x8xf32>)
      outs(%e4 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %o1 = tensor.empty() : tensor<4x5x8xf32>
  %num = hip.reduce_sum(%ctx) ins(%y, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o1 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  %o2 = tensor.empty() : tensor<4x5x8xf32>
  %den = hip.reduce_sum(%ctx) ins(%c, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o2 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  return %num, %den : tensor<4x5x8xf32>, tensor<4x5x8xf32>
}

// -----

// KEEP: the two sums reduce different axes.
// CHECK-LABEL: func.func @different_axes
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum_count
func.func @different_axes(%ctx: !hip.context, %x: tensor<3x4x5x8xf32>,
    %w: tensor<3x1x5x8xf32>, %ax: tensor<1xi64>)
    -> (tensor<3x5x8xf32>, tensor<4x5x8xf32>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x4x5x8xf32>
  %m = hip.mul(%ctx) ins(%x, %w : tensor<3x4x5x8xf32>, tensor<3x1x5x8xf32>)
      outs(%e0 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %e1 = tensor.empty() : tensor<3x4x5x8xf32>
  %ab = hip.abs(%ctx) ins(%m : tensor<3x4x5x8xf32>)
      outs(%e1 : tensor<3x4x5x8xf32>) : tensor<3x4x5x8xf32>
  %e2 = tensor.empty() : tensor<3x4x5x8xui8>
  %lt = hip.less(%ctx) ins(%zero, %ab : tensor<f32>, tensor<3x4x5x8xf32>)
      outs(%e2 : tensor<3x4x5x8xui8>) : tensor<3x4x5x8xui8>
  %e3 = tensor.empty() : tensor<3x4x5x8xf32>
  %c = hip.cast(%ctx) ins(%lt : tensor<3x4x5x8xui8>)
      outs(%e3 : tensor<3x4x5x8xf32>) {to = 1 : i64} : tensor<3x4x5x8xf32>
  %e4 = tensor.empty() : tensor<3x4x5x8xf32>
  %y = hip.mul(%ctx) ins(%m, %c : tensor<3x4x5x8xf32>, tensor<3x4x5x8xf32>)
      outs(%e4 : tensor<3x4x5x8xf32>) -> tensor<3x4x5x8xf32>
  %o1 = tensor.empty() : tensor<3x5x8xf32>
  %num = hip.reduce_sum(%ctx) ins(%y, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o1 : tensor<3x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<3x5x8xf32>
  %o2 = tensor.empty() : tensor<4x5x8xf32>
  %den = hip.reduce_sum(%ctx) ins(%c, %ax : tensor<3x4x5x8xf32>, tensor<1xi64>)
      outs(%o2 : tensor<4x5x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xf32>
  return %num, %den : tensor<3x5x8xf32>, tensor<4x5x8xf32>
}

// -----

// KEEP: bf16 has no kernel.
// CHECK-LABEL: func.func @bf16
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum_count
func.func @bf16(%ctx: !hip.context, %x: tensor<3x4x5x8xbf16>,
    %w: tensor<3x1x5x8xbf16>, %ax: tensor<1xi64>)
    -> (tensor<4x5x8xbf16>, tensor<4x5x8xbf16>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x4x5x8xbf16>
  %m = hip.mul(%ctx) ins(%x, %w : tensor<3x4x5x8xbf16>, tensor<3x1x5x8xbf16>)
      outs(%e0 : tensor<3x4x5x8xbf16>) -> tensor<3x4x5x8xbf16>
  %e1 = tensor.empty() : tensor<3x4x5x8xbf16>
  %ab = hip.abs(%ctx) ins(%m : tensor<3x4x5x8xbf16>)
      outs(%e1 : tensor<3x4x5x8xbf16>) : tensor<3x4x5x8xbf16>
  %e2 = tensor.empty() : tensor<3x4x5x8xui8>
  %lt = hip.less(%ctx) ins(%zero, %ab : tensor<f32>, tensor<3x4x5x8xbf16>)
      outs(%e2 : tensor<3x4x5x8xui8>) : tensor<3x4x5x8xui8>
  %e3 = tensor.empty() : tensor<3x4x5x8xbf16>
  %c = hip.cast(%ctx) ins(%lt : tensor<3x4x5x8xui8>)
      outs(%e3 : tensor<3x4x5x8xbf16>) {to = 16 : i64} : tensor<3x4x5x8xbf16>
  %e4 = tensor.empty() : tensor<3x4x5x8xbf16>
  %y = hip.mul(%ctx) ins(%m, %c : tensor<3x4x5x8xbf16>, tensor<3x4x5x8xbf16>)
      outs(%e4 : tensor<3x4x5x8xbf16>) -> tensor<3x4x5x8xbf16>
  %o1 = tensor.empty() : tensor<4x5x8xbf16>
  %num = hip.reduce_sum(%ctx) ins(%y, %ax : tensor<3x4x5x8xbf16>, tensor<1xi64>)
      outs(%o1 : tensor<4x5x8xbf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xbf16>
  %o2 = tensor.empty() : tensor<4x5x8xbf16>
  %den = hip.reduce_sum(%ctx) ins(%c, %ax : tensor<3x4x5x8xbf16>, tensor<1xi64>)
      outs(%o2 : tensor<4x5x8xbf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<4x5x8xbf16>
  return %num, %den : tensor<4x5x8xbf16>, tensor<4x5x8xbf16>
}
