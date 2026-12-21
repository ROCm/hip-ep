// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fuse-reduce-of-product turns a hip.mul read only by a hip.reduce_sum or
// hip.reduce_mean into one hip.reduce_product, which reads the two operands
// and writes the reduced tensor.

// RUN: hip-mlir-opt %s --hip-fuse-reduce-of-product --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fuse-reduce-of-product --verify-each -o %t.again
// RUN: diff %t %t.again

// Two planes blended with per-pixel weights that broadcast along the depth:
// the sum over the two planes.
// CHECK-LABEL: func.func @weighted_sum
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<1x2x32x32x32xf32>, %[[B:.*]]: tensor<1x2x1x32x32xf32>)
// CHECK-NOT: hip.mul
// CHECK: %[[Y:.*]] = hip.reduce_product(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<1x2x32x32x32xf32>, tensor<1x2x1x32x32xf32>) outs(%{{.*}} : tensor<1x32x32x32xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>}
// CHECK-NOT: hip.reduce_sum
// CHECK: return %[[Y]]
func.func @weighted_sum(%ctx: !hip.context, %a: tensor<1x2x32x32x32xf32>,
    %b: tensor<1x2x1x32x32xf32>) -> tensor<1x32x32x32xf32> {
  %e0 = tensor.empty() : tensor<1x2x32x32x32xf32>
  %p = hip.mul(%ctx) ins(%a, %b : tensor<1x2x32x32x32xf32>, tensor<1x2x1x32x32xf32>) outs(%e0 : tensor<1x2x32x32x32xf32>) -> tensor<1x2x32x32x32xf32>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<1x32x32x32xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<1x2x32x32x32xf32>, tensor<1xi64>) outs(%e1 : tensor<1x32x32x32xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1x32x32x32xf32>
  return %y : tensor<1x32x32x32xf32>
}

// A mean of squares over two adjacent axes, in f16 with keepdims: one value
// twice, mean = 1.
// CHECK-LABEL: func.func @mean_of_squares
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x16x16xf16>)
// CHECK: %[[Y:.*]] = hip.reduce_product(%[[CTX]]) ins(%[[X]], %[[X]] : tensor<2x8x16x16xf16>, tensor<2x8x16x16xf16>) outs(%{{.*}} : tensor<2x8x1x1xf16>) {mean = 1 : i64, reduced_axes = array<i64: 2, 3>}
// CHECK-NOT: hip.reduce_mean
// CHECK: return %[[Y]]
func.func @mean_of_squares(%ctx: !hip.context, %x: tensor<2x8x16x16xf16>)
    -> tensor<2x8x1x1xf16> {
  %e0 = tensor.empty() : tensor<2x8x16x16xf16>
  %p = hip.mul(%ctx) ins(%x, %x : tensor<2x8x16x16xf16>, tensor<2x8x16x16xf16>) outs(%e0 : tensor<2x8x16x16xf16>) -> tensor<2x8x16x16xf16>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>
  %e1 = tensor.empty() : tensor<2x8x1x1xf16>
  %y = hip.reduce_mean(%ctx) ins(%p, %axes : tensor<2x8x16x16xf16>, tensor<2xi64>) outs(%e1 : tensor<2x8x1x1xf16>)
      {keepdims = 1 : i64, reduced_axes = array<i64: 2, 3>} : tensor<2x8x1x1xf16>
  return %y : tensor<2x8x1x1xf16>
}

// A vector broadcast along the reduced last axis is not an operand of the
// product's extents there, but one broadcast along all of the run is: here
// the right operand has extent 1 on the reduced axis.
// CHECK-LABEL: func.func @operand_broadcast_along_the_axis
// CHECK: hip.reduce_product(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<4x64xf32>, tensor<4x1xf32>) outs(%{{.*}} : tensor<4xf32>)
func.func @operand_broadcast_along_the_axis(%ctx: !hip.context,
    %a: tensor<4x64xf32>, %b: tensor<4x1xf32>) -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4x64xf32>
  %p = hip.mul(%ctx) ins(%a, %b : tensor<4x64xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x64xf32>) -> tensor<4x64xf32>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<4xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<4x64xf32>, tensor<1xi64>) outs(%e1 : tensor<4xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xf32>
  return %y : tensor<4xf32>
}

// A product of rank 5 as the conversion writes it: both operands packed to
// rank 4, multiplied and unpacked. The operands in front of the pack are
// reduced, and the pack goes away.
// CHECK-LABEL: func.func @packed_rank5
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<1x2x32x32x32xf32>, %[[B:.*]]: tensor<1x2x1x32x32xf32>)
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: hip.mul
// CHECK: %[[Y:.*]] = hip.reduce_product(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<1x2x32x32x32xf32>, tensor<1x2x1x32x32xf32>) outs(%{{.*}} : tensor<1x32x32x32xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>}
// CHECK-NOT: tensor.expand_shape
// CHECK: return %[[Y]]
func.func @packed_rank5(%ctx: !hip.context, %a: tensor<1x2x32x32x32xf32>,
    %b: tensor<1x2x1x32x32xf32>) -> tensor<1x32x32x32xf32> {
  %ca = tensor.collapse_shape %a [[0], [1], [2], [3, 4]] : tensor<1x2x32x32x32xf32> into tensor<1x2x32x1024xf32>
  %cb = tensor.collapse_shape %b [[0], [1], [2], [3, 4]] : tensor<1x2x1x32x32xf32> into tensor<1x2x1x1024xf32>
  %e0 = tensor.empty() : tensor<1x2x32x1024xf32>
  %p = hip.mul(%ctx) ins(%ca, %cb : tensor<1x2x32x1024xf32>, tensor<1x2x1x1024xf32>) outs(%e0 : tensor<1x2x32x1024xf32>) -> tensor<1x2x32x1024xf32>
  %x = tensor.expand_shape %p [[0], [1], [2], [3, 4]] output_shape [1, 2, 32, 32, 32] : tensor<1x2x32x1024xf32> into tensor<1x2x32x32x32xf32>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<1x32x32x32xf32>
  %y = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<1x2x32x32x32xf32>, tensor<1xi64>) outs(%e1 : tensor<1x32x32x32xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1x32x32x32xf32>
  return %y : tensor<1x32x32x32xf32>
}

// KEEP: the product has a second reader, so it is written anyway.
// CHECK-LABEL: func.func @product_read_twice
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.reduce_product
func.func @product_read_twice(%ctx: !hip.context, %a: tensor<4x64xf32>,
    %b: tensor<4x64xf32>) -> (tensor<4xf32>, tensor<4x64xf32>) {
  %e0 = tensor.empty() : tensor<4x64xf32>
  %p = hip.mul(%ctx) ins(%a, %b : tensor<4x64xf32>, tensor<4x64xf32>) outs(%e0 : tensor<4x64xf32>) -> tensor<4x64xf32>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<4xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<4x64xf32>, tensor<1xi64>) outs(%e1 : tensor<4xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xf32>
  return %y, %p : tensor<4xf32>, tensor<4x64xf32>
}

// KEEP: one operand is broadcast on one of the two reduced axes only, which
// has no single stride through the run.
// CHECK-LABEL: func.func @partly_broadcast_along_the_axes
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.reduce_product
func.func @partly_broadcast_along_the_axes(%ctx: !hip.context,
    %a: tensor<4x8x16xf32>, %b: tensor<4x1x16xf32>) -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4x8x16xf32>
  %p = hip.mul(%ctx) ins(%a, %b : tensor<4x8x16xf32>, tensor<4x1x16xf32>) outs(%e0 : tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
  %axes = hip.constant {value = dense<[1, 2]> : tensor<2xi64>} : tensor<2xi64>
  %e1 = tensor.empty() : tensor<4xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<4x8x16xf32>, tensor<2xi64>) outs(%e1 : tensor<4xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1, 2>} : tensor<4xf32>
  return %y : tensor<4xf32>
}

// KEEP: integers. The fused kernel accumulates in fp32.
// CHECK-LABEL: func.func @integer_product
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.reduce_product
func.func @integer_product(%ctx: !hip.context, %a: tensor<4x64xi32>,
    %b: tensor<4x64xi32>) -> tensor<4xi32> {
  %e0 = tensor.empty() : tensor<4x64xi32>
  %p = hip.mul(%ctx) ins(%a, %b : tensor<4x64xi32>, tensor<4x64xi32>) outs(%e0 : tensor<4x64xi32>) -> tensor<4x64xi32>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<4xi32>
  %y = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<4x64xi32>, tensor<1xi64>) outs(%e1 : tensor<4xi32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xi32>
  return %y : tensor<4xi32>
}

// KEEP: axes that are not adjacent.
// CHECK-LABEL: func.func @axes_apart
// CHECK: hip.mul
// CHECK-NOT: hip.reduce_product
func.func @axes_apart(%ctx: !hip.context, %a: tensor<4x8x16xf32>,
    %b: tensor<4x8x16xf32>) -> tensor<8xf32> {
  %e0 = tensor.empty() : tensor<4x8x16xf32>
  %p = hip.mul(%ctx) ins(%a, %b : tensor<4x8x16xf32>, tensor<4x8x16xf32>) outs(%e0 : tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
  %axes = hip.constant {value = dense<[0, 2]> : tensor<2xi64>} : tensor<2xi64>
  %e1 = tensor.empty() : tensor<8xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<4x8x16xf32>, tensor<2xi64>) outs(%e1 : tensor<8xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 0, 2>} : tensor<8xf32>
  return %y : tensor<8xf32>
}

// KEEP: an empty slice. The kernel writes nothing for it, and the two ops
// give the zeros of an empty sum.
// CHECK-LABEL: func.func @empty_slice
// CHECK: hip.mul
// CHECK-NOT: hip.reduce_product
func.func @empty_slice(%ctx: !hip.context, %a: tensor<2x0xf32>,
    %b: tensor<2x0xf32>) -> tensor<2xf32> {
  %e0 = tensor.empty() : tensor<2x0xf32>
  %p = hip.mul(%ctx) ins(%a, %b : tensor<2x0xf32>, tensor<2x0xf32>) outs(%e0 : tensor<2x0xf32>) -> tensor<2x0xf32>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<2xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<2x0xf32>, tensor<1xi64>) outs(%e1 : tensor<2xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2xf32>
  return %y : tensor<2xf32>
}

// KEEP: the square sum under a square root is an L2 norm, which the
// canonicalization of hip.sqrt turns into hip.reduce_l2.
// CHECK-LABEL: func.func @square_sum_of_l2_norm
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.reduce_product
func.func @square_sum_of_l2_norm(%ctx: !hip.context, %a: tensor<4x64xf32>)
    -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4x64xf32>
  %p = hip.mul(%ctx) ins(%a, %a : tensor<4x64xf32>, tensor<4x64xf32>) outs(%e0 : tensor<4x64xf32>) -> tensor<4x64xf32>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<4xf32>
  %r = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<4x64xf32>, tensor<1xi64>) outs(%e1 : tensor<4xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xf32>
  %y = hip.sqrt(%ctx) ins(%r : tensor<4xf32>) outs(%e2 : tensor<4xf32>) : tensor<4xf32>
  return %y : tensor<4xf32>
}
