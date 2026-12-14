// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A reduction whose reduced axes all have extent 1 reduces single elements,
// and is replaced by its input or by a collapse of it
// (lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp). Each KEEP case below differs
// from a folded one in the single fact that makes the op compute, or that
// leaves the fold unproven.

// keepdims: the result is the input.
// CHECK-LABEL: func.func @mean_keepdims
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<8x256x1x1xf16>, %{{.*}}: tensor<2xi64>)
// CHECK-NOT: hip.reduce_mean
// CHECK: return %[[X]] : tensor<8x256x1x1xf16>
func.func @mean_keepdims(%ctx: !hip.context, %x: tensor<8x256x1x1xf16>,
    %axes: tensor<2xi64>) -> tensor<8x256x1x1xf16> {
  %e = tensor.empty() : tensor<8x256x1x1xf16>
  %y = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<8x256x1x1xf16>, tensor<2xi64>)
      outs(%e : tensor<8x256x1x1xf16>) {reduced_axes = array<i64: 2, 3>}
      : tensor<8x256x1x1xf16>
  return %y : tensor<8x256x1x1xf16>
}

// No keepdims: the reduced unit dimensions collapse into their neighbour.
// CHECK-LABEL: func.func @sum_collapses
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<8x256x1x1xf32>, %{{.*}}: tensor<2xi64>)
// CHECK-NOT: hip.reduce_sum
// CHECK: %[[Y:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0], [1, 2, 3]] : tensor<8x256x1x1xf32> into tensor<8x256xf32>
// CHECK: return %[[Y]] : tensor<8x256xf32>
func.func @sum_collapses(%ctx: !hip.context, %x: tensor<8x256x1x1xf32>,
    %axes: tensor<2xi64>) -> tensor<8x256xf32> {
  %e = tensor.empty() : tensor<8x256xf32>
  %y = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<8x256x1x1xf32>, tensor<2xi64>)
      outs(%e : tensor<8x256xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 2, 3>} : tensor<8x256xf32>
  return %y : tensor<8x256xf32>
}

// Reduced dimensions in front of a kept one join its group, and a kept
// dimension may be dynamic.
// CHECK-LABEL: func.func @max_leading_and_dynamic
// CHECK-NOT: hip.reduce_max
// CHECK: tensor.collapse_shape %{{.*}} {{\[}}[0, 1], [2, 3]] : tensor<1x?x4x1xf32> into tensor<?x4xf32>
func.func @max_leading_and_dynamic(%ctx: !hip.context,
    %x: tensor<1x?x4x1xf32>, %axes: tensor<2xi64>, %e: tensor<?x4xf32>)
    -> tensor<?x4xf32> {
  %y = hip.reduce_max(%ctx) ins(%x, %axes : tensor<1x?x4x1xf32>, tensor<2xi64>)
      outs(%e : tensor<?x4xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 0, 3>} : tensor<?x4xf32>
  return %y : tensor<?x4xf32>
}

// KEEP: every dimension reduced. The result would be a rank-0 view of the
// 1x1 input, and a graph output that is such a view keeps the shape of the
// buffer, so the reduction keeps its kernel.
// CHECK-LABEL: func.func @min_to_scalar
// CHECK: hip.reduce_min(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1xi32>, tensor<2xi64>) outs(%{{.*}} : tensor<i32>)
// CHECK-NOT: tensor.collapse_shape
func.func @min_to_scalar(%ctx: !hip.context, %x: tensor<1x1xi32>,
    %axes: tensor<2xi64>) -> tensor<i32> {
  %e = tensor.empty() : tensor<i32>
  %y = hip.reduce_min(%ctx) ins(%x, %axes : tensor<1x1xi32>, tensor<2xi64>)
      outs(%e : tensor<i32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<i32>
  return %y : tensor<i32>
}

// The product of one element.
// CHECK-LABEL: func.func @prod_keepdims
// CHECK-NOT: hip.reduce_prod
// CHECK: return %{{.*}} : tensor<4x1xf32>
func.func @prod_keepdims(%ctx: !hip.context, %x: tensor<4x1xf32>,
    %axes: tensor<1xi64>) -> tensor<4x1xf32> {
  %e = tensor.empty() : tensor<4x1xf32>
  %y = hip.reduce_prod(%ctx) ins(%x, %axes : tensor<4x1xf32>, tensor<1xi64>)
      outs(%e : tensor<4x1xf32>) {reduced_axes = array<i64: 1>} : tensor<4x1xf32>
  return %y : tensor<4x1xf32>
}

// KEEP: one reduced axis has several elements.
// CHECK-LABEL: func.func @mean_one_axis_computes
// CHECK: hip.reduce_mean
func.func @mean_one_axis_computes(%ctx: !hip.context, %x: tensor<8x256x1x7xf32>,
    %axes: tensor<2xi64>) -> tensor<8x256x1x1xf32> {
  %e = tensor.empty() : tensor<8x256x1x1xf32>
  %y = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<8x256x1x7xf32>, tensor<2xi64>)
      outs(%e : tensor<8x256x1x1xf32>) {reduced_axes = array<i64: 2, 3>}
      : tensor<8x256x1x1xf32>
  return %y : tensor<8x256x1x1xf32>
}

// KEEP: a dynamic reduced extent is not known to be 1.
// CHECK-LABEL: func.func @sum_dynamic_reduced_axis
// CHECK: hip.reduce_sum
func.func @sum_dynamic_reduced_axis(%ctx: !hip.context, %x: tensor<8x?xf32>,
    %axes: tensor<1xi64>) -> tensor<8x1xf32> {
  %e = tensor.empty() : tensor<8x1xf32>
  %y = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<8x?xf32>, tensor<1xi64>)
      outs(%e : tensor<8x1xf32>) {reduced_axes = array<i64: 1>} : tensor<8x1xf32>
  return %y : tensor<8x1xf32>
}

// KEEP: the reduced axes are not known at compile time.
// CHECK-LABEL: func.func @sum_runtime_axes
// CHECK: hip.reduce_sum
func.func @sum_runtime_axes(%ctx: !hip.context, %x: tensor<8x1xf32>,
    %axes: tensor<1xi64>) -> tensor<8x1xf32> {
  %e = tensor.empty() : tensor<8x1xf32>
  %y = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<8x1xf32>, tensor<1xi64>)
      outs(%e : tensor<8x1xf32>) : tensor<8x1xf32>
  return %y : tensor<8x1xf32>
}

// KEEP: an empty axis list reduces every axis or none; that form is left.
// CHECK-LABEL: func.func @sum_empty_axes
// CHECK: hip.reduce_sum
func.func @sum_empty_axes(%ctx: !hip.context, %x: tensor<1x1xf32>,
    %axes: tensor<0xi64>) -> tensor<1x1xf32> {
  %e = tensor.empty() : tensor<1x1xf32>
  %y = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<1x1xf32>, tensor<0xi64>)
      outs(%e : tensor<1x1xf32>) {reduced_axes = array<i64>} : tensor<1x1xf32>
  return %y : tensor<1x1xf32>
}

// KEEP: the L2 norm of one element is its absolute value.
// CHECK-LABEL: func.func @l2_takes_abs
// CHECK: hip.reduce_l2
func.func @l2_takes_abs(%ctx: !hip.context, %x: tensor<8x1xf32>,
    %axes: tensor<1xi64>) -> tensor<8x1xf32> {
  %e = tensor.empty() : tensor<8x1xf32>
  %y = hip.reduce_l2(%ctx) ins(%x, %axes : tensor<8x1xf32>, tensor<1xi64>)
      outs(%e : tensor<8x1xf32>) {reduced_axes = array<i64: 1>} : tensor<8x1xf32>
  return %y : tensor<8x1xf32>
}

// KEEP: in memref form the op writes a buffer and has no result to forward.
// CHECK-LABEL: func.func @mean_memref
// CHECK: hip.reduce_mean
func.func @mean_memref(%ctx: !hip.context, %x: memref<8x1xf32>,
    %axes: memref<1xi64>, %y: memref<8x1xf32>) {
  hip.reduce_mean(%ctx) ins(%x, %axes : memref<8x1xf32>, memref<1xi64>)
      outs(%y : memref<8x1xf32>) {reduced_axes = array<i64: 1>}
  return
}
