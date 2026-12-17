// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-fusion-transform --verify-each --split-input-file -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fusion-transform --verify-each --split-input-file -o %t.again
// RUN: diff %t %t.again

// hip-fusion-transform turns a hip.mul that a hip.reduce_sum reads, and
// nothing else, into hip.mul_reduce_sum, which never writes the product
// (lib/Dialect/Hip/Transforms/fusion_pattern/mul_reduce_sum_fusion.cpp). Each
// KEEP case differs from a fused one in the single fact that stops it.
//
// The axes operand %a is a function argument: with `reduced_axes` present the
// attribute is what names the axes.

// The attention-weights shape: the weights are broadcast over axis 1.
// CHECK-LABEL: func.func @broadcast_weights_f32
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<2x4x6x8xf32>, %[[W:[^:, ]+]]: tensor<2x1x6x8xf32>
// CHECK-NOT: hip.mul(
// CHECK-NOT: hip.reduce_sum
// CHECK: %[[E:.*]] = tensor.empty() : tensor<2x4x6xf32>
// CHECK: %[[Y:.*]] = hip.mul_reduce_sum(%[[CTX]]) ins(%[[W]], %[[X]] : tensor<2x1x6x8xf32>, tensor<2x4x6x8xf32>) outs(%[[E]] : tensor<2x4x6xf32>) {reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
// CHECK: return %[[Y]]
func.func @broadcast_weights_f32(%ctx: !hip.context, %x: tensor<2x4x6x8xf32>,
    %w: tensor<2x1x6x8xf32>, %a: tensor<1xi64>) -> tensor<2x4x6xf32> {
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<2x1x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// f16 takes the same form.
// CHECK-LABEL: func.func @broadcast_weights_f16
// CHECK-NOT: hip.mul(
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x1x6x8xf16>, tensor<2x4x6x8xf16>) outs(%{{.*}} : tensor<2x4x6xf16>) {reduced_axes = array<i64: 3>} : tensor<2x4x6xf16>
func.func @broadcast_weights_f16(%ctx: !hip.context, %x: tensor<2x4x6x8xf16>,
    %w: tensor<2x1x6x8xf16>, %a: tensor<1xi64>) -> tensor<2x4x6xf16> {
  %ep = tensor.empty() : tensor<2x4x6x8xf16>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf16>, tensor<2x1x6x8xf16>)
      outs(%ep : tensor<2x4x6x8xf16>) -> tensor<2x4x6x8xf16>
  %e = tensor.empty() : tensor<2x4x6xf16>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xf16>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf16>
  return %y : tensor<2x4x6xf16>
}

// The multiply commutes: the operand with the shape of the product is x.
// CHECK-LABEL: func.func @weights_first
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x1x6x8xf32>, tensor<2x4x6x8xf32>)
func.func @weights_first(%ctx: !hip.context, %x: tensor<2x4x6x8xf32>,
    %w: tensor<2x1x6x8xf32>, %a: tensor<1xi64>) -> tensor<2x4x6xf32> {
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%w, %x : tensor<2x1x6x8xf32>, tensor<2x4x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// Equal shapes and a reduction over an outer axis, with the inner axes after it.
// CHECK-LABEL: func.func @outer_axis_equal_shapes
// CHECK-NOT: hip.mul(
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x6x4x8xf32>, tensor<1x6x4x8xf32>) outs(%{{.*}} : tensor<1x4x8xf32>) {reduced_axes = array<i64: 1>} : tensor<1x4x8xf32>
func.func @outer_axis_equal_shapes(%ctx: !hip.context,
    %x: tensor<1x6x4x8xf32>, %w: tensor<1x6x4x8xf32>, %a: tensor<1xi64>)
    -> tensor<1x4x8xf32> {
  %ep = tensor.empty() : tensor<1x6x4x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<1x6x4x8xf32>, tensor<1x6x4x8xf32>)
      outs(%ep : tensor<1x6x4x8xf32>) -> tensor<1x6x4x8xf32>
  %e = tensor.empty() : tensor<1x4x8xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<1x6x4x8xf32>, tensor<1xi64>)
      outs(%e : tensor<1x4x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1x4x8xf32>
  return %y : tensor<1x4x8xf32>
}

// Weights that are 1 over every axis after the reduced one.
// CHECK-LABEL: func.func @weights_one_over_inner
// CHECK-NOT: hip.mul(
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x6x1x1xf32>, tensor<2x6x4x8xf32>)
func.func @weights_one_over_inner(%ctx: !hip.context, %x: tensor<2x6x4x8xf32>,
    %w: tensor<2x6x1x1xf32>, %a: tensor<1xi64>) -> tensor<2x4x8xf32> {
  %ep = tensor.empty() : tensor<2x6x4x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x6x4x8xf32>, tensor<2x6x1x1xf32>)
      outs(%ep : tensor<2x6x4x8xf32>) -> tensor<2x6x4x8xf32>
  %e = tensor.empty() : tensor<2x4x8xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x6x4x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// Per-level outputs joined along the reduced axis: the concat and the collapse
// are not written, the fused op reads each level.
// CHECK-LABEL: func.func @joined_levels
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<2x4x6x4xf32>, %[[B:[^:, ]+]]: tensor<2x4x6x4xf32>, %[[W:[^:, ]+]]: tensor<2x1x6x8xf32>
// CHECK-NOT: hip.concat
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: hip.mul(
// CHECK: hip.mul_reduce_sum(%[[CTX]]) ins(%[[W]], %[[A]], %[[B]] : tensor<2x1x6x8xf32>, tensor<2x4x6x4xf32>, tensor<2x4x6x4xf32>) outs(%{{.*}} : tensor<2x4x6xf32>) {reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
func.func @joined_levels(%ctx: !hip.context, %a: tensor<2x4x6x4xf32>,
    %b: tensor<2x4x6x4xf32>, %w: tensor<2x1x6x8xf32>, %ax: tensor<1xi64>)
    -> tensor<2x4x6xf32> {
  %ea = tensor.expand_shape %a [[0], [1], [2], [3, 4]] output_shape [2, 4, 6, 1, 4]
      : tensor<2x4x6x4xf32> into tensor<2x4x6x1x4xf32>
  %eb = tensor.expand_shape %b [[0], [1], [2], [3, 4]] output_shape [2, 4, 6, 1, 4]
      : tensor<2x4x6x4xf32> into tensor<2x4x6x1x4xf32>
  %ec = tensor.empty() : tensor<2x4x6x2x4xf32>
  %j = hip.concat(%ctx) ins(%ea, %eb : tensor<2x4x6x1x4xf32>, tensor<2x4x6x1x4xf32>)
      outs(%ec : tensor<2x4x6x2x4xf32>) {axis = 3 : i64} : tensor<2x4x6x2x4xf32>
  %x = tensor.collapse_shape %j [[0], [1], [2], [3, 4]]
      : tensor<2x4x6x2x4xf32> into tensor<2x4x6x8xf32>
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<2x1x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %ax : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// Pieces that are not an expansion of a row tensor are collapsed to one.
// CHECK-LABEL: func.func @joined_pieces_collapsed
// CHECK: %[[R:.*]] = tensor.collapse_shape %{{.*}} {{\[\[0\], \[1\], \[2\], \[3, 4\]\]}} : tensor<2x4x6x1x4xf32> into tensor<2x4x6x4xf32>
// CHECK-NOT: hip.concat
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %[[R]], %{{.*}} :
func.func @joined_pieces_collapsed(%ctx: !hip.context,
    %ea: tensor<2x4x6x1x4xf32>, %eb: tensor<2x4x6x1x4xf32>,
    %w: tensor<2x1x6x8xf32>, %ax: tensor<1xi64>) -> tensor<2x4x6xf32> {
  %ec = tensor.empty() : tensor<2x4x6x2x4xf32>
  %j = hip.concat(%ctx) ins(%ea, %eb : tensor<2x4x6x1x4xf32>, tensor<2x4x6x1x4xf32>)
      outs(%ec : tensor<2x4x6x2x4xf32>) {axis = 3 : i64} : tensor<2x4x6x2x4xf32>
  %x = tensor.collapse_shape %j [[0], [1], [2], [3, 4]]
      : tensor<2x4x6x2x4xf32> into tensor<2x4x6x8xf32>
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<2x1x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %ax : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// -----

// KEEP: the join is read by something else too, so it is written and the fused
// op takes it as its one input; the multiply and the reduction still fuse.
// CHECK-LABEL: func.func @join_has_another_reader
// CHECK: hip.concat
// CHECK-NOT: hip.mul(
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x1x6x8xf32>, tensor<2x4x6x8xf32>)
func.func @join_has_another_reader(%ctx: !hip.context,
    %a: tensor<2x4x6x4xf32>, %b: tensor<2x4x6x4xf32>,
    %w: tensor<2x1x6x8xf32>, %ax: tensor<1xi64>)
    -> (tensor<2x4x6xf32>, tensor<2x4x6x8xf32>) {
  %ec = tensor.empty() : tensor<2x4x6x8xf32>
  %x = hip.concat(%ctx) ins(%a, %b : tensor<2x4x6x4xf32>, tensor<2x4x6x4xf32>)
      outs(%ec : tensor<2x4x6x8xf32>) {axis = 3 : i64} : tensor<2x4x6x8xf32>
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<2x1x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %ax : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y, %x : tensor<2x4x6xf32>, tensor<2x4x6x8xf32>
}

// -----

// KEEP: a concat along another axis than the reduced one is not a join of rows.
// CHECK-LABEL: func.func @concat_on_another_axis
// CHECK: hip.concat
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x1x6x8xf32>, tensor<2x4x6x8xf32>)
func.func @concat_on_another_axis(%ctx: !hip.context,
    %a: tensor<2x2x6x8xf32>, %b: tensor<2x2x6x8xf32>,
    %w: tensor<2x1x6x8xf32>, %ax: tensor<1xi64>) -> tensor<2x4x6xf32> {
  %ec = tensor.empty() : tensor<2x4x6x8xf32>
  %x = hip.concat(%ctx) ins(%a, %b : tensor<2x2x6x8xf32>, tensor<2x2x6x8xf32>)
      outs(%ec : tensor<2x4x6x8xf32>) {axis = 1 : i64} : tensor<2x4x6x8xf32>
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<2x1x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %ax : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// -----

// KEEP: the product is also an output.
// CHECK-LABEL: func.func @product_has_another_reader
// CHECK: hip.mul(
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.mul_reduce_sum
func.func @product_has_another_reader(%ctx: !hip.context,
    %x: tensor<2x4x6x8xf32>, %w: tensor<2x1x6x8xf32>, %a: tensor<1xi64>)
    -> (tensor<2x4x6xf32>, tensor<2x4x6x8xf32>) {
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<2x1x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y, %p : tensor<2x4x6xf32>, tensor<2x4x6x8xf32>
}

// -----

// KEEP: a value times itself is the reduce_l2 form.
// CHECK-LABEL: func.func @square
// CHECK: hip.mul(
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.mul_reduce_sum
func.func @square(%ctx: !hip.context, %x: tensor<2x4x6x8xf32>, %a: tensor<1xi64>)
    -> tensor<2x4x6xf32> {
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %x : tensor<2x4x6x8xf32>, tensor<2x4x6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// -----

// KEEP: bf16 has no kernel.
// CHECK-LABEL: func.func @bf16
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum
func.func @bf16(%ctx: !hip.context, %x: tensor<2x4x6x8xbf16>,
    %w: tensor<2x1x6x8xbf16>, %a: tensor<1xi64>) -> tensor<2x4x6xbf16> {
  %ep = tensor.empty() : tensor<2x4x6x8xbf16>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xbf16>, tensor<2x1x6x8xbf16>)
      outs(%ep : tensor<2x4x6x8xbf16>) -> tensor<2x4x6x8xbf16>
  %e = tensor.empty() : tensor<2x4x6xbf16>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xbf16>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xbf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xbf16>
  return %y : tensor<2x4x6xbf16>
}

// -----

// KEEP: an integer multiply-sum is not an f16 or f32 one.
// CHECK-LABEL: func.func @i32
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum
func.func @i32(%ctx: !hip.context, %x: tensor<2x4x6x8xi32>,
    %w: tensor<2x1x6x8xi32>, %a: tensor<1xi64>) -> tensor<2x4x6xi32> {
  %ep = tensor.empty() : tensor<2x4x6x8xi32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xi32>, tensor<2x1x6x8xi32>)
      outs(%ep : tensor<2x4x6x8xi32>) -> tensor<2x4x6x8xi32>
  %e = tensor.empty() : tensor<2x4x6xi32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xi32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xi32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xi32>
  return %y : tensor<2x4x6xi32>
}

// -----

// KEEP: dynamic extents cannot be told apart from a broadcast.
// CHECK-LABEL: func.func @dynamic
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum
func.func @dynamic(%ctx: !hip.context, %x: tensor<?x4x6x8xf32>,
    %w: tensor<?x1x6x8xf32>, %a: tensor<1xi64>, %ep: tensor<?x4x6x8xf32>,
    %e: tensor<?x4x6xf32>) -> tensor<?x4x6xf32> {
  %p = hip.mul(%ctx) ins(%x, %w : tensor<?x4x6x8xf32>, tensor<?x1x6x8xf32>)
      outs(%ep : tensor<?x4x6x8xf32>) -> tensor<?x4x6x8xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<?x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<?x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<?x4x6xf32>
  return %y : tensor<?x4x6xf32>
}

// -----

// KEEP: weights of another rank are broadcast from the right, which the kernel
// does not read.
// CHECK-LABEL: func.func @weights_of_lower_rank
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum
func.func @weights_of_lower_rank(%ctx: !hip.context, %x: tensor<2x4x6x8xf32>,
    %w: tensor<6x8xf32>, %a: tensor<1xi64>) -> tensor<2x4x6xf32> {
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<6x8xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// -----

// KEEP: the weights are 1 on the reduced axis, which makes the sum a scaled
// sum, not a weighted one.
// CHECK-LABEL: func.func @weights_one_on_reduced_axis
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum
func.func @weights_one_on_reduced_axis(%ctx: !hip.context,
    %x: tensor<2x4x6x8xf32>, %w: tensor<2x4x6x1xf32>, %a: tensor<1xi64>)
    -> tensor<2x4x6xf32> {
  %ep = tensor.empty() : tensor<2x4x6x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x4x6x8xf32>, tensor<2x4x6x1xf32>)
      outs(%ep : tensor<2x4x6x8xf32>) -> tensor<2x4x6x8xf32>
  %e = tensor.empty() : tensor<2x4x6xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x4x6x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<2x4x6xf32>
  return %y : tensor<2x4x6xf32>
}

// -----

// After the reduced axis the weights are 1 on one axis and matched on the
// other: two inner groups, which the kernel takes.
// CHECK-LABEL: func.func @weights_mixed_over_inner
// CHECK-NOT: hip.mul(
// CHECK: hip.mul_reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x6x1x8xf32>, tensor<2x6x4x8xf32>)
func.func @weights_mixed_over_inner(%ctx: !hip.context, %x: tensor<2x6x4x8xf32>,
    %w: tensor<2x6x1x8xf32>, %a: tensor<1xi64>) -> tensor<2x4x8xf32> {
  %ep = tensor.empty() : tensor<2x6x4x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x6x4x8xf32>, tensor<2x6x1x8xf32>)
      outs(%ep : tensor<2x6x4x8xf32>) -> tensor<2x6x4x8xf32>
  %e = tensor.empty() : tensor<2x4x8xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x6x4x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x4x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// -----

// KEEP: the kernel takes at most three inner groups of axes the weights treat
// alike; this one alternates four.
// CHECK-LABEL: func.func @too_many_inner_groups
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum
func.func @too_many_inner_groups(%ctx: !hip.context,
    %x: tensor<2x6x2x3x2x3xf32>, %w: tensor<2x6x2x1x2x1xf32>, %a: tensor<1xi64>)
    -> tensor<2x2x3x2x3xf32> {
  %ep = tensor.empty() : tensor<2x6x2x3x2x3xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x6x2x3x2x3xf32>, tensor<2x6x2x1x2x1xf32>)
      outs(%ep : tensor<2x6x2x3x2x3xf32>) -> tensor<2x6x2x3x2x3xf32>
  %e = tensor.empty() : tensor<2x2x3x2x3xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x6x2x3x2x3xf32>, tensor<1xi64>)
      outs(%e : tensor<2x2x3x2x3xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2x2x3x2x3xf32>
  return %y : tensor<2x2x3x2x3xf32>
}

// -----

// KEEP: the kernel takes at most four outer groups of axes the weights treat
// alike; this one alternates five.
// CHECK-LABEL: func.func @too_many_outer_groups
// CHECK: hip.mul(
// CHECK-NOT: hip.mul_reduce_sum
func.func @too_many_outer_groups(%ctx: !hip.context,
    %x: tensor<2x3x2x3x2x8xf32>, %w: tensor<2x1x2x1x2x8xf32>, %a: tensor<1xi64>)
    -> tensor<2x3x2x3x2xf32> {
  %ep = tensor.empty() : tensor<2x3x2x3x2x8xf32>
  %p = hip.mul(%ctx) ins(%x, %w : tensor<2x3x2x3x2x8xf32>, tensor<2x1x2x1x2x8xf32>)
      outs(%ep : tensor<2x3x2x3x2x8xf32>) -> tensor<2x3x2x3x2x8xf32>
  %e = tensor.empty() : tensor<2x3x2x3x2xf32>
  %y = hip.reduce_sum(%ctx) ins(%p, %a : tensor<2x3x2x3x2x8xf32>, tensor<1xi64>)
      outs(%e : tensor<2x3x2x3x2xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 5>} : tensor<2x3x2x3x2xf32>
  return %y : tensor<2x3x2x3x2xf32>
}
