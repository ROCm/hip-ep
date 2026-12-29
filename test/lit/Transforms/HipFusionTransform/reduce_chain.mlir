// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-fusion-transform --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fusion-transform --verify-each -o %t.again
// RUN: diff %t %t.again

// hip-fusion-transform merges two reductions of one kind, one reading the
// other, into one reduction when their axes together are one run of
// consecutive axes
// (lib/Dialect/Hip/Transforms/fusion_pattern/reduce_chain_fusion.cpp). Each KEEP
// case below differs from a merged one in the single fact that makes one
// reduction unable to do the work of the two.
//
// The axes operands %a1 and %a2 are function arguments here: with
// `reduced_axes` present, the attribute is what names the axes.

// Without keepdims: the outer axis 2 of the inner result is axis 2 of %x.
// CHECK-LABEL: func.func @max_of_max
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x64x7x7xf16>,
// CHECK: %[[AXES:.*]] = arith.constant dense<[2, 3]> : tensor<2xi64>
// CHECK: %[[E:.*]] = tensor.empty() : tensor<8x64xf16>
// CHECK: %[[Y:.*]] = hip.reduce_max(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<8x64x7x7xf16>, tensor<2xi64>) outs(%[[E]] : tensor<8x64xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2, 3>} : tensor<8x64xf16>
// CHECK-NOT: hip.reduce_max
// CHECK: return %[[Y]]
func.func @max_of_max(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8x64xf16> {
  %e0 = tensor.empty() : tensor<8x64x7xf16>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<8x64x7xf16>
  %e1 = tensor.empty() : tensor<8x64xf16>
  %y = hip.reduce_max(%ctx) ins(%t, %a1 : tensor<8x64x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<8x64xf16>
  return %y : tensor<8x64xf16>
}

// Without keepdims the inner reduction drops axis 1 of %x, so axis 1 of its
// result is axis 2 of %x: together they are axes 1 and 2.
// CHECK-LABEL: func.func @outer_axis_mapped_back
// CHECK: %[[AXES:.*]] = arith.constant dense<[1, 2]> : tensor<2xi64>
// CHECK: hip.reduce_sum(%{{.*}}) ins(%{{.*}}, %[[AXES]] : tensor<8x64x7x7xf16>, tensor<2xi64>) outs(%{{.*}} : tensor<8x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1, 2>} : tensor<8x7xf16>
// CHECK-NOT: hip.reduce_sum
func.func @outer_axis_mapped_back(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8x7xf16> {
  %e0 = tensor.empty() : tensor<8x7x7xf16>
  %t = hip.reduce_sum(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x7x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<8x7x7xf16>
  %e1 = tensor.empty() : tensor<8x7xf16>
  %y = hip.reduce_sum(%ctx) ins(%t, %a1 : tensor<8x7x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<8x7xf16>
  return %y : tensor<8x7xf16>
}

// With keepdims the reduced axes stay, so both axis lists index %x.
// CHECK-LABEL: func.func @mean_of_mean_keepdims
// CHECK: %[[AXES:.*]] = arith.constant dense<[2, 3]> : tensor<2xi64>
// CHECK: hip.reduce_mean(%{{.*}}) ins(%{{.*}}, %[[AXES]] : tensor<8x64x7x7xf16>, tensor<2xi64>) outs(%{{.*}} : tensor<8x64x1x1xf16>) {reduced_axes = array<i64: 2, 3>} : tensor<8x64x1x1xf16>
// CHECK-NOT: hip.reduce_mean
func.func @mean_of_mean_keepdims(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8x64x1x1xf16> {
  %e0 = tensor.empty() : tensor<8x64x7x1xf16>
  %t = hip.reduce_mean(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7x1xf16>) {reduced_axes = array<i64: 3>} : tensor<8x64x7x1xf16>
  %e1 = tensor.empty() : tensor<8x64x1x1xf16>
  %y = hip.reduce_mean(%ctx) ins(%t, %a1 : tensor<8x64x7x1xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64x1x1xf16>) {reduced_axes = array<i64: 2>} : tensor<8x64x1x1xf16>
  return %y : tensor<8x64x1x1xf16>
}

// Three in a row merge two at a time into one over axes 1, 2 and 3.
// CHECK-LABEL: func.func @three_in_a_row
// CHECK: %[[AXES:.*]] = arith.constant dense<[1, 2, 3]> : tensor<3xi64>
// CHECK: hip.reduce_min(%{{.*}}) ins(%{{.*}}, %[[AXES]] : tensor<8x64x7x7xf16>, tensor<3xi64>) outs(%{{.*}} : tensor<8xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1, 2, 3>} : tensor<8xf16>
// CHECK-NOT: hip.reduce_min
func.func @three_in_a_row(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8xf16> {
  %e0 = tensor.empty() : tensor<8x64x7xf16>
  %t = hip.reduce_min(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<8x64x7xf16>
  %e1 = tensor.empty() : tensor<8x64xf16>
  %u = hip.reduce_min(%ctx) ins(%t, %a1 : tensor<8x64x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<8x64xf16>
  %e2 = tensor.empty() : tensor<8xf16>
  %y = hip.reduce_min(%ctx) ins(%u, %a1 : tensor<8x64xf16>, tensor<1xi64>)
      outs(%e2 : tensor<8xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<8xf16>
  return %y : tensor<8xf16>
}

// KEEP: three outputs of 89401 elements each. One kernel would reduce them on
// three thread blocks, where the inner reduction alone runs on 897.
// CHECK-LABEL: func.func @long_rows_few_outputs
// CHECK: %[[T:.*]] = hip.reduce_max
// CHECK: hip.reduce_max(%{{.*}}) ins(%[[T]],
func.func @long_rows_few_outputs(%ctx: !hip.context, %x: tensor<1x3x299x299xf32>,
    %a1: tensor<1xi64>, %a2: tensor<1xi64>) -> tensor<1x3xf32> {
  %e0 = tensor.empty() : tensor<1x3x299xf32>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<1x3x299x299xf32>, tensor<1xi64>) outs(%e0 : tensor<1x3x299xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<1x3x299xf32>
  %e1 = tensor.empty() : tensor<1x3xf32>
  %y = hip.reduce_max(%ctx) ins(%t, %a2 : tensor<1x3x299xf32>, tensor<1xi64>) outs(%e1 : tensor<1x3xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<1x3xf32>
  return %y : tensor<1x3xf32>
}

// KEEP: the same rows with 64 channels are still more than 1024 elements per
// output.
// CHECK-LABEL: func.func @long_rows_64_outputs
// CHECK: %[[T:.*]] = hip.reduce_max
// CHECK: hip.reduce_max(%{{.*}}) ins(%[[T]],
func.func @long_rows_64_outputs(%ctx: !hip.context, %x: tensor<1x64x299x299xf32>,
    %a1: tensor<1xi64>, %a2: tensor<1xi64>) -> tensor<1x64xf32> {
  %e0 = tensor.empty() : tensor<1x64x299xf32>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<1x64x299x299xf32>, tensor<1xi64>) outs(%e0 : tensor<1x64x299xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<1x64x299xf32>
  %e1 = tensor.empty() : tensor<1x64xf32>
  %y = hip.reduce_max(%ctx) ins(%t, %a2 : tensor<1x64x299xf32>, tensor<1xi64>) outs(%e1 : tensor<1x64xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<1x64xf32>
  return %y : tensor<1x64xf32>
}

// The same rows with 256 channels: each of the 256 thread blocks of the
// merged kernel has under 1024 elements per output to reduce.
// CHECK-LABEL: func.func @long_rows_many_outputs
// CHECK: %[[AXES:.*]] = arith.constant dense<[2, 3]> : tensor<2xi64>
// CHECK: hip.reduce_max(%{{.*}}) ins(%{{.*}}, %[[AXES]] : tensor<1x256x299x299xf32>, tensor<2xi64>) outs(%{{.*}} : tensor<1x256xf32>)
// CHECK-NOT: hip.reduce_max
func.func @long_rows_many_outputs(%ctx: !hip.context, %x: tensor<1x256x299x299xf32>,
    %a1: tensor<1xi64>, %a2: tensor<1xi64>) -> tensor<1x256xf32> {
  %e0 = tensor.empty() : tensor<1x256x299xf32>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<1x256x299x299xf32>, tensor<1xi64>) outs(%e0 : tensor<1x256x299xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<1x256x299xf32>
  %e1 = tensor.empty() : tensor<1x256xf32>
  %y = hip.reduce_max(%ctx) ins(%t, %a2 : tensor<1x256x299xf32>, tensor<1xi64>) outs(%e1 : tensor<1x256xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<1x256xf32>
  return %y : tensor<1x256xf32>
}

// KEEP: axes 3 and 0 of %x are not one run; one kernel reduces one run.
// CHECK-LABEL: func.func @axes_not_one_run
// CHECK: %[[T:.*]] = hip.reduce_max
// CHECK: hip.reduce_max(%{{.*}}) ins(%[[T]],
func.func @axes_not_one_run(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<64x7xf16> {
  %e0 = tensor.empty() : tensor<8x64x7xf16>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<8x64x7xf16>
  %e1 = tensor.empty() : tensor<64x7xf16>
  %y = hip.reduce_max(%ctx) ins(%t, %a1 : tensor<8x64x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<64x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<64x7xf16>
  return %y : tensor<64x7xf16>
}

// KEEP: the inner reduction keeps its axis and the outer one drops its own;
// one reduction keeps all of its axes or none.
// CHECK-LABEL: func.func @keepdims_differ
// CHECK: %[[T:.*]] = hip.reduce_max
// CHECK: hip.reduce_max(%{{.*}}) ins(%[[T]],
func.func @keepdims_differ(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8x64x1xf16> {
  %e0 = tensor.empty() : tensor<8x64x7x1xf16>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7x1xf16>) {reduced_axes = array<i64: 3>} : tensor<8x64x7x1xf16>
  %e1 = tensor.empty() : tensor<8x64x1xf16>
  %y = hip.reduce_max(%ctx) ins(%t, %a1 : tensor<8x64x7x1xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64x1xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<8x64x1xf16>
  return %y : tensor<8x64x1xf16>
}

// KEEP: the maximum of sums is not a reduction of %x.
// CHECK-LABEL: func.func @two_kinds
// CHECK: %[[T:.*]] = hip.reduce_sum
// CHECK: hip.reduce_max(%{{.*}}) ins(%[[T]],
func.func @two_kinds(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8x64xf16> {
  %e0 = tensor.empty() : tensor<8x64x7xf16>
  %t = hip.reduce_sum(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<8x64x7xf16>
  %e1 = tensor.empty() : tensor<8x64xf16>
  %y = hip.reduce_max(%ctx) ins(%t, %a1 : tensor<8x64x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<8x64xf16>
  return %y : tensor<8x64xf16>
}

// KEEP: the inner result has another reader, so it is computed either way.
// CHECK-LABEL: func.func @inner_has_another_reader
// CHECK: %[[T:.*]] = hip.reduce_max
// CHECK: %[[Y:.*]] = hip.reduce_max(%{{.*}}) ins(%[[T]],
// CHECK: return %[[Y]], %[[T]]
func.func @inner_has_another_reader(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> (tensor<8x64xf16>, tensor<8x64x7xf16>) {
  %e0 = tensor.empty() : tensor<8x64x7xf16>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<8x64x7xf16>
  %e1 = tensor.empty() : tensor<8x64xf16>
  %y = hip.reduce_max(%ctx) ins(%t, %a1 : tensor<8x64x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<8x64xf16>
  return %y, %t : tensor<8x64xf16>, tensor<8x64x7xf16>
}

// KEEP: the inner axes are read at run time (no `reduced_axes`).
// CHECK-LABEL: func.func @runtime_axes
// CHECK: %[[T:.*]] = hip.reduce_max
// CHECK: hip.reduce_max(%{{.*}}) ins(%[[T]],
func.func @runtime_axes(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8x64xf16> {
  %e0 = tensor.empty() : tensor<8x64x7xf16>
  %t = hip.reduce_max(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7xf16>) {keepdims = 0 : i64} : tensor<8x64x7xf16>
  %e1 = tensor.empty() : tensor<8x64xf16>
  %y = hip.reduce_max(%ctx) ins(%t, %a1 : tensor<8x64x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<8x64xf16>
  return %y : tensor<8x64xf16>
}

// KEEP: a product is not one of the kinds taken.
// CHECK-LABEL: func.func @product_of_products
// CHECK: %[[T:.*]] = hip.reduce_prod
// CHECK: hip.reduce_prod(%{{.*}}) ins(%[[T]],
func.func @product_of_products(%ctx: !hip.context, %x: tensor<8x64x7x7xf16>,
    %a1: tensor<1xi64>, %a2: tensor<2xi64>) -> tensor<8x64xf16> {
  %e0 = tensor.empty() : tensor<8x64x7xf16>
  %t = hip.reduce_prod(%ctx) ins(%x, %a1 : tensor<8x64x7x7xf16>, tensor<1xi64>)
      outs(%e0 : tensor<8x64x7xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<8x64x7xf16>
  %e1 = tensor.empty() : tensor<8x64xf16>
  %y = hip.reduce_prod(%ctx) ins(%t, %a1 : tensor<8x64x7xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x64xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<8x64xf16>
  return %y : tensor<8x64xf16>
}
