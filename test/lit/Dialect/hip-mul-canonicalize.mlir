// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A hip.reduce_sum multiplied by the constant 1 / N, N being the number of
// elements the sum adds into each output element, becomes one hip.reduce_mean
// (lib/Dialect/Hip/IR/HipMulCanonicalize.cpp). Each KEEP case below differs from a
// rewritten one in the single fact that makes the pair something other than a
// mean, or that leaves the rewrite unproven.

// A spatial mean: N = 7 * 7, and 0.0204081628 is 1 / 49 in f32.
// CHECK-LABEL: func.func @spatial_mean
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x256x7x7xf32>, %[[AXES:[^:, ]+]]: tensor<2xi64>)
// CHECK-NOT: hip.reduce_sum
// CHECK-NOT: hip.constant
// CHECK-NOT: hip.mul
// CHECK: %[[E:.*]] = tensor.empty() : tensor<8x256x1x1xf32>
// CHECK: %[[Y:.*]] = hip.reduce_mean(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<8x256x7x7xf32>, tensor<2xi64>) outs(%[[E]] : tensor<8x256x1x1xf32>) {reduced_axes = array<i64: 2, 3>} : tensor<8x256x1x1xf32>
// CHECK: return %[[Y]]
func.func @spatial_mean(%ctx: !hip.context, %x: tensor<8x256x7x7xf32>,
    %axes: tensor<2xi64>) -> tensor<8x256x1x1xf32> {
  %e0 = tensor.empty() : tensor<8x256x1x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<8x256x7x7xf32>, tensor<2xi64>)
      outs(%e0 : tensor<8x256x1x1xf32>) {reduced_axes = array<i64: 2, 3>}
      : tensor<8x256x1x1xf32>
  %c = hip.constant {value = dense<0.0204081628> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<8x256x1x1xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<8x256x1x1xf32>, tensor<f32>)
      outs(%e1 : tensor<8x256x1x1xf32>) -> tensor<8x256x1x1xf32>
  return %y : tensor<8x256x1x1xf32>
}

// The factor is the left operand, f16, in an arith.constant whose equal
// values are not stored as a splat; the sum does not keep its axis.
// 0.03125 is 1 / 32.
// CHECK-LABEL: func.func @factor_first_no_keepdims
// CHECK-NOT: hip.mul
// CHECK: hip.reduce_mean(%{{.*}}) ins(%{{.*}} : tensor<4x32xf16>, tensor<1xi64>) outs(%{{.*}} : tensor<4xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xf16>
func.func @factor_first_no_keepdims(%ctx: !hip.context, %x: tensor<4x32xf16>,
    %axes: tensor<1xi64>) -> tensor<4xf16> {
  %e0 = tensor.empty() : tensor<4xf16>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<4x32xf16>, tensor<1xi64>)
      outs(%e0 : tensor<4xf16>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>}
      : tensor<4xf16>
  %c = arith.constant dense<[0.03125, 0.03125, 0.03125, 0.03125]> : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xf16>
  %y = hip.mul(%ctx) ins(%c, %s : tensor<4xf16>, tensor<4xf16>)
      outs(%e1 : tensor<4xf16>) -> tensor<4xf16>
  return %y : tensor<4xf16>
}

// KEEP: 1 / 48 is not the reciprocal of the 49 elements summed.
// CHECK-LABEL: func.func @other_factor
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @other_factor(%ctx: !hip.context, %x: tensor<8x256x7x7xf32>,
    %axes: tensor<2xi64>) -> tensor<8x256x1x1xf32> {
  %e0 = tensor.empty() : tensor<8x256x1x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<8x256x7x7xf32>, tensor<2xi64>)
      outs(%e0 : tensor<8x256x1x1xf32>) {reduced_axes = array<i64: 2, 3>}
      : tensor<8x256x1x1xf32>
  %c = hip.constant {value = dense<0.020833334> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<8x256x1x1xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<8x256x1x1xf32>, tensor<f32>)
      outs(%e1 : tensor<8x256x1x1xf32>) -> tensor<8x256x1x1xf32>
  return %y : tensor<8x256x1x1xf32>
}

// KEEP: only one of the factors is 1 / N.
// CHECK-LABEL: func.func @factors_differ
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @factors_differ(%ctx: !hip.context, %x: tensor<2x32xf32>,
    %axes: tensor<1xi64>) -> tensor<2x1xf32> {
  %e0 = tensor.empty() : tensor<2x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<2x32xf32>, tensor<1xi64>)
      outs(%e0 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>} : tensor<2x1xf32>
  %c = arith.constant dense<[[0.03125], [0.0625]]> : tensor<2x1xf32>
  %e1 = tensor.empty() : tensor<2x1xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<2x1xf32>, tensor<2x1xf32>)
      outs(%e1 : tensor<2x1xf32>) -> tensor<2x1xf32>
  return %y : tensor<2x1xf32>
}

// KEEP: the factor is computed at run time.
// CHECK-LABEL: func.func @runtime_factor
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @runtime_factor(%ctx: !hip.context, %x: tensor<2x32xf32>,
    %axes: tensor<1xi64>, %c: tensor<f32>) -> tensor<2x1xf32> {
  %e0 = tensor.empty() : tensor<2x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<2x32xf32>, tensor<1xi64>)
      outs(%e0 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>} : tensor<2x1xf32>
  %e1 = tensor.empty() : tensor<2x1xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<2x1xf32>, tensor<f32>)
      outs(%e1 : tensor<2x1xf32>) -> tensor<2x1xf32>
  return %y : tensor<2x1xf32>
}

// KEEP: the sum has another reader, so it runs either way.
// CHECK-LABEL: func.func @sum_has_another_reader
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @sum_has_another_reader(%ctx: !hip.context, %x: tensor<2x32xf32>,
    %axes: tensor<1xi64>) -> (tensor<2x1xf32>, tensor<2x1xf32>) {
  %e0 = tensor.empty() : tensor<2x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<2x32xf32>, tensor<1xi64>)
      outs(%e0 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<0.03125> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x1xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<2x1xf32>, tensor<f32>)
      outs(%e1 : tensor<2x1xf32>) -> tensor<2x1xf32>
  return %y, %s : tensor<2x1xf32>, tensor<2x1xf32>
}

// KEEP: the reduced extent, so N, is known only at run time.
// CHECK-LABEL: func.func @dynamic_extent
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @dynamic_extent(%ctx: !hip.context, %x: tensor<2x?xf32>,
    %axes: tensor<1xi64>) -> tensor<2x1xf32> {
  %e0 = tensor.empty() : tensor<2x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<2x?xf32>, tensor<1xi64>)
      outs(%e0 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<0.03125> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x1xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<2x1xf32>, tensor<f32>)
      outs(%e1 : tensor<2x1xf32>) -> tensor<2x1xf32>
  return %y : tensor<2x1xf32>
}

// KEEP: the axes are read at run time, so which extents are summed is not
// known.
// CHECK-LABEL: func.func @runtime_axes
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @runtime_axes(%ctx: !hip.context, %x: tensor<32x32xf32>,
    %axes: tensor<1xi64>) -> tensor<32xf32> {
  %e0 = tensor.empty() : tensor<32xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<32x32xf32>, tensor<1xi64>)
      outs(%e0 : tensor<32xf32>) {keepdims = 0 : i64} : tensor<32xf32>
  %c = hip.constant {value = dense<0.03125> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<32xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<32xf32>, tensor<f32>)
      outs(%e1 : tensor<32xf32>) -> tensor<32xf32>
  return %y : tensor<32xf32>
}

// KEEP: the factor broadcasts the sum to a larger tensor, which a mean does
// not produce.
// CHECK-LABEL: func.func @factor_broadcasts_sum
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @factor_broadcasts_sum(%ctx: !hip.context, %x: tensor<2x32xf32>,
    %axes: tensor<1xi64>) -> tensor<2x3xf32> {
  %e0 = tensor.empty() : tensor<2x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<2x32xf32>, tensor<1xi64>)
      outs(%e0 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<0.03125> : tensor<3xf32>} : tensor<3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<2x1xf32>, tensor<3xf32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}

// KEEP: hip.reduce_mean has an f16 and an f32 kernel, not an f64 one.
// CHECK-LABEL: func.func @f64_sum
// CHECK: hip.reduce_sum
// CHECK: hip.mul
func.func @f64_sum(%ctx: !hip.context, %x: tensor<2x32xf64>,
    %axes: tensor<1xi64>) -> tensor<2x1xf64> {
  %e0 = tensor.empty() : tensor<2x1xf64>
  %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<2x32xf64>, tensor<1xi64>)
      outs(%e0 : tensor<2x1xf64>) {reduced_axes = array<i64: 1>} : tensor<2x1xf64>
  %c = hip.constant {value = dense<0.03125> : tensor<f64>} : tensor<f64>
  %e1 = tensor.empty() : tensor<2x1xf64>
  %y = hip.mul(%ctx) ins(%s, %c : tensor<2x1xf64>, tensor<f64>)
      outs(%e1 : tensor<2x1xf64>) -> tensor<2x1xf64>
  return %y : tensor<2x1xf64>
}
