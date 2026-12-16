// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A hip.prelu whose constant slope is one value for every element becomes a
// hip.leaky_relu (lib/Dialect/Hip/IR/HipPReluCanonicalize.cpp). Each KEEP case
// below differs from a rewritten one in the single fact that makes the two
// ops differ, or that leaves the rewrite unproven.

// A per-channel slope that is a splat, in a hip.constant.
// CHECK-LABEL: func.func @per_channel_splat
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<1x4x8x8xf32>)
// CHECK-NOT: hip.prelu
// CHECK-NOT: hip.constant
// CHECK: %[[E:.*]] = tensor.empty() : tensor<1x4x8x8xf32>
// CHECK: %[[Y:.*]] = hip.leaky_relu(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xf32>) outs(%[[E]] : tensor<1x4x8x8xf32>) {alpha = 2.500000e-01 : f64} : tensor<1x4x8x8xf32>
// CHECK: return %[[Y]]
func.func @per_channel_splat(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>)
    -> tensor<1x4x8x8xf32> {
  %slope = hip.constant {value = dense<0.25> : tensor<1x4x1x1xf32>}
      : tensor<1x4x1x1xf32>
  %e = tensor.empty() : tensor<1x4x8x8xf32>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<1x4x8x8xf32>, tensor<1x4x1x1xf32>)
      outs(%e : tensor<1x4x8x8xf32>) : tensor<1x4x8x8xf32>
  return %y : tensor<1x4x8x8xf32>
}

// Equal values that are not stored as a splat, f16, in an arith.constant.
// 0.125 is exact in f16, so alpha is 0.125.
// CHECK-LABEL: func.func @equal_values_f16
// CHECK-NOT: hip.prelu
// CHECK: hip.leaky_relu(%{{.*}}) ins(%{{.*}} : tensor<2x3xf16>) outs(%{{.*}} : tensor<2x3xf16>) {alpha = 1.250000e-01 : f64}
func.func @equal_values_f16(%ctx: !hip.context, %x: tensor<2x3xf16>)
    -> tensor<2x3xf16> {
  %slope = arith.constant dense<[0.125, 0.125, 0.125]> : tensor<3xf16>
  %e = tensor.empty() : tensor<2x3xf16>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<2x3xf16>, tensor<3xf16>)
      outs(%e : tensor<2x3xf16>) : tensor<2x3xf16>
  return %y : tensor<2x3xf16>
}

// A scalar slope with a dynamic extent.
// CHECK-LABEL: func.func @scalar_slope_dynamic
// CHECK-NOT: hip.prelu
// CHECK: hip.leaky_relu(%{{.*}}) ins(%{{.*}} : tensor<?x8xf32>) outs(%{{.*}} : tensor<?x8xf32>) {alpha = 5.000000e-01 : f64}
func.func @scalar_slope_dynamic(%ctx: !hip.context, %x: tensor<?x8xf32>,
    %e: tensor<?x8xf32>) -> tensor<?x8xf32> {
  %slope = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<?x8xf32>, tensor<f32>)
      outs(%e : tensor<?x8xf32>) : tensor<?x8xf32>
  return %y : tensor<?x8xf32>
}

// KEEP: the channels have different slopes.
// CHECK-LABEL: func.func @different_slopes
// CHECK: hip.prelu
func.func @different_slopes(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>)
    -> tensor<1x2x8x8xf32> {
  %slope = hip.constant {value = dense<[[[[0.25]], [[0.5]]]]> : tensor<1x2x1x1xf32>}
      : tensor<1x2x1x1xf32>
  %e = tensor.empty() : tensor<1x2x8x8xf32>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%e : tensor<1x2x8x8xf32>) : tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// KEEP: a slope of 0. PRelu gives 0 * -inf = NaN for x = -inf; the rocMLIR
// LeakyRelu lowering, max(x, 0 * x), would give -inf.
// CHECK-LABEL: func.func @zero_slope
// CHECK: hip.prelu
func.func @zero_slope(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>)
    -> tensor<1x2x8x8xf32> {
  %slope = hip.constant {value = dense<0.0> : tensor<1x2x1x1xf32>}
      : tensor<1x2x1x1xf32>
  %e = tensor.empty() : tensor<1x2x8x8xf32>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%e : tensor<1x2x8x8xf32>) : tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// KEEP: an infinite slope. PRelu gives 0 for x = 0; the rocMLIR LeakyRelu
// lowering, select(x > 0, x, inf * x), would give NaN.
// CHECK-LABEL: func.func @infinite_slope
// CHECK: hip.prelu
func.func @infinite_slope(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>)
    -> tensor<1x2x8x8xf32> {
  %slope = hip.constant {value = dense<0x7F800000> : tensor<1x2x1x1xf32>}
      : tensor<1x2x1x1xf32>
  %e = tensor.empty() : tensor<1x2x8x8xf32>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%e : tensor<1x2x8x8xf32>) : tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// KEEP: the slope is not a constant.
// CHECK-LABEL: func.func @runtime_slope
// CHECK: hip.prelu
func.func @runtime_slope(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>,
    %slope: tensor<1x4x1x1xf32>) -> tensor<1x4x8x8xf32> {
  %e = tensor.empty() : tensor<1x4x8x8xf32>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<1x4x8x8xf32>, tensor<1x4x1x1xf32>)
      outs(%e : tensor<1x4x8x8xf32>) : tensor<1x4x8x8xf32>
  return %y : tensor<1x4x8x8xf32>
}

// KEEP: hip.leaky_relu has no bf16 kernel.
// CHECK-LABEL: func.func @bf16
// CHECK: hip.prelu
func.func @bf16(%ctx: !hip.context, %x: tensor<2x3xbf16>) -> tensor<2x3xbf16> {
  %slope = hip.constant {value = dense<0.25> : tensor<3xbf16>} : tensor<3xbf16>
  %e = tensor.empty() : tensor<2x3xbf16>
  %y = hip.prelu(%ctx) ins(%x, %slope : tensor<2x3xbf16>, tensor<3xbf16>)
      outs(%e : tensor<2x3xbf16>) : tensor<2x3xbf16>
  return %y : tensor<2x3xbf16>
}

// KEEP: in memref form the op has no result, and the slope is a buffer.
// CHECK-LABEL: func.func @memref_form
// CHECK: hip.prelu
func.func @memref_form(%ctx: !hip.context, %x: memref<2x3xf32>,
    %slope: memref<3xf32>, %y: memref<2x3xf32>) {
  hip.prelu(%ctx) ins(%x, %slope : memref<2x3xf32>, memref<3xf32>)
      outs(%y : memref<2x3xf32>)
  return
}

// KEEP: x is the result of a convolution whose filters read 256 * 3 * 3
// inputs for 256 * 14 * 14 outputs. The rocMLIR tuning can run it with
// split-K, which a LeakyRelu in its kernel would rule out.
// CHECK-LABEL: func.func @behind_split_k_conv
// CHECK: hip.conv
// CHECK-NOT: hip.leaky_relu
// CHECK: hip.prelu
func.func @behind_split_k_conv(%ctx: !hip.context,
    %x: tensor<1x256x14x14xf32>, %w: tensor<256x256x3x3xf32>)
    -> tensor<1x256x14x14xf32> {
  %slope = hip.constant {value = dense<0.25> : tensor<256x1x1xf32>}
      : tensor<256x1x1xf32>
  %e0 = tensor.empty() : tensor<1x256x14x14xf32>
  %h = hip.conv(%ctx) ins(%x, %w : tensor<1x256x14x14xf32>, tensor<256x256x3x3xf32>)
      outs(%e0 : tensor<1x256x14x14xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]}
      : tensor<1x256x14x14xf32>
  %e1 = tensor.empty() : tensor<1x256x14x14xf32>
  %y = hip.prelu(%ctx) ins(%h, %slope : tensor<1x256x14x14xf32>, tensor<256x1x1xf32>)
      outs(%e1 : tensor<1x256x14x14xf32>) : tensor<1x256x14x14xf32>
  return %y : tensor<1x256x14x14xf32>
}

// The same behind a convolution whose filters read 16 * 3 * 3 inputs: no
// split-K there, and the LeakyRelu joins the kernel.
// CHECK-LABEL: func.func @behind_shallow_conv
// CHECK: hip.conv
// CHECK-NOT: hip.prelu
// CHECK: hip.leaky_relu
func.func @behind_shallow_conv(%ctx: !hip.context,
    %x: tensor<1x16x112x112xf32>, %w: tensor<64x16x3x3xf32>)
    -> tensor<1x64x112x112xf32> {
  %slope = hip.constant {value = dense<0.25> : tensor<64x1x1xf32>}
      : tensor<64x1x1xf32>
  %e0 = tensor.empty() : tensor<1x64x112x112xf32>
  %h = hip.conv(%ctx) ins(%x, %w : tensor<1x16x112x112xf32>, tensor<64x16x3x3xf32>)
      outs(%e0 : tensor<1x64x112x112xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]}
      : tensor<1x64x112x112xf32>
  %e1 = tensor.empty() : tensor<1x64x112x112xf32>
  %y = hip.prelu(%ctx) ins(%h, %slope : tensor<1x64x112x112xf32>, tensor<64x1x1xf32>)
      outs(%e1 : tensor<1x64x112x112xf32>) : tensor<1x64x112x112xf32>
  return %y : tensor<1x64x112x112xf32>
}
