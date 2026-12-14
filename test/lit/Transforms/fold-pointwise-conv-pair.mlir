// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-pointwise-conv-pair merges a 1x1 convolution into the convolution
// next to it when nothing is between them and the merged convolution does no
// more work. The filters are splats, so the merged values are easy to check.

// RUN: hip-mlir-opt %s --hip-fold-pointwise-conv-pair --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fold-pointwise-conv-pair --verify-each -o %t.again
// RUN: diff %t %t.again

// 3x3 (4 -> 8, pad 1, bias 1) then 1x1 (8 -> 2, bias 0.25): one 3x3 conv
// (4 -> 2) with weights 8 * 0.5 * 1 = 4 and bias 8 * 0.5 * 1 + 0.25 = 4.25.
// 4*8*9 + 8*2 = 304 multiply-adds per pixel against 4*2*9 = 72.
// CHECK-LABEL: func.func @kxk_then_1x1
// CHECK-SAME: %[[X:[^:]*]]: tensor<1x4x8x8xf32>
// CHECK: %[[W:.*]] = hip.constant {value = dense<4.000000e+00> : tensor<2x4x3x3xf32>}
// CHECK: %[[B:.*]] = hip.constant {value = dense<4.250000e+00> : tensor<2xf32>}
// CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %[[W]], %[[B]] : tensor<1x4x8x8xf32>, tensor<2x4x3x3xf32>, tensor<2xf32>)
// CHECK-SAME: kernel_shape = [3, 3]
// CHECK-SAME: pads = [1, 1, 1, 1]
// CHECK-NOT: hip.conv
// CHECK: return %[[Y]]
func.func @kxk_then_1x1(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>)
    -> tensor<1x2x8x8xf32> {
  %w1 = hip.constant {value = dense<1.0> : tensor<8x4x3x3xf32>} : tensor<8x4x3x3xf32>
  %b1 = hip.constant {value = dense<1.0> : tensor<8xf32>} : tensor<8xf32>
  %e1 = tensor.empty() : tensor<1x8x8x8xf32>
  %t = hip.conv(%ctx) ins(%x, %w1, %b1 : tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>, tensor<8xf32>) outs(%e1 : tensor<1x8x8x8xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x8x8x8xf32>
  %w2 = hip.constant {value = dense<0.5> : tensor<2x8x1x1xf32>} : tensor<2x8x1x1xf32>
  %b2 = hip.constant {value = dense<0.25> : tensor<2xf32>} : tensor<2xf32>
  %e2 = tensor.empty() : tensor<1x2x8x8xf32>
  %y = hip.conv(%ctx) ins(%t, %w2, %b2 : tensor<1x8x8x8xf32>, tensor<2x8x1x1xf32>, tensor<2xf32>) outs(%e2 : tensor<1x2x8x8xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// 1x1 (4 -> 8, bias 1) then 3x3 without padding (8 -> 2, bias 0.25): one
// 3x3 conv of x with weights 4 and bias 0.25 + 8 * 9 * 0.5 * 1 = 36.25.
// CHECK-LABEL: func.func @pointwise_then_kxk
// CHECK: hip.constant {value = dense<4.000000e+00> : tensor<2x4x3x3xf32>}
// CHECK: hip.constant {value = dense<3.625000e+01> : tensor<2xf32>}
// CHECK: hip.conv(%{{.*}}) ins(%arg1, %{{.*}}, %{{.*}} : tensor<1x4x8x8xf32>, tensor<2x4x3x3xf32>, tensor<2xf32>) outs(%{{.*}} : tensor<1x2x6x6xf32>)
// CHECK-NOT: hip.conv
func.func @pointwise_then_kxk(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>)
    -> tensor<1x2x6x6xf32> {
  %w1 = hip.constant {value = dense<1.0> : tensor<8x4x1x1xf32>} : tensor<8x4x1x1xf32>
  %b1 = hip.constant {value = dense<1.0> : tensor<8xf32>} : tensor<8xf32>
  %e1 = tensor.empty() : tensor<1x8x8x8xf32>
  %t = hip.conv(%ctx) ins(%x, %w1, %b1 : tensor<1x4x8x8xf32>, tensor<8x4x1x1xf32>, tensor<8xf32>) outs(%e1 : tensor<1x8x8x8xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x8x8x8xf32>
  %w2 = hip.constant {value = dense<0.5> : tensor<2x8x3x3xf32>} : tensor<2x8x3x3xf32>
  %b2 = hip.constant {value = dense<0.25> : tensor<2xf32>} : tensor<2xf32>
  %e2 = tensor.empty() : tensor<1x2x6x6xf32>
  %y = hip.conv(%ctx) ins(%t, %w2, %b2 : tensor<1x8x8x8xf32>, tensor<2x8x3x3xf32>, tensor<2xf32>) outs(%e2 : tensor<1x2x6x6xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x2x6x6xf32>
  return %y : tensor<1x2x6x6xf32>
}

// A padded 3x3 after a 1x1 without a bias merges: its zero padding is what
// the merged conv pads with.
// CHECK-LABEL: func.func @pointwise_no_bias_then_padded
// CHECK-COUNT-1: hip.conv(
// CHECK-SAME: pads = [1, 1, 1, 1]
func.func @pointwise_no_bias_then_padded(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
    -> tensor<1x2x8x8xf16> {
  %w1 = hip.constant {value = dense<1.0> : tensor<8x4x1x1xf16>} : tensor<8x4x1x1xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %t = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x8x8xf16>, tensor<8x4x1x1xf16>) outs(%e1 : tensor<1x8x8x8xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x8x8x8xf16>
  %w2 = hip.constant {value = dense<0.5> : tensor<2x8x3x3xf16>} : tensor<2x8x3x3xf16>
  %e2 = tensor.empty() : tensor<1x2x8x8xf16>
  %y = hip.conv(%ctx) ins(%t, %w2 : tensor<1x8x8x8xf16>, tensor<2x8x3x3xf16>) outs(%e2 : tensor<1x2x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x2x8x8xf16>
  return %y : tensor<1x2x8x8xf16>
}

// KEEP: the merged weight 256 * 256 is not finite in f16, although the two
// convolutions give finite results for inputs such as 1 / 256.
// CHECK-LABEL: func.func @merged_weight_overflow_kept
// CHECK-COUNT-2: hip.conv(
func.func @merged_weight_overflow_kept(%ctx: !hip.context, %x: tensor<1x1x8x8xf16>)
    -> tensor<1x1x8x8xf16> {
  %w1 = hip.constant {value = dense<256.0> : tensor<1x1x1x1xf16>} : tensor<1x1x1x1xf16>
  %e1 = tensor.empty() : tensor<1x1x8x8xf16>
  %t = hip.conv(%ctx) ins(%x, %w1 : tensor<1x1x8x8xf16>, tensor<1x1x1x1xf16>) outs(%e1 : tensor<1x1x8x8xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x1x8x8xf16>
  %w2 = hip.constant {value = dense<256.0> : tensor<1x1x1x1xf16>} : tensor<1x1x1x1xf16>
  %e2 = tensor.empty() : tensor<1x1x8x8xf16>
  %y = hip.conv(%ctx) ins(%t, %w2 : tensor<1x1x8x8xf16>, tensor<1x1x1x1xf16>) outs(%e2 : tensor<1x1x8x8xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x1x8x8xf16>
  return %y : tensor<1x1x8x8xf16>
}

// KEEP: the padded 3x3 would see the 1x1 bias at the border.
// CHECK-LABEL: func.func @pointwise_bias_then_padded_kept
// CHECK-COUNT-2: hip.conv(
func.func @pointwise_bias_then_padded_kept(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>)
    -> tensor<1x2x8x8xf32> {
  %w1 = hip.constant {value = dense<1.0> : tensor<8x4x1x1xf32>} : tensor<8x4x1x1xf32>
  %b1 = hip.constant {value = dense<1.0> : tensor<8xf32>} : tensor<8xf32>
  %e1 = tensor.empty() : tensor<1x8x8x8xf32>
  %t = hip.conv(%ctx) ins(%x, %w1, %b1 : tensor<1x4x8x8xf32>, tensor<8x4x1x1xf32>, tensor<8xf32>) outs(%e1 : tensor<1x8x8x8xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x8x8x8xf32>
  %w2 = hip.constant {value = dense<0.5> : tensor<2x8x3x3xf32>} : tensor<2x8x3x3xf32>
  %e2 = tensor.empty() : tensor<1x2x8x8xf32>
  %y = hip.conv(%ctx) ins(%t, %w2 : tensor<1x8x8x8xf32>, tensor<2x8x3x3xf32>) outs(%e2 : tensor<1x2x8x8xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// KEEP: a 1x1 that widens 2 -> 16 channels after a 3x3: 4*2*9 + 2*16 = 104
// multiply-adds per pixel against 4*16*9 = 576 merged.
// CHECK-LABEL: func.func @widening_kept
// CHECK-COUNT-2: hip.conv(
func.func @widening_kept(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>)
    -> tensor<1x16x8x8xf32> {
  %w1 = hip.constant {value = dense<1.0> : tensor<2x4x3x3xf32>} : tensor<2x4x3x3xf32>
  %e1 = tensor.empty() : tensor<1x2x8x8xf32>
  %t = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x8x8xf32>, tensor<2x4x3x3xf32>) outs(%e1 : tensor<1x2x8x8xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x2x8x8xf32>
  %w2 = hip.constant {value = dense<0.5> : tensor<16x2x1x1xf32>} : tensor<16x2x1x1xf32>
  %e2 = tensor.empty() : tensor<1x16x8x8xf32>
  %y = hip.conv(%ctx) ins(%t, %w2 : tensor<1x2x8x8xf32>, tensor<16x2x1x1xf32>) outs(%e2 : tensor<1x16x8x8xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x8xf32>
  return %y : tensor<1x16x8x8xf32>
}

// KEEP: the intermediate is also returned.
// CHECK-LABEL: func.func @intermediate_read_twice_kept
// CHECK-COUNT-2: hip.conv(
func.func @intermediate_read_twice_kept(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>)
    -> (tensor<1x2x8x8xf32>, tensor<1x8x8x8xf32>) {
  %w1 = hip.constant {value = dense<1.0> : tensor<8x4x3x3xf32>} : tensor<8x4x3x3xf32>
  %e1 = tensor.empty() : tensor<1x8x8x8xf32>
  %t = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>) outs(%e1 : tensor<1x8x8x8xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x8x8x8xf32>
  %w2 = hip.constant {value = dense<0.5> : tensor<2x8x1x1xf32>} : tensor<2x8x1x1xf32>
  %e2 = tensor.empty() : tensor<1x2x8x8xf32>
  %y = hip.conv(%ctx) ins(%t, %w2 : tensor<1x8x8x8xf32>, tensor<2x8x1x1xf32>) outs(%e2 : tensor<1x2x8x8xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x2x8x8xf32>
  return %y, %t : tensor<1x2x8x8xf32>, tensor<1x8x8x8xf32>
}
