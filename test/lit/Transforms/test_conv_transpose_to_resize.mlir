// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-decompose-conv-transpose --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-decompose-conv-transpose --verify-each -o %t.again
// RUN: diff %t %t.again

// hip-decompose-conv-transpose turns a transposed convolution whose filter
// only copies into a nearest hip.resize
// (CopyingConvTransposeToResize in lib/Dialect/Hip/Transforms/DecomposeConvTranspose.cpp):
// one group per channel, stride == kernel, no padding, every tap 1. Each KEEP
// case below differs from a rewritten one in the single fact that makes the op
// more than a copy.

// 2x2 kernel at stride 2: every input element fills a 2x2 block.
// CHECK-LABEL: func.func @upsample_by_two
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<1x4x8x8xf16>)
// CHECK-NOT: hip.conv_transpose
// CHECK-NOT: hip.constant
// CHECK: %[[E:.*]] = tensor.empty() : tensor<1x4x16x16xf16>
// CHECK: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xf16>) outs(%[[E]] : tensor<1x4x16x16xf16>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x4x16x16xf16>
// CHECK: return %[[Y]]
func.func @upsample_by_two(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
    -> tensor<1x4x16x16xf16> {
  %w = hip.constant {value = dense<1.0> : tensor<4x1x2x2xf16>} : tensor<4x1x2x2xf16>
  %init = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>, tensor<4x1x2x2xf16>)
      outs(%init : tensor<1x4x16x16xf16>)
      {kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<1x4x16x16xf16>
  return %y : tensor<1x4x16x16xf16>
}

// A 3x2 kernel at stride 3x2, f32, a batch of 2.
// CHECK-LABEL: func.func @upsample_three_by_two
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.resize(%{{.*}}) ins(%{{.*}} : tensor<2x4x8x8xf32>) outs(%{{.*}} : tensor<2x4x24x16xf32>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<2x4x24x16xf32>
func.func @upsample_three_by_two(%ctx: !hip.context, %x: tensor<2x4x8x8xf32>)
    -> tensor<2x4x24x16xf32> {
  %w = hip.constant {value = dense<1.0> : tensor<4x1x3x2xf32>} : tensor<4x1x3x2xf32>
  %init = tensor.empty() : tensor<2x4x24x16xf32>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<2x4x8x8xf32>, tensor<4x1x3x2xf32>)
      outs(%init : tensor<2x4x24x16xf32>)
      {kernel_shape = [3, 2], strides = [3, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<2x4x24x16xf32>
  return %y : tensor<2x4x24x16xf32>
}

// KEEP: every tap is 2, so the op scales as well as copies.
// CHECK-LABEL: func.func @taps_of_two
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.conv(
func.func @taps_of_two(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
    -> tensor<1x4x16x16xf16> {
  %w = hip.constant {value = dense<2.0> : tensor<4x1x2x2xf16>} : tensor<4x1x2x2xf16>
  %init = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>, tensor<4x1x2x2xf16>)
      outs(%init : tensor<1x4x16x16xf16>)
      {kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<1x4x16x16xf16>
  return %y : tensor<1x4x16x16xf16>
}

// KEEP: one tap of the 16 is 0.5.
// CHECK-LABEL: func.func @one_tap_differs
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.conv(
func.func @one_tap_differs(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
    -> tensor<1x4x16x16xf16> {
  %w = hip.constant {value = dense<[[[[1.0, 1.0], [1.0, 1.0]]], [[[1.0, 1.0], [1.0, 1.0]]], [[[1.0, 0.5], [1.0, 1.0]]], [[[1.0, 1.0], [1.0, 1.0]]]]> : tensor<4x1x2x2xf16>} : tensor<4x1x2x2xf16>
  %init = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>, tensor<4x1x2x2xf16>)
      outs(%init : tensor<1x4x16x16xf16>)
      {kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<1x4x16x16xf16>
  return %y : tensor<1x4x16x16xf16>
}

// KEEP: a 2x2 kernel at stride 1: the output windows overlap and their
// elements are sums.
// CHECK-LABEL: func.func @windows_overlap
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.conv(
func.func @windows_overlap(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
    -> tensor<1x4x9x9xf16> {
  %w = hip.constant {value = dense<1.0> : tensor<4x1x2x2xf16>} : tensor<4x1x2x2xf16>
  %init = tensor.empty() : tensor<1x4x9x9xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>, tensor<4x1x2x2xf16>)
      outs(%init : tensor<1x4x9x9xf16>)
      {kernel_shape = [2, 2], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<1x4x9x9xf16>
  return %y : tensor<1x4x9x9xf16>
}

// KEEP: a pad of 1 crops the border of the upsampled tensor.
// CHECK-LABEL: func.func @cropped
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.conv(
func.func @cropped(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
    -> tensor<1x4x14x14xf16> {
  %w = hip.constant {value = dense<1.0> : tensor<4x1x2x2xf16>} : tensor<4x1x2x2xf16>
  %init = tensor.empty() : tensor<1x4x14x14xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>, tensor<4x1x2x2xf16>)
      outs(%init : tensor<1x4x14x14xf16>)
      {kernel_shape = [2, 2], strides = [2, 2], pads = [1, 1, 1, 1],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<1x4x14x14xf16>
  return %y : tensor<1x4x14x14xf16>
}

// KEEP: a bias is added to the copy.
// CHECK-LABEL: func.func @with_bias
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.conv(
func.func @with_bias(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>, %b: tensor<4xf16>)
    -> tensor<1x4x16x16xf16> {
  %w = hip.constant {value = dense<1.0> : tensor<4x1x2x2xf16>} : tensor<4x1x2x2xf16>
  %init = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w, %b : tensor<1x4x8x8xf16>, tensor<4x1x2x2xf16>, tensor<4xf16>)
      outs(%init : tensor<1x4x16x16xf16>)
      {kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<1x4x16x16xf16>
  return %y : tensor<1x4x16x16xf16>
}

// KEEP: the output width, 16777218, is beyond the 2^24 extents the resize
// kernel samples.
// CHECK-LABEL: func.func @wider_than_resize
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.conv(
func.func @wider_than_resize(%ctx: !hip.context, %x: tensor<1x2x1x8388609xf32>)
    -> tensor<1x2x1x16777218xf32> {
  %w = hip.constant {value = dense<1.0> : tensor<2x1x1x2xf32>} : tensor<2x1x1x2xf32>
  %init = tensor.empty() : tensor<1x2x1x16777218xf32>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x2x1x8388609xf32>, tensor<2x1x1x2xf32>)
      outs(%init : tensor<1x2x1x16777218xf32>)
      {kernel_shape = [1, 2], strides = [1, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 2 : i64}
      : tensor<1x2x1x16777218xf32>
  return %y : tensor<1x2x1x16777218xf32>
}

// KEEP: N * C * H = 65536 * 32768 output rows, beyond INT32_MAX.
// CHECK-LABEL: func.func @more_rows_than_resize
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv_transpose
// CHECK: hip.conv(
func.func @more_rows_than_resize(%ctx: !hip.context, %x: tensor<1x65536x16384x1xf16>)
    -> tensor<1x65536x32768x1xf16> {
  %w = hip.constant {value = dense<1.0> : tensor<65536x1x2x1xf16>} : tensor<65536x1x2x1xf16>
  %init = tensor.empty() : tensor<1x65536x32768x1xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x65536x16384x1xf16>, tensor<65536x1x2x1xf16>)
      outs(%init : tensor<1x65536x32768x1xf16>)
      {kernel_shape = [2, 1], strides = [2, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 65536 : i64}
      : tensor<1x65536x32768x1xf16>
  return %y : tensor<1x65536x32768x1xf16>
}

// KEEP: one group of four channels: every output channel is the sum of all
// four input channels. The decomposition takes it instead.
// CHECK-LABEL: func.func @one_group
// CHECK-NOT: hip.resize
// CHECK: hip.conv(
// CHECK-NOT: hip.resize
func.func @one_group(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
    -> tensor<1x4x16x16xf16> {
  %w = hip.constant {value = dense<1.0> : tensor<4x4x2x2xf16>} : tensor<4x4x2x2xf16>
  %init = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>, tensor<4x4x2x2xf16>)
      outs(%init : tensor<1x4x16x16xf16>)
      {kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 1 : i64}
      : tensor<1x4x16x16xf16>
  return %y : tensor<1x4x16x16xf16>
}

// KEEP: the filter is not a constant.
// CHECK-LABEL: func.func @runtime_filter
// CHECK-NOT: hip.resize
// CHECK: hip.conv_transpose
func.func @runtime_filter(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>, %w: tensor<4x1x2x2xf16>)
    -> tensor<1x4x16x16xf16> {
  %init = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.conv_transpose(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>, tensor<4x1x2x2xf16>)
      outs(%init : tensor<1x4x16x16xf16>)
      {kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], output_padding = [0, 0], group = 4 : i64}
      : tensor<1x4x16x16xf16>
  return %y : tensor<1x4x16x16xf16>
}
