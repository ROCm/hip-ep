// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Conv1x1ChannelsLastInput: an fp16 1x1 hip.conv whose only input is a
// channels-last tensor transposed to channels-first reads the channels-last
// tensor (input_channels_last), and the transpose goes away.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// SD 1.5 proj_out: [N, H, W, C] -> [N, C, H, W] -> 1x1 conv with a bias.
// CHECK-LABEL: func.func @proj_out
// CHECK-SAME:    %[[X:[^:]+]]: tensor<2x64x64x320xf16>
// CHECK-NOT:     hip.transpose
// CHECK:         hip.conv(%{{.*}}) ins(%[[X]], %{{.*}}, %{{.*}} : tensor<2x64x64x320xf16>, tensor<320x320x1x1xf16>, tensor<320xf16>)
// CHECK-SAME:      input_channels_last
// CHECK-NOT:     hip.transpose
func.func @proj_out(%ctx: !hip.context, %x: tensor<2x64x64x320xf16>,
                    %w: tensor<320x320x1x1xf16>,
                    %b: tensor<320xf16>) -> tensor<2x320x64x64xf16> {
  %e0 = tensor.empty() : tensor<2x320x64x64xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<2x64x64x320xf16>) outs(%e0 : tensor<2x320x64x64xf16>) {perm = [0, 3, 1, 2]} : tensor<2x320x64x64xf16>
  %e1 = tensor.empty() : tensor<2x320x64x64xf16>
  %y = hip.conv(%ctx) ins(%t, %w, %b : tensor<2x320x64x64xf16>, tensor<320x320x1x1xf16>, tensor<320xf16>) outs(%e1 : tensor<2x320x64x64xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<2x320x64x64xf16>
  return %y : tensor<2x320x64x64xf16>
}

// -----

// Rank 3 and no bias: [N, L, C] -> [N, C, L].
// CHECK-LABEL: func.func @rank3_no_bias
// CHECK-NOT:     hip.transpose
// CHECK:         hip.conv{{.*}}input_channels_last
func.func @rank3_no_bias(%ctx: !hip.context, %x: tensor<2x128x64xf16>,
                         %w: tensor<32x64x1xf16>) -> tensor<2x32x128xf16> {
  %e0 = tensor.empty() : tensor<2x64x128xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<2x128x64xf16>) outs(%e0 : tensor<2x64x128xf16>) {perm = [0, 2, 1]} : tensor<2x64x128xf16>
  %e1 = tensor.empty() : tensor<2x32x128xf16>
  %y = hip.conv(%ctx) ins(%t, %w : tensor<2x64x128xf16>, tensor<32x64x1xf16>) outs(%e1 : tensor<2x32x128xf16>) {dilations = [1], group = 1 : i64, kernel_shape = [1], pads = [0, 0], strides = [1]} : tensor<2x32x128xf16>
  return %y : tensor<2x32x128xf16>
}

// -----

// The channels-first tensor has another reader, so it stays.
// CHECK-LABEL: func.func @transpose_two_readers
// CHECK:         hip.transpose
// CHECK-NOT:     input_channels_last
func.func @transpose_two_readers(%ctx: !hip.context, %x: tensor<2x8x8x64xf16>,
                                 %w: tensor<32x64x1x1xf16>)
    -> (tensor<2x32x8x8xf16>, tensor<2x64x8x8xf16>) {
  %e0 = tensor.empty() : tensor<2x64x8x8xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<2x8x8x64xf16>) outs(%e0 : tensor<2x64x8x8xf16>) {perm = [0, 3, 1, 2]} : tensor<2x64x8x8xf16>
  %e1 = tensor.empty() : tensor<2x32x8x8xf16>
  %y = hip.conv(%ctx) ins(%t, %w : tensor<2x64x8x8xf16>, tensor<32x64x1x1xf16>) outs(%e1 : tensor<2x32x8x8xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<2x32x8x8xf16>
  return %y, %t : tensor<2x32x8x8xf16>, tensor<2x64x8x8xf16>
}

// -----

// Not channels-last to channels-first.
// CHECK-LABEL: func.func @other_perm
// CHECK:         hip.transpose
// CHECK-NOT:     input_channels_last
func.func @other_perm(%ctx: !hip.context, %x: tensor<2x64x8x8xf16>,
                      %w: tensor<32x64x1x1xf16>) -> tensor<2x32x8x8xf16> {
  %e0 = tensor.empty() : tensor<2x64x8x8xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<2x64x8x8xf16>) outs(%e0 : tensor<2x64x8x8xf16>) {perm = [0, 1, 3, 2]} : tensor<2x64x8x8xf16>
  %e1 = tensor.empty() : tensor<2x32x8x8xf16>
  %y = hip.conv(%ctx) ins(%t, %w : tensor<2x64x8x8xf16>, tensor<32x64x1x1xf16>) outs(%e1 : tensor<2x32x8x8xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<2x32x8x8xf16>
  return %y : tensor<2x32x8x8xf16>
}

// -----

// A 3x3 kernel and a strided 1x1 are not plain 1x1 convolutions.
// CHECK-LABEL: func.func @not_plain_1x1
// CHECK-COUNT-2: hip.transpose
// CHECK-NOT:     input_channels_last
func.func @not_plain_1x1(%ctx: !hip.context, %x: tensor<2x8x8x64xf16>,
                         %w3: tensor<32x64x3x3xf16>, %w1: tensor<32x64x1x1xf16>)
    -> (tensor<2x32x8x8xf16>, tensor<2x32x4x4xf16>) {
  %e0 = tensor.empty() : tensor<2x64x8x8xf16>
  %t0 = hip.transpose(%ctx) ins(%x : tensor<2x8x8x64xf16>) outs(%e0 : tensor<2x64x8x8xf16>) {perm = [0, 3, 1, 2]} : tensor<2x64x8x8xf16>
  %e1 = tensor.empty() : tensor<2x32x8x8xf16>
  %y0 = hip.conv(%ctx) ins(%t0, %w3 : tensor<2x64x8x8xf16>, tensor<32x64x3x3xf16>) outs(%e1 : tensor<2x32x8x8xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<2x32x8x8xf16>
  %e2 = tensor.empty() : tensor<2x64x8x8xf16>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x8x8x64xf16>) outs(%e2 : tensor<2x64x8x8xf16>) {perm = [0, 3, 1, 2]} : tensor<2x64x8x8xf16>
  %e3 = tensor.empty() : tensor<2x32x4x4xf16>
  %y1 = hip.conv(%ctx) ins(%t1, %w1 : tensor<2x64x8x8xf16>, tensor<32x64x1x1xf16>) outs(%e3 : tensor<2x32x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [2, 2]} : tensor<2x32x4x4xf16>
  return %y0, %y1 : tensor<2x32x8x8xf16>, tensor<2x32x4x4xf16>
}

// -----

// fp32 stays: only fp16 has the channels-last GEMM at run time.
// CHECK-LABEL: func.func @f32
// CHECK:         hip.transpose
// CHECK-NOT:     input_channels_last
func.func @f32(%ctx: !hip.context, %x: tensor<2x8x8x64xf32>,
               %w: tensor<32x64x1x1xf32>) -> tensor<2x32x8x8xf32> {
  %e0 = tensor.empty() : tensor<2x64x8x8xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<2x8x8x64xf32>) outs(%e0 : tensor<2x64x8x8xf32>) {perm = [0, 3, 1, 2]} : tensor<2x64x8x8xf32>
  %e1 = tensor.empty() : tensor<2x32x8x8xf32>
  %y = hip.conv(%ctx) ins(%t, %w : tensor<2x64x8x8xf32>, tensor<32x64x1x1xf32>) outs(%e1 : tensor<2x32x8x8xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<2x32x8x8xf32>
  return %y : tensor<2x32x8x8xf32>
}
