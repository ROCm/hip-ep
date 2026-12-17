// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-conv-to-gemm --split-input-file %s | FileCheck %s

// A ViT patch embedding (stride == kernel == 32, no padding) becomes a gather,
// a GEMM with the bias and a transpose back to channels-first.
// CHECK-LABEL: func.func @patch_embed
// CHECK-NOT:     hip.conv
// CHECK:         tensor.expand_shape {{.*}} tensor<1x3x7x32x7x32xf32>
// CHECK:         hip.transpose
// CHECK:         tensor.collapse_shape {{.*}} tensor<49x3072xf32>
// CHECK:         hip.gemm
// CHECK-SAME:      transB = 1
// CHECK:         hip.transpose
// CHECK-NOT:     hip.conv
func.func @patch_embed(%ctx: !hip.context, %x: tensor<1x3x224x224xf32>,
                       %w: tensor<768x3x32x32xf32>,
                       %b: tensor<768xf32>) -> tensor<1x768x7x7xf32> {
  %init = tensor.empty() : tensor<1x768x7x7xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w, %b : tensor<1x3x224x224xf32>, tensor<768x3x32x32xf32>, tensor<768xf32>)
      outs(%init : tensor<1x768x7x7xf32>)
      {kernel_shape = [32, 32], strides = [32, 32], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x768x7x7xf32>
  return %y : tensor<1x768x7x7xf32>
}

// -----

// A strided 3x3 conv overlaps its patches and stays a conv.
// CHECK-LABEL: func.func @overlapping_stays_conv
// CHECK:         hip.conv
// CHECK-NOT:     hip.gemm
func.func @overlapping_stays_conv(%ctx: !hip.context, %x: tensor<1x3x224x224xf32>,
                                  %w: tensor<8x3x3x3xf32>) -> tensor<1x8x111x111xf32> {
  %init = tensor.empty() : tensor<1x8x111x111xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x3x224x224xf32>, tensor<8x3x3x3xf32>)
      outs(%init : tensor<1x8x111x111xf32>)
      {kernel_shape = [3, 3], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x8x111x111xf32>
  return %y : tensor<1x8x111x111xf32>
}

// -----

// A 1x1 kernel is not a patch embedding (the guard in the pattern): it stays.
// CHECK-LABEL: func.func @one_by_one_stays_conv
// CHECK:         hip.conv
// CHECK-NOT:     hip.gemm
func.func @one_by_one_stays_conv(%ctx: !hip.context, %x: tensor<1x64x14x14xf32>,
                                 %w: tensor<128x64x1x1xf32>) -> tensor<1x128x14x14xf32> {
  %init = tensor.empty() : tensor<1x128x14x14xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x64x14x14xf32>, tensor<128x64x1x1xf32>)
      outs(%init : tensor<1x128x14x14xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x128x14x14xf32>
  return %y : tensor<1x128x14x14xf32>
}

// -----

// A patch-embed shaped conv fed by a dequantize_linear is left to the integer
// anchors of the rocMLIR flow, unlike in hip-fusion-transform where QConvFusion
// ranks above this pattern.
// CHECK-LABEL: func.func @dequantized_stays_conv
// CHECK:         hip.dequantize_linear
// CHECK:         hip.conv
// CHECK-NOT:     hip.gemm
func.func @dequantized_stays_conv(%ctx: !hip.context, %xq: tensor<1x3x64x64xi8>,
                                  %w: tensor<16x3x8x8xf32>) -> tensor<1x16x8x8xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x3x64x64xf32>
  %x = hip.dequantize_linear(%ctx)
      ins(%xq, %scale : tensor<1x3x64x64xi8>, tensor<f32>)
      outs(%e0 : tensor<1x3x64x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x3x64x64xf32>
  %init = tensor.empty() : tensor<1x16x8x8xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x3x64x64xf32>, tensor<16x3x8x8xf32>)
      outs(%init : tensor<1x16x8x8xf32>)
      {kernel_shape = [8, 8], strides = [8, 8], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x8xf32>
  return %y : tensor<1x16x8x8xf32>
}
