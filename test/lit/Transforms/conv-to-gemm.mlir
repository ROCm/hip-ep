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

// -----

// A 1x1 conv with a constant filter is a GEMM against the filter stored once
// as [C, M]: W[m, c] = 1 + 2m + c here, so W^T rows run over m. The positions
// are the GEMM's rows, read through transA from [C, P]; the result is
// transposed once, back to channels-first.
// CHECK-LABEL: func.func @pointwise
// CHECK-NOT:     hip.conv
// CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00, 5.000000e+00], [2.000000e+00, 4.000000e+00, 6.000000e+00]]> : tensor<2x3xf32>}
// CHECK:         tensor.collapse_shape {{.*}} {{\[\[}}0, 1], [2, 3]] : tensor<1x2x2x2xf32> into tensor<2x4xf32>
// CHECK:         hip.gemm
// CHECK-SAME:      ins({{.*}} : tensor<2x4xf32>, tensor<2x3xf32>, tensor<3xf32>)
// CHECK-SAME:      transA = 1 : i64
// CHECK:         tensor.expand_shape {{.*}} {{\[\[}}0, 1], [2, 3]] {{.*}} into tensor<2x2x1x3xf32>
// CHECK:         hip.transpose
// CHECK-SAME:      perm = [2, 3, 0, 1]
// CHECK-NOT:     hip.conv
func.func @pointwise(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>,
                     %b: tensor<3xf32>) -> tensor<1x3x2x2xf32> {
  %w = hip.constant {value = dense<[[[[1.0]], [[2.0]]], [[[3.0]], [[4.0]]], [[[5.0]], [[6.0]]]]> : tensor<3x2x1x1xf32>} : tensor<3x2x1x1xf32>
  %init = tensor.empty() : tensor<1x3x2x2xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w, %b : tensor<1x2x2x2xf32>, tensor<3x2x1x1xf32>, tensor<3xf32>)
      outs(%init : tensor<1x3x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x3x2x2xf32>
  return %y : tensor<1x3x2x2xf32>
}

// -----

// A stride of 2 keeps every other row and column: a strided slice in front.
// CHECK-LABEL: func.func @pointwise_strided
// CHECK-NOT:     hip.conv
// CHECK:         tensor.extract_slice {{.*}}[0, 0, 0, 0] [1, 16, 4, 4] [1, 1, 2, 2] : tensor<1x16x8x8xf32> to tensor<1x16x4x4xf32>
// CHECK:         tensor.collapse_shape {{.*}} into tensor<16x16xf32>
// CHECK:         hip.gemm
// CHECK-SAME:      tensor<16x16xf32>, tensor<16x24xf32>
// CHECK:         tensor.expand_shape {{.*}} into tensor<4x4x1x24xf32>
// CHECK:         hip.transpose
func.func @pointwise_strided(%ctx: !hip.context,
                             %x: tensor<1x16x8x8xf32>) -> tensor<1x24x4x4xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<24x16x1x1xf32>} : tensor<24x16x1x1xf32>
  %init = tensor.empty() : tensor<1x24x4x4xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x16x8x8xf32>, tensor<24x16x1x1xf32>)
      outs(%init : tensor<1x24x4x4xf32>)
      {kernel_shape = [1, 1], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x24x4x4xf32>
  return %y : tensor<1x24x4x4xf32>
}

// -----

// A batch above 1 stays: its rows are not one collapse of the NCHW input.
// CHECK-LABEL: func.func @pointwise_batch_stays_conv
// CHECK:         hip.conv
// CHECK-NOT:     hip.gemm
func.func @pointwise_batch_stays_conv(%ctx: !hip.context,
                                      %x: tensor<2x64x4x4xf32>) -> tensor<2x64x4x4xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x1x1xf32>} : tensor<64x64x1x1xf32>
  %init = tensor.empty() : tensor<2x64x4x4xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<2x64x4x4xf32>, tensor<64x64x1x1xf32>)
      outs(%init : tensor<2x64x4x4xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<2x64x4x4xf32>
  return %y : tensor<2x64x4x4xf32>
}

// -----

// Activation-bound: 256 positions of 4 -> 6 channels read and write 2560
// elements for a 24-element filter, so the transpose of the result would cost
// more than the filter read saves.
// CHECK-LABEL: func.func @pointwise_activation_bound_stays_conv
// CHECK:         hip.conv
// CHECK-NOT:     hip.gemm
func.func @pointwise_activation_bound_stays_conv(%ctx: !hip.context,
                                                 %x: tensor<1x4x16x16xf32>) -> tensor<1x6x16x16xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<6x4x1x1xf32>} : tensor<6x4x1x1xf32>
  %init = tensor.empty() : tensor<1x6x16x16xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x4x16x16xf32>, tensor<6x4x1x1xf32>)
      outs(%init : tensor<1x6x16x16xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x6x16x16xf32>
  return %y : tensor<1x6x16x16xf32>
}

// -----

// Not taken: an f16 conv (rocMLIR runs those on the matrix units already).
// CHECK-LABEL: func.func @pointwise_f16_stays_conv
// CHECK:         hip.conv
// CHECK-NOT:     hip.gemm
func.func @pointwise_f16_stays_conv(%ctx: !hip.context,
                                    %x: tensor<1x64x4x4xf16>) -> tensor<1x64x4x4xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x1x1xf16>} : tensor<64x64x1x1xf16>
  %init = tensor.empty() : tensor<1x64x4x4xf16>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x64x4x4xf16>, tensor<64x64x1x1xf16>)
      outs(%init : tensor<1x64x4x4xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x4x4xf16>
  return %y : tensor<1x64x4x4xf16>
}

// -----

// A filter that is not a constant cannot be pre-transposed.
// CHECK-LABEL: func.func @pointwise_runtime_filter_stays_conv
// CHECK:         hip.conv
// CHECK-NOT:     hip.gemm
func.func @pointwise_runtime_filter_stays_conv(%ctx: !hip.context,
                                               %x: tensor<1x64x4x4xf32>,
                                               %w: tensor<64x64x1x1xf32>) -> tensor<1x64x4x4xf32> {
  %init = tensor.empty() : tensor<1x64x4x4xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x64x4x4xf32>, tensor<64x64x1x1xf32>)
      outs(%init : tensor<1x64x4x4xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x4x4xf32>
  return %y : tensor<1x64x4x4xf32>
}

// -----

// A 1x1 conv whose result a quantize_linear reads stays for the integer
// anchors.
// CHECK-LABEL: func.func @pointwise_quantized_stays_conv
// CHECK:         hip.conv
// CHECK:         hip.quantize_linear
// CHECK-NOT:     hip.gemm
func.func @pointwise_quantized_stays_conv(%ctx: !hip.context,
                                          %x: tensor<1x64x4x4xf32>) -> tensor<1x64x4x4xi8> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x1x1xf32>} : tensor<64x64x1x1xf32>
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %init = tensor.empty() : tensor<1x64x4x4xf32>
  %y = hip.conv(%ctx)
      ins(%x, %w : tensor<1x64x4x4xf32>, tensor<64x64x1x1xf32>)
      outs(%init : tensor<1x64x4x4xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x4x4xf32>
  %e = tensor.empty() : tensor<1x64x4x4xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%y, %scale : tensor<1x64x4x4xf32>, tensor<f32>)
      outs(%e : tensor<1x64x4x4xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x64x4x4xi8>
  return %q : tensor<1x64x4x4xi8>
}
