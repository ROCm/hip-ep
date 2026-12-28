// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// GGML's other elementwise functions: SQR as x * x, SQRT, LOG, and the UNARY
// kinds sign, ReLU, GELU (tanh and exact), floor and ceil.

#x = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// CHECK-LABEL: func.func @functions(
// CHECK: hip.mul
// CHECK: hip.sqrt
// CHECK: hip.log
// CHECK: hip.sign
// CHECK: hip.leaky_relu
// CHECK-SAME: alpha = 0.000000e+00
// CHECK: hip.gelu
// CHECK-SAME: approximate = "tanh"
// The exact GELU is hip.gelu's default, approximate = "none".
// CHECK: hip.gelu(%arg0) ins(%{{[0-9]+}} : tensor<1x1x2x8xf32>) outs(%{{[0-9]+}} : tensor<1x1x2x8xf32>) : tensor<1x1x2x8xf32>
// CHECK: hip.floor
// CHECK: hip.ceil
// CHECK-NOT: ggml.
func.func @functions(%x: tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x> {
  %0 = ggml.sqr %x : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %1 = ggml.sqrt %0 : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %2 = ggml.log %1 : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %3 = ggml.unary %2 {unary_kind = #ggml.unary_kind<sign>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %4 = ggml.unary %3 {unary_kind = #ggml.unary_kind<relu>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %5 = ggml.unary %4 {unary_kind = #ggml.unary_kind<gelu>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %6 = ggml.unary %5 {unary_kind = #ggml.unary_kind<gelu_erf>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %7 = ggml.unary %6 {unary_kind = #ggml.unary_kind<floor>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %8 = ggml.unary %7 {unary_kind = #ggml.unary_kind<ceil>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  return %8 : tensor<1x1x2x8xf32, #x>
}

// -----

// Whole rows pooled (llama.cpp's windows the width of the row): the windows a
// trailing axis, reduced to their maximum or their mean.

#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#pooled = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>

// CHECK-LABEL: func.func @pool(
// CHECK: tensor.expand_shape
// CHECK-SAME: tensor<1x1x2x8xf32> into tensor<1x1x2x2x4xf32>
// CHECK: hip.reduce_max
// CHECK: hip.reduce_mean
func.func @pool(%x: tensor<1x1x2x8xf32, #rows>)
    -> (tensor<1x1x2x2xf32, #pooled>, tensor<1x1x2x2xf32, #pooled>) {
  %max = ggml.pool_1d %x {pool_kind = #ggml.pool_kind<maximum>, kernel = 4 : i64,
                          stride = 4 : i64, padding = 0 : i64}
    : (tensor<1x1x2x8xf32, #rows>) -> tensor<1x1x2x2xf32, #pooled>
  %avg = ggml.pool_1d %x {pool_kind = #ggml.pool_kind<average>, kernel = 4 : i64,
                          stride = 4 : i64, padding = 0 : i64}
    : (tensor<1x1x2x8xf32, #rows>) -> tensor<1x1x2x2xf32, #pooled>
  return %max, %avg : tensor<1x1x2x2xf32, #pooled>, tensor<1x1x2x2xf32, #pooled>
}

// -----

#img = #ggml.layout<ne = [10, 1, 8, 1], nb = [4, 40, 40, 320], offset = 0>
#taps = #ggml.layout<ne = [4, 1, 1, 8], nb = [4, 16, 16, 16], offset = 0>
#conv = #ggml.layout<ne = [1, 1, 8, 1], nb = [4, 4, 4, 32], offset = 0>

// The dilated taps: four column slices three apart, each times its channels'
// tap, summed.
// CHECK-LABEL: func.func @conv_2d_dw(
// CHECK: tensor.extract_slice %{{.*}}[0, 0, 0, 0] [1, 8, 1, 1]
// CHECK: hip.mul
// CHECK: tensor.extract_slice %{{.*}}[0, 0, 0, 3] [1, 8, 1, 1]
// CHECK: hip.mul
// CHECK: hip.add
// CHECK: tensor.extract_slice %{{.*}}[0, 0, 0, 9] [1, 8, 1, 1]
// CHECK: hip.mul
// CHECK: hip.add
// CHECK-NOT: ggml.conv_2d_dw
func.func @conv_2d_dw(%w: tensor<8x1x1x4xf32, #taps>, %x: tensor<1x8x1x10xf32, #img>)
    -> tensor<1x8x1x1xf32, #conv> {
  %y = ggml.conv_2d_dw %w, %x {stride_w = 1 : i64, stride_h = 1 : i64,
                               pad_w = 0 : i64, pad_h = 0 : i64,
                               dilation_w = 3 : i64, dilation_h = 1 : i64}
    : (tensor<8x1x1x4xf32, #taps>, tensor<1x8x1x10xf32, #img>) -> tensor<1x8x1x1xf32, #conv>
  return %y : tensor<1x8x1x1xf32, #conv>
}

// -----

#img16 = #ggml.layout<ne = [10, 1, 8, 1], nb = [4, 40, 40, 320], offset = 0>
#taps16 = #ggml.layout<ne = [4, 1, 1, 8], nb = [2, 8, 8, 8], offset = 0>
#conv16 = #ggml.layout<ne = [1, 1, 8, 1], nb = [4, 4, 4, 32], offset = 0>

// An f16 kernel is widened to f32 once, ahead of the taps.
// CHECK-LABEL: func.func @conv_2d_dw_f16_kernel(
// CHECK: hip.cast
// CHECK-SAME: tensor<8x1x1x4xf16
// CHECK: tensor.extract_slice
// CHECK: hip.mul
// CHECK-NOT: ggml.conv_2d_dw
func.func @conv_2d_dw_f16_kernel(%w: tensor<8x1x1x4xf16, #taps16>, %x: tensor<1x8x1x10xf32, #img16>)
    -> tensor<1x8x1x1xf32, #conv16> {
  %y = ggml.conv_2d_dw %w, %x {stride_w = 1 : i64, stride_h = 1 : i64,
                               pad_w = 0 : i64, pad_h = 0 : i64,
                               dilation_w = 3 : i64, dilation_h = 1 : i64}
    : (tensor<8x1x1x4xf16, #taps16>, tensor<1x8x1x10xf32, #img16>) -> tensor<1x8x1x1xf32, #conv16>
  return %y : tensor<1x8x1x1xf32, #conv16>
}
