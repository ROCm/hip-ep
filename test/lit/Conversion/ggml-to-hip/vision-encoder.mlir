// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// The operations of a ViT-style encoder graph: layer norms, a patch
// embedding's unfold and its product, a position table's bilinear resize, and the
// two-section vision RoPE.

// A layer norm and its affine part, GGML's NORM, MUL and ADD: one
// hip.layer_norm with the scale and the bias as [H] vectors.

#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#feature = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 0>

// CHECK-LABEL: func.func @affine_norm(
// CHECK: hip.layer_norm(%arg0) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x1x2x8xf32>, tensor<8xf32>, tensor<8xf32>)
// CHECK-NOT: ggml.
func.func @affine_norm(%x: tensor<1x1x2x8xf32, #rows>,
                       %w: tensor<1x1x1x8xf32, #feature>,
                       %b: tensor<1x1x1x8xf32, #feature>)
    -> tensor<1x1x2x8xf32, #rows> {
  %n = ggml.norm %x {epsilon = 1.0e-6 : f32}
    : (tensor<1x1x2x8xf32, #rows>) -> tensor<1x1x2x8xf32, #rows>
  %s = ggml.mul %n, %w
    : (tensor<1x1x2x8xf32, #rows>, tensor<1x1x1x8xf32, #feature>) -> tensor<1x1x2x8xf32, #rows>
  %y = ggml.add %s, %b
    : (tensor<1x1x2x8xf32, #rows>, tensor<1x1x1x8xf32, #feature>) -> tensor<1x1x2x8xf32, #rows>
  return %y : tensor<1x1x2x8xf32, #rows>
}

// -----

// A NORM nothing scales: hip.layer_norm by a scale of ones, no bias.

#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// CHECK-LABEL: func.func @plain_norm(
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<8xf32>}
// CHECK: hip.layer_norm(%arg0) ins(%{{.*}}, %{{.*}} : tensor<1x1x2x8xf32>, tensor<8xf32>)
// CHECK-NOT: ggml.
func.func @plain_norm(%x: tensor<1x1x2x8xf32, #rows>) -> tensor<1x1x2x8xf32, #rows> {
  %n = ggml.norm %x {epsilon = 1.0e-6 : f32}
    : (tensor<1x1x2x8xf32, #rows>) -> tensor<1x1x2x8xf32, #rows>
  return %n : tensor<1x1x2x8xf32, #rows>
}

// -----

// A convolution's columns arrive as F16 (IM2COL's result): widened, then the
// f32 product by the F16 kernel (on this branch the dense matmul path, which
// reads the F16 kernel as stored).

#cols = #ggml.layout<ne = [12, 6, 1, 1], nb = [2, 24, 144, 144], offset = 0>
#kernel = #ggml.layout<ne = [12, 4, 1, 1], nb = [2, 24, 96, 96], offset = 0>
#out = #ggml.layout<ne = [4, 6, 1, 1], nb = [4, 16, 96, 96], offset = 0>

// CHECK-LABEL: func.func @f16_columns(
// CHECK: hip.cast{{.*}}outs(%{{.*}} : tensor<1x1x6x12xf32>)
// CHECK: hip.ggml_dense_matmul{{.*}}ins(%{{.*}}, %{{.*}} : tensor<1x1x6x12xf32>, tensor<1x1x4x12xf16>)
// CHECK-NOT: ggml.
func.func @f16_columns(%kernel: tensor<1x1x4x12xf16, #kernel>,
                       %cols: tensor<1x1x6x12xf16, #cols>) -> tensor<1x1x6x4xf32, #out> {
  %y = "ggml.mul_mat"(%kernel, %cols) <{hint = 0 : i64, precision = #ggml.compute_precision<default>}>
    : (tensor<1x1x4x12xf16, #kernel>, tensor<1x1x6x12xf16, #cols>) -> tensor<1x1x6x4xf32, #out>
  return %y : tensor<1x1x6x4xf32, #out>
}

// -----

// A patch embedding's unfold: 2x2 windows, stride 2, of a [1, 3, 4, 6] input
// are its blocks moved to [N, OH, OW, C, KH, KW] and read as rows of 12, cast
// to F16.

#kernel = #ggml.layout<ne = [2, 2, 3, 2], nb = [2, 4, 8, 24], offset = 0>
#image = #ggml.layout<ne = [6, 4, 3, 1], nb = [4, 24, 96, 288], offset = 0>
#cols = #ggml.layout<ne = [12, 3, 2, 1], nb = [2, 24, 72, 144], offset = 0>

// CHECK-LABEL: func.func @patches(
// CHECK: tensor.expand_shape
// CHECK-SAME: tensor<1x3x4x6xf32> into tensor<1x3x2x2x3x2xf32>
// CHECK: hip.transpose
// CHECK-SAME: perm = [0, 2, 4, 1, 3, 5]
// CHECK: tensor.collapse_shape
// CHECK-SAME: into tensor<1x2x3x12xf32>
// CHECK: hip.cast{{.*}}outs(%{{.*}} : tensor<1x2x3x12xf16>)
// CHECK-NOT: ggml.
func.func @patches(%kernel: tensor<2x3x2x2xf16, #kernel>,
                   %image: tensor<1x3x4x6xf32, #image>) -> tensor<1x2x3x12xf16, #cols> {
  %c = ggml.im2col %kernel, %image {stride0 = 2 : i64, stride1 = 2 : i64,
                                    padding0 = 0 : i64, padding1 = 0 : i64,
                                    dilation0 = 1 : i64, dilation1 = 1 : i64,
                                    two_dimensional = 1 : i64}
    : (tensor<2x3x2x2xf16, #kernel>, tensor<1x3x4x6xf32, #image>) -> tensor<1x2x3x12xf16, #cols>
  return %c : tensor<1x2x3x12xf16, #cols>
}

// -----

// A position table resized by bilinear interpolation with aligned corners
// (GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS = 257): hip.resize,
// linear, align_corners, over the two leading GGML dimensions.

#table = #ggml.layout<ne = [3, 3, 4, 1], nb = [4, 12, 36, 144], offset = 0>
#grid = #ggml.layout<ne = [6, 5, 4, 1], nb = [4, 24, 120, 480], offset = 0>

// CHECK-LABEL: func.func @resized_table(
// CHECK: hip.resize(%arg0) ins(%{{.*}} : tensor<1x4x3x3xf32>) outs(%{{.*}} : tensor<1x4x5x6xf32>)
// CHECK-SAME: coord_transform = 2
// CHECK-SAME: mode = 1
// CHECK-SAME: prefix_count = 2
// CHECK-SAME: spatial_rank = 2
// CHECK-NOT: ggml.
func.func @resized_table(%t: tensor<1x4x3x3xf32, #table>) -> tensor<1x4x5x6xf32, #grid> {
  %r = ggml.upscale %t {mode = 257 : i64}
    : (tensor<1x4x3x3xf32, #table>) -> tensor<1x4x5x6xf32, #grid>
  return %r : tensor<1x4x5x6xf32, #grid>
}

// -----

// The vision RoPE (GGML_ROPE_TYPE_VISION): `dimensions` = 4 pairs (i, i + 4)
// of an 8-wide row; sections [2, 2]: pairs 0 and 1 turn by position row 0,
// pairs 2 and 3 by row 1, each section's powers counted from its first pair,
// theta_scale = 10000^(-2/4) = 0.01.

// CHECK-LABEL: func.func @vision_rope(
// CHECK-DAG: hip.constant {value = dense<{{\[\[\[}}1.000000e+00, 1.000000e+00, 0.000000e+00, 0.000000e+00]]]> : tensor<1x1x4xf32>}
// CHECK-DAG: hip.constant {value = dense<{{\[\[\[}}0.000000e+00, 0.000000e+00, 1.000000e+00, 1.000000e+00]]]> : tensor<1x1x4xf32>}
// CHECK-DAG: hip.constant {source_name = "ggml.rope.powers", value = dense<{{\[\[\[}}1.000000e+00, 0.00999999977, 1.000000e+00, 0.00999999977]]]> : tensor<1x1x4xf32>}
// CHECK-NOT: interleaved = 1
// CHECK-NOT: ggml.rope
func.func @vision_rope(%input: tensor<1x2x1x8xf32>,
                       %positions: tensor<1x1x1x8xi32>) -> tensor<1x2x1x8xf32> {
  %result = "ggml.rope"(%input, %positions) <{
    attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
    beta_slow = 1.0 : f32, dimensions = 4 : i64,
    extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
    frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<vision>,
    original_context = 0 : i64, sections = [2, 2, 2, 2]
  }> : (tensor<1x2x1x8xf32>, tensor<1x1x1x8xi32>) -> tensor<1x2x1x8xf32>
  return %result : tensor<1x2x1x8xf32>
}
