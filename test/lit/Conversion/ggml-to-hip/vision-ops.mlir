// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A vision encoder's layer norm - NORM, scaled and shifted by row vectors -
// is ONNX's LayerNormalization, hip.layer_norm; an unscaled one has a scale of
// ones.

#rows = #ggml.layout<ne = [8, 4, 1, 1], nb = [4, 32, 128, 128], offset = 0>
#vector = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 0>

// CHECK-LABEL: func.func @layer_norm(
// CHECK: hip.layer_norm(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x1x4x8xf32>, tensor<8xf32>, tensor<8xf32>)
// CHECK-SAME: epsilon = 9.99999997E-7 : f32
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<8xf32>}
// CHECK: hip.layer_norm(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x4x8xf32>, tensor<8xf32>)
// CHECK-NOT: ggml.
func.func @layer_norm(%x: tensor<1x1x4x8xf32, #rows>,
                      %w: tensor<1x1x1x8xf32, #vector>,
                      %b: tensor<1x1x1x8xf32, #vector>)
    -> (tensor<1x1x4x8xf32, #rows>, tensor<1x1x4x8xf32, #rows>) {
  %n = ggml.norm %x {epsilon = 1.0e-6 : f32}
    : (tensor<1x1x4x8xf32, #rows>) -> tensor<1x1x4x8xf32, #rows>
  %s = ggml.mul %n, %w
    : (tensor<1x1x4x8xf32, #rows>, tensor<1x1x1x8xf32, #vector>) -> tensor<1x1x4x8xf32, #rows>
  %y = ggml.add %s, %b
    : (tensor<1x1x4x8xf32, #rows>, tensor<1x1x1x8xf32, #vector>) -> tensor<1x1x4x8xf32, #rows>
  %plain = ggml.norm %x {epsilon = 1.0e-6 : f32}
    : (tensor<1x1x4x8xf32, #rows>) -> tensor<1x1x4x8xf32, #rows>
  return %y, %plain : tensor<1x1x4x8xf32, #rows>, tensor<1x1x4x8xf32, #rows>
}

// -----

// POOL_2D of an image [width, height, channels, batch] - NCHW - is hip.pool:
// GGML's average divides by the whole window.

#image = #ggml.layout<ne = [8, 6, 3, 1], nb = [4, 32, 192, 576], offset = 0>
#pooled = #ggml.layout<ne = [4, 3, 3, 1], nb = [4, 16, 48, 144], offset = 0>

// CHECK-LABEL: func.func @pool(
// CHECK: hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x3x6x8xf32>) outs(%{{.*}} : tensor<1x3x3x4xf32>)
// CHECK-SAME: count_include_pad = 1 : i64
// CHECK-SAME: kernel_shape = [2, 2]
// CHECK-SAME: pool_mode = 0 : i64
// CHECK-NOT: ggml.
func.func @pool(%x: tensor<1x3x6x8xf32, #image>) -> tensor<1x3x3x4xf32, #pooled> {
  %p = ggml.pool_2d %x {pool_kind = #ggml.pool_kind<average>,
                        kernel0 = 2 : i64, kernel1 = 2 : i64,
                        stride0 = 2 : i64, stride1 = 2 : i64,
                        padding0 = 0 : i64, padding1 = 0 : i64}
    : (tensor<1x3x6x8xf32, #image>) -> tensor<1x3x3x4xf32, #pooled>
  return %p : tensor<1x3x3x4xf32, #pooled>
}

// -----

// A bilinear UPSCALE with aligned corners (position embeddings fitted to an
// image's patches) is hip.resize, linear, align corners.

#grid = #ggml.layout<ne = [4, 4, 8, 1], nb = [4, 16, 64, 512], offset = 0>
#fitted = #ggml.layout<ne = [6, 5, 8, 1], nb = [4, 24, 120, 960], offset = 0>

// CHECK-LABEL: func.func @upscale(
// CHECK: hip.resize(%{{.*}}) ins(%{{.*}} : tensor<1x8x4x4xf32>) outs(%{{.*}} : tensor<1x8x5x6xf32>)
// CHECK-SAME: coord_transform = 2 : i64
// CHECK-SAME: mode = 1 : i64
// CHECK-SAME: prefix_count = 2 : i64
// CHECK-SAME: spatial_rank = 2 : i64
// CHECK-NOT: ggml.
func.func @upscale(%x: tensor<1x8x4x4xf32, #grid>) -> tensor<1x8x5x6xf32, #fitted> {
  %r = ggml.upscale %x {mode = 257 : i64}
    : (tensor<1x8x4x4xf32, #grid>) -> tensor<1x8x5x6xf32, #fitted>
  return %r : tensor<1x8x5x6xf32, #fitted>
}

// -----

// IM2COL of patches that tile the image (a stride of the kernel, no padding
// or dilation): the image read as blocks, transposed so each patch's
// elements are a row in GGML's order [channels, kernel rows, kernel columns],
// cast to the result's type.

#kernel = #ggml.layout<ne = [2, 2, 3, 5], nb = [2, 4, 8, 24], offset = 0>
#image = #ggml.layout<ne = [6, 4, 3, 1], nb = [4, 24, 96, 288], offset = 0>
#patches = #ggml.layout<ne = [12, 3, 2, 1], nb = [2, 24, 72, 144], offset = 0>

// CHECK-LABEL: func.func @im2col(
// CHECK: tensor.expand_shape {{.*}} into tensor<1x3x2x2x3x2xf32>
// CHECK: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<1x3x2x2x3x2xf32>) outs(%{{.*}} : tensor<1x2x3x3x2x2xf32>)
// CHECK-SAME: perm = [0, 2, 4, 1, 3, 5]
// CHECK: tensor.collapse_shape {{.*}} into tensor<1x2x3x12xf32>
// CHECK: hip.cast
// CHECK-SAME: tensor<1x2x3x12xf16>
// CHECK-NOT: ggml.
func.func @im2col(%k: tensor<5x3x2x2xf16, #kernel>, %x: tensor<1x3x4x6xf32, #image>)
    -> tensor<1x2x3x12xf16, #patches> {
  %p = ggml.im2col %k, %x {stride0 = 2 : i64, stride1 = 2 : i64,
                           padding0 = 0 : i64, padding1 = 0 : i64,
                           dilation0 = 1 : i64, dilation1 = 1 : i64,
                           two_d = true}
    : (tensor<5x3x2x2xf16, #kernel>, tensor<1x3x4x6xf32, #image>) -> tensor<1x2x3x12xf16, #patches>
  return %p : tensor<1x2x3x12xf16, #patches>
}
