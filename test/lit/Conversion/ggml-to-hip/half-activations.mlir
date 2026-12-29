// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A product of half-precision activations - a convolution's patches, which
// ggml's im2col writes in f16 - by a dense f16 weight: the activations
// widened to f32, then GGML's f32 product by the weight.

// CHECK-LABEL: func.func @patches(
// CHECK: %[[X:.*]] = hip.cast(%{{.*}}) ins(%{{.*}} : tensor<1x1x6x16xf16>) outs(%{{.*}} : tensor<1x1x6x16xf32>)
// CHECK: hip.{{(matmul|ggml_dense_matmul)}}(%{{.*}}) ins(%[[X]],
// CHECK-NOT: ggml.
func.func @patches(%w: tensor<1x1x8x16xf16>, %x: tensor<1x1x6x16xf16>)
    -> tensor<1x1x6x8xf32> {
  %y = "ggml.mul_mat"(%w, %x) <{
    precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 192, 192], ggml.ne = [8, 6, 1, 1]
  } : (tensor<1x1x8x16xf16>, tensor<1x1x6x16xf16>) -> tensor<1x1x6x8xf32>
  return %y : tensor<1x1x6x8xf32>
}
