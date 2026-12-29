// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Typed embedding, FP32 RMS statistics, FP16 scale and activation, followed
// by a dense FP16 projection. This graph must not insert full tensor casts.
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s
// CHECK-LABEL: func.func @token_flow
// CHECK-NOT: hip.cast
// CHECK: hip.gather
// CHECK-SAME: xf16>
// CHECK: hip.rms_norm
// CHECK-SAME: tensor<256xf16>
// CHECK-SAME: stash_type = 1
// CHECK: hip.swish
// CHECK-SAME: xf16>
// CHECK: hip.matmul
// CHECK-SAME: xf16>
// CHECK-NOT: hip.cast
// CHECK: return
func.func @token_flow(%table: tensor<1x1x512x256xf16>,
                      %ids: tensor<1x1x1x128xi32>,
                      %gamma: tensor<1x1x1x256xf16>,
                      %weight: tensor<1x1x64x256xf16>)
    -> tensor<1x1x128x64xf16> {
  %embedding = "ggml.get_rows"(%table, %ids) {ggml.contiguous = true} :
      (tensor<1x1x512x256xf16>, tensor<1x1x1x128xi32>) -> tensor<1x1x128x256xf16>
  %norm = "ggml.rms_norm"(%embedding) <{epsilon = 1.0e-5 : f32}> {
      ggml.contiguous = true
  } : (tensor<1x1x128x256xf16>) -> tensor<1x1x128x256xf16>
  %scaled = "ggml.mul"(%norm, %gamma) {ggml.contiguous = true} :
      (tensor<1x1x128x256xf16>, tensor<1x1x1x256xf16>) -> tensor<1x1x128x256xf16>
  %activated = "ggml.unary"(%scaled) <{unary_kind = #ggml.unary_kind<silu>}> {
      ggml.contiguous = true
  } : (tensor<1x1x128x256xf16>) -> tensor<1x1x128x256xf16>
  %projected = "ggml.mul_mat"(%weight, %activated) <{
      precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {ggml.contiguous = true} :
      (tensor<1x1x64x256xf16>, tensor<1x1x128x256xf16>) -> tensor<1x1x128x64xf16>
  return %projected : tensor<1x1x128x64xf16>
}
