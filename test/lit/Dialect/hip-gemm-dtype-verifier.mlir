// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics

func.func @mixed_inputs(%ctx: !hip.context, %a: memref<2x4xf16>, %b: memref<4x8xbf16>, %y: memref<2x8xf32>) {
  // expected-error @below {{GEMM inputs must have the same dtype}}
  hip.matmul(%ctx) ins(%a, %b : memref<2x4xf16>, memref<4x8xbf16>) outs(%y : memref<2x8xf32>)
  return
}
// -----
func.func @unsupported_output(%ctx: !hip.context, %a: memref<2x4xf16>, %b: memref<4x8xf16>, %y: memref<2x8xf64>) {
  // expected-error @below {{GEMM output must match the input dtype or be f32 for f16/bf16 inputs}}
  hip.matmul(%ctx) ins(%a, %b : memref<2x4xf16>, memref<4x8xf16>) outs(%y : memref<2x8xf64>)
  return
}
// -----
func.func @gemm_mixed_inputs(%ctx: !hip.context, %a: memref<2x4xf16>, %b: memref<4x8xf32>, %y: memref<2x8xf32>) {
  // expected-error @below {{GEMM inputs must have the same dtype}}
  hip.gemm(%ctx) ins(%a, %b : memref<2x4xf16>, memref<4x8xf32>) outs(%y : memref<2x8xf32>)
  return
}
// -----
func.func @gemm_wrong_bias(%ctx: !hip.context, %a: memref<2x4xbf16>, %b: memref<4x8xbf16>, %c: memref<8xbf16>, %y: memref<2x8xf32>) {
  // expected-error @below {{GEMM C must have the output dtype}}
  hip.gemm(%ctx) ins(%a, %b, %c : memref<2x4xbf16>, memref<4x8xbf16>, memref<8xbf16>) outs(%y : memref<2x8xf32>)
  return
}
// -----
func.func @accepted_bf16_score(%ctx: !hip.context, %a: memref<2x4xbf16>, %b: memref<4x8xbf16>, %y: memref<2x8xf32>) {
  hip.matmul(%ctx) ins(%a, %b : memref<2x4xbf16>, memref<4x8xbf16>) outs(%y : memref<2x8xf32>)
  return
}
// -----
func.func @accepted_fp64(%ctx: !hip.context, %a: memref<2x4xf64>, %b: memref<4x8xf64>, %y: memref<2x8xf64>) {
  hip.gemm(%ctx) ins(%a, %b : memref<2x4xf64>, memref<4x8xf64>) outs(%y : memref<2x8xf64>)
  return
}
// -----
func.func @gemm_geglu_valid(%ctx: !hip.context, %a: tensor<?x320xf16>,
                 %w: tensor<320x2560xf16>, %b: tensor<2560xf16>,
                 %e: tensor<?x1280xf16>) -> tensor<?x1280xf16> {
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<?x320xf16>, tensor<320x2560xf16>, tensor<2560xf16>) outs(%e : tensor<?x1280xf16>) : tensor<?x1280xf16>
  return %y : tensor<?x1280xf16>
}
// -----
func.func @gemm_geglu_k_mismatch(%ctx: !hip.context, %a: tensor<8x256xf16>,
                      %w: tensor<320x2560xf16>, %b: tensor<2560xf16>,
                      %e: tensor<8x1280xf16>) -> tensor<8x1280xf16> {
  // expected-error @+1 {{input K 256 differs from weight K 320}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x256xf16>, tensor<320x2560xf16>, tensor<2560xf16>) outs(%e : tensor<8x1280xf16>) : tensor<8x1280xf16>
  return %y : tensor<8x1280xf16>
}
// -----
func.func @gemm_geglu_bias_width(%ctx: !hip.context, %a: tensor<8x320xf16>,
                      %w: tensor<320x2560xf16>, %b: tensor<1280xf16>,
                      %e: tensor<8x1280xf16>) -> tensor<8x1280xf16> {
  // expected-error @+1 {{bias extent 1280 differs from weight columns 2560}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x320xf16>, tensor<320x2560xf16>, tensor<1280xf16>) outs(%e : tensor<8x1280xf16>) : tensor<8x1280xf16>
  return %y : tensor<8x1280xf16>
}
// -----
func.func @gemm_geglu_output_width(%ctx: !hip.context, %a: tensor<8x320xf16>,
                        %w: tensor<320x2560xf16>, %b: tensor<2560xf16>,
                        %e: tensor<8x2560xf16>) -> tensor<8x2560xf16> {
  // expected-error @+1 {{weight columns 2560 must be twice the output's 2560}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x320xf16>, tensor<320x2560xf16>, tensor<2560xf16>) outs(%e : tensor<8x2560xf16>) : tensor<8x2560xf16>
  return %y : tensor<8x2560xf16>
}
// -----
func.func @gemm_geglu_f32(%ctx: !hip.context, %a: tensor<8x320xf32>,
               %w: tensor<320x2560xf32>, %b: tensor<2560xf32>,
               %e: tensor<8x1280xf32>) -> tensor<8x1280xf32> {
  // expected-error @+1 {{supports only f16}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x320xf32>, tensor<320x2560xf32>, tensor<2560xf32>) outs(%e : tensor<8x1280xf32>) : tensor<8x1280xf32>
  return %y : tensor<8x1280xf32>
}
