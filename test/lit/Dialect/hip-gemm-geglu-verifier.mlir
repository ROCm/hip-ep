// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @valid
// CHECK: hip.gemm_geglu
func.func @valid(%ctx: !hip.context, %a: tensor<?x320xf16>,
                 %w: tensor<320x2560xf16>, %b: tensor<2560xf16>,
                 %e: tensor<?x1280xf16>) -> tensor<?x1280xf16> {
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<?x320xf16>, tensor<320x2560xf16>, tensor<2560xf16>) outs(%e : tensor<?x1280xf16>) : tensor<?x1280xf16>
  return %y : tensor<?x1280xf16>
}

// -----

func.func @k_mismatch(%ctx: !hip.context, %a: tensor<8x256xf16>,
                      %w: tensor<320x2560xf16>, %b: tensor<2560xf16>,
                      %e: tensor<8x1280xf16>) -> tensor<8x1280xf16> {
  // expected-error @+1 {{input K 256 differs from weight K 320}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x256xf16>, tensor<320x2560xf16>, tensor<2560xf16>) outs(%e : tensor<8x1280xf16>) : tensor<8x1280xf16>
  return %y : tensor<8x1280xf16>
}

// -----

func.func @bias_width(%ctx: !hip.context, %a: tensor<8x320xf16>,
                      %w: tensor<320x2560xf16>, %b: tensor<1280xf16>,
                      %e: tensor<8x1280xf16>) -> tensor<8x1280xf16> {
  // expected-error @+1 {{bias extent 1280 differs from weight columns 2560}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x320xf16>, tensor<320x2560xf16>, tensor<1280xf16>) outs(%e : tensor<8x1280xf16>) : tensor<8x1280xf16>
  return %y : tensor<8x1280xf16>
}

// -----

func.func @output_width(%ctx: !hip.context, %a: tensor<8x320xf16>,
                        %w: tensor<320x2560xf16>, %b: tensor<2560xf16>,
                        %e: tensor<8x2560xf16>) -> tensor<8x2560xf16> {
  // expected-error @+1 {{weight columns 2560 must be twice the output's 2560}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x320xf16>, tensor<320x2560xf16>, tensor<2560xf16>) outs(%e : tensor<8x2560xf16>) : tensor<8x2560xf16>
  return %y : tensor<8x2560xf16>
}

// -----

func.func @f32(%ctx: !hip.context, %a: tensor<8x320xf32>,
               %w: tensor<320x2560xf32>, %b: tensor<2560xf32>,
               %e: tensor<8x1280xf32>) -> tensor<8x1280xf32> {
  // expected-error @+1 {{supports only f16}}
  %y = hip.gemm_geglu(%ctx) ins(%a, %w, %b : tensor<8x320xf32>, tensor<320x2560xf32>, tensor<2560xf32>) outs(%e : tensor<8x1280xf32>) : tensor<8x1280xf32>
  return %y : tensor<8x1280xf32>
}
