// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics

// A window of the cache's rows: K - 1 I32 indices.
func.func @window_length(%ctx: !hip.context, %x: memref<1x1x2x16xf32>,
                         %weights: memref<16x4xf32>, %cache: memref<96xf32>,
                         %window: memref<2xi32>, %y: memref<1x1x2x16xf32>,
                         %next: memref<96xf32>) {
  // expected-error @+1 {{requires a window of K - 1 I32 rows}}
  hip.ssm_conv_ggml_cache(%ctx) ins(%x, %weights, %cache : memref<1x1x2x16xf32>, memref<16x4xf32>, memref<96xf32>)
      window(%window : memref<2xi32>)
      outs(%y, %next : memref<1x1x2x16xf32>, memref<96xf32>) {kernel_size = 4 : i64}
  return
}

// -----

// The cache's rows: at least K - 1 of C values.
func.func @window_cache_rows(%ctx: !hip.context, %x: memref<1x1x2x16xf32>,
                             %weights: memref<16x4xf32>, %cache: memref<40xf32>,
                             %window: memref<3xi32>, %y: memref<1x1x2x16xf32>,
                             %next: memref<40xf32>) {
  // expected-error @+1 {{requires a cache of rows of C values, at least K - 1, written back as the same type}}
  hip.ssm_conv_ggml_cache(%ctx) ins(%x, %weights, %cache : memref<1x1x2x16xf32>, memref<16x4xf32>, memref<40xf32>)
      window(%window : memref<3xi32>)
      outs(%y, %next : memref<1x1x2x16xf32>, memref<40xf32>) {kernel_size = 4 : i64}
  return
}
