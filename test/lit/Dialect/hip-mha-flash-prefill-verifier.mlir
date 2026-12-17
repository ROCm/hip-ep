// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.mha_flash_prefill's verifier: a valid op round-trips; strided operands,
// keys of other tokens, a width past 256 and a non-positive scale are refused.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @valid
// CHECK: hip.mha_flash_prefill
func.func @valid(%ctx: !hip.context, %q: memref<1x?x16x72xf16>,
                 %k: memref<1x16x?x72xf16>, %v: memref<1x16x?x72xf16>,
                 %o: memref<1x?x16x72xf16>) {
  hip.mha_flash_prefill(%ctx) ins(%q, %k, %v : memref<1x?x16x72xf16>,
                                  memref<1x16x?x72xf16>, memref<1x16x?x72xf16>)
                              outs(%o : memref<1x?x16x72xf16>) {scale = 0.117851131 : f32}
  return
}

// -----

func.func @strided_key(%ctx: !hip.context, %q: memref<1x4x2x72xf16>,
                       %k: memref<1x2x4x72xf16, strided<[1152, 576, 144, 1]>>,
                       %v: memref<1x2x4x72xf16>, %o: memref<1x4x2x72xf16>) {
  // expected-error @+1 {{requires packed (identity-layout) operands}}
  hip.mha_flash_prefill(%ctx) ins(%q, %k, %v : memref<1x4x2x72xf16>,
                                  memref<1x2x4x72xf16, strided<[1152, 576, 144, 1]>>, memref<1x2x4x72xf16>)
                              outs(%o : memref<1x4x2x72xf16>) {scale = 0.117851131 : f32}
  return
}

// -----

func.func @other_tokens(%ctx: !hip.context, %q: memref<1x4x2x72xf16>,
                        %k: memref<1x2x8x72xf16>, %v: memref<1x2x8x72xf16>,
                        %o: memref<1x4x2x72xf16>) {
  // expected-error @+1 {{requires [B, N, S, D] keys and values of the query's batch, heads, tokens and width}}
  hip.mha_flash_prefill(%ctx) ins(%q, %k, %v : memref<1x4x2x72xf16>,
                                  memref<1x2x8x72xf16>, memref<1x2x8x72xf16>)
                              outs(%o : memref<1x4x2x72xf16>) {scale = 0.117851131 : f32}
  return
}

// -----

func.func @too_wide(%ctx: !hip.context, %q: memref<1x4x2x264xf16>,
                    %k: memref<1x2x4x264xf16>, %v: memref<1x2x4x264xf16>,
                    %o: memref<1x4x2x264xf16>) {
  // expected-error @+1 {{requires static query heads and a head width whose multiple of 16 is at most 256}}
  hip.mha_flash_prefill(%ctx) ins(%q, %k, %v : memref<1x4x2x264xf16>,
                                  memref<1x2x4x264xf16>, memref<1x2x4x264xf16>)
                              outs(%o : memref<1x4x2x264xf16>) {scale = 0.0625 : f32}
  return
}

// -----

func.func @negative_scale(%ctx: !hip.context, %q: memref<1x4x2x72xf16>,
                          %k: memref<1x2x4x72xf16>, %v: memref<1x2x4x72xf16>,
                          %o: memref<1x4x2x72xf16>) {
  // expected-error @+1 {{requires a finite positive scale}}
  hip.mha_flash_prefill(%ctx) ins(%q, %k, %v : memref<1x4x2x72xf16>,
                                  memref<1x2x4x72xf16>, memref<1x2x4x72xf16>)
                              outs(%o : memref<1x4x2x72xf16>) {scale = -1.0 : f32}
  return
}
