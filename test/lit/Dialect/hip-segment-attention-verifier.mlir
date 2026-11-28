// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.segment_attention takes query / output [Sq, H, D] and key / value
// [H, Skv, D] in f16, with i64 id vectors as long as their sequences. The
// kernel indexes all of them unchecked, so statically known mismatches are
// rejected here; dynamic extents are left to the runtime check.
//
// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @valid
// CHECK:         hip.segment_attention
func.func @valid(%ctx: !hip.context, %q: memref<?x16x72xf16, 1>, %k: memref<16x?x72xf16, 1>,
                 %v: memref<16x?x72xf16, 1>, %ids: memref<?xi64, 1>, %out: memref<?x16x72xf16, 1>) {
  hip.segment_attention(%ctx) ins(%q, %k, %v, %ids, %ids : memref<?x16x72xf16, 1>,
      memref<16x?x72xf16, 1>, memref<16x?x72xf16, 1>, memref<?xi64, 1>, memref<?xi64, 1>)
      outs(%out : memref<?x16x72xf16, 1>) {scale = 1.178590e-01 : f32}
  return
}

// -----

func.func @heads_mismatch(%ctx: !hip.context, %q: memref<8x2x16xf16, 1>, %k: memref<3x8x16xf16, 1>,
                          %v: memref<3x8x16xf16, 1>, %ids: memref<8xi64, 1>, %out: memref<8x2x16xf16, 1>) {
  // expected-error @+1 {{query heads (axis 1) must match key heads (axis 0)}}
  hip.segment_attention(%ctx) ins(%q, %k, %v, %ids, %ids : memref<8x2x16xf16, 1>,
      memref<3x8x16xf16, 1>, memref<3x8x16xf16, 1>, memref<8xi64, 1>, memref<8xi64, 1>)
      outs(%out : memref<8x2x16xf16, 1>) {scale = 2.500000e-01 : f32}
  return
}

// -----

func.func @ids_length(%ctx: !hip.context, %q: memref<8x2x16xf16, 1>, %k: memref<2x8x16xf16, 1>,
                      %v: memref<2x8x16xf16, 1>, %qids: memref<7xi64, 1>, %kids: memref<8xi64, 1>,
                      %out: memref<8x2x16xf16, 1>) {
  // expected-error @+1 {{id vector of length 7 does not match its sequence of 8}}
  hip.segment_attention(%ctx) ins(%q, %k, %v, %qids, %kids : memref<8x2x16xf16, 1>,
      memref<2x8x16xf16, 1>, memref<2x8x16xf16, 1>, memref<7xi64, 1>, memref<8xi64, 1>)
      outs(%out : memref<8x2x16xf16, 1>) {scale = 2.500000e-01 : f32}
  return
}

// -----

func.func @f32(%ctx: !hip.context, %q: memref<8x2x16xf32, 1>, %k: memref<2x8x16xf32, 1>,
               %v: memref<2x8x16xf32, 1>, %ids: memref<8xi64, 1>, %out: memref<8x2x16xf32, 1>) {
  // expected-error @+1 {{query, key, value and output must be rank-3 f16}}
  hip.segment_attention(%ctx) ins(%q, %k, %v, %ids, %ids : memref<8x2x16xf32, 1>,
      memref<2x8x16xf32, 1>, memref<2x8x16xf32, 1>, memref<8xi64, 1>, memref<8xi64, 1>)
      outs(%out : memref<8x2x16xf32, 1>) {scale = 2.500000e-01 : f32}
  return
}
