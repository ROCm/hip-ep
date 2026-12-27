// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Combined-pass test: hip-promote-strided-operands followed by
// hip-winograd-guard-inputs with nonzero input_guard_bytes.

// RUN: hip-mlir-opt --hip-promote-strided-operands --hip-winograd-guard-inputs %s | FileCheck %s

// Both arms of the select (pool-backed alias and promoted temp alloc) are
// pool-backed, so hip-winograd-guard-inputs must not add an extra copy.
// CHECK-LABEL: func.func @pool_backed_select_not_recopied
// CHECK:         %[[SRC:.*]] = memref.alloc() : memref<2x16x8x8xf16>
// CHECK:         %[[SV:.*]] = memref.subview %[[SRC]]
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x16x8x8xf16>
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous %[[SV]]
// CHECK:         scf.if
// CHECK-NEXT:      memref.copy %[[SV]], %[[TMP]]
// CHECK:         %[[ALIAS:.*]] = hip.contiguous_alias %[[SV]]
// CHECK:         %[[IN:.*]] = arith.select %[[DENSE]], %[[ALIAS]], %[[TMP]]
// CHECK-NOT:     memref.copy
// CHECK:         hip.winograd_conv(%{{.*}}) ins(%[[IN]], %{{.*}} :
func.func @pool_backed_select_not_recopied(
    %ctx: !hip.context,
    %w: memref<32x16x3x3xf16>,
    %y: memref<1x32x8x8xf16>) {
  %src = memref.alloc() : memref<2x16x8x8xf16>
  %sv = memref.subview %src[1, 0, 0, 0][1, 16, 8, 8][1, 1, 1, 1]
      : memref<2x16x8x8xf16>
        to memref<1x16x8x8xf16, strided<[1024, 64, 8, 1], offset: 1024>>
  hip.winograd_conv(%ctx)
      ins(%sv, %w : memref<1x16x8x8xf16, strided<[1024, 64, 8, 1], offset: 1024>>,
          memref<32x16x3x3xf16>)
      outs(%y : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  memref.dealloc %src : memref<2x16x8x8xf16>
  return
}

// An argument is not pool-backed, so reading it in place would only move the
// copy into hip-winograd-guard-inputs. The promoted copy serves as the pooled
// input, and the pair of passes makes exactly one copy.
// CHECK-LABEL: func.func @arg_input_copied_once
// CHECK-NOT:     hip.is_contiguous
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x16x8x8xf16>
// CHECK-NEXT:    memref.copy %[[SV]], %[[TMP]]
// CHECK-NOT:     memref.copy
// CHECK:         hip.winograd_conv(%{{.*}}) ins(%[[TMP]], %{{.*}} :
func.func @arg_input_copied_once(
    %ctx: !hip.context,
    %src: memref<2x16x8x8xf16>,
    %w: memref<32x16x3x3xf16>) {
  %y = memref.alloc() : memref<1x32x8x8xf16>
  %sv = memref.subview %src[1, 0, 0, 0][1, 16, 8, 8][1, 1, 1, 1]
      : memref<2x16x8x8xf16>
        to memref<1x16x8x8xf16, strided<[1024, 64, 8, 1], offset: 1024>>
  hip.winograd_conv(%ctx)
      ins(%sv, %w : memref<1x16x8x8xf16, strided<[1024, 64, 8, 1], offset: 1024>>,
          memref<32x16x3x3xf16>)
      outs(%y : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  return
}
