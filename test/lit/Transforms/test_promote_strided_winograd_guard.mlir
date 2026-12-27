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

// When the alias arm comes from a non-pool-backed function argument,
// hip-winograd-guard-inputs must still guard it with a pooled copy.
// CHECK-LABEL: func.func @arg_backed_select_still_guarded
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous
// CHECK:         scf.if
// CHECK-NEXT:      memref.copy
// CHECK:         %[[IN:.*]] = arith.select %[[DENSE]],
// CHECK:         %[[GUARD:.*]] = memref.alloc() : memref<1x16x8x8xf16>
// CHECK-NEXT:    memref.copy %[[IN]], %[[GUARD]]
// CHECK-NEXT:    hip.winograd_conv(%{{.*}}) ins(%[[GUARD]], %{{.*}} :
func.func @arg_backed_select_still_guarded(
    %ctx: !hip.context,
    %src: memref<2x16x8x8xf16>,
    %w: memref<32x16x3x3xf16>,
    %y: memref<1x32x8x8xf16>) {
  %sv = memref.subview %src[1, 0, 0, 0][1, 16, 8, 8][1, 1, 1, 1]
      : memref<2x16x8x8xf16>
        to memref<1x16x8x8xf16, strided<[1024, 64, 8, 1], offset: 1024>>
  hip.winograd_conv(%ctx)
      ins(%sv, %w : memref<1x16x8x8xf16, strided<[1024, 64, 8, 1], offset: 1024>>,
          memref<32x16x3x3xf16>)
      outs(%y : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  return
}
