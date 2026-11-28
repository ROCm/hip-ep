// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip-winograd-guard-inputs copies the input of a hip.winograd_conv
// with input_guard_bytes > 0 into a fresh alloc (which hip-pool-allocs later
// pools) unless the input is already backed by an entry-block memref.alloc.
//
// Test cases:
// 1. func_arg      - a function-argument input is copied
// 2. alloc_output  - a graph-output (hip.alloc_output) input is copied
// 3. entry_alloc   - an entry-block alloc, read through a view, is unchanged
// 4. no_guard      - input_guard_bytes = 0 leaves the op untouched
// 5. nested        - a guarded conv outside the entry block is an error
// 6. shared_source - two convs reading one func arg share a single copy
// 7. written_between - a write to the source between two convs forces a
//                      second copy
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-guard-inputs -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @func_arg
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[a-z0-9]+]]: memref<1x16x8x8xf16>,
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1x16x8x8xf16>
// CHECK-NEXT: memref.copy %[[X]], %[[TMP]]
// CHECK-NEXT: hip.winograd_conv(%{{.*}}) ins(%[[TMP]], %{{.*}} :
// CHECK-NEXT: memref.dealloc %[[TMP]]
func.func @func_arg(%ctx: !hip.context, %x: memref<1x16x8x8xf16>,
                    %w: memref<32x16x3x3xf16>, %y: memref<1x32x8x8xf16>) {
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  return
}

// -----

// CHECK-LABEL: func.func @alloc_output
// CHECK: %[[OUT:.*]] = hip.alloc_output
// CHECK: hip.sigmoid
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1x16x8x8xf16>
// CHECK-NEXT: memref.copy %[[OUT]], %[[TMP]]
// CHECK-NEXT: hip.winograd_conv(%{{.*}}) ins(%[[TMP]], %{{.*}} :
func.func @alloc_output(%ctx: !hip.context, %x: memref<1x16x8x8xf16>,
                        %w: memref<32x16x3x3xf16>, %y: memref<1x32x8x8xf16>) {
  %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<1x16x8x8xf16>
  hip.sigmoid(%ctx) ins(%x : memref<1x16x8x8xf16>)
      outs(%out : memref<1x16x8x8xf16>)
  hip.winograd_conv(%ctx) ins(%out, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  return
}

// -----

// CHECK-LABEL: func.func @entry_alloc
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<16x64xf16>
// CHECK: %[[V:.*]] = memref.expand_shape %[[BUF]]
// CHECK-NOT: memref.copy
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[V]], %{{.*}} :
func.func @entry_alloc(%ctx: !hip.context, %x: memref<16x64xf16>,
                       %w: memref<32x16x3x3xf16>, %y: memref<1x32x8x8xf16>) {
  %buf = memref.alloc() : memref<16x64xf16>
  hip.sigmoid(%ctx) ins(%x : memref<16x64xf16>) outs(%buf : memref<16x64xf16>)
  %v = memref.expand_shape %buf [[0, 1], [2, 3]] output_shape [1, 16, 8, 8]
      : memref<16x64xf16> into memref<1x16x8x8xf16>
  hip.winograd_conv(%ctx) ins(%v, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  return
}

// -----

// CHECK-LABEL: func.func @no_guard
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: hip.winograd_conv(%{{.*}}) ins(%arg1, %arg2 :
func.func @no_guard(%ctx: !hip.context, %x: memref<1x16x8x8xf16>,
                    %w: memref<32x16x3x3xf16>, %y: memref<1x32x8x8xf16>) {
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y : memref<1x32x8x8xf16>)
  return
}

// -----

func.func @nested(%ctx: !hip.context, %cond: i1, %x: memref<1x16x8x8xf16>,
                  %w: memref<32x16x3x3xf16>, %y: memref<1x32x8x8xf16>) {
  scf.if %cond {
    // expected-error @+1 {{must be in the function entry block}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                                memref<32x16x3x3xf16>)
        outs(%y : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  }
  return
}

// -----

// CHECK-LABEL: func.func @shared_source
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[a-z0-9]+]]: memref<1x16x8x8xf16>,
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1x16x8x8xf16>
// CHECK-NEXT: memref.copy %[[X]], %[[TMP]]
// CHECK-NEXT: hip.winograd_conv(%{{.*}}) ins(%[[TMP]], %{{.*}} :
// CHECK-NOT: memref.copy
// CHECK-NOT: memref.dealloc
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[TMP]], %{{.*}} :
// CHECK-NEXT: memref.dealloc %[[TMP]]
// CHECK-NEXT: return
func.func @shared_source(%ctx: !hip.context, %x: memref<1x16x8x8xf16>,
                         %w: memref<32x16x3x3xf16>, %y1: memref<1x32x8x8xf16>,
                         %y2: memref<1x32x8x8xf16>) {
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y1 : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y2 : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  return
}

// -----

// CHECK-LABEL: func.func @written_between
// CHECK-COUNT-2: memref.copy
// CHECK-NOT: memref.copy
func.func @written_between(%ctx: !hip.context, %x: memref<1x16x8x8xf16>,
                           %w: memref<32x16x3x3xf16>,
                           %y1: memref<1x32x8x8xf16>,
                           %y2: memref<1x32x8x8xf16>) {
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y1 : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  hip.sigmoid(%ctx) ins(%x : memref<1x16x8x8xf16>)
      outs(%x : memref<1x16x8x8xf16>)
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                              memref<32x16x3x3xf16>)
      outs(%y2 : memref<1x32x8x8xf16>) {input_guard_bytes = 16 : i64}
  return
}
