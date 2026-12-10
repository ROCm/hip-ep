// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --convert-hip-to-llvm | FileCheck %s

module {
  // Keep runtime dispatch: aliased model bindings retain optimized controls,
  // while distinct outputs use the wrapper's cache-copy fallback.
  // CHECK-LABEL: llvm.func @separate_f16_runtime_binding
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.call @wrap_paged_attention_separate(
  // CHECK-NOT: llvm.call @wrap_paged_attention_generic(
  // CHECK: llvm.return
  func.func @separate_f16_runtime_binding(
      %ctx: !hip.context, %q: memref<2x256xf16, 1>,
      %k: memref<2x256xf16, 1>, %v: memref<2x256xf16, 1>,
      %kc: memref<1x256x1x256xf16, 1>, %vc: memref<1x256x1x256xf16, 1>,
      %cu: memref<?xi32, 1>, %past: memref<?xi32, 1>,
      %table: memref<?x1xi32, 1>, %out: memref<2x256xf16, 1>,
      %kco: memref<1x256x1x256xf16, 1>,
      %vco: memref<1x256x1x256xf16, 1>) {
    "hip.paged_attention_separate"(%ctx, %q, %k, %v, %kc, %vc, %cu,
                                  %past, %table, %out, %kco, %vco)
        {num_heads = 1 : i64, kv_num_heads = 1 : i64,
         scale = 6.250000e-02 : f32}
        : (!hip.context, memref<2x256xf16, 1>, memref<2x256xf16, 1>,
           memref<2x256xf16, 1>, memref<1x256x1x256xf16, 1>,
           memref<1x256x1x256xf16, 1>, memref<?xi32, 1>,
           memref<?xi32, 1>, memref<?x1xi32, 1>, memref<2x256xf16, 1>,
           memref<1x256x1x256xf16, 1>, memref<1x256x1x256xf16, 1>) -> ()
    return
  }
}

// -----

module {
  // CHECK-LABEL: llvm.func @separate_f16_proven_alias
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.call @wrap_paged_attention_separate(
  // CHECK-NOT: llvm.call @wrap_paged_attention_generic(
  // CHECK: llvm.return
  func.func @separate_f16_proven_alias(
      %ctx: !hip.context, %q: memref<2x256xf16, 1>,
      %k: memref<2x256xf16, 1>, %v: memref<2x256xf16, 1>,
      %kc: memref<1x256x1x256xf16, 1>, %vc: memref<1x256x1x256xf16, 1>,
      %cu: memref<2xi32, 1>, %past: memref<1xi32, 1>,
      %table: memref<1x1xi32, 1>, %out: memref<2x256xf16, 1>) {
    "hip.paged_attention_separate"(%ctx, %q, %k, %v, %kc, %vc, %cu,
                                  %past, %table, %out, %kc, %vc)
        {num_heads = 1 : i64, kv_num_heads = 1 : i64,
         scale = 6.250000e-02 : f32}
        : (!hip.context, memref<2x256xf16, 1>, memref<2x256xf16, 1>,
           memref<2x256xf16, 1>, memref<1x256x1x256xf16, 1>,
           memref<1x256x1x256xf16, 1>, memref<2xi32, 1>,
           memref<1xi32, 1>, memref<1x1xi32, 1>, memref<2x256xf16, 1>,
           memref<1x256x1x256xf16, 1>, memref<1x256x1x256xf16, 1>) -> ()
    return
  }
}

// -----

module {
  // The generic runtime is f16-only. Preserve the local FP32-query/FP16-cache
  // path and its runtime validation instead of silently reinterpreting it.
  // CHECK-LABEL: llvm.func @separate_f32
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.call @wrap_paged_attention_separate(
  // CHECK-NOT: llvm.call @wrap_paged_attention_generic(
  // CHECK: llvm.return
  func.func @separate_f32(
      %ctx: !hip.context, %q: memref<2x256xf32, 1>,
      %k: memref<2x256xf32, 1>, %v: memref<2x256xf32, 1>,
      %kc: memref<1x256x1x256xf16, 1>, %vc: memref<1x256x1x256xf16, 1>,
      %cu: memref<2xi32, 1>, %past: memref<1xi32, 1>,
      %table: memref<1x1xi32, 1>, %out: memref<2x256xf32, 1>,
      %kco: memref<1x256x1x256xf16, 1>,
      %vco: memref<1x256x1x256xf16, 1>) {
    "hip.paged_attention_separate"(%ctx, %q, %k, %v, %kc, %vc, %cu,
                                  %past, %table, %out, %kco, %vco)
        {num_heads = 1 : i64, kv_num_heads = 1 : i64,
         scale = 6.250000e-02 : f32}
        : (!hip.context, memref<2x256xf32, 1>, memref<2x256xf32, 1>,
           memref<2x256xf32, 1>, memref<1x256x1x256xf16, 1>,
           memref<1x256x1x256xf16, 1>, memref<2xi32, 1>,
           memref<1xi32, 1>, memref<1x1xi32, 1>, memref<2x256xf32, 1>,
           memref<1x256x1x256xf16, 1>, memref<1x256x1x256xf16, 1>) -> ()
    return
  }
}
