// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

module {
  func.func @sparse_paged(
      %ctx: !hip.context,
      %q: memref<?x512xf16, 1>,
      %k: memref<?x256xf16, 1>,
      %v: memref<?x256xf16, 1>,
      %kc: memref<?x16x2x128xf16, 1>,
      %vc: memref<?x16x2x128xf16, 1>,
      %cu: memref<?xi32, 1>,
      %past: memref<?xi32, 1>,
      %bt: memref<?x?xi32, 1>,
      %sel: memref<?x64xi32, 1>,
      %counts: memref<?xi32, 1>,
      %out: memref<?x512xf16, 1>,
      %kco: memref<?x16x2x128xf16, 1>,
      %vco: memref<?x16x2x128xf16, 1>) {
    hip.sparse_paged_attention(%ctx)
        ins(%q, %k, %v, %kc, %vc, %cu, %past, %bt, %sel, %counts :
            memref<?x512xf16, 1>, memref<?x256xf16, 1>, memref<?x256xf16, 1>,
            memref<?x16x2x128xf16, 1>, memref<?x16x2x128xf16, 1>,
            memref<?xi32, 1>, memref<?xi32, 1>, memref<?x?xi32, 1>,
            memref<?x64xi32, 1>, memref<?xi32, 1>)
        outs(%out, %kco, %vco : memref<?x512xf16, 1>,
             memref<?x16x2x128xf16, 1>, memref<?x16x2x128xf16, 1>)
        {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.0 : f32}
    // The unset scale is folded to 1 / sqrt(128).
    // CHECK-LABEL: llvm.func @sparse_paged(
    // CHECK: llvm.mlir.constant(0.0883883461 : f32) : f32
    // CHECK: llvm.call @wrap_sparse_paged_attention({{.*}}) : ({{.*}}i64, f32) -> i32
    // CHECK-NOT: hip.sparse_paged_attention
    return
  }
}
