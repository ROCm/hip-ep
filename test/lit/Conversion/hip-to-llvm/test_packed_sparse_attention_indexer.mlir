// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

module {
  func.func @packed_sai(
      %ctx: !hip.context,
      %q: memref<?x512xf16, 1>,
      %k: memref<?x128xf16, 1>,
      %qw: memref<128xf16, 1>,
      %kw: memref<128xf16, 1>,
      %cos: memref<?x?x64xf16, 1>,
      %sin: memref<?x?x64xf16, 1>,
      %cu: memref<?xi32, 1>,
      %past: memref<?xi32, 1>,
      %state: memref<?x262144x128xf16, 1>,
      %buf: memref<?x7x128xf16, 1>,
      %lens: memref<?x2xi32, 1>,
      %sel: memref<?x2051xi32, 1>,
      %counts: memref<?xi32, 1>,
      %pstate: memref<?x262144x128xf16, 1>,
      %pbuf: memref<?x7x128xf16, 1>,
      %plens: memref<?x2xi32, 1>) {
    hip.packed_sparse_attention_indexer(%ctx)
        ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
            memref<?x512xf16, 1>, memref<128xf16, 1>,
            memref<128xf16, 1>, memref<?x?x64xf16, 1>, memref<?x?x64xf16, 1>,
            memref<?xi32, 1>, memref<?xi32, 1>,
            memref<?x262144x128xf16, 1>, memref<?x7x128xf16, 1>,
            memref<?x2xi32, 1>)
        key(%k : memref<?x128xf16, 1>)
        outs(%sel, %counts, %pstate, %pbuf, %plens :
            memref<?x2051xi32, 1>, memref<?xi32, 1>,
            memref<?x262144x128xf16, 1>, memref<?x7x128xf16, 1>,
            memref<?x2xi32, 1>)
        {compress_ratio = 4 : i64, token_budget = 2048 : i64,
         epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
    // CHECK-LABEL: llvm.func @packed_sai(
    // CHECK: %[[T:.*]] = llvm.extractvalue %{{.*}}[3, 0] : !llvm.struct<(ptr<1>, ptr<1>, i64, array<2 x i64>, array<2 x i64>)>
    // CHECK: %[[B:.*]] = llvm.extractvalue %{{.*}}[3, 0] : !llvm.struct<(ptr<1>, ptr<1>, i64, array<3 x i64>, array<3 x i64>)>
    // CHECK-NEXT: %[[N:.*]] = llvm.mlir.constant(4 : i64) : i64
    // CHECK-NEXT: %[[D:.*]] = llvm.mlir.constant(128 : i64) : i64
    // CHECK-NEXT: %[[PACKED:.*]] = llvm.mlir.constant(0 : i64) : i64
    // CHECK-NEXT: %[[R:.*]] = llvm.mlir.constant(64 : i64) : i64
    // CHECK: %[[RATIO:.*]] = llvm.mlir.constant(4 : i64) : i64
    // CHECK-NEXT: %[[BUDGET:.*]] = llvm.mlir.constant(2048 : i64) : i64
    // CHECK-NEXT: %[[ELEM:.*]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK-NEXT: %[[EPS:.*]] = llvm.mlir.constant(9.99999997E-7 : f32) : f32
    // CHECK-NEXT: %[[SCALE:.*]] = llvm.mlir.constant(0.0883883461 : f32) : f32
    // CHECK-NEXT: llvm.call @wrap_packed_sparse_attention_indexer(%arg0, {{.*}}%[[T]], %[[B]], %[[N]], %[[D]], %[[PACKED]], %[[R]], {{.*}}%[[RATIO]], %[[BUDGET]], %[[ELEM]], %[[EPS]], %[[SCALE]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, f32) -> i32
    return
  }

  // Packed query/key projection, a shared rank 2 rotary table and f32.
  func.func @packed_sai_packed_key(
      %ctx: !hip.context,
      %qk: memref<4x640xf32, 1>,
      %qw: memref<128xf32, 1>,
      %kw: memref<128xf32, 1>,
      %cos: memref<64x32xf32, 1>,
      %sin: memref<64x32xf32, 1>,
      %cu: memref<3xi32, 1>,
      %past: memref<2xi32, 1>,
      %state: memref<2x512x128xf32, 1>,
      %buf: memref<2x15x128xf32, 1>,
      %lens: memref<2x2xi32, 1>,
      %sel: memref<4x71xi32, 1>,
      %counts: memref<4xi32, 1>,
      %pstate: memref<2x512x128xf32, 1>,
      %pbuf: memref<2x15x128xf32, 1>,
      %plens: memref<2x2xi32, 1>) {
    hip.packed_sparse_attention_indexer(%ctx)
        ins(%qk, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
            memref<4x640xf32, 1>, memref<128xf32, 1>, memref<128xf32, 1>,
            memref<64x32xf32, 1>, memref<64x32xf32, 1>, memref<3xi32, 1>,
            memref<2xi32, 1>, memref<2x512x128xf32, 1>,
            memref<2x15x128xf32, 1>, memref<2x2xi32, 1>)
        outs(%sel, %counts, %pstate, %pbuf, %plens :
            memref<4x71xi32, 1>, memref<4xi32, 1>, memref<2x512x128xf32, 1>,
            memref<2x15x128xf32, 1>, memref<2x2xi32, 1>)
        {compress_ratio = 8 : i64, token_budget = 64 : i64,
         epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
    // CHECK-LABEL: llvm.func @packed_sai_packed_key(
    // CHECK: %[[NOKEY:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: %[[T:.*]] = llvm.mlir.constant(4 : i64) : i64
    // CHECK-NEXT: %[[B:.*]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK-NEXT: %[[N:.*]] = llvm.mlir.constant(4 : i64) : i64
    // CHECK-NEXT: %[[D:.*]] = llvm.mlir.constant(128 : i64) : i64
    // CHECK-NEXT: %[[PACKED:.*]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK-NEXT: %[[R:.*]] = llvm.mlir.constant(32 : i64) : i64
    // CHECK: %[[RATIO:.*]] = llvm.mlir.constant(8 : i64) : i64
    // CHECK-NEXT: %[[BUDGET:.*]] = llvm.mlir.constant(64 : i64) : i64
    // CHECK-NEXT: %[[ELEM:.*]] = llvm.mlir.constant(4 : i64) : i64
    // CHECK-NEXT: %[[EPS:.*]] = llvm.mlir.constant(9.99999997E-7 : f32) : f32
    // CHECK-NEXT: %[[SCALE:.*]] = llvm.mlir.constant(0.0883883461 : f32) : f32
    // CHECK-NEXT: llvm.call @wrap_packed_sparse_attention_indexer(%arg0, {{.*}}%[[NOKEY]], {{.*}}%[[T]], %[[B]], %[[N]], %[[D]], %[[PACKED]], %[[R]], {{.*}}%[[RATIO]], %[[BUDGET]], %[[ELEM]], %[[EPS]], %[[SCALE]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, f32) -> i32
    return
  }
}
