// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// hip.gemm_geglu lowers to one wrap_gemm_geglu call with its op-state slot,
// the four buffer pointers, and M, K, H taken from the input and output.

module {
  func.func @gemm_geglu_static(
      %ctx: !hip.context,
      %input: memref<8192x320xf16, 1>,
      %weight: memref<320x2560xf16, 1>,
      %bias: memref<2560xf16, 1>,
      %output: memref<8192x1280xf16, 1>) {
    // CHECK-LABEL: llvm.func @gemm_geglu_static
    // CHECK-DAG: llvm.mlir.constant(8192 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(320 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(1280 : i64) : i64
    // CHECK: llvm.call @wrap_gemm_geglu({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.gemm_geglu(%ctx) ins(%input, %weight, %bias : memref<8192x320xf16, 1>,
                             memref<320x2560xf16, 1>, memref<2560xf16, 1>)
                         outs(%output : memref<8192x1280xf16, 1>)
    return
  }

  func.func @gemm_geglu_dynamic_rows(
      %ctx: !hip.context,
      %input: memref<?x640xf16, 1>,
      %weight: memref<640x5120xf16, 1>,
      %bias: memref<5120xf16, 1>,
      %output: memref<?x2560xf16, 1>) {
    // CHECK-LABEL: llvm.func @gemm_geglu_dynamic_rows
    // CHECK-DAG: llvm.extractvalue %{{.*}}[3, 0]
    // CHECK-DAG: llvm.mlir.constant(640 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(2560 : i64) : i64
    // CHECK: llvm.call @wrap_gemm_geglu({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.gemm_geglu(%ctx) ins(%input, %weight, %bias : memref<?x640xf16, 1>,
                             memref<640x5120xf16, 1>, memref<5120xf16, 1>)
                         outs(%output : memref<?x2560xf16, 1>)
    return
  }
}
