// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// hip.geglu lowers to one wrap_geglu call with the flattened leading extent,
// output trailing extent, and runtime data-type code (f32=0, f16=1).
// hip.gemm_geglu lowers to one wrap_gemm_geglu call with the four buffer
// pointers, and M, K, H taken from the input and output.

module {
  func.func @geglu_static_f16(
      %ctx: !hip.context,
      %input: memref<2x16x64xf16, 1>,
      %output: memref<2x16x32xf16, 1>) {
    // CHECK-LABEL: llvm.func @geglu_static_f16
    // CHECK-DAG: llvm.mlir.constant(2 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(16 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(32 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(1 : i64) : i64
    // CHECK: llvm.call @wrap_geglu({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.geglu(%ctx) ins(%input : memref<2x16x64xf16, 1>)
                    outs(%output : memref<2x16x32xf16, 1>)
    return
  }

  func.func @geglu_dynamic_f32(
      %ctx: !hip.context,
      %input: memref<?x256xf32, 1>,
      %output: memref<?x128xf32, 1>) {
    // CHECK-LABEL: llvm.func @geglu_dynamic_f32
    // CHECK-DAG: llvm.extractvalue %{{.*}}[3, 0]
    // CHECK-DAG: llvm.mlir.constant(128 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(0 : i64) : i64
    // CHECK: llvm.call @wrap_geglu({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.geglu(%ctx) ins(%input : memref<?x256xf32, 1>)
                    outs(%output : memref<?x128xf32, 1>)
    return
  }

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
    // CHECK: llvm.call @wrap_gemm_geglu({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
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
    // CHECK: llvm.call @wrap_gemm_geglu({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.gemm_geglu(%ctx) ins(%input, %weight, %bias : memref<?x640xf16, 1>,
                             memref<640x5120xf16, 1>, memref<5120xf16, 1>)
                         outs(%output : memref<?x2560xf16, 1>)
    return
  }
}
