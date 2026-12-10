// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// hip.geglu lowers to one wrap_geglu call with the flattened leading extent,
// output trailing extent, and runtime data-type code (f32=0, f16=1).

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
}
