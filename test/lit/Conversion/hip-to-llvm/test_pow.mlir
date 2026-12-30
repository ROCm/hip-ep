// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  func.func @pow_static(
      %ctx: !hip.context,
      %input: memref<4x8xf32, 1>,
      %output: memref<4x8xf32, 1>) {
    // CHECK-LABEL: llvm.func @pow_static
    // CHECK: llvm.mlir.constant(2.200000e+00 : f64) : f64
    // CHECK: llvm.call @wrap_pow({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f64) -> i32
    hip.pow(%ctx) ins(%input : memref<4x8xf32, 1>)
                  outs(%output : memref<4x8xf32, 1>)
                  {exponent = 2.2 : f64}
    return
  }

  func.func @pow_dynamic_f16(
      %ctx: !hip.context,
      %input: memref<?x?xf16, 1>,
      %output: memref<?x?xf16, 1>) {
    // CHECK-LABEL: llvm.func @pow_dynamic_f16
    // CHECK-DAG: llvm.extractvalue %{{.*}}[3, 0]
    // CHECK-DAG: llvm.extractvalue %{{.*}}[3, 1]
    // CHECK: llvm.call @wrap_pow({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f64) -> i32
    hip.pow(%ctx) ins(%input : memref<?x?xf16, 1>)
                  outs(%output : memref<?x?xf16, 1>)
                  {exponent = 0.25 : f64}
    return
  }

  func.func @pow_scalar_base(
      %ctx: !hip.context,
      %exponent: memref<4x8xf32, 1>,
      %output: memref<4x8xf32, 1>) {
    // CHECK-LABEL: llvm.func @pow_scalar_base
    // CHECK: llvm.mlir.constant(1.000000e+04 : f64) : f64
    // CHECK: llvm.call @wrap_pow_scalar_base({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f64) -> i32
    hip.pow_scalar_base(%ctx) ins(%exponent : memref<4x8xf32, 1>)
                              outs(%output : memref<4x8xf32, 1>)
                              {base = 1.0e4 : f64}
    return
  }

  func.func @pow_scalar_base_dynamic_f16(
      %ctx: !hip.context,
      %exponent: memref<?xf16, 1>,
      %output: memref<?xf16, 1>) {
    // CHECK-LABEL: llvm.func @pow_scalar_base_dynamic_f16
    // CHECK: llvm.extractvalue %{{.*}}[3, 0]
    // CHECK: llvm.call @wrap_pow_scalar_base({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f64) -> i32
    hip.pow_scalar_base(%ctx) ins(%exponent : memref<?xf16, 1>)
                              outs(%output : memref<?xf16, 1>)
                              {base = 10.0 : f64}
    return
  }

  // The runtime picks the kernel by the data type code: 2 is bf16, 6 is f64.
  func.func @pow_scalar_base_bf16(
      %ctx: !hip.context,
      %exponent: memref<5xbf16, 1>,
      %output: memref<5xbf16, 1>) {
    // CHECK-LABEL: llvm.func @pow_scalar_base_bf16
    // CHECK: %[[TYPE:.*]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK: llvm.call @wrap_pow_scalar_base({{.*}}, %[[TYPE]], %{{[^,]*}})
    hip.pow_scalar_base(%ctx) ins(%exponent : memref<5xbf16, 1>)
                              outs(%output : memref<5xbf16, 1>)
                              {base = 10.0 : f64}
    return
  }

  // The base stays f64: 1.00000001 would round to 1.0 in f32.
  func.func @pow_scalar_base_f64(
      %ctx: !hip.context,
      %exponent: memref<5xf64, 1>,
      %output: memref<5xf64, 1>) {
    // CHECK-LABEL: llvm.func @pow_scalar_base_f64
    // CHECK: %[[TYPE:.*]] = llvm.mlir.constant(6 : i64) : i64
    // CHECK: %[[BASE:.*]] = llvm.mlir.constant(1.00000000{{[0-9]+}} : f64) : f64
    // CHECK: llvm.call @wrap_pow_scalar_base({{.*}}, %[[TYPE]], %[[BASE]])
    hip.pow_scalar_base(%ctx) ins(%exponent : memref<5xf64, 1>)
                              outs(%output : memref<5xf64, 1>)
                              {base = 1.00000001 : f64}
    return
  }
}
