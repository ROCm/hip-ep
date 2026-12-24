// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// A hip.matmul by a dense weight - a constant B, or an f16 or bf16 B by f32
// A - calls wrap_dense_weight_matmul with wrap_hipblasLtMatmul's arguments
// and then A's and B's data types (HIPDNN_EP_DATATYPE_*: f32 0, f16 1,
// bf16 2) and whether B is constant. Neither attribute nor mixed types, the
// call is wrap_hipblasLtMatmul's as before (test_matmul.mlir).

// A constant f32 weight, one matrix: transA 0, transB 1, f32 by f32,
// constant_b 1.
// CHECK-LABEL: llvm.func @constant_f32(
// CHECK: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT: llvm.call @wrap_dense_weight_matmul({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
// CHECK-NOT: wrap_hipblasLtMatmul
func.func @constant_f32(%ctx: !hip.context, %x: memref<1x1x3x64xf32, 1>,
                        %w: memref<1x1x8x64xf32, 1>,
                        %y: memref<1x1x3x8xf32, 1>) {
  hip.matmul(%ctx) ins(%x, %w : memref<1x1x3x64xf32, 1>, memref<1x1x8x64xf32, 1>)
      outs(%y : memref<1x1x3x8xf32, 1>) {transB = 1 : i64, constant_b}
  return
}

// A bf16 weight that is not constant: mixed types alone take the dense call,
// constant_b 0.
// CHECK-LABEL: llvm.func @bf16_weight(
// CHECK: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(2 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.call @wrap_dense_weight_matmul
func.func @bf16_weight(%ctx: !hip.context, %x: memref<1x1x3x64xf32, 1>,
                       %w: memref<1x1x8x64xbf16, 1>,
                       %y: memref<1x1x3x8xf32, 1>) {
  hip.matmul(%ctx) ins(%x, %w : memref<1x1x3x64xf32, 1>, memref<1x1x8x64xbf16, 1>)
      outs(%y : memref<1x1x3x8xf32, 1>) {transB = 1 : i64}
  return
}

// CHECK-LABEL: llvm.func @scaled_bias(
// CHECK: llvm.call @wrap_scaled_matmul_bias(
// CHECK-NOT: llvm.call
// CHECK: llvm.return
func.func @scaled_bias(%ctx: !hip.context, %input: memref<64x32xf32, 1>,
                       %weight: memref<16x32xf16, 1>, %bias: memref<1x16xf32, 1>,
                       %output: memref<64x16xf32, 1>) {
  hip.matmul(%ctx) ins(%input, %weight : memref<64x32xf32, 1>, memref<16x32xf16, 1>)
      outs(%output : memref<64x16xf32, 1>) {transB = 1 : i64, constant_b, hip.single_bias_user}
  hip.add(%ctx) ins(%output, %bias : memref<64x16xf32, 1>, memref<1x16xf32, 1>)
      outs(%output : memref<64x16xf32, 1>)
  return
}

// CHECK-LABEL: llvm.func @small_bias(
// CHECK: llvm.call @wrap_dense_weight_matmul(
// CHECK-NOT: wrap_scaled_matmul_bias
// CHECK: llvm.return
func.func @small_bias(%ctx: !hip.context, %input: memref<8x32xf32, 1>,
                      %weight: memref<16x32xf16, 1>, %bias: memref<1x16xf32, 1>,
                      %output: memref<8x16xf32, 1>) {
  hip.matmul(%ctx) ins(%input, %weight : memref<8x32xf32, 1>, memref<16x32xf16, 1>)
      outs(%output : memref<8x16xf32, 1>) {transB = 1 : i64, constant_b, hip.single_bias_user}
  hip.add(%ctx) ins(%output, %bias : memref<8x16xf32, 1>, memref<1x16xf32, 1>)
      outs(%output : memref<8x16xf32, 1>)
  return
}

// An f16 weight [K, N] (transB 0) is no error: the runtime takes hipBLASLt
// for what its kernels do not read.
// CHECK-LABEL: llvm.func @f16_weight_k_major(
// CHECK: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT: llvm.call @wrap_dense_weight_matmul
func.func @f16_weight_k_major(%ctx: !hip.context, %x: memref<1x1x3x64xf32, 1>,
                              %w: memref<1x1x64x8xf16, 1>,
                              %y: memref<1x1x3x8xf32, 1>) {
  hip.matmul(%ctx) ins(%x, %w : memref<1x1x3x64xf32, 1>, memref<1x1x64x8xf16, 1>)
      outs(%y : memref<1x1x3x8xf32, 1>) {constant_b}
  return
}

// A matrix a batch: B's batch stride is K * N, computed from the extents.
// CHECK-LABEL: llvm.func @batched_weight(
// CHECK: %[[K:.*]] = llvm.extractvalue %{{.*}}[3, 3]
// CHECK: %[[N:.*]] = llvm.extractvalue %{{.*}}[3, 2]
// CHECK: %[[KN:.*]] = llvm.mul %[[K]], %[[N]] : i64
// CHECK: llvm.call @wrap_dense_weight_matmul(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[KN]],
func.func @batched_weight(%ctx: !hip.context, %x: memref<1x2x3x64xf32, 1>,
                          %w: memref<1x2x8x64xbf16, 1>,
                          %y: memref<1x2x3x8xf32, 1>) {
  hip.matmul(%ctx) ins(%x, %w : memref<1x2x3x64xf32, 1>, memref<1x2x8x64xbf16, 1>)
      outs(%y : memref<1x2x3x8xf32, 1>) {transB = 1 : i64, constant_b}
  return
}

// Dynamic rows: M is read from A's descriptor at run time.
// CHECK-LABEL: llvm.func @dynamic_rows(
// CHECK: llvm.extractvalue %{{.*}}[3, 2]
// CHECK: llvm.call @wrap_dense_weight_matmul
func.func @dynamic_rows(%ctx: !hip.context, %x: memref<1x1x?x64xf32, 1>,
                        %w: memref<1x1x8x64xf32, 1>,
                        %y: memref<1x1x?x8xf32, 1>) {
  hip.matmul(%ctx) ins(%x, %w : memref<1x1x?x64xf32, 1>, memref<1x1x8x64xf32, 1>)
      outs(%y : memref<1x1x?x8xf32, 1>) {transB = 1 : i64, constant_b}
  return
}

// Neither attribute nor mixed types: hipBLASLt's call, as hip.matmul always
// made it.
// CHECK-LABEL: llvm.func @plain(
// CHECK: llvm.call @wrap_hipblasLtMatmul
// CHECK-NOT: wrap_dense_weight_matmul
// CHECK: llvm.return
func.func @plain(%ctx: !hip.context, %x: memref<1x1x3x64xf32, 1>,
                 %w: memref<1x1x8x64xf32, 1>, %y: memref<1x1x3x8xf32, 1>) {
  hip.matmul(%ctx) ins(%x, %w : memref<1x1x3x64xf32, 1>, memref<1x1x8x64xf32, 1>)
      outs(%y : memref<1x1x3x8xf32, 1>) {transB = 1 : i64}
  return
}
