// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: %python %S/../../Inputs/sinkhorn_norm.py > %t
// RUN: hip-mlir-opt %t --hip-fusion-transform | FileCheck %s
// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s --check-prefix=LOWER

// The generator emits the full chain, a chain one round too short, and a
// full-length chain whose last reduction repeats the previous axis.
// CHECK-LABEL: func.func @alternating
// CHECK-SAME: (%[[CTX:[^:]+]]: !hip.context, %[[INPUT:[^:]+]]: tensor<2x3x4x4xf16>)
// CHECK-NOT: hip.reduce_sum
// CHECK-NOT: hip.add
// CHECK-NOT: hip.div
// CHECK: %[[OUT:[^ ]+]] = hip.sinkhorn_norm(%[[CTX]]) ins(%[[INPUT]] : tensor<2x3x4x4xf16>)
// CHECK-SAME: {axes = array<i64: 2, 3>, epsilon_bits = 12288 : i64, iterations = 39 : i64}
// CHECK-NEXT: return %[[OUT]] : tensor<2x3x4x4xf16>

// CHECK-LABEL: func.func @too_short
// CHECK-NOT: hip.sinkhorn_norm
// CHECK-COUNT-38: hip.div
// CHECK-NOT: hip.sinkhorn_norm
// CHECK: return

// CHECK-LABEL: func.func @wrong_axis
// CHECK-NOT: hip.sinkhorn_norm
// CHECK-COUNT-39: hip.div
// CHECK-NOT: hip.sinkhorn_norm
// CHECK: return

// Verify the bufferized op forwards batch, sequence, epsilon bits and round
// count in order to the runtime wrapper.
// LOWER-LABEL: llvm.func @lower_sinkhorn_norm
// LOWER-DAG: %[[BATCH:[^ ]+]] = llvm.mlir.constant(2 : i64) : i64
// LOWER-DAG: %[[SEQ:[^ ]+]] = llvm.mlir.constant(3 : i64) : i64
// LOWER-DAG: %[[EPS:[^ ]+]] = llvm.mlir.constant(12288 : i64) : i64
// LOWER-DAG: %[[ITERS:[^ ]+]] = llvm.mlir.constant(39 : i64) : i64
// LOWER: llvm.call @wrap_sinkhorn_norm({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[BATCH]], %[[SEQ]], %[[EPS]], %[[ITERS]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i32
func.func @lower_sinkhorn_norm(
    %ctx: !hip.context, %input: memref<2x3x4x4xf16, 1>,
    %output: memref<2x3x4x4xf16, 1>) {
  hip.sinkhorn_norm(%ctx) ins(%input : memref<2x3x4x4xf16, 1>)
      outs(%output : memref<2x3x4x4xf16, 1>)
      {axes = array<i64: 2, 3>, epsilon_bits = 12288 : i64, iterations = 39 : i64}
  return
}
