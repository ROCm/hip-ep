// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.check_extent lowers to one llvm.call into wrap_check_extent with
// the (actual, expected) -> status signature. The actual extent of a dynamic
// axis is a field of the memref descriptor, so the call reads no tensor data.
// ============================================================================

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // CHECK: llvm.func @wrap_check_extent(i64, i64) -> i32

  // CHECK-LABEL: llvm.func @check_against_constant
  // CHECK: %[[EXPECTED:.*]] = llvm.mlir.constant(3 : i64) : i64
  // CHECK: %[[ACTUAL:.*]] = llvm.extractvalue %{{.*}}[3, 0]
  // CHECK: llvm.call @wrap_check_extent(%[[ACTUAL]], %[[EXPECTED]]) : (i64, i64) -> i32
  // CHECK-NOT: hip.check_extent
  func.func @check_against_constant(%b: memref<?x4x2xf32, 1>) {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %n = memref.dim %b, %c0 : memref<?x4x2xf32, 1>
    hip.check_extent(%n, %c3)
    return
  }

  // CHECK-LABEL: llvm.func @check_against_other_operand
  // CHECK-DAG: %[[ACTUAL:.*]] = llvm.extractvalue %{{.*}}[3, 0]
  // CHECK-DAG: %[[EXPECTED:.*]] = llvm.extractvalue %{{.*}}[3, 1]
  // CHECK: llvm.call @wrap_check_extent(%[[ACTUAL]], %[[EXPECTED]]) : (i64, i64) -> i32
  // CHECK-NOT: hip.check_extent
  func.func @check_against_other_operand(%a: memref<2x?xf32, 1>, %b: memref<?x4xf32, 1>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %bj = memref.dim %b, %c0 : memref<?x4xf32, 1>
    %aj = memref.dim %a, %c1 : memref<2x?xf32, 1>
    hip.check_extent(%bj, %aj)
    return
  }
}
