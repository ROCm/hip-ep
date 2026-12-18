// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.qlinear_matmul -> wrap_qlinear_matmul
//
// UINT8 activations are HIPDNN_EP_DATATYPE_UINT8 = 7. INT8 weights are
// HIPDNN_EP_DATATYPE_INT8 = 5. Per-tensor scale and zero-point counts are 1.
//
// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // CHECK-LABEL: llvm.func @qlinear_matmul_row
  // CHECK-DAG: llvm.mlir.constant(4 : i64)
  // CHECK-DAG: llvm.mlir.constant(3 : i64)
  // CHECK-DAG: llvm.mlir.constant(7 : i64)
  // CHECK-DAG: llvm.mlir.constant(5 : i64)
  // CHECK: llvm.call @wrap_qlinear_matmul
  func.func @qlinear_matmul_row(
      %ctx: !hip.context,
      %a: memref<1x4xui8, 1>, %as: memref<f32, 1>, %az: memref<ui8, 1>,
      %b: memref<4x3xi8, 1>, %bs: memref<f32, 1>, %bz: memref<i8, 1>,
      %ys: memref<f32, 1>, %yz: memref<ui8, 1>,
      %y: memref<1x3xui8, 1>) {
    hip.qlinear_matmul(%ctx) ins(%a, %as, %az, %b, %bs, %bz, %ys, %yz :
        memref<1x4xui8, 1>, memref<f32, 1>, memref<ui8, 1>,
        memref<4x3xi8, 1>, memref<f32, 1>, memref<i8, 1>,
        memref<f32, 1>, memref<ui8, 1>)
      outs(%y : memref<1x3xui8, 1>)
    return
  }

  // A dynamic K on a is checked against b's rows: the runtime has one K, so
  // a mismatch is passed as 0 and rejected there instead of reading b out of
  // bounds.
  // CHECK-LABEL: llvm.func @qlinear_matmul_dynamic_k
  // CHECK: %[[BK:.*]] = llvm.mlir.constant(4 : i64)
  // CHECK: %[[EQ:.*]] = llvm.icmp "eq" %{{.*}}, %[[BK]]
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i64)
  // CHECK: %[[K:.*]] = llvm.select %[[EQ]], %[[BK]], %[[ZERO]]
  // CHECK: llvm.call @wrap_qlinear_matmul({{.*}}, %[[K]],
  func.func @qlinear_matmul_dynamic_k(
      %ctx: !hip.context,
      %a: memref<?x?xui8, 1>, %as: memref<f32, 1>, %az: memref<ui8, 1>,
      %b: memref<4x3xi8, 1>, %bs: memref<f32, 1>, %bz: memref<i8, 1>,
      %ys: memref<f32, 1>, %yz: memref<ui8, 1>,
      %y: memref<?x3xui8, 1>) {
    hip.qlinear_matmul(%ctx) ins(%a, %as, %az, %b, %bs, %bz, %ys, %yz :
        memref<?x?xui8, 1>, memref<f32, 1>, memref<ui8, 1>,
        memref<4x3xi8, 1>, memref<f32, 1>, memref<i8, 1>,
        memref<f32, 1>, memref<ui8, 1>)
      outs(%y : memref<?x3xui8, 1>)
    return
  }
}
