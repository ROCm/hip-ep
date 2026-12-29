// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// CHECK-LABEL: llvm.func @scale_dynamic
// CHECK: llvm.mlir.constant(0.0883883461 : f32)
// CHECK: llvm.call @wrap_scale
// CHECK-SAME: (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, f32) -> i32
func.func @scale_dynamic(%ctx: !hip.context, %x: memref<?x128xf16, 1>, %y: memref<?x128xf16, 1>) {
  hip.scale(%ctx) ins(%x : memref<?x128xf16, 1>) outs(%y : memref<?x128xf16, 1>) {scale = 0.0883883461 : f32, bias = 0.01337 : f32}
  return
}

// CHECK-LABEL: llvm.func @half_rows
// CHECK: llvm.call @wrap_set_rows_f16
func.func @half_rows(%ctx: !hip.context, %x: memref<?x1024xf16, 1>, %ids: memref<?xi64, 1>, %state: memref<16384x1024xf16, 1>, %out: memref<16384x1024xf16, 1>) {
  hip.set_rows(%ctx) ins(%x, %ids, %state : memref<?x1024xf16, 1>, memref<?xi64, 1>, memref<16384x1024xf16, 1>) outs(%out : memref<16384x1024xf16, 1>)
  return
}

// The existing F32 API stays selected for F32 rows.
// CHECK-LABEL: llvm.func @float_rows
// CHECK: llvm.call @wrap_set_rows(
func.func @float_rows(%ctx: !hip.context, %x: memref<3x16xf32, 1>, %ids: memref<3xi32, 1>, %state: memref<64x16xf16, 1>, %out: memref<64x16xf16, 1>) {
  hip.set_rows(%ctx) ins(%x, %ids, %state : memref<3x16xf32, 1>, memref<3xi32, 1>, memref<64x16xf16, 1>) outs(%out : memref<64x16xf16, 1>)
  return
}
