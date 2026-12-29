// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// REQUIRES: hip_ggml
// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// A row program's last argument is the mask of its f16 rows: the kernel
// loads those rows as halves.

// The second row f16: mask 2. Then K, the mask, the call.
// CHECK-LABEL: llvm.func @half_rows(
// CHECK: %[[K:.*]] = llvm.mlir.constant(64 : i64) : i64
// CHECK-NEXT: %[[MASK:.*]] = llvm.mlir.constant(2 : i64) : i64
// CHECK: llvm.call @wrap_row_program({{.*}}, %[[K]], %[[MASK]])
func.func @half_rows(%ctx: !hip.context, %a: memref<1x1x4x64xf16, 1>,
                     %b: memref<1x1x4x64xf32, 1>, %v: memref<64xf32, 1>,
                     %y: memref<1x1x4x64xf16, 1>) {
  hip.row_program(%ctx) ins(%b, %a : memref<1x1x4x64xf32, 1>, memref<1x1x4x64xf16, 1>)
      vectors(%v : memref<64xf32, 1>) outs(%y : memref<1x1x4x64xf16, 1>)
      {K = 64 : i64, code = array<i32: 0, 0, 0, 0, 0, 1, 1, 0, 9, 0, 0, 0, 11, 0, 0, 1, 12, 0, 0, 0>, registers = 2 : i64}
  return
}

// f32 rows only: mask 0.
// CHECK-LABEL: llvm.func @float_rows(
// CHECK: %[[K:.*]] = llvm.mlir.constant(64 : i64) : i64
// CHECK-NEXT: %[[MASK:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @wrap_row_program({{.*}}, %[[K]], %[[MASK]])
func.func @float_rows(%ctx: !hip.context, %b: memref<1x1x4x64xf32, 1>,
                      %v: memref<64xf32, 1>, %y: memref<1x1x4x64xf32, 1>) {
  hip.row_program(%ctx) ins(%b : memref<1x1x4x64xf32, 1>)
      vectors(%v : memref<64xf32, 1>) outs(%y : memref<1x1x4x64xf32, 1>)
      {K = 64 : i64, code = array<i32: 0, 0, 0, 0, 9, 0, 0, 0, 7, 0, 0, 0>, registers = 1 : i64}
  return
}
