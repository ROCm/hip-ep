// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.qsoftmax lowers to one llvm.call @wrap_qsoftmax with rows (the product
// of every dimension but the last), cols (the last dimension), and the
// per-tensor parameters; the unsigned flags follow the element types.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // CHECK-LABEL: llvm.func @qsoftmax_i8
  func.func @qsoftmax_i8(%ctx: !hip.context, %x: memref<2x8x256xi8, 1>,
                         %y: memref<2x8x256xi8, 1>) {
    hip.qsoftmax(%ctx) ins(%x : memref<2x8x256xi8, 1>)
        outs(%y : memref<2x8x256xi8, 1>)
        {input_scale = 2.000000e-01 : f32, input_zp = -3 : i64,
         output_scale = 3.906250e-03 : f32, output_zp = -128 : i64}
    // CHECK: llvm.call @wrap_qsoftmax({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, i64, i64, f32, i64, i64) -> i32
    return
  }

  // CHECK-LABEL: llvm.func @qsoftmax_u8_to_i8
  func.func @qsoftmax_u8_to_i8(%ctx: !hip.context, %x: memref<?x64xui8, 1>,
                               %y: memref<?x64xi8, 1>) {
    hip.qsoftmax(%ctx) ins(%x : memref<?x64xui8, 1>)
        outs(%y : memref<?x64xi8, 1>)
        {input_scale = 5.000000e-02 : f32, input_zp = 7 : i64,
         output_scale = 3.906250e-03 : f32, output_zp = 0 : i64}
    // CHECK: llvm.call @wrap_qsoftmax
    return
  }
}
