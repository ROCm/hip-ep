// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.qskip_layer_norm lowers to one llvm.call @wrap_qskip_layer_norm. Absent
// beta / bias / sum operands become null pointers, and an fp32 output passes
// output_scale 0.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // CHECK-LABEL: llvm.func @qskip_full
  func.func @qskip_full(%ctx: !hip.context, %input: memref<1x64x576xf32, 1>,
                        %skip: memref<1x64x576xi8, 1>, %gamma: memref<576xf32, 1>,
                        %beta: memref<576xf32, 1>, %out: memref<1x64x576xi8, 1>,
                        %sum: memref<1x64x576xf32, 1>) {
    hip.qskip_layer_norm(%ctx)
        ins(%input, %skip, %gamma : memref<1x64x576xf32, 1>,
            memref<1x64x576xi8, 1>, memref<576xf32, 1>,
            beta %beta : memref<576xf32, 1>)
        outs(%out, %sum : memref<1x64x576xi8, 1>, memref<1x64x576xf32, 1>)
        {epsilon = 9.99999997E-7 : f32, round_sum, skip_scale = 5.000000e-02 : f32,
         skip_zp = -2 : i64, output_scale = 1.000000e-01 : f32, output_zp = 5 : i64}
    // CHECK: llvm.mlir.constant(1.000000e-01 : f32) : f32
    // CHECK: llvm.call @wrap_qskip_layer_norm({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, f32, i32, f32, i64, i64, f32, i64, i64) -> i32
    return
  }

  // CHECK-LABEL: llvm.func @qskip_fp32_output
  func.func @qskip_fp32_output(%ctx: !hip.context, %input: memref<8x128xf32, 1>,
                               %skip: memref<8x128xui8, 1>, %gamma: memref<128xf32, 1>,
                               %out: memref<8x128xf32, 1>) {
    hip.qskip_layer_norm(%ctx)
        ins(%input, %skip, %gamma : memref<8x128xf32, 1>,
            memref<8x128xui8, 1>, memref<128xf32, 1>)
        outs(%out : memref<8x128xf32, 1>)
        {epsilon = 9.99999974E-6 : f32, skip_scale = 2.500000e-01 : f32,
         skip_zp = 3 : i64}
    // CHECK: llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @wrap_qskip_layer_norm
    return
  }
}
