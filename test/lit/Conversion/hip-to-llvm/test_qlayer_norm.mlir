// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.qlayer_norm lowers to one llvm.call @wrap_qlayer_norm. An absent beta
// becomes a null pointer, and an fp32 output passes output_scale 0.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // CHECK-LABEL: llvm.func @qln_full
  func.func @qln_full(%ctx: !hip.context, %input: memref<1x64x576xi8, 1>,
                      %gamma: memref<576xf32, 1>, %beta: memref<576xf32, 1>,
                      %out: memref<1x64x576xi8, 1>) {
    hip.qlayer_norm(%ctx)
        ins(%input, %gamma : memref<1x64x576xi8, 1>, memref<576xf32, 1>,
            beta %beta : memref<576xf32, 1>)
        outs(%out : memref<1x64x576xi8, 1>)
        {epsilon = 9.99999997E-7 : f32, input_scale = 5.000000e-02 : f32,
         input_zp = -2 : i64, output_scale = 1.000000e-01 : f32, output_zp = 5 : i64}
    // CHECK: llvm.call @wrap_qlayer_norm({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, f32, i64, i64, f32, i64, i64) -> i32
    return
  }

  // CHECK-LABEL: llvm.func @qln_fp32_output
  func.func @qln_fp32_output(%ctx: !hip.context, %input: memref<8x128xui8, 1>,
                             %gamma: memref<128xf32, 1>, %out: memref<8x128xf32, 1>) {
    hip.qlayer_norm(%ctx)
        ins(%input, %gamma : memref<8x128xui8, 1>, memref<128xf32, 1>)
        outs(%out : memref<8x128xf32, 1>)
        {epsilon = 9.99999974E-6 : f32, input_scale = 2.500000e-01 : f32,
         input_zp = 3 : i64}
    // CHECK: llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @wrap_qlayer_norm
    return
  }
}
