// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.layer_norm is correctly lowered to llvm.call @wrap_layer_normalization.
//
// Test cases:
// 1. Static shape: 1x128x4096 f16, with bias, output only
// 2. Dynamic shape: ?x?x512 f16, with bias, output only
// ============================================================================

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // --- Case 1: static shape with bias ---
  func.func @layer_norm_static(
      %ctx: !hip.context,
      %input: memref<1x128x4096xf16, 1>,
      %scale: memref<4096xf16, 1>,
      %bias: memref<4096xf16, 1>,
      %output: memref<1x128x4096xf16, 1>) {
    // CHECK-LABEL: llvm.func @layer_norm_static
    hip.layer_norm(%ctx)
        ins(%input, %scale, %bias :
            memref<1x128x4096xf16, 1>, memref<4096xf16, 1>, memref<4096xf16, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {axis = -1 : i64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : i64}
    // CHECK: llvm.call @wrap_layer_normalization
    return
  }

  // --- Case 2: dynamic shape with bias ---
  func.func @layer_norm_dynamic(
      %ctx: !hip.context,
      %input: memref<?x?x512xf16, 1>,
      %scale: memref<512xf16, 1>,
      %bias: memref<512xf16, 1>,
      %output: memref<?x?x512xf16, 1>) {
    // CHECK-LABEL: llvm.func @layer_norm_dynamic
    hip.layer_norm(%ctx)
        ins(%input, %scale, %bias :
            memref<?x?x512xf16, 1>, memref<512xf16, 1>, memref<512xf16, 1>)
        outs(%output : memref<?x?x512xf16, 1>)
        {axis = -1 : i64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : i64}
    // CHECK: llvm.mlir.constant(1 : i64)
    // CHECK: llvm.extractvalue {{.*}}[3, 0]
    // CHECK: llvm.mul
    // CHECK: llvm.extractvalue {{.*}}[3, 1]
    // CHECK: llvm.mul
    // CHECK: llvm.call @wrap_layer_normalization
    return
  }

  // --- Case 3: quantized I/O. The entry takes the arguments of the float
  // one, the type code of the codes (UINT16 = 9) and the four parameters.
  func.func @layer_norm_qdq_ui16(
      %ctx: !hip.context,
      %input: memref<2x197x768xui16, 1>,
      %scale: memref<768xf32, 1>,
      %bias: memref<768xf32, 1>,
      %output: memref<2x197x768xui16, 1>) {
    // CHECK-LABEL: llvm.func @layer_norm_qdq_ui16
    hip.layer_norm(%ctx)
        ins(%input, %scale, %bias :
            memref<2x197x768xui16, 1>, memref<768xf32, 1>, memref<768xf32, 1>)
        outs(%output : memref<2x197x768xui16, 1>)
        {axis = -1 : i64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : i64,
         qdq_input_scale = 2.000000e-04 : f32, qdq_input_zp = 30000 : i64,
         qdq_output_scale = 1.250000e-04 : f32, qdq_output_zp = 31000 : i64}
    // CHECK: %[[DT:.*]] = llvm.mlir.constant(9 : i64) : i64
    // CHECK: %[[IS:.*]] = llvm.mlir.constant(2.000000e-04 : f32) : f32
    // CHECK: %[[IZ:.*]] = llvm.mlir.constant(30000 : i64) : i64
    // CHECK: %[[OS:.*]] = llvm.mlir.constant(1.250000e-04 : f32) : f32
    // CHECK: %[[OZ:.*]] = llvm.mlir.constant(31000 : i64) : i64
    // CHECK: llvm.call @wrap_layer_normalization_qdq({{.*}}, %[[DT]], %[[IS]], %[[IZ]], %[[OS]], %[[OZ]])
    return
  }
}
