// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.matmul_nbits is correctly lowered to an LLVM call to
// wrap_matmul_nbits runtime function.
//
// This test validates:
// - Runtime call generation (hip.matmul_nbits → llvm.call @wrap_matmul_nbits)
// - Pointer extraction for required operands (A, B, scales, output)
// - Null pointer generation for absent optional operands (zero_points, g_idx, bias)
// - Pointer extraction for present optional operands
// - Dimension extraction from memref descriptors (M, batch_count)
// - Attribute-to-constant lowering (N, K, bits, block_size, data types)
// ============================================================================

// RUN: hip-mlir-opt --assign-op-state-slots --convert-hip-to-llvm %s | FileCheck %s

module {
  // ===== Test 1: Basic MatMulNBits (no optional operands) =====

  func.func @test_matmul_nbits_basic(%ctx: !hip.context,
                                      %A: memref<1x128x2880xf16, 1>,
                                      %B: memref<5120x90x16xui8, 1>,
                                      %scales: memref<5120x90xf16, 1>,
                                      %output: memref<1x128x5120xf16, 1>) {
    hip.matmul_nbits(%ctx) ins(%A, %B, %scales :
        memref<1x128x2880xf16, 1>, memref<5120x90x16xui8, 1>,
        memref<5120x90xf16, 1>)
        outs(%output : memref<1x128x5120xf16, 1>)
        {K = 2880 : i64, N = 5120 : i64, bits = 4 : i64,
         block_size = 32 : i64, accuracy_level = 4 : i64,
         zp_elem_size = 0 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @test_matmul_nbits_basic
  // CHECK: llvm.call @wrap_matmul_nbits({{.*}}) :
  // CHECK-SAME: (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
  // Verify 18 parameters:
  // - 1 i32: op_state_slot (2nd arg; per-instance MatmulNbitsState; threaded by
  //          --assign-op-state-slots, replaces shared RuntimeState::zp_unpack_cache)
  // - 8 pointers: state, A, B, scales, zero_points(null), g_idx(null), bias(null), output
  // - 9 i64: M=128, N=5120, K=2880, batch_count=1, bits=4, block_size=32,
  //          data_type=1, zp_elem_size=0, scale_data_type=1

  // ===== Test 2: MatMulNBits with zero_points =====

  func.func @test_matmul_nbits_with_zp(%ctx: !hip.context,
                                        %A: memref<1x128x2880xf16, 1>,
                                        %B: memref<5120x90x16xui8, 1>,
                                        %scales: memref<5120x90xf16, 1>,
                                        %zp: memref<5120x90xui8, 1>,
                                        %output: memref<1x128x5120xf16, 1>) {
    hip.matmul_nbits(%ctx) ins(%A, %B, %scales :
        memref<1x128x2880xf16, 1>, memref<5120x90x16xui8, 1>,
        memref<5120x90xf16, 1>)
        zero_points(%zp : memref<5120x90xui8, 1>)
        outs(%output : memref<1x128x5120xf16, 1>)
        {K = 2880 : i64, N = 5120 : i64, bits = 4 : i64,
         block_size = 32 : i64, accuracy_level = 4 : i64,
         zp_elem_size = 1 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @test_matmul_nbits_with_zp
  // CHECK: llvm.call @wrap_matmul_nbits({{.*}}) :
  // CHECK-SAME: (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32

  // ===== Test 3: 2D MatMulNBits (no batch dimension) =====

  func.func @test_matmul_nbits_2d(%ctx: !hip.context,
                                   %A: memref<128x2880xf16, 1>,
                                   %B: memref<5120x90x16xui8, 1>,
                                   %scales: memref<5120x90xf16, 1>,
                                   %output: memref<128x5120xf16, 1>) {
    hip.matmul_nbits(%ctx) ins(%A, %B, %scales :
        memref<128x2880xf16, 1>, memref<5120x90x16xui8, 1>,
        memref<5120x90xf16, 1>)
        outs(%output : memref<128x5120xf16, 1>)
        {K = 2880 : i64, N = 5120 : i64, bits = 4 : i64,
         block_size = 32 : i64, accuracy_level = 4 : i64,
         zp_elem_size = 0 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @test_matmul_nbits_2d
  // CHECK: llvm.call @wrap_matmul_nbits({{.*}}) :
  // CHECK-SAME: (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
  // M=128, batch_count=1 (2D: no batch dims)

  func.func @test_matmul_nbits_bf16(%ctx: !hip.context,
                                   %a: memref<8x128xbf16, 1>,
                                   %b: memref<64x4x16xui8, 1>,
                                   %scales: memref<64x4xbf16, 1>,
                                   %output: memref<8x64xbf16, 1>) {
    hip.matmul_nbits(%ctx)
        ins(%a, %b, %scales : memref<8x128xbf16, 1>,
            memref<64x4x16xui8, 1>, memref<64x4xbf16, 1>)
        outs(%output : memref<8x64xbf16, 1>)
        {K = 128 : i64, N = 64 : i64, bits = 4 : i64,
         block_size = 32 : i64, accuracy_level = 4 : i64,
         zp_elem_size = 0 : i64, scale_data_type = 2 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @test_matmul_nbits_bf16
  // CHECK: %[[BODY:.*]] = llvm.mlir.constant(2 : i64)
  // CHECK: %[[SCALE:.*]] = llvm.mlir.constant(2 : i64)
  // CHECK: llvm.call @wrap_matmul_nbits({{.*}}, %[[BODY]], %{{[^,]+}}, %[[SCALE]])

  // ===== Test 4: matmul_nbits fused into the hyper-connection pre_mix =====

  func.func @test_matmul_nbits_hc_pre_mix(%ctx: !hip.context,
                                          %A: memref<2x64x320xf16, 1>,
                                          %B: memref<10240x10x16xui8, 1>,
                                          %scales: memref<10240x10xf16, 1>,
                                          %streams: memref<2x64x10240xf16, 1>,
                                          %output: memref<2x64x2560xf16, 1>) {
    hip.matmul_nbits_hc_pre_mix(%ctx) ins(%A, %B, %scales, %streams :
        memref<2x64x320xf16, 1>, memref<10240x10x16xui8, 1>,
        memref<10240x10xf16, 1>, memref<2x64x10240xf16, 1>)
        outs(%output : memref<2x64x2560xf16, 1>)
        {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64,
         branches = 4 : i64, hidden = 2560 : i64,
         reduction_scale = 2.500000e-01 : f32}
    return
  }

  // rows = 2 * 64, then N, K, bits, block_size, elem_size, scale_elem_size,
  // branches, hidden and the reduction scale.
  // CHECK-LABEL: llvm.func @test_matmul_nbits_hc_pre_mix
  // CHECK-DAG: %[[HID:.*]] = llvm.mlir.constant(2560 : i64) : i64
  // CHECK-DAG: %[[SC:.*]] = llvm.mlir.constant(2.500000e-01 : f32) : f32
  // CHECK: llvm.call @wrap_matmul_nbits_hc_pre_mix(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[HID]], %[[SC]], %{{[^,]*}}, %{{[^)]*}}) :
  // CHECK-SAME: (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr, !llvm.ptr) -> i32
}
