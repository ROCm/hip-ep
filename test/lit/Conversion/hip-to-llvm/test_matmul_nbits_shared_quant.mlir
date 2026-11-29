// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// int4 matmul_nbits over one activation with the same K and block size share
// its dp4a quantization: every member calls wrap_matmul_nbits_q with the slot
// of the first one in the block, which keeps the quantized activation for the
// others. A matmul_nbits over another activation stays on wrap_matmul_nbits.

// RUN: hip-mlir-opt --assign-op-state-slots --convert-hip-to-llvm %s | FileCheck %s

module {
  func.func @shared(%ctx: !hip.context, %A: memref<1x1x2560xf16, 1>,
                    %X: memref<1x1x2560xf16, 1>,
                    %B0: memref<512x80x16xui8, 1>, %S0: memref<512x80xf16, 1>,
                    %B1: memref<640x80x16xui8, 1>, %S1: memref<640x80xf16, 1>,
                    %O0: memref<1x1x512xf16, 1>, %O1: memref<1x1x640xf16, 1>,
                    %O2: memref<1x1x640xf16, 1>) {
    hip.matmul_nbits(%ctx) ins(%A, %B0, %S0 : memref<1x1x2560xf16, 1>, memref<512x80x16xui8, 1>, memref<512x80xf16, 1>) outs(%O0 : memref<1x1x512xf16, 1>) {K = 2560 : i64, N = 512 : i64, bits = 4 : i64, block_size = 32 : i64, accuracy_level = 4 : i64, zp_elem_size = 2 : i64}
    hip.matmul_nbits(%ctx) ins(%A, %B1, %S1 : memref<1x1x2560xf16, 1>, memref<640x80x16xui8, 1>, memref<640x80xf16, 1>) outs(%O1 : memref<1x1x640xf16, 1>) {K = 2560 : i64, N = 640 : i64, bits = 4 : i64, block_size = 32 : i64, accuracy_level = 4 : i64, zp_elem_size = 2 : i64}
    hip.matmul_nbits(%ctx) ins(%X, %B1, %S1 : memref<1x1x2560xf16, 1>, memref<640x80x16xui8, 1>, memref<640x80xf16, 1>) outs(%O2 : memref<1x1x640xf16, 1>) {K = 2560 : i64, N = 640 : i64, bits = 4 : i64, block_size = 32 : i64, accuracy_level = 4 : i64, zp_elem_size = 2 : i64}
    return
  }
}

// CHECK-LABEL: llvm.func @shared
// CHECK: %[[S0:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[L0:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: llvm.call @wrap_matmul_nbits_q(%{{.*}}, %[[S0]], %[[L0]], {{.*}}) : (!llvm.ptr, i32, i32, !llvm.ptr
// CHECK: %[[S1:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: %[[L1:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: llvm.call @wrap_matmul_nbits_q(%{{.*}}, %[[S1]], %[[L1]], {{.*}}) : (!llvm.ptr, i32, i32, !llvm.ptr
// CHECK: llvm.call @wrap_matmul_nbits(%{{.*}}) : (!llvm.ptr, i32, !llvm.ptr
// CHECK-NOT: llvm.call @wrap_matmul_nbits_q
