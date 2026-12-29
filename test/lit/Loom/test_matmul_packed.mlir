// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A compiled hip.matmul_packed lowers to wrap_packed_matmul with the image,
// its size, the grid function, the three buffers and both row counts. An
// operation no backend compiled cannot be lowered.

// REQUIRES: hip_loom
// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics --assign-op-state-slots --convert-hip-to-llvm | FileCheck %s

module {
  llvm.mlir.global internal constant @image(dense<0> : tensor<64xi8>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<64 x i8>
  llvm.func @grid(%m: !llvm.ptr, %count: i64, %out: !llvm.ptr, %capacity: i64) -> i32 {
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }

  // CHECK-LABEL: llvm.func @compiled
  func.func @compiled(%ctx: !hip.context, %a: memref<?x256xf32>,
                      %b: memref<65x144xi8>, %y: memref<?x65xf32>) {
    // CHECK: %[[IMAGE:.*]] = llvm.mlir.addressof @image : !llvm.ptr
    // CHECK: %[[SIZE:.*]] = llvm.mlir.constant(64 : i64) : i64
    // CHECK: %[[GRID:.*]] = llvm.mlir.addressof @grid : !llvm.ptr
    // CHECK: llvm.call @wrap_packed_matmul({{.*}}, %[[IMAGE]], %[[SIZE]], %[[GRID]], {{.*}}) : (!llvm.ptr, i32, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i32
    hip.matmul_packed(%ctx) ins(%a, %b : memref<?x256xf32>, memref<65x144xi8>)
        outs(%y : memref<?x65xf32>) {K = 256 : i64, N = 65 : i64,
        encoding = "q4_K", encoding_version = 1 : i64, group_size = 256 : i64,
        hip.packed.grid = @grid, hip.packed.image = @image}
    return
  }
}

// -----

module {
  func.func @uncompiled(%ctx: !hip.context, %a: memref<1x256xf32>,
                        %b: memref<65x144xi8>, %y: memref<1x65xf32>) {
    // expected-error @+1 {{failed to legalize operation 'hip.matmul_packed'}}
    hip.matmul_packed(%ctx) ins(%a, %b : memref<1x256xf32>, memref<65x144xi8>)
        outs(%y : memref<1x65xf32>) {K = 256 : i64, N = 65 : i64,
        encoding = "q4_K", encoding_version = 1 : i64, group_size = 256 : i64}
    return
  }
}
