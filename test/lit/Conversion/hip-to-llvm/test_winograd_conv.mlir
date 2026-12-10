// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s
// RUN: hip-mlir-opt %s --convert-hip-to-llvm \
// RUN:   | grep -c 'llvm.mlir.global internal constant @__hip_winograd_code_object_' \
// RUN:   | FileCheck %s --check-prefix=GLOBALS

// hip-convert-conv-to-winograd packed every immediate into `kernargs`, so the
// launch copies that template into a stack buffer, stores the operand
// pointers at `pointer_offsets`, and hands both to the code-object launcher.
// Convolutions that selected the same kernel share one embedded code object.

// CHECK-DAG: llvm.mlir.global internal constant @__hip_winograd_code_object_{{[0-9A-F]+}}("ELF") {addr_space = 0 : i32, alignment = 8 : i64}
// CHECK-DAG: llvm.mlir.global internal constant @__hip_winograd_kernel_name_{{[0-9A-F]+}}("main\00") {addr_space = 0 : i32, alignment = 8 : i64}
// CHECK-DAG: llvm.mlir.global internal constant @__hip_winograd_kernargs_{{[0-9A-F]+}}("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32, alignment = 8 : i64}
// GLOBALS: 1

// CHECK-LABEL: llvm.func @winograd
// CHECK-SAME: (%[[CTX:arg0]]: !llvm.ptr,
module {
  func.func @winograd(%ctx: !hip.context, %x: memref<1x4x8x8xf32, 1>,
                      %w: memref<4x4x3x3xf32, 1>, %b: memref<4xf32, 1>,
                      %y: memref<1x4x8x8xf32, 1>, %z: memref<1x4x8x8xf32, 1>,
                      %sync: memref<16xi8, 1>, %acc: memref<64xi32, 1>) {
    // CHECK: %[[CO:.*]] = llvm.mlir.addressof @__hip_winograd_code_object_
    // CHECK: %[[NAME:.*]] = llvm.mlir.addressof @__hip_winograd_kernel_name_
    // CHECK: %[[TEMPLATE:.*]] = llvm.mlir.addressof @__hip_winograd_kernargs_
    // CHECK: %[[X:.*]] = llvm.addrspacecast
    // CHECK: %[[W:.*]] = llvm.addrspacecast
    // CHECK: %[[B:.*]] = llvm.addrspacecast
    // CHECK: %[[Y:.*]] = llvm.addrspacecast
    // CHECK: %[[SIZE:.*]] = llvm.mlir.constant(32 : i64) : i64
    // CHECK: %[[ARGS:.*]] = llvm.alloca %{{.*}} x !llvm.array<32 x i8> {alignment = 8 : i64}
    // CHECK: "llvm.intr.memcpy"(%[[ARGS]], %[[TEMPLATE]], %[[SIZE]]) <{isVolatile = false}>
    // CHECK: %[[S0:.*]] = llvm.getelementptr %[[ARGS]][0] : (!llvm.ptr) -> !llvm.ptr, i8
    // CHECK: llvm.store %[[X]], %[[S0]] <alignment = 8> : !llvm.ptr, !llvm.ptr
    // CHECK: %[[S1:.*]] = llvm.getelementptr %[[ARGS]][8] : (!llvm.ptr) -> !llvm.ptr, i8
    // CHECK: llvm.store %[[W]], %[[S1]] <alignment = 8> : !llvm.ptr, !llvm.ptr
    // CHECK: %[[S2:.*]] = llvm.getelementptr %[[ARGS]][24] : (!llvm.ptr) -> !llvm.ptr, i8
    // CHECK: llvm.store %[[B]], %[[S2]] <alignment = 8> : !llvm.ptr, !llvm.ptr
    // CHECK: %[[S3:.*]] = llvm.getelementptr %[[ARGS]][16] : (!llvm.ptr) -> !llvm.ptr, i8
    // CHECK: llvm.store %[[Y]], %[[S3]] <alignment = 8> : !llvm.ptr, !llvm.ptr
    // CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: %[[BLOCK:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK: %[[GRID:.*]] = llvm.mlir.constant(20 : i64) : i64
    // CHECK: %[[NONE:.*]] = llvm.mlir.constant(0 : i64) : i64
    // CHECK: llvm.call @wrap_launch_code_object(%[[CTX]], %[[CO]], %[[NAME]], %[[BLOCK]], %[[GRID]], %[[ARGS]], %[[SIZE]], %[[NULL]], %[[NULL]], %[[NONE]])
    hip.winograd_conv(%ctx) ins(%x, %w, %b : memref<1x4x8x8xf32, 1>,
                                memref<4x4x3x3xf32, 1>, memref<4xf32, 1>)
        outs(%y : memref<1x4x8x8xf32, 1>)
        {code_object = "ELF", kernel_name = "main", grid_size = 20 : i64,
         block_size = 256 : i64,
         kernargs = array<i8: 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
         pointer_offsets = array<i64: 0, 8, 24, 16>}
    // CHECK: %[[CO2:.*]] = llvm.mlir.addressof @__hip_winograd_code_object_
    // CHECK: llvm.call @wrap_launch_code_object(%[[CTX]], %[[CO2]],
    hip.winograd_conv(%ctx) ins(%y, %w : memref<1x4x8x8xf32, 1>,
                                memref<4x4x3x3xf32, 1>)
        outs(%z : memref<1x4x8x8xf32, 1>)
        {code_object = "ELF", kernel_name = "main", grid_size = 20 : i64,
         block_size = 256 : i64,
         kernargs = array<i8: 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
         pointer_offsets = array<i64: 0, 8, 16>}

    // Scratch buffers follow the output in `outs`; their pointers follow the
    // output's in pointer_offsets. Only the buffer marked in
    // scratch_zero_init is zeroed, over its 16 bytes.
    // CHECK: llvm.addrspacecast
    // CHECK: llvm.addrspacecast
    // CHECK: llvm.addrspacecast
    // CHECK: %[[SYNC:.*]] = llvm.addrspacecast
    // CHECK: %[[ACC:.*]] = llvm.addrspacecast
    // CHECK: %[[SARGS:.*]] = llvm.alloca %{{.*}} x !llvm.array<48 x i8>
    // CHECK: %[[SS:.*]] = llvm.getelementptr %[[SARGS]][32] : (!llvm.ptr) -> !llvm.ptr, i8
    // CHECK: llvm.store %[[SYNC]], %[[SS]]
    // CHECK: %[[AS:.*]] = llvm.getelementptr %[[SARGS]][40] : (!llvm.ptr) -> !llvm.ptr, i8
    // CHECK: llvm.store %[[ACC]], %[[AS]]
    // CHECK: %[[ZP:.*]] = llvm.alloca %{{.*}} x !llvm.array<1 x ptr>
    // CHECK: %[[ZB:.*]] = llvm.alloca %{{.*}} x !llvm.array<1 x i64>
    // CHECK: %[[ZP0:.*]] = llvm.getelementptr %[[ZP]][0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    // CHECK: llvm.store %[[SYNC]], %[[ZP0]]
    // CHECK: %[[ZB0:.*]] = llvm.getelementptr %[[ZB]][0] : (!llvm.ptr) -> !llvm.ptr, i64
    // CHECK: %[[BYTES:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK: llvm.store %[[BYTES]], %[[ZB0]]
    // CHECK: %[[ONE:.*]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK: llvm.call @wrap_launch_code_object(%[[CTX]], {{.*}}, %[[ZP]], %[[ZB]], %[[ONE]])
    hip.winograd_conv(%ctx) ins(%y, %w : memref<1x4x8x8xf32, 1>,
                                memref<4x4x3x3xf32, 1>)
        outs(%z, %sync, %acc : memref<1x4x8x8xf32, 1>, memref<16xi8, 1>,
                               memref<64xi32, 1>)
        {code_object = "ELF", kernel_name = "main", grid_size = 20 : i64,
         block_size = 256 : i64,
         kernargs = array<i8: 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
         pointer_offsets = array<i64: 0, 8, 16, 32, 40>,
         scratch_zero_init = array<i1: true, false>}
    return
  }
}
