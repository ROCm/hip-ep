// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s --implicit-check-not=hip.bitwise

func.func @xor_dynamic(%ctx: !hip.context, %a: memref<?x1xui64, 1>,
                       %b: memref<5xui64, 1>, %c: memref<?x5xui64, 1>) {
  // CHECK-LABEL: llvm.func @xor_dynamic
  // CHECK: llvm.extractvalue %{{.*}}[3, 0]
  // CHECK: %[[RANK:.*]] = llvm.mlir.constant(2 : i64)
  // CHECK-NEXT: %[[BYTES:.*]] = llvm.mlir.constant(8 : i32)
  // CHECK-NEXT: %[[XOR:.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-NEXT: llvm.call @wrap_bitwise({{.*}}, %[[RANK]], %[[BYTES]], %[[XOR]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i32, i32) -> i32
  hip.bitwise_xor(%ctx) ins(%a, %b : memref<?x1xui64, 1>, memref<5xui64, 1>)
                        outs(%c : memref<?x5xui64, 1>)
  return
}

func.func @not_scalar(%ctx: !hip.context, %x: memref<i16, 1>, %y: memref<i16, 1>) {
  // CHECK-LABEL: llvm.func @not_scalar
  // CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK: %[[RANK:.*]] = llvm.mlir.constant(0 : i64)
  // CHECK-NEXT: %[[BYTES:.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-NEXT: %[[NOT:.*]] = llvm.mlir.constant(3 : i32)
  // CHECK-NEXT: llvm.call @wrap_bitwise(%{{[^,]+}}, %{{[^,]+}}, %[[NULL]], %{{[^,]+}}, %{{[^,]+}}, %[[NULL]], %{{[^,]+}}, %[[RANK]], %[[BYTES]], %[[NOT]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i32, i32) -> i32
  hip.bitwise_not(%ctx) ins(%x : memref<i16, 1>) outs(%y : memref<i16, 1>)
  return
}
