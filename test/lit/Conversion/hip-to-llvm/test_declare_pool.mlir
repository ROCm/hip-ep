// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// The declaration does not touch host scratch, so the stored value is still
// forwarded to the readback.

// CHECK-LABEL: llvm.func @declare_pool(
// CHECK-SAME: %[[CTX:.*]]: !llvm.ptr, %[[BOUND:.*]]: i64, %[[N:.*]]: i32)
// CHECK: %[[DOMAIN:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: llvm.call @hipdnn_ep_declare_pool_bound(%[[CTX]], %[[DOMAIN]], %[[BOUND]]) : (!llvm.ptr, i32, i64) -> ()
// CHECK-NOT: llvm.call @hipdnn_ep_readback_scalar
// CHECK: llvm.return %[[N]] : i32
func.func @declare_pool(%ctx: !hip.context, %bound: index, %n: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %size = arith.constant 64 : index
  %scratch = hip.get_host_scratch(%ctx, %size) : memref<?xi8>
  %slot = memref.view %scratch[%c0][] : memref<?xi8> to memref<1xi32>
  memref.store %n, %slot[%c0] : memref<1xi32>
  hip.declare_pool(%ctx, %bound) {domain_id = 1 : i64}
  %r = hip.readback_scalar(%ctx, %slot : memref<1xi32>) -> i32
  return %r : i32
}
