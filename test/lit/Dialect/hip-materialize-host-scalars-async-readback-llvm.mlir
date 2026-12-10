// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-materialize-host-scalars \
// RUN:   --expand-strided-metadata --convert-scf-to-cf --convert-hip-to-llvm \
// RUN:   | FileCheck %s

// The readback slot of a padded element is aligned to a power of two, not to
// its 6-byte payload.
// CHECK-LABEL: llvm.func @padded_load_after_copy(
// CHECK: llvm.alloca %{{.*}} x i48 {alignment = 8 : i64}
// CHECK: llvm.call @hipdnn_ep_readback_scalar
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> i48
func.func @padded_load_after_copy(%ctx: !hip.context, %src: memref<1xi48>)
    -> i48 {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<1xi48>
  memref.copy %src, %a : memref<1xi48> to memref<1xi48>
  %v = memref.load %a[%c0] : memref<1xi48>
  return %v : i48
}

// A readback in a loop reuses one slot allocated in the entry block, so the
// stack does not grow per iteration.
// CHECK-LABEL: llvm.func @readback_in_loop(
// CHECK: llvm.alloca %{{.*}} x i64 {alignment = 8 : i64}
// CHECK-NOT: llvm.alloca
// CHECK: llvm.br
// CHECK-NOT: llvm.alloca
// CHECK: llvm.call @hipdnn_ep_readback_scalar
// CHECK-NOT: llvm.alloca
// CHECK: llvm.return
func.func @readback_in_loop(%ctx: !hip.context, %src: memref<1xi64>,
                            %n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i64
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (i64) {
    %v = hip.readback_scalar(%ctx, %src : memref<1xi64>) -> i64
    %s = arith.addi %acc, %v : i64
    scf.yield %s : i64
  }
  return %sum : i64
}

// hip.stream_wait waits for the session stream.
// CHECK-LABEL: llvm.func @stream_wait(
// CHECK: %[[STREAM:.*]] = llvm.call @hipdnn_ep_state_get_stream(
// CHECK: llvm.call @wrap_hipStreamSynchronize(%[[STREAM]])
func.func @stream_wait(%ctx: !hip.context) {
  hip.stream_wait(%ctx)
  return
}

// A dynamic reshape loads its extents from the shape buffer on the host. The
// stream is synchronized before that load, so it sees the copied extent.
// CHECK-LABEL: llvm.func @reshape_shape_after_copy(
// CHECK-NOT: llvm.load
// CHECK: llvm.call @wrap_hipStreamSynchronize
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> i64
// CHECK: llvm.return
func.func @reshape_shape_after_copy(%ctx: !hip.context, %src: memref<1xindex>,
    %data: memref<?xi64>) -> memref<?x?xi64> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %shape = memref.alloc() : memref<2xindex>
  memref.store %c1, %shape[%c0] : memref<2xindex>
  %part = memref.subview %shape[1] [1] [1]
      : memref<2xindex> to memref<1xindex, strided<[1], offset: 1>>
  memref.copy %src, %part
      : memref<1xindex> to memref<1xindex, strided<[1], offset: 1>>
  %r = memref.reshape %data(%shape)
      : (memref<?xi64>, memref<2xindex>) -> memref<?x?xi64>
  return %r : memref<?x?xi64>
}
