// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-declare-pool-bounds --cse --canonicalize --verify-each | FileCheck %s

// CHECK-LABEL: func.func @main_graph(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: memref<?x16xf32>
// CHECK: %[[N:.*]] = memref.dim %[[X]], %{{.*}}
// CHECK: %[[SIZE:.*]] = arith.muli %[[N]], %c64
// CHECK: hip.declare_pool(%[[CTX]], %[[SIZE]])
// CHECK-NOT: domain_id
// CHECK: hip.stream_wait
// CHECK: hip.get_pool(%[[CTX]], %[[SIZE]])
func.func @main_graph(%ctx: !hip.context, %x: memref<?x16xf32>)
    -> memref<?xi8> {
  hip.stream_wait(%ctx)
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %n = memref.dim %x, %c0 : memref<?x16xf32>
  %size = arith.muli %n, %c64 : index
  %pool = hip.get_pool(%ctx, %size) : memref<?xi8>
  return %pool : memref<?xi8>
}

// -----

// The slice length max(min(end, len) - min(max(start, 0), len), 0) is at most
// len whatever the two readbacks return.

// CHECK-LABEL: func.func @main_graph(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[MASK:.*]]: memref<?x?xi64>
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[C255:.*]] = arith.constant 255 : index
// CHECK-DAG: %[[C256:.*]] = arith.constant 256 : index
// CHECK-DAG: %[[C4096:.*]] = arith.constant 4096 : index
// CHECK: %[[LEN:.*]] = memref.dim %[[MASK]], %[[C1]]
// CHECK: %[[MAX:.*]] = arith.maxsi %[[LEN]], %[[C0]]
// CHECK: %[[BYTES:.*]] = arith.muli %[[MAX]], %[[C4096]]
// CHECK: %[[PADDED:.*]] = arith.addi %[[BYTES]], %[[C255]]
// CHECK: %[[BLOCKS:.*]] = arith.divui %[[PADDED]], %[[C256]]
// CHECK: %[[BOUND:.*]] = arith.muli %[[BLOCKS]], %[[C256]]
// CHECK: hip.declare_pool(%[[CTX]], %[[BOUND]]) {domain_id = 1 : i64}
// CHECK: hip.readback_scalar
// CHECK: hip.get_pool
func.func @main_graph(%ctx: !hip.context, %mask: memref<?x?xi64>,
                      %start: memref<i64>, %end: memref<i64>) -> memref<?xi8> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c255 = arith.constant 255 : index
  %c256 = arith.constant 256 : index
  %c4096 = arith.constant 4096 : index
  %len = memref.dim %mask, %c1 : memref<?x?xi64>
  %s = hip.readback_scalar(%ctx, %start : memref<i64>) -> i64
  %s_index = arith.index_cast %s : i64 to index
  %e = hip.readback_scalar(%ctx, %end : memref<i64>) -> i64
  %e_index = arith.index_cast %e : i64 to index
  %s_wrapped = arith.addi %s_index, %len : index
  %s_negative = arith.cmpi slt, %s_index, %c0 : index
  %s_select = arith.select %s_negative, %s_wrapped, %s_index : index
  %s_max = arith.maxsi %s_select, %c0 : index
  %s_clamped = arith.minsi %s_max, %len : index
  %e_clamped = arith.minsi %e_index, %len : index
  %diff = arith.subi %e_clamped, %s_clamped : index
  %count = arith.maxsi %diff, %c0 : index
  %bytes = arith.muli %count, %c4096 : index
  %padded = arith.addi %bytes, %c255 : index
  %blocks = arith.divui %padded, %c256 : index
  %size = arith.muli %blocks, %c256 : index
  %pool = hip.get_pool(%ctx, %size) {domain_id = 1 : i64} : memref<?xi8>
  return %pool : memref<?xi8>
}

// -----

// CHECK-LABEL: func.func @main_graph(
// CHECK-NOT: hip.declare_pool
// CHECK: hip.get_pool
func.func @main_graph(%ctx: !hip.context, %count: memref<i64>)
    -> memref<?xi8> {
  %c0 = arith.constant 0 : index
  %c4096 = arith.constant 4096 : index
  %n = hip.readback_scalar(%ctx, %count : memref<i64>) -> i64
  %index = arith.index_cast %n : i64 to index
  %rows = arith.maxsi %index, %c0 : index
  %size = arith.muli %rows, %c4096 : index
  %pool = hip.get_pool(%ctx, %size) : memref<?xi8>
  return %pool : memref<?xi8>
}
