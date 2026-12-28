// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The CPU driver in Inputs/hip-pool-domains-probe.c supplies host-backed pools to
// the real If trampolines. The corrupt paths have no alternate dead slot:
// their unsafe capacities (256/512 B) cannot hold both live allocations.
// The safe reuse control below must retain exactly the baseline capacity.
// RUN: hip-mlir-opt --hip-pool-allocs %s | FileCheck %s --check-prefix=LOCAL
// RUN: hip-mlir-opt --hip-pool-allocs --hip-resolve-pool-domain-conflicts --hip-verify-pool-domains %s | FileCheck %s --check-prefix=ASSIGNED
// RUN: hip-mlir-opt --hip-pool-allocs --hip-resolve-pool-domain-conflicts %s -o %t
// RUN: not hip-mlir-opt %t --hip-verify-pool-domains='propose=overwrite:1:0' 2>&1 | FileCheck %s --check-prefix=UNSAFE
// UNSAFE: live caller pool domain 0 may be acquired by @overwrite

// ASSIGNED-LABEL: func.func @probe
// ASSIGNED: hip.get_pool({{.*}}) : memref<?xi8>
// ASSIGNED-LABEL: func.func private @same_size
// ASSIGNED: hip.get_pool({{.*}}) {domain_id = 1 : i64}
// ASSIGNED-LABEL: func.func private @larger
// ASSIGNED: hip.get_pool({{.*}}) {domain_id = 1 : i64}
// ASSIGNED-LABEL: func.func private @reuse_body
// ASSIGNED: hip.get_pool({{.*}}) : memref<?xi8>

// LOCAL-LABEL: func.func @probe
// LOCAL-SAME: hipdnn.pool_size = 256
// LOCAL: hip.get_pool({{.*}}) : memref<?xi8>
// LOCAL: hip.if
// LOCAL-LABEL: func.func private @same_size
// LOCAL-SAME: hipdnn.pool_size = 256
// LOCAL: hip.get_pool({{.*}}) : memref<?xi8>
// LOCAL-LABEL: func.func private @larger
// LOCAL-SAME: hipdnn.pool_size = 512
// LOCAL: hip.get_pool({{.*}}) : memref<?xi8>
func.func @probe(%ctx: !hip.context, %take: i1) -> i32 {
  %zero = arith.constant 0 : index
  %ten = arith.constant 10 : i32
  %a = memref.alloc() : memref<64xi32>
  %out = memref.alloca() : memref<1xi32>
  memref.store %ten, %a[%zero] : memref<64xi32>
  hip.if(%ctx, %take) outs(%out : memref<1xi32>)
      captures(%a : memref<64xi32>)
      then @same_size else @larger {num_outputs = 1 : i32}
  %sum = memref.load %out[%zero] : memref<1xi32>
  %after = memref.load %a[%zero] : memref<64xi32>
  // Encode both observations: expected 30 * 100 + 10.
  %hundred = arith.constant 100 : i32
  %scaled = arith.muli %sum, %hundred : i32
  %result = arith.addi %scaled, %after : i32
  return %result : i32
}

func.func private @same_size(%ctx: !hip.context, %a: memref<64xi32>,
                             %out: memref<1xi32> {bufferize.result}) {
  %zero = arith.constant 0 : index
  %twenty = arith.constant 20 : i32
  %b = memref.alloc() : memref<64xi32>
  memref.store %twenty, %b[%zero] : memref<64xi32>
  %x = memref.load %a[%zero] : memref<64xi32>
  %y = memref.load %b[%zero] : memref<64xi32>
  %sum = arith.addi %x, %y : i32
  memref.store %sum, %out[%zero] : memref<1xi32>
  return
}

func.func private @larger(%ctx: !hip.context, %a: memref<64xi32>,
                          %out: memref<1xi32> {bufferize.result}) {
  %zero = arith.constant 0 : index
  %twenty = arith.constant 20 : i32
  %b = memref.alloc() : memref<128xi32>
  memref.store %twenty, %b[%zero] : memref<128xi32>
  %x = memref.load %a[%zero] : memref<64xi32>
  %y = memref.load %b[%zero] : memref<128xi32>
  %sum = arith.addi %x, %y : i32
  memref.store %sum, %out[%zero] : memref<1xi32>
  return
}

// The parent base is dead before either call. Growing its slot is safe.
func.func @reuse(%ctx: !hip.context, %take: i1) -> i32 {
  %zero = arith.constant 0 : index
  %ten = arith.constant 10 : i32
  %temp = memref.alloc() : memref<64xi32>
  %a = memref.alloca() : memref<1xi32>
  %out = memref.alloca() : memref<1xi32>
  memref.store %ten, %temp[%zero] : memref<64xi32>
  %value = memref.load %temp[%zero] : memref<64xi32>
  memref.store %value, %a[%zero] : memref<1xi32>
  hip.if(%ctx, %take) outs(%out : memref<1xi32>) captures(%a : memref<1xi32>)
      then @reuse_body else @reuse_body {num_outputs = 1 : i32}
  hip.if(%ctx, %take) outs(%a : memref<1xi32>) captures(%out : memref<1xi32>)
      then @reuse_body else @reuse_body {num_outputs = 1 : i32}
  %result = memref.load %a[%zero] : memref<1xi32>
  return %result : i32
}

func.func private @reuse_body(%ctx: !hip.context, %a: memref<1xi32>,
                              %out: memref<1xi32> {bufferize.result}) {
  %zero = arith.constant 0 : index
  %twenty = arith.constant 20 : i32
  %b = memref.alloc() : memref<128xi32>
  memref.store %twenty, %b[%zero] : memref<128xi32>
  %x = memref.load %a[%zero] : memref<1xi32>
  %y = memref.load %b[%zero] : memref<128xi32>
  %sum = arith.addi %x, %y : i32
  memref.store %sum, %out[%zero] : memref<1xi32>
  return
}

// Only the second result aliases the pool. The forwarded descriptor, not
// the original SSA value, is live across the call.
// ASSIGNED-LABEL: func.func @forwarded(
// ASSIGNED: memref.distinct_objects
// ASSIGNED-LABEL: func.func private @overwrite(
// ASSIGNED: hip.get_pool({{.*}}) {domain_id = 1 : i64}
func.func @forwarded(%ctx: !hip.context) -> i32 {
  %zero = arith.constant 0 : index
  %ten = arith.constant 10 : i32
  %other = memref.alloca() : memref<1xi32>
  %a = memref.alloc() : memref<64xi32>
  %unused, %alias = memref.distinct_objects %other, %a : memref<1xi32>, memref<64xi32>
  memref.store %ten, %alias[%zero] : memref<64xi32>
  call @overwrite(%ctx) : (!hip.context) -> ()
  %after = memref.load %alias[%zero] : memref<64xi32>
  return %after : i32
}

func.func private @overwrite(%ctx: !hip.context) {
  %zero = arith.constant 0 : index
  %twenty = arith.constant 20 : i32
  %b = memref.alloc() : memref<64xi32>
  memref.store %twenty, %b[%zero] : memref<64xi32>
  return
}
