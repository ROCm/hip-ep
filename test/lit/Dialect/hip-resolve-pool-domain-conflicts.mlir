// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: hip-mlir-opt %s --hip-resolve-pool-domain-conflicts --hip-verify-pool-domains -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-resolve-pool-domain-conflicts --hip-verify-pool-domains -o %t.again
// RUN: diff %t %t.again
// RUN: not hip-mlir-opt %t --hip-verify-pool-domains='propose=choose:2:0' 2>&1 | FileCheck %s --check-prefix=UNSAFE
// RUN: not hip-mlir-opt %t --hip-verify-pool-domains='propose=choose:2:2147483647' 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: not hip-mlir-opt %t --hip-verify-pool-domains='propose=choose:5:0' 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: hip-mlir-opt %s --hip-resolve-pool-domain-conflicts --hip-collect-pool-metadata | FileCheck %s --check-prefix=ENTRY
// UNSAFE: live caller pool domain 0 may be acquired by @choose
// INVALID: invalid proposed pool domain 2147483647
// MISSING: no pool domain matches proposal choose:5:0
// ENTRY: module attributes {{.*}}hipdnn.pool_size = 256 : i64

// D1 is dead (128 B); D2 will be reacquired after the call (1024 B).
// Reassign to D2. Only the entry's summary should survive collection.
// CHECK-LABEL: func.func private @choose(
// CHECK-NOT: hipdnn.
// CHECK: hip.get_pool({{.*}}) {domain_id = 2 : i64}
func.func private @choose(%ctx: !hip.context) attributes {
  hipdnn.buffer_count = 1 : i64, hipdnn.buffer_offsets = [0], hipdnn.pool_size = 1024 : i64
} {
  %n = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}
// CHECK-LABEL: func.func @main_graph(
// CHECK-SAME: hipdnn.pool_size = 256
// CHECK: hip.get_pool({{.*}}) : memref<?xi8>
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
// CHECK: call @choose
// CHECK: hip.get_pool({{.*}}) {domain_id = 2 : i64}
func.func @main_graph(%ctx: !hip.context) attributes {
  hipdnn.buffer_count = 3 : i64, hipdnn.buffer_offsets = [0, 0, 0],
  hipdnn.buffer_domains = [0, 1, 2], hipdnn.domain_count = 3 : i64,
  hipdnn.pool_size = 256 : i64, hipdnn.pool_sizes = [256, 128, 1024]
} {
  %zero = arith.constant 0 : index
  %a = arith.constant 256 : index
  %b = arith.constant 128 : index
  %c = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %a) : memref<?xi8>
  %q = hip.get_pool(%ctx, %b) {domain_id = 1 : i64} : memref<?xi8>
  %x = memref.load %q[%zero] : memref<?xi8>
  call @choose(%ctx) : (!hip.context) -> ()
  %r = hip.get_pool(%ctx, %c) {domain_id = 2 : i64} : memref<?xi8>
  %v = memref.view %p[%zero][] : memref<?xi8> to memref<1xi8>
  %y = memref.load %r[%zero] : memref<?xi8>
  return
}

// A different caller with no later acquisition keeps its dead D2.
// Even though D1 is free, using it would grow an additional slot.
func.func @dead(%ctx: !hip.context, %n: index) {
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %q = hip.get_pool(%ctx, %n) {domain_id = 2 : i64} : memref<?xi8>
  %x = memref.load %q[%zero] : memref<?xi8>
  call @dynamic(%ctx, %n) : (!hip.context, index) -> ()
  %y = memref.load %p[%zero] : memref<?xi8>
  return
}
// CHECK-LABEL: func.func private @dynamic(
// CHECK: hip.get_pool({{.*}}) {domain_id = 2 : i64}
func.func private @dynamic(%ctx: !hip.context, %n: index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}

// The helper must avoid ordinary D1 and Scan D0, preserving its own D2.
// D3 and D4 cost the same in Scan, but D4 is already paid for in ordinary.
func.func @both(%ctx: !hip.context, %in: memref<2xi32>, %out: memref<2xi32>) {
  %n = arith.constant 1024 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %n) {domain_id = 1 : i64} : memref<?xi8>
  %q = hip.get_pool(%ctx, %n) {domain_id = 4 : i64} : memref<?xi8>
  call @shared(%ctx) : (!hip.context) -> ()
  hip.scan(%ctx) scan_inputs(%in : memref<2xi32>) outs(%out : memref<2xi32>)
      body @scan_body {num_scan_inputs = 1 : i32, num_scan_outputs = 1 : i32, num_state_variables = 0 : i32}
  hip.scan(%ctx) scan_inputs(%in : memref<2xi32>) outs(%out : memref<2xi32>)
      body @scan_body {num_scan_inputs = 1 : i32, num_scan_outputs = 1 : i32, num_state_variables = 0 : i32}
  %x = memref.load %p[%zero] : memref<?xi8>
  return
}
// CHECK-LABEL: func.func private @scan_body(
// CHECK: hip.get_pool({{.*}}) : memref<?xi8>
func.func private @scan_body(%ctx: !hip.context, %a: memref<i32>, %b: memref<i32>) {
  %n = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  call @middle(%ctx) : (!hip.context) -> ()
  %x = memref.load %p[%zero] : memref<?xi8>
  return
}
func.func private @middle(%ctx: !hip.context) {
  call @shared(%ctx) : (!hip.context) -> ()
  return
}
// CHECK-LABEL: func.func private @shared(
// CHECK: hip.get_pool({{.*}}) {domain_id = 4 : i64}
// CHECK: hip.get_pool({{.*}}) {domain_id = 2 : i64}
func.func private @shared(%ctx: !hip.context) {
  %n = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %q = hip.get_pool(%ctx, %n) {domain_id = 2 : i64} : memref<?xi8>
  return
}

// Only one arm owns a small D1. Put both large requests on D2, so
// alternating arms retain 256 + 64 + 1024 bytes, not 256 + 1024 + 1024.
func.func @arms(%ctx: !hip.context, %cond: i1, %out: memref<1xi8>) {
  %size = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  %v = memref.view %p[%zero][] : memref<?xi8> to memref<1xi8>
  hip.if(%ctx, %cond) outs(%out : memref<1xi8>) captures(%v : memref<1xi8>)
      then @one else @two {num_outputs = 1 : i32}
  return
}
// CHECK-LABEL: func.func private @one(
// CHECK: hip.get_pool({{.*}}) {domain_id = 2 : i64}
func.func private @one(%ctx: !hip.context, %a: memref<1xi8>, %out: memref<1xi8>) {
  %size = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}
// CHECK-LABEL: func.func private @two(
// CHECK: hip.get_pool({{.*}}) {domain_id = 2 : i64}
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
func.func private @two(%ctx: !hip.context, %a: memref<1xi8>, %out: memref<1xi8>) {
  %size = arith.constant 1024 : index
  %small = arith.constant 64 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  %q = hip.get_pool(%ctx, %small) {domain_id = 1 : i64} : memref<?xi8>
  return
}

// A direct, unconditional predecessor leaves D3 available after return.
// A conditional call to @maybe cannot provide the same guarantee for D1.
func.func @sequence(%ctx: !hip.context, %cond: i1) {
  %size = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  scf.if %cond {
    func.call @maybe(%ctx) : (!hip.context) -> ()
  }
  call @first(%ctx) : (!hip.context) -> ()
  call @second(%ctx) : (!hip.context) -> ()
  %x = memref.load %p[%zero] : memref<?xi8>
  return
}
func.func private @maybe(%ctx: !hip.context) {
  %size = arith.constant 4096 : index
  %p = hip.get_pool(%ctx, %size) {domain_id = 1 : i64} : memref<?xi8>
  return
}
func.func private @first(%ctx: !hip.context) {
  %size = arith.constant 4096 : index
  %p = hip.get_pool(%ctx, %size) {domain_id = 3 : i64} : memref<?xi8>
  return
}
// CHECK-LABEL: func.func private @second(
// CHECK: hip.get_pool({{.*}}) {domain_id = 3 : i64}
func.func private @second(%ctx: !hip.context) {
  %size = arith.constant 4096 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}

// Mirror @arms: the two-domain arm already uses D1 for the large request.
// The other arm should share it, not grow the small D2 from 64 to 1024.
func.func @mirror(%ctx: !hip.context, %cond: i1, %out: memref<1xi8>) {
  %size = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  %v = memref.view %p[%zero][] : memref<?xi8> to memref<1xi8>
  hip.if(%ctx, %cond) outs(%out : memref<1xi8>) captures(%v : memref<1xi8>)
      then @small_first else @large_only {num_outputs = 1 : i32}
  return
}
// CHECK-LABEL: func.func private @small_first(
// CHECK: hip.get_pool({{.*}}) {domain_id = 2 : i64}
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
func.func private @small_first(%ctx: !hip.context, %a: memref<1xi8>, %out: memref<1xi8>) {
  %small = arith.constant 64 : index
  %size = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %small) : memref<?xi8>
  %q = hip.get_pool(%ctx, %size) {domain_id = 1 : i64} : memref<?xi8>
  return
}
// CHECK-LABEL: func.func private @large_only(
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
func.func private @large_only(%ctx: !hip.context, %a: memref<1xi8>, %out: memref<1xi8>) {
  %size = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}

// Either loop may be skipped. D3 costs no more than a fresh domain on
// the second-only path and saves 4096 bytes when both bodies execute.
func.func @loops(%ctx: !hip.context, %n: index, %m: index, %state: memref<4xi8>) {
  %size = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %true = arith.constant true
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  hip.loop(%ctx, %n, %true) iter_args(%state : memref<4xi8>)
      body @fixed {cond_is_passthrough, num_loop_carried = 1 : i32}
  hip.loop(%ctx, %m, %true) iter_args(%state : memref<4xi8>)
      body @reuse {cond_is_passthrough, num_loop_carried = 1 : i32}
  %x = memref.load %p[%zero] : memref<?xi8>
  return
}
func.func private @fixed(%ctx: !hip.context, %i: memref<i64>, %c: memref<i1>,
                         %in: memref<4xi8>, %out: memref<4xi8>) {
  %size = arith.constant 4096 : index
  %p = hip.get_pool(%ctx, %size) {domain_id = 3 : i64} : memref<?xi8>
  return
}
// CHECK-LABEL: func.func private @reuse(
// CHECK: hip.get_pool({{.*}}) {domain_id = 3 : i64}
func.func private @reuse(%ctx: !hip.context, %i: memref<i64>, %c: memref<i1>,
                         %in: memref<4xi8>, %out: memref<4xi8>) {
  %size = arith.constant 4096 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}

// The optional call contributes two equally good alternatives to D1.
// Pick the lower ID, D3, regardless of insertion or hash table order.
func.func @tie_break(%ctx: !hip.context, %cond: i1) {
  %size = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  scf.if %cond {
    func.call @alternatives(%ctx) : (!hip.context) -> ()
  }
  call @conflict(%ctx) : (!hip.context) -> ()
  %x = memref.load %p[%zero] : memref<?xi8>
  return
}
func.func private @alternatives(%ctx: !hip.context) {
  %size = arith.constant 512 : index
  %a = hip.get_pool(%ctx, %size) {domain_id = 8 : i64} : memref<?xi8>
  %b = hip.get_pool(%ctx, %size) {domain_id = 3 : i64} : memref<?xi8>
  return
}
// CHECK-LABEL: func.func private @conflict(
// CHECK: hip.get_pool({{.*}}) {domain_id = 3 : i64}
func.func private @conflict(%ctx: !hip.context) {
  %size = arith.constant 512 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}
