// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: hip-mlir-opt %s --hip-resolve-pool-domain-conflicts --hip-verify-pool-domains | FileCheck %s
// RUN: %if pool-domain-probe %{ env PATH="%{pool_probe_path}" %python %S/../Inputs/run_pool_domains.py %}
//
// Inputs/run_pool_domains.py executes this with the CPU driver. It calls
// reserve before or after timeline (or skips it). The parent keeps only
// the first 256 B live across the call.
// For a 1280 B parent the last 1024 B are dead, but cannot be borrowed by
// whole-slot planning. Both branches should share D1, never D0.
// CHECK-LABEL: func.func @reserve
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
func.func @reserve(%ctx: !hip.context, %size: index) {
  %p = hip.get_pool(%ctx, %size) {domain_id = 1 : i64} : memref<?xi8>
  %zero = arith.constant 0 : index
  %v = arith.constant 7 : i8
  memref.store %v, %p[%zero] : memref<?xi8>
  return
}

// CHECK-LABEL: func.func @timeline
// CHECK: hip.get_pool({{.*}}) : memref<?xi8>
// CHECK: hip.if
func.func @timeline(%ctx: !hip.context, %size: index, %large: i1) -> i32 {
  %zero = arith.constant 0 : index
  %ten = arith.constant 10 : i32
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  %a = memref.view %p[%zero][] : memref<?xi8> to memref<64xi32>
  %out = memref.alloca() : memref<1xi32>
  %one = arith.constant 1 : index
  %last = arith.subi %size, %one : index
  %byte = arith.constant 7 : i8
  memref.store %ten, %a[%zero] : memref<64xi32>
  memref.store %byte, %p[%last] : memref<?xi8>
  hip.if(%ctx, %large) outs(%out : memref<1xi32>) captures(%a : memref<64xi32>)
      then @big else @little {num_outputs = 1 : i32}
  %result = memref.load %out[%zero] : memref<1xi32>
  return %result : i32
}

// CHECK-LABEL: func.func private @big
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
func.func private @big(%ctx: !hip.context, %a: memref<64xi32>,
                       %out: memref<1xi32> {bufferize.result}) {
  %n = arith.constant 1024 : index
  %zero = arith.constant 0 : index
  %v = arith.constant 20 : i32
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %b = memref.view %p[%zero][] : memref<?xi8> to memref<256xi32>
  memref.store %v, %b[%zero] : memref<256xi32>
  %x = memref.load %a[%zero] : memref<64xi32>
  memref.store %x, %out[%zero] : memref<1xi32>
  return
}

// CHECK-LABEL: func.func private @little
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
func.func private @little(%ctx: !hip.context, %a: memref<64xi32>,
                          %out: memref<1xi32> {bufferize.result}) {
  %n = arith.constant 512 : index
  %zero = arith.constant 0 : index
  %v = arith.constant 20 : i32
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %b = memref.view %p[%zero][] : memref<?xi8> to memref<128xi32>
  memref.store %v, %b[%zero] : memref<128xi32>
  %x = memref.load %a[%zero] : memref<64xi32>
  memref.store %x, %out[%zero] : memref<1xi32>
  return
}
