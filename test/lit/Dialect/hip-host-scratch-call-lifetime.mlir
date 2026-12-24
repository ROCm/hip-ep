// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --hip-materialize-host-scalars %s | FileCheck %s
//
// Host scratch is separate from device domains. The caller writes through
// its original descriptor after an If with a larger then-body. The three
// functions need 1, 2 and 1 slots respectively. All acquire the same total
// before any view is created; no call can grow the buffer under its parent.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[P:.*]] = hip.get_host_scratch(%{{.*}}, %c256)
// CHECK: %[[A:.*]] = memref.view %[[P]][%c0{{.*}}][]
// CHECK: hip.if
// CHECK: memref.store {{.*}}, %[[A]][]
func.func @main_graph(%ctx: !hip.context, %cond: i1, %x: i64,
                      %out: memref<i32>) {
  %a = memref.alloc() : memref<i64>
  memref.store %x, %a[] : memref<i64>
  hip.if(%ctx, %cond) outs(%out : memref<i32>)
      captures(%a : memref<i64>) then @large else @small
      {num_outputs = 1 : i32}
  memref.store %x, %a[] : memref<i64>
  hip.cast(%ctx) ins(%a : memref<i64>) outs(%out : memref<i32>) {to = 6 : i64}
  return
}

// CHECK-LABEL: func.func private @large
// CHECK: %[[L:.*]] = hip.get_host_scratch(%{{.*}}, %c256)
// CHECK: memref.view %[[L]][%c64{{.*}}][]
// CHECK: memref.view %[[L]][%c128{{.*}}][]
func.func private @large(%ctx: !hip.context, %a: memref<i64>,
                         %out: memref<i32> {bufferize.result}) {
  %x = arith.constant 1 : i64
  %b = memref.alloc() : memref<i64>
  %c = memref.alloc() : memref<i64>
  memref.store %x, %b[] : memref<i64>
  memref.store %x, %c[] : memref<i64>
  hip.cast(%ctx) ins(%b : memref<i64>) outs(%out : memref<i32>) {to = 6 : i64}
  hip.cast(%ctx) ins(%c : memref<i64>) outs(%out : memref<i32>) {to = 6 : i64}
  return
}

// CHECK-LABEL: func.func private @small
// CHECK: %[[S:.*]] = hip.get_host_scratch(%{{.*}}, %c256)
// CHECK: memref.view %[[S]][%c192{{.*}}][]
func.func private @small(%ctx: !hip.context, %a: memref<i64>,
                         %out: memref<i32> {bufferize.result}) {
  %x = arith.constant 2 : i64
  %b = memref.alloc() : memref<i64>
  memref.store %x, %b[] : memref<i64>
  hip.cast(%ctx) ins(%b : memref<i64>) outs(%out : memref<i32>) {to = 6 : i64}
  return
}

// -----

// Equal-size, repeated body. A host write after the loop must still use
// the original caller view; the body has its own 64 B aligned slot.
// CHECK-LABEL: func.func @repeated
// CHECK: %[[P:.*]] = hip.get_host_scratch(%{{.*}}, %c128)
// CHECK: %[[A:.*]] = memref.view %[[P]][%c0{{.*}}][]
// CHECK: hip.loop
// CHECK: memref.store {{.*}}, %[[A]][]
func.func @repeated(%ctx: !hip.context, %value: i64, %state: memref<i32>) {
  %n = arith.constant 3 : index
  %true = arith.constant true
  %a = memref.alloc() : memref<i64>
  memref.store %value, %a[] : memref<i64>
  hip.cast(%ctx) ins(%a : memref<i64>) outs(%state : memref<i32>) {to = 6 : i64}
  hip.loop(%ctx, %n, %true) iter_args(%state : memref<i32>)
      body @iteration {cond_is_passthrough, num_loop_carried = 1 : i32}
  memref.store %value, %a[] : memref<i64>
  hip.cast(%ctx) ins(%a : memref<i64>) outs(%state : memref<i32>) {to = 6 : i64}
  return
}
// CHECK-LABEL: func.func private @iteration
// CHECK: %[[B:.*]] = hip.get_host_scratch(%{{.*}}, %c128)
// CHECK: memref.view %[[B]][%c64{{.*}}][]
func.func private @iteration(%ctx: !hip.context, %i: memref<i64>, %cond: memref<i1>,
                             %in: memref<i32>, %out: memref<i32> {bufferize.result}) {
  %x = arith.constant 1 : i64
  %b = memref.alloc() : memref<i64>
  memref.store %x, %b[] : memref<i64>
  hip.cast(%ctx) ins(%b : memref<i64>) outs(%out : memref<i32>) {to = 6 : i64}
  return
}
