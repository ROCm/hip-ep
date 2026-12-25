// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// GGML's gated delta rule calls its wrappers with bare pointers, the value's
// sequences and tokens, the query's heads, the value's heads and width, the
// snapshots kept - and, writing them into a cache, the cache it copies (or
// null), where the slots begin, how far apart, and the cache's size - and a
// replay's pending rows and counts (or nulls), its pending tokens and whether
// it keeps the state they leave.
//
// REQUIRES: hip_ggml
// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// CHECK-LABEL: llvm.func @packed
// CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: llvm.call @wrap_gated_delta_net_ggml({{.*}}, %[[NULL]], %{{.*}}, %{{.*}}, %{{.*}}, {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
func.func @packed(%ctx: !hip.context, %q: memref<1x?x16x128xf32, 1>,
                  %k: memref<1x?x16x128xf32, 1>, %v: memref<1x?x32x128xf32, 1>,
                  %g: memref<1x?x32x1xf32, 1>, %b: memref<1x?x32x1xf32, 1>,
                  %s: memref<1x32x128x128xf32, 1>,
                  %out: memref<1x1x?x4096xf32, 1>) {
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %k, %v, %g, %b, %s : memref<1x?x16x128xf32, 1>,
        memref<1x?x16x128xf32, 1>, memref<1x?x32x128xf32, 1>,
        memref<1x?x32x1xf32, 1>, memref<1x?x32x1xf32, 1>,
        memref<1x32x128x128xf32, 1>)
    outs(%out : memref<1x1x?x4096xf32, 1>) {snapshots = 4 : i64}
  return
}

// CHECK-LABEL: llvm.func @into_cache
// CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: %[[FIRST:.*]] = llvm.mlir.constant(1024 : i64) : i64
// CHECK-NEXT: %[[STRIDE:.*]] = llvm.mlir.constant(524288 : i64) : i64
// CHECK-NEXT: %[[SIZE:.*]] = llvm.mlir.constant(2097152 : i64) : i64
// CHECK: llvm.call @wrap_gated_delta_net_ggml_cache(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL]], {{.*}}, %[[FIRST]], %[[STRIDE]], %[[SIZE]], %{{[^,]*}}, %{{[^,]*}})
func.func @into_cache(%ctx: !hip.context, %q: memref<1x?x16x128xf32, 1>,
                      %k: memref<1x?x16x128xf32, 1>,
                      %v: memref<1x?x32x128xf32, 1>,
                      %g: memref<1x?x32x1xf32, 1>, %b: memref<1x?x32x1xf32, 1>,
                      %s: memref<1x32x128x128xf32, 1>,
                      %out: memref<1x1x?x4096xf32, 1>,
                      %cache: memref<1x1x4x524288xf32, 1>) {
  hip.gated_delta_net_ggml_cache(%ctx)
    ins(%q, %k, %v, %g, %b, %s : memref<1x?x16x128xf32, 1>,
        memref<1x?x16x128xf32, 1>, memref<1x?x32x128xf32, 1>,
        memref<1x?x32x1xf32, 1>, memref<1x?x32x1xf32, 1>,
        memref<1x32x128x128xf32, 1>)
    outs(%out, %cache : memref<1x1x?x4096xf32, 1>,
         memref<1x1x4x524288xf32, 1>)
    {snapshots = 2 : i64, first_element = 1024 : i64,
     slot_stride = 524288 : i64}
  return
}

// A replay kept: its pending keys, values, gates and counts after the
// outputs, three pending tokens and keep 1 after the snapshots.
// CHECK-LABEL: llvm.func @replay_kept
// CHECK: %[[PENDING:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK-NEXT: %[[KEEP:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: llvm.call @wrap_gated_delta_net_ggml({{.*}}, %[[PENDING]], %[[KEEP]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
func.func @replay_kept(%ctx: !hip.context, %q: memref<1x?x16x128xf32, 1>,
                       %k: memref<1x?x16x128xf32, 1>,
                       %v: memref<1x?x32x128xf32, 1>,
                       %g: memref<1x?x32x1xf32, 1>, %b: memref<1x?x32x1xf32, 1>,
                       %s: memref<1x32x128x128xf32, 1>,
                       %pk: memref<1x3x16x128xf32, 1>,
                       %pv: memref<1x3x32x128xf32, 1>,
                       %pgb: memref<1x6x32x1xf32, 1>,
                       %n: memref<1x1x1x1xi32, 1>,
                       %out: memref<1x1x?x4096xf32, 1>) {
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %k, %v, %g, %b, %s : memref<1x?x16x128xf32, 1>,
        memref<1x?x16x128xf32, 1>, memref<1x?x32x128xf32, 1>,
        memref<1x?x32x1xf32, 1>, memref<1x?x32x1xf32, 1>,
        memref<1x32x128x128xf32, 1>)
    replay(%pk, %pv, %pgb, %n : memref<1x3x16x128xf32, 1>,
           memref<1x3x32x128xf32, 1>, memref<1x6x32x1xf32, 1>,
           memref<1x1x1x1xi32, 1>)
    outs(%out : memref<1x1x?x4096xf32, 1>) {snapshots = 1 : i64,
                                            keep_replayed}
  return
}

// One sequence over packed convolution rows: the rows, alpha, beta, the
// gate's bias and coefficients, the state and both outputs as bare pointers,
// null replay and step-input pointers, then the tokens (the rows' third
// extent), the heads, the width, the norm's epsilon, no pending tokens and
// nothing kept.
// CHECK-LABEL: llvm.func @packed_rows
// CHECK: %[[EPSILON:.*]] = llvm.mlir.constant(9.99999997E-7 : f32) : f32
// CHECK: %[[NONE:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: %[[KEEP:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @wrap_gated_delta_net_ggml_packed({{.*}}, %[[EPSILON]], %[[NONE]], %[[KEEP]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f32, i64, i64) -> i32
func.func @packed_rows(%ctx: !hip.context, %qkv: memref<1x1x?x8192xf32, 1>,
                       %alpha: memref<1x1x?x32xf32, 1>,
                       %beta: memref<1x1x?x32xf32, 1>,
                       %bias: memref<32xf32, 1>, %a: memref<32xf32, 1>,
                       %state: memref<1x1x1x524288xf32, 1>,
                       %out: memref<1x1x?x4096xf32, 1>,
                       %new: memref<1x1x1x524288xf32, 1>) {
  hip.gated_delta_net_ggml_packed(%ctx)
    ins(%qkv, %alpha, %beta, %bias, %a, %state : memref<1x1x?x8192xf32, 1>,
        memref<1x1x?x32xf32, 1>, memref<1x1x?x32xf32, 1>, memref<32xf32, 1>,
        memref<32xf32, 1>, memref<1x1x1x524288xf32, 1>)
    outs(%out, %new : memref<1x1x?x4096xf32, 1>,
         memref<1x1x1x524288xf32, 1>)
    {heads_qk = 16 : i64, heads_v = 32 : i64, head_size = 128 : i64,
     norm_epsilon = 1.0e-06 : f32}
  return
}

// A verifying step over packed rows: the replay's pending keys, values,
// gates and counts after the outputs, the step's inputs after them, then
// the pending tokens (3) and the kept state (1).
// CHECK-LABEL: llvm.func @packed_replay_kept
// CHECK: %[[PENDING:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK-NEXT: %[[KEEP:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: llvm.call @wrap_gated_delta_net_ggml_packed({{.*}}, %[[PENDING]], %[[KEEP]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f32, i64, i64) -> i32
func.func @packed_replay_kept(%ctx: !hip.context,
                              %qkv: memref<1x1x?x8192xf32, 1>,
                              %alpha: memref<1x1x?x32xf32, 1>,
                              %beta: memref<1x1x?x32xf32, 1>,
                              %bias: memref<32xf32, 1>, %a: memref<32xf32, 1>,
                              %state: memref<1x1x1x524288xf32, 1>,
                              %pk: memref<1x3x16x128xf32, 1>,
                              %pv: memref<1x3x32x128xf32, 1>,
                              %pg: memref<1x6x32x1xf32, 1>,
                              %n: memref<1x1x1x1xi32, 1>,
                              %out: memref<1x1x?x4096xf32, 1>,
                              %new: memref<1x1x1x524288xf32, 1>,
                              %sk: memref<1x?x16x128xf32, 1>,
                              %sv: memref<1x?x32x128xf32, 1>,
                              %sg: memref<1x?x32x1xf32, 1>,
                              %sb: memref<1x?x32x1xf32, 1>) {
  hip.gated_delta_net_ggml_packed(%ctx)
    ins(%qkv, %alpha, %beta, %bias, %a, %state : memref<1x1x?x8192xf32, 1>,
        memref<1x1x?x32xf32, 1>, memref<1x1x?x32xf32, 1>, memref<32xf32, 1>,
        memref<32xf32, 1>, memref<1x1x1x524288xf32, 1>)
    replay(%pk, %pv, %pg, %n : memref<1x3x16x128xf32, 1>,
           memref<1x3x32x128xf32, 1>, memref<1x6x32x1xf32, 1>,
           memref<1x1x1x1xi32, 1>)
    outs(%out, %new, %sk, %sv, %sg, %sb : memref<1x1x?x4096xf32, 1>,
         memref<1x1x1x524288xf32, 1>, memref<1x?x16x128xf32, 1>,
         memref<1x?x32x128xf32, 1>, memref<1x?x32x1xf32, 1>,
         memref<1x?x32x1xf32, 1>)
    {heads_qk = 16 : i64, heads_v = 32 : i64, head_size = 128 : i64,
     norm_epsilon = 1.0e-06 : f32, keep_replayed}
  return
}
