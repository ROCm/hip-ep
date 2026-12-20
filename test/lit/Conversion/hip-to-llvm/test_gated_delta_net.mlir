// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics --convert-hip-to-llvm %s | FileCheck %s

func.func @reject_short_replay_metadata(
    %ctx: !hip.context, %source: memref<?xf32, 1>,
    %capsule: memref<?xf32, 1>, %dest: memref<?xf32, 1>,
    %metadata: memref<1xi64, 1>, %output: memref<?xf32, 1>) {
  // expected-error @+1 {{requires metadata of type tensor<11xi64> or memref<11xi64>}}
  "hip.gated_delta_net_state_replay"(%ctx, %source, %capsule, %dest,
      %metadata, %output) : (!hip.context, memref<?xf32, 1>,
      memref<?xf32, 1>, memref<?xf32, 1>, memref<1xi64, 1>, memref<?xf32, 1>) -> ()
  return
}

// -----

module {
  // CHECK-LABEL: llvm.func @gdn_capture_replay
  // CHECK: llvm.call @wrap_varlen_gated_delta_net_updates({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32) -> i32
  // CHECK: llvm.call @wrap_gated_delta_net_state_replay({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i32
  func.func @gdn_capture_replay(
      %ctx: !hip.context, %qkv: memref<?x10240xf16, 1>, %cu: memref<?xi32, 1>,
      %decay: memref<?x48xf32, 1>, %beta: memref<?x48xf32, 1>,
      %past: memref<?x48x128x128xf32, 1>, %gate: memref<48xf32, 1>,
      %counts: memref<?xi32, 1>, %active: memref<1xi32, 1>,
      %output: memref<?x48x128xf16, 1>, %present: memref<?x48x128x128xf32, 1>,
      %updates: memref<?x57680xf32, 1>, %source: memref<?xf32, 1>,
      %capsule: memref<?xf32, 1>, %dest: memref<?xf32, 1>,
      %metadata: memref<11xi64, 1>, %replayed: memref<?xf32, 1>) {
    "hip.varlen_gated_delta_net_updates"(%ctx, %qkv, %cu, %decay, %beta, %past,
        %gate, %gate, %counts, %active, %output, %present, %updates)
        {key_heads = 16 : i64, value_heads = 48 : i64,
         state_update_capacity = 7 : i64, scale = 0.08838835 : f32}
        : (!hip.context, memref<?x10240xf16, 1>, memref<?xi32, 1>,
           memref<?x48xf32, 1>, memref<?x48xf32, 1>,
           memref<?x48x128x128xf32, 1>, memref<48xf32, 1>, memref<48xf32, 1>,
           memref<?xi32, 1>, memref<1xi32, 1>, memref<?x48x128xf16, 1>,
           memref<?x48x128x128xf32, 1>, memref<?x57680xf32, 1>) -> ()
    "hip.gated_delta_net_state_replay"(%ctx, %source, %capsule, %dest,
        %metadata, %replayed) : (!hip.context, memref<?xf32, 1>,
        memref<?xf32, 1>, memref<?xf32, 1>, memref<11xi64, 1>, memref<?xf32, 1>) -> ()
    return
  }

  func.func @gdn_packed(
      %ctx: !hip.context,
      %qkv: memref<?x?x10240xf16, 1>,
      %decay: memref<?x?x48xf32, 1>,
      %beta: memref<?x?x48xf32, 1>,
      %state: memref<?x48x128x128xf32, 1>,
      %a_log: memref<48xf32, 1>,
      %dt_bias: memref<48xf32, 1>,
      %out: memref<?x?x48x128xf16, 1>,
      %final: memref<?x48x128x128xf32, 1>) {
    hip.gated_delta_net(%ctx)
        ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
            memref<?x?x10240xf16, 1>, memref<?x?x48xf32, 1>,
            memref<?x?x48xf32, 1>, memref<?x48x128x128xf32, 1>,
            memref<48xf32, 1>, memref<48xf32, 1>)
        outs(%out, %final : memref<?x?x48x128xf16, 1>,
                            memref<?x48x128x128xf32, 1>)
        {scale = 0.0 : f32}
    // CHECK-LABEL: llvm.func @gdn_packed
    // CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @wrap_gated_delta_net(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[NULL]], %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, i64, i64, i64) -> i32
    return
  }

  func.func @gdn_varlen(
      %ctx: !hip.context,
      %qkv: memref<?x10240xf16, 1>,
      %decay: memref<?x48xf32, 1>,
      %beta: memref<?x48xf32, 1>,
      %cu: memref<?xi32, 1>,
      %state: memref<?x48x128x128xf32, 1>,
      %a_log: memref<48xf32, 1>,
      %dt_bias: memref<48xf32, 1>,
      %out: memref<?x48x128xf16, 1>,
      %final: memref<?x48x128x128xf32, 1>) {
    hip.gated_delta_net(%ctx)
        ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
            memref<?x10240xf16, 1>, memref<?x48xf32, 1>, memref<?x48xf32, 1>,
            memref<?x48x128x128xf32, 1>, memref<48xf32, 1>, memref<48xf32, 1>)
        cu(%cu : memref<?xi32, 1>)
        outs(%out, %final : memref<?x48x128xf16, 1>,
                            memref<?x48x128x128xf32, 1>)
        {scale = 0.0 : f32}
    // CHECK-LABEL: llvm.func @gdn_varlen
    // CHECK-NOT: llvm.mlir.zero
    // CHECK: llvm.call @wrap_gated_delta_net(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, i64, i64, i64) -> i32
    return
  }

  // f16 decay and beta that are the halves of one [1, 1, 96] projection: the
  // call gets each view's first element (aligned pointer + offset), gate_f16
  // and the shared token stride 96.
  func.func @gdn_strided_f16_gates(
      %ctx: !hip.context,
      %qkv: memref<1x1x10240xf16, 1>,
      %decay: memref<1x1x48xf16, strided<[96, 96, 1]>, 1>,
      %beta: memref<1x1x48xf16, strided<[96, 96, 1], offset: 48>, 1>,
      %state: memref<1x48x128x128xf32, 1>,
      %a_log: memref<48xf32, 1>,
      %dt_bias: memref<48xf32, 1>,
      %out: memref<1x1x48x128xf16, 1>,
      %final: memref<1x48x128x128xf32, 1>) {
    hip.gated_delta_net(%ctx)
        ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
            memref<1x1x10240xf16, 1>,
            memref<1x1x48xf16, strided<[96, 96, 1]>, 1>,
            memref<1x1x48xf16, strided<[96, 96, 1], offset: 48>, 1>,
            memref<1x48x128x128xf32, 1>, memref<48xf32, 1>, memref<48xf32, 1>)
        outs(%out, %final : memref<1x1x48x128xf16, 1>,
                            memref<1x48x128x128xf32, 1>)
        {scale = 0.0 : f32}
    // CHECK-LABEL: llvm.func @gdn_strided_f16_gates
    // CHECK-COUNT-2: llvm.getelementptr inbounds {{.*}} f16
    // CHECK: %[[STRIDE:.*]] = llvm.mlir.constant(96 : i64) : i64
    // CHECK: llvm.call @wrap_gated_delta_net({{.*}}, %[[STRIDE]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, i64, i64, i64) -> i32
    return
  }
}
