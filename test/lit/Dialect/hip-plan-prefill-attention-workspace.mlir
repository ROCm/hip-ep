// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-plan-prefill-workspace %s | FileCheck %s

module {
  memref.global "private" @w : memref<4x64x16xui8> {hip.external_data = {disk_resident}}
  func.func private @read_query_extent() -> index
  func.func @main_graph(%ctx: !hip.context, %tokens: index,
      %x: memref<2x64xf16>, %routing: memref<2x4xf16>,
      %s1: memref<4x64x2xf16>, %w2: memref<4x64x8xui8>,
      %s2: memref<4x64x1xf16>, %output: memref<2x64xf16>,
      %broadcast: i1, %norm: memref<128xf16>,
      %rope: memref<32x64xf16>, %past: memref<1x16x128xf16>,
      %present: memref<1x19x128xf16>, %sel: memref<1x3x2051xi32>,
      %packed_qk: memref<5x640xf16>, %cu: memref<3xi32>, %past_lens: memref<2xi32>,
      %state: memref<2x64x128xf16>, %buf: memref<2x7x128xf16>, %lens: memref<2x2xi32>,
      %packed_sel: memref<5x2051xi32>, %packed_counts: memref<5xi32>,
      %pstate: memref<2x64x128xf16>, %pbuf: memref<2x7x128xf16>, %plens: memref<2x2xi32>,
      %qkv: memref<1x7x768xf16>, %pk: memref<1x1x32x128xf16>,
      %pv: memref<1x1x32x128xf16>, %idx: memref<7x2051xi32>,
      %cnt: memref<7xi32>, %seq: memref<1xi32>,
      %out: memref<1x7x512xf16>, %presk: memref<1x1x32x128xf16>,
      %presv: memref<1x1x32x128xf16>) {
    %w = memref.get_global @w : memref<4x64x16xui8>
    hip.qmoe(%ctx) ins(%x, %routing, %w, %s1, %w2, %s2 : memref<2x64xf16>, memref<2x4xf16>, memref<4x64x16xui8>, memref<4x64x2xf16>, memref<4x64x8xui8>, memref<4x64x1xf16>) outs(%output : memref<2x64xf16>) {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64}
    %p1 = hip.get_pool(%ctx, %tokens) : memref<?xi8>
    %p2 = hip.get_pool(%ctx, %tokens) {domain_id = 1 : i64} : memref<?xi8>
    %c0 = arith.constant 0 : index
    %readback = func.call @read_query_extent() : () -> index
    %query_tokens = arith.select %broadcast, %readback, %tokens : index
    %qk = memref.view %p1[%c0][%query_tokens] : memref<?xi8> to memref<1x?x640xf16>
    hip.sparse_attention_indexer(%ctx)
        ins(%qk, %norm, %norm, %rope, %rope, %past :
            memref<1x?x640xf16>, memref<128xf16>, memref<128xf16>,
            memref<32x64xf16>, memref<32x64xf16>, memref<1x16x128xf16>)
        outs(%sel, %present : memref<1x3x2051xi32>, memref<1x19x128xf16>)
        {compress_ratio = 4 : i64, token_budget = 2048 : i64,
         epsilon = 1.0e-6 : f32, scale = 0.08838835 : f32}
    hip.packed_sparse_attention_indexer(%ctx)
        ins(%packed_qk, %norm, %norm, %rope, %rope, %cu, %past_lens, %state, %buf, %lens :
            memref<5x640xf16>, memref<128xf16>, memref<128xf16>,
            memref<32x64xf16>, memref<32x64xf16>, memref<3xi32>, memref<2xi32>,
            memref<2x64x128xf16>, memref<2x7x128xf16>, memref<2x2xi32>)
        outs(%packed_sel, %packed_counts, %pstate, %pbuf, %plens :
            memref<5x2051xi32>, memref<5xi32>, memref<2x64x128xf16>,
            memref<2x7x128xf16>, memref<2x2xi32>)
        {compress_ratio = 4 : i64, token_budget = 2048 : i64,
         epsilon = 1.0e-6 : f32, scale = 0.08838835 : f32}
    hip.dynamic_sparse_attention(%ctx) ins(%qkv : memref<1x7x768xf16>)
        cache(%pk, %pv : memref<1x1x32x128xf16>, memref<1x1x32x128xf16>)
        select(%idx, %cnt, %seq : memref<7x2051xi32>, memref<7xi32>, memref<1xi32>)
        outs(%out, %presk, %presv : memref<1x7x512xf16>, memref<1x1x32x128xf16>,
             memref<1x1x32x128xf16>)
        {num_heads = 4 : i64, kv_num_heads = 1 : i64, scale = 0.08838835 : f32}
    return
  }
}

// CHECK-LABEL: func.func @main_graph(
// CHECK-NOT: call @hipdnn_ep_plan_graph_pool
// CHECK: %[[UNKNOWN:.*]] = arith.constant 0 : index
// CHECK: %[[EARLY_T:.*]] = arith.select %arg8, %[[UNKNOWN]], %arg1 : index
// CHECK: %[[SAI_T:.*]] = arith.index_castui %[[EARLY_T]] : index to i64
// CHECK-DAG: %[[SAI_P:.*]] = arith.constant 16 : i64
// CHECK-DAG: %[[SAI_CAP:.*]] = arith.constant 19 : i64
// CHECK: call @hipdnn_ep_plan_indexer_workspace(%arg0, {{.*}}, %[[SAI_T]], %[[SAI_P]], %[[SAI_CAP]],
// CHECK-DAG: %[[PACKED_T:.*]] = arith.constant 5 : i64
// CHECK-DAG: %[[PACKED_B:.*]] = arith.constant 2 : i64
// CHECK-DAG: %[[PACKED_H:.*]] = arith.constant 4 : i64
// CHECK-DAG: %[[PACKED_CAP:.*]] = arith.constant 64 : i64
// CHECK: call @hipdnn_ep_plan_packed_indexer_workspace(%arg0, %[[PACKED_T]], %[[PACKED_B]], %[[PACKED_H]], %[[PACKED_CAP]])
// CHECK-DAG: %[[DSA_T:.*]] = arith.constant 7 : i64
// CHECK: call @hipdnn_ep_plan_attention_workspace(%arg0, {{.*}}, %[[DSA_T]],
// CHECK: hip.qmoe
// CHECK-NOT: call @hipdnn_ep_plan_graph_pool
