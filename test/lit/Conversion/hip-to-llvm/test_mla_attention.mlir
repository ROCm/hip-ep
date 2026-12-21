// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.mla_attention lowers to a wrap_mla_attention call:
// - 10 pointers (query, cache, k_b, v_b, k_b_scales, v_b_scales,
//   k_b_zero_points, v_b_zero_points, kv_seqlen, output), null for absent
//   optional operands
// - the five geometry attributes, scale and block_size as constants
// - batch and query length from query dims 0/1, cache length from cache dim 2
// - shape_mismatch: runtime comparisons of every dim the verifier skips
//   because one side is dynamic, ORed; constant 0 when all are static
// ============================================================================

// RUN: hip-mlir-opt --assign-op-state-slots --convert-hip-to-llvm %s | FileCheck %s

module {
  // ===== int4 up-projections, k_b zero points, valid-row count, dynamic
  // lengths =====
  func.func @mla_int4(%ctx: !hip.context,
                      %q: memref<1x?x4096xf16, 1>,
                      %cache: memref<1x1x?x320xf16, 1>,
                      %kb: memref<2048x2x64xui8, 1>,
                      %vb: memref<4096x2x64xui8, 1>,
                      %ks: memref<2048x2xf16, 1>,
                      %vs: memref<4096x2xf16, 1>,
                      %kz: memref<2048x1xui8, 1>,
                      %lengths: memref<1xi64, 1>,
                      %out: memref<1x?x4096xf16, 1>) {
    hip.mla_attention(%ctx)
        ins(%q, %cache, %kb, %vb : memref<1x?x4096xf16, 1>,
            memref<1x1x?x320xf16, 1>, memref<2048x2x64xui8, 1>,
            memref<4096x2x64xui8, 1>)
        k_b_scales(%ks : memref<2048x2xf16, 1>)
        v_b_scales(%vs : memref<4096x2xf16, 1>)
        k_b_zero_points(%kz : memref<2048x1xui8, 1>)
        kv_seqlen(%lengths : memref<1xi64, 1>)
        outs(%out : memref<1x?x4096xf16, 1>)
        {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
         qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32,
         block_size = 128 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @mla_int4
  // CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK: %[[H:.*]] = llvm.mlir.constant(32 : i64) : i64
  // CHECK-NEXT: %[[L:.*]] = llvm.mlir.constant(256 : i64) : i64
  // CHECK-NEXT: %[[DN:.*]] = llvm.mlir.constant(64 : i64) : i64
  // CHECK-NEXT: %[[R:.*]] = llvm.mlir.constant(64 : i64) : i64
  // CHECK-NEXT: %[[DV:.*]] = llvm.mlir.constant(128 : i64) : i64
  // CHECK-NEXT: %[[SCALE:.*]] = llvm.mlir.constant(1.950000e-01 : f32) : f32
  // CHECK-NEXT: %[[BS:.*]] = llvm.mlir.constant(128 : i64) : i64
  // Only the output rows are dynamic against the query's:
  // CHECK-NEXT: %[[OS:.*]] = llvm.extractvalue %{{[0-9]+}}[3, 1]
  // CHECK-NEXT: %[[QS:.*]] = llvm.extractvalue %{{[0-9]+}}[3, 1]
  // CHECK-NEXT: %[[NE:.*]] = llvm.icmp "ne" %[[OS]], %[[QS]] : i64
  // CHECK-NEXT: %[[MM:.*]] = llvm.zext %[[NE]] : i1 to i64
  // Absent v_b zero points are null:
  // CHECK-NEXT: llvm.call @wrap_mla_attention(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL]], %{{[^,]*}}, %{{[^,]*}}, %[[H]], %[[L]], %[[DN]], %[[R]], %[[DV]], %[[SCALE]], %[[BS]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[MM]])
  // CHECK-SAME: (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, f32, i64, i64, i64, i64, i64) -> i32

  // ===== fp16 up-projections: no scales, no valid-row count =====
  func.func @mla_fp16(%ctx: !hip.context,
                      %q: memref<2x1x4096xf16, 1>,
                      %cache: memref<2x1x77x320xf16, 1>,
                      %kb: memref<256x2048xf16, 1>,
                      %vb: memref<256x4096xf16, 1>,
                      %out: memref<2x1x4096xf16, 1>) {
    hip.mla_attention(%ctx)
        ins(%q, %cache, %kb, %vb : memref<2x1x4096xf16, 1>,
            memref<2x1x77x320xf16, 1>, memref<256x2048xf16, 1>,
            memref<256x4096xf16, 1>)
        outs(%out : memref<2x1x4096xf16, 1>)
        {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
         qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
    return
  }

  // CHECK-LABEL: llvm.func @mla_fp16
  // CHECK: %[[NULL2:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK-NEXT: %[[B:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: %[[S:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK-NEXT: %[[T:.*]] = llvm.mlir.constant(77 : i64) : i64
  // CHECK: %[[BS0:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: %[[NOMM:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: llvm.call @wrap_mla_attention(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL2]], %[[NULL2]], %[[NULL2]], %[[NULL2]], %[[NULL2]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[BS0]], %[[B]], %[[S]], %[[T]], %[[NOMM]])

  // ===== every dim the verifier skips is compared at runtime =====
  func.func @mla_dynamic(%ctx: !hip.context,
                         %q: memref<?x?x?xf16, 1>,
                         %cache: memref<?x1x?x?xf16, 1>,
                         %kb: memref<256x2048xf16, 1>,
                         %vb: memref<256x4096xf16, 1>,
                         %lengths: memref<?xi64, 1>,
                         %out: memref<?x?x?xf16, 1>) {
    hip.mla_attention(%ctx)
        ins(%q, %cache, %kb, %vb : memref<?x?x?xf16, 1>,
            memref<?x1x?x?xf16, 1>, memref<256x2048xf16, 1>,
            memref<256x4096xf16, 1>)
        kv_seqlen(%lengths : memref<?xi64, 1>)
        outs(%out : memref<?x?x?xf16, 1>)
        {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
         qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
    return
  }

  // CHECK-LABEL: llvm.func @mla_dynamic
  // CHECK: llvm.extractvalue %[[QD:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[CD:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %{{[0-9]+}}[1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %{{[0-9]+}}[1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[LD:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[OD:[0-9]+]][1]
  // Batches of cache, output and kv_seqlen, then the output rows:
  // CHECK: %[[A1:.*]] = llvm.extractvalue %[[CD]][3, 0]
  // CHECK-NEXT: %[[B1:.*]] = llvm.extractvalue %[[QD]][3, 0]
  // CHECK-NEXT: %[[E1:.*]] = llvm.icmp "ne" %[[A1]], %[[B1]] : i64
  // CHECK-NEXT: %[[A2:.*]] = llvm.extractvalue %[[OD]][3, 0]
  // CHECK-NEXT: %[[B2:.*]] = llvm.extractvalue %[[QD]][3, 0]
  // CHECK-NEXT: %[[E2:.*]] = llvm.icmp "ne" %[[A2]], %[[B2]] : i64
  // CHECK-NEXT: %[[R2:.*]] = llvm.or %[[E1]], %[[E2]] : i1
  // CHECK-NEXT: %[[A3:.*]] = llvm.extractvalue %[[LD]][3, 0]
  // CHECK-NEXT: %[[B3:.*]] = llvm.extractvalue %[[QD]][3, 0]
  // CHECK-NEXT: %[[E3:.*]] = llvm.icmp "ne" %[[A3]], %[[B3]] : i64
  // CHECK-NEXT: %[[R3:.*]] = llvm.or %[[R2]], %[[E3]] : i1
  // CHECK-NEXT: %[[A4:.*]] = llvm.extractvalue %[[OD]][3, 1]
  // CHECK-NEXT: %[[B4:.*]] = llvm.extractvalue %[[QD]][3, 1]
  // CHECK-NEXT: %[[E4:.*]] = llvm.icmp "ne" %[[A4]], %[[B4]] : i64
  // CHECK-NEXT: %[[R4:.*]] = llvm.or %[[R3]], %[[E4]] : i1
  // Query width 32 * (64 + 64), cache row 256 + 64, output width 32 * 128:
  // CHECK-NEXT: %[[A5:.*]] = llvm.extractvalue %[[QD]][3, 2]
  // CHECK-NEXT: %[[C5:.*]] = llvm.mlir.constant(4096 : i64) : i64
  // CHECK-NEXT: %[[E5:.*]] = llvm.icmp "ne" %[[A5]], %[[C5]] : i64
  // CHECK-NEXT: %[[R5:.*]] = llvm.or %[[R4]], %[[E5]] : i1
  // CHECK-NEXT: %[[A6:.*]] = llvm.extractvalue %[[CD]][3, 3]
  // CHECK-NEXT: %[[C6:.*]] = llvm.mlir.constant(320 : i64) : i64
  // CHECK-NEXT: %[[E6:.*]] = llvm.icmp "ne" %[[A6]], %[[C6]] : i64
  // CHECK-NEXT: %[[R6:.*]] = llvm.or %[[R5]], %[[E6]] : i1
  // CHECK-NEXT: %[[A7:.*]] = llvm.extractvalue %[[OD]][3, 2]
  // CHECK-NEXT: %[[C7:.*]] = llvm.mlir.constant(4096 : i64) : i64
  // CHECK-NEXT: %[[E7:.*]] = llvm.icmp "ne" %[[A7]], %[[C7]] : i64
  // CHECK-NEXT: %[[R7:.*]] = llvm.or %[[R6]], %[[E7]] : i1
  // CHECK-NEXT: %[[MM2:.*]] = llvm.zext %[[R7]] : i1 to i64
  // CHECK-NEXT: llvm.call @wrap_mla_attention({{.*}}, %[[MM2]])
}
