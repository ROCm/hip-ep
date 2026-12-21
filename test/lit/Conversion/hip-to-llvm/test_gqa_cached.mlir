// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.gqa_cached lowers to a wrap_gqa_cached call:
// - the op's own op-state slot (its GEMM descriptor cache)
// - 5 pointers (query, key, value, kv_seqlen, output), null without kv_seqlen
// - num_heads, kv_num_heads and scale as constants
// - batch and query length from query dims 0/1, buffer rows from key dim 2,
//   then the key and value head dims
// - shape_mismatch: runtime comparisons of every dim the verifier skips
//   because one side is dynamic, ORed; constant 0 when all are static
// - a kv_seqlen key: shared by calls that read the same lengths buffer with no
//   write in between, -1 without kv_seqlen
// - key/value head dims that differ, or non-fp16 tensors, are compile errors
// ============================================================================

// RUN: hip-mlir-opt --assign-op-state-slots --convert-hip-to-llvm --split-input-file --verify-diagnostics %s | FileCheck %s

module {
  // ===== GQA heads, valid-row count, dynamic lengths =====
  func.func @kv_lengths(%ctx: !hip.context,
                        %q: memref<1x?x1024xf16, 1>,
                        %k: memref<1x2x?x128xf16, 1>,
                        %v: memref<1x2x?x128xf16, 1>,
                        %lengths: memref<1xi64, 1>,
                        %out: memref<1x?x1024xf16, 1>) {
    hip.gqa_cached(%ctx)
        ins(%q, %k, %v : memref<1x?x1024xf16, 1>, memref<1x2x?x128xf16, 1>,
            memref<1x2x?x128xf16, 1>)
        kv_seqlen(%lengths : memref<1xi64, 1>)
        outs(%out : memref<1x?x1024xf16, 1>)
        {num_heads = 8 : i64, kv_num_heads = 2 : i64, scale = 0.0625 : f32}
    return
  }

  // CHECK-LABEL: llvm.func @kv_lengths
  // CHECK: %[[SLOT:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: llvm.extractvalue %[[QD:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[KD:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[VD:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %{{[0-9]+}}[1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[OD:[0-9]+]][1]
  // CHECK: %[[H:.*]] = llvm.mlir.constant(8 : i64) : i64
  // CHECK-NEXT: %[[G:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: %[[SCALE:.*]] = llvm.mlir.constant(6.250000e-02 : f32) : f32
  // CHECK: %[[DK:.*]] = llvm.mlir.constant(128 : i64) : i64
  // CHECK-NEXT: %[[DV:.*]] = llvm.mlir.constant(128 : i64) : i64
  // Only the output rows and the value rows are dynamic against their
  // reference; the batches and widths are static and not compared.
  // CHECK-NEXT: %[[OS:.*]] = llvm.extractvalue %[[OD]][3, 1]
  // CHECK-NEXT: %[[QS:.*]] = llvm.extractvalue %[[QD]][3, 1]
  // CHECK-NEXT: %[[NE1:.*]] = llvm.icmp "ne" %[[OS]], %[[QS]] : i64
  // CHECK-NEXT: %[[VT:.*]] = llvm.extractvalue %[[VD]][3, 2]
  // CHECK-NEXT: %[[KT:.*]] = llvm.extractvalue %[[KD]][3, 2]
  // CHECK-NEXT: %[[NE2:.*]] = llvm.icmp "ne" %[[VT]], %[[KT]] : i64
  // CHECK-NEXT: %[[OR:.*]] = llvm.or %[[NE1]], %[[NE2]] : i1
  // CHECK-NEXT: %[[MM:.*]] = llvm.zext %[[OR]] : i1 to i64
  // CHECK-NEXT: %[[KEY:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: llvm.call @wrap_gqa_cached(%{{[^,]*}}, %[[SLOT]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[H]], %[[G]], %[[SCALE]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[DK]], %[[DV]], %[[MM]], %[[KEY]])
  // CHECK-SAME: (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, i64, i64, i64, i64, i64, i64, i32) -> i32

  // ===== no kv_seqlen: null pointer, static geometry =====
  func.func @all_rows(%ctx: !hip.context,
                      %q: memref<2x1x512xf16, 1>,
                      %k: memref<2x8x77x64xf16, 1>,
                      %v: memref<2x8x77x64xf16, 1>,
                      %out: memref<2x1x512xf16, 1>) {
    hip.gqa_cached(%ctx)
        ins(%q, %k, %v : memref<2x1x512xf16, 1>, memref<2x8x77x64xf16, 1>,
            memref<2x8x77x64xf16, 1>)
        outs(%out : memref<2x1x512xf16, 1>)
        {num_heads = 8 : i64, kv_num_heads = 8 : i64, scale = 0.125 : f32}
    return
  }

  // CHECK-LABEL: llvm.func @all_rows
  // CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK-NEXT: %[[SLOT1:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: %[[B:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: %[[S:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK-NEXT: %[[T:.*]] = llvm.mlir.constant(77 : i64) : i64
  // CHECK-NOT: llvm.icmp
  // CHECK: %[[NOMM:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: %[[NOKEY:.*]] = llvm.mlir.constant(-1 : i32) : i32
  // CHECK-NEXT: llvm.call @wrap_gqa_cached(%{{[^,]*}}, %[[SLOT1]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[B]], %[[S]], %[[T]], %{{[^,]*}}, %{{[^,]*}}, %[[NOMM]], %[[NOKEY]])

  // ===== every dim the verifier skips is compared at runtime =====
  func.func @dynamic_dims(%ctx: !hip.context,
                          %q: memref<?x?x?xf16, 1>,
                          %k: memref<?x?x?x64xf16, 1>,
                          %v: memref<?x?x?x64xf16, 1>,
                          %lengths: memref<?xi64, 1>,
                          %out: memref<?x?x?xf16, 1>) {
    hip.gqa_cached(%ctx)
        ins(%q, %k, %v : memref<?x?x?xf16, 1>, memref<?x?x?x64xf16, 1>,
            memref<?x?x?x64xf16, 1>)
        kv_seqlen(%lengths : memref<?xi64, 1>)
        outs(%out : memref<?x?x?xf16, 1>)
        {num_heads = 8 : i64, kv_num_heads = 2 : i64, scale = 0.125 : f32}
    return
  }

  // CHECK-LABEL: llvm.func @dynamic_dims
  // CHECK: llvm.extractvalue %[[QD2:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[KD2:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[VD2:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[LD2:[0-9]+]][1]
  // CHECK-NEXT: llvm.addrspacecast
  // CHECK-NEXT: llvm.extractvalue %[[OD2:[0-9]+]][1]
  // Batches of key, value, output and kv_seqlen against the query's:
  // CHECK: %[[A1:.*]] = llvm.extractvalue %[[KD2]][3, 0]
  // CHECK-NEXT: %[[B1:.*]] = llvm.extractvalue %[[QD2]][3, 0]
  // CHECK-NEXT: %[[E1:.*]] = llvm.icmp "ne" %[[A1]], %[[B1]] : i64
  // CHECK-NEXT: %[[A2:.*]] = llvm.extractvalue %[[VD2]][3, 0]
  // CHECK-NEXT: %[[B2:.*]] = llvm.extractvalue %[[QD2]][3, 0]
  // CHECK-NEXT: %[[E2:.*]] = llvm.icmp "ne" %[[A2]], %[[B2]] : i64
  // CHECK-NEXT: %[[R2:.*]] = llvm.or %[[E1]], %[[E2]] : i1
  // CHECK-NEXT: %[[A3:.*]] = llvm.extractvalue %[[OD2]][3, 0]
  // CHECK-NEXT: %[[B3:.*]] = llvm.extractvalue %[[QD2]][3, 0]
  // CHECK-NEXT: %[[E3:.*]] = llvm.icmp "ne" %[[A3]], %[[B3]] : i64
  // CHECK-NEXT: %[[R3:.*]] = llvm.or %[[R2]], %[[E3]] : i1
  // CHECK-NEXT: %[[A4:.*]] = llvm.extractvalue %[[LD2]][3, 0]
  // CHECK-NEXT: %[[B4:.*]] = llvm.extractvalue %[[QD2]][3, 0]
  // CHECK-NEXT: %[[E4:.*]] = llvm.icmp "ne" %[[A4]], %[[B4]] : i64
  // CHECK-NEXT: %[[R4:.*]] = llvm.or %[[R3]], %[[E4]] : i1
  // Output rows against query rows, value rows against key rows:
  // CHECK-NEXT: %[[A5:.*]] = llvm.extractvalue %[[OD2]][3, 1]
  // CHECK-NEXT: %[[B5:.*]] = llvm.extractvalue %[[QD2]][3, 1]
  // CHECK-NEXT: %[[E5:.*]] = llvm.icmp "ne" %[[A5]], %[[B5]] : i64
  // CHECK-NEXT: %[[R5:.*]] = llvm.or %[[R4]], %[[E5]] : i1
  // CHECK-NEXT: %[[A6:.*]] = llvm.extractvalue %[[VD2]][3, 2]
  // CHECK-NEXT: %[[B6:.*]] = llvm.extractvalue %[[KD2]][3, 2]
  // CHECK-NEXT: %[[E6:.*]] = llvm.icmp "ne" %[[A6]], %[[B6]] : i64
  // CHECK-NEXT: %[[R6:.*]] = llvm.or %[[R5]], %[[E6]] : i1
  // K/V heads against kv_num_heads, query and output widths against 8 * 64:
  // CHECK-NEXT: %[[A7:.*]] = llvm.extractvalue %[[KD2]][3, 1]
  // CHECK-NEXT: %[[C7:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: %[[E7:.*]] = llvm.icmp "ne" %[[A7]], %[[C7]] : i64
  // CHECK-NEXT: %[[R7:.*]] = llvm.or %[[R6]], %[[E7]] : i1
  // CHECK-NEXT: %[[A8:.*]] = llvm.extractvalue %[[VD2]][3, 1]
  // CHECK-NEXT: %[[C8:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: %[[E8:.*]] = llvm.icmp "ne" %[[A8]], %[[C8]] : i64
  // CHECK-NEXT: %[[R8:.*]] = llvm.or %[[R7]], %[[E8]] : i1
  // CHECK-NEXT: %[[A9:.*]] = llvm.extractvalue %[[QD2]][3, 2]
  // CHECK-NEXT: %[[C9:.*]] = llvm.mlir.constant(512 : i64) : i64
  // CHECK-NEXT: %[[E9:.*]] = llvm.icmp "ne" %[[A9]], %[[C9]] : i64
  // CHECK-NEXT: %[[R9:.*]] = llvm.or %[[R8]], %[[E9]] : i1
  // CHECK-NEXT: %[[A10:.*]] = llvm.extractvalue %[[OD2]][3, 2]
  // CHECK-NEXT: %[[C10:.*]] = llvm.mlir.constant(512 : i64) : i64
  // CHECK-NEXT: %[[E10:.*]] = llvm.icmp "ne" %[[A10]], %[[C10]] : i64
  // CHECK-NEXT: %[[R10:.*]] = llvm.or %[[R9]], %[[E10]] : i1
  // CHECK-NEXT: %[[MM2:.*]] = llvm.zext %[[R10]] : i1 to i64
  // CHECK-NEXT: %[[KEY2:.*]] = llvm.mlir.constant({{[0-9]+}} : i32) : i32
  // CHECK-NEXT: llvm.call @wrap_gqa_cached({{.*}}, %[[MM2]], %[[KEY2]])
}

// -----

// Calls reading %l0 share a key until %l0 is written; %l1 has its own. The
// key follows the two head-dim constants (96).
func.func @shared_lengths(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %out: memref<1x4x384xf16, 1>) {
  %l0 = hip.alloc(%ctx) : memref<1xi64, 1>
  %l1 = hip.alloc(%ctx) : memref<1xi64, 1>
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l1 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  %c0 = arith.constant 0 : index
  %len = arith.constant 37 : i64
  memref.store %len, %l0[%c0] : memref<1xi64, 1>
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @shared_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached

// -----

// Lengths in a view of a hip.get_pool pool keep their key across writes to
// other views of the pool, which the pool planner keeps disjoint from live
// buffers; a write through their own view gives a new key.
func.func @pool_lengths(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %out: memref<1x4x384xf16, 1>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %pool = hip.get_pool(%ctx, %c64) : memref<?xi8, 1>
  %l = memref.view %pool[%c0][] : memref<?xi8, 1> to memref<1xi64, 1>
  %other = memref.view %pool[%c8][] : memref<?xi8, 1> to memref<1xi64, 1>
  %len = arith.constant 37 : i64
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  memref.store %len, %other[%c0] : memref<1xi64, 1>
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  memref.store %len, %l[%c0] : memref<1xi64, 1>
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @pool_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached

// -----

// Views of a buffer no pool planner placed may overlap: a write through
// another view of %buf gives a new key.
func.func @buffer_lengths(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %buf: memref<64xi8, 1>) {
  %c0 = arith.constant 0 : index
  %out = hip.alloc(%ctx) : memref<1x4x384xf16, 1>
  %l = memref.view %buf[%c0][] : memref<64xi8, 1> to memref<1xi64, 1>
  %other = memref.view %buf[%c0][] : memref<64xi8, 1> to memref<1xi64, 1>
  %len = arith.constant 37 : i64
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  memref.store %len, %other[%c0] : memref<1xi64, 1>
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @buffer_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached

// -----

// Distinct arguments may be bound to the same buffer: a write to %l1 gives
// the lengths in %l0 a new key.
func.func @argument_lengths(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l0: memref<1xi64, 1>, %l1: memref<1xi64, 1>) {
  %c0 = arith.constant 0 : index
  %out = hip.alloc(%ctx) : memref<1x4x384xf16, 1>
  %len = arith.constant 37 : i64
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  memref.store %len, %l1[%c0] : memref<1xi64, 1>
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @argument_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached

// -----

// A call may write any buffer it can reach without taking it as an operand:
// lengths in an argument (%l) get a new key after it, lengths in an
// allocation (%la) keep theirs.
func.func private @update_lengths(!hip.context)

func.func @unknown_call(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l: memref<1xi64, 1>) {
  %out = hip.alloc(%ctx) : memref<1x4x384xf16, 1>
  %la = hip.alloc(%ctx) : memref<1xi64, 1>
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%la : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  func.call @update_lengths(%ctx) : (!hip.context) -> ()
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%la : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @unknown_call
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.call @update_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached

// -----

// A call that takes an allocation (%la) or a pool view (%lp) may keep it, so
// any later call may write it: both get a new key after @update_retained.
func.func private @retain(memref<1xi64, 1>)
func.func private @update_retained(!hip.context)

func.func @escaped_lengths(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %out = hip.alloc(%ctx) : memref<1x4x384xf16, 1>
  %la = hip.alloc(%ctx) : memref<1xi64, 1>
  %pool = hip.get_pool(%ctx, %c64) : memref<?xi8, 1>
  %lp = memref.view %pool[%c0][] : memref<?xi8, 1> to memref<1xi64, 1>
  func.call @retain(%la) : (memref<1xi64, 1>) -> ()
  func.call @retain(%lp) : (memref<1xi64, 1>) -> ()
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%la : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%lp : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  func.call @update_retained(%ctx) : (!hip.context) -> ()
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%la : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%lp : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @escaped_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.call @update_retained
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(3 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached

// -----

// Calls that may run more than once per Compute get no key (-1): those in a
// function something references and those in a loop.
func.func private @body(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l: memref<1xi64, 1>, %out: memref<1x4x384xf16, 1>) {
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

func.func @caller(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l: memref<1xi64, 1>, %out: memref<1x4x384xf16, 1>) {
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  func.call @body(%ctx, %q, %k, %v, %l, %out)
      : (!hip.context, memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
         memref<1x2x64x96xf16, 1>, memref<1xi64, 1>,
         memref<1x4x384xf16, 1>) -> ()
  return
}

func.func @looped(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l: memref<1xi64, 1>, %out: memref<1x4x384xf16, 1>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  cf.br ^loop(%c0 : index)
^loop(%i: index):
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  %next = arith.addi %i, %c1 : index
  %done = arith.cmpi eq, %next, %n : index
  cf.cond_br %done, ^exit, ^loop(%next : index)
^exit:
  return
}

// CHECK-LABEL: @body(
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK-LABEL: llvm.func @caller(
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached
// CHECK-LABEL: llvm.func @looped(
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_gqa_cached

// -----

func.func @split_head_dims(%ctx: !hip.context, %q: memref<1x1x1536xf16, 1>,
    %k: memref<1x8x16x192xf16, 1>, %v: memref<1x8x16x128xf16, 1>,
    %out: memref<1x1x1024xf16, 1>) {
  // expected-error @+2 {{runtime needs one head dim for key and value}}
  // expected-error @+1 {{failed to legalize operation 'hip.gqa_cached'}}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x1x1536xf16, 1>, memref<1x8x16x192xf16, 1>,
          memref<1x8x16x128xf16, 1>)
      outs(%out : memref<1x1x1024xf16, 1>)
      {num_heads = 8 : i64, kv_num_heads = 8 : i64, scale = 0.072 : f32}
  return
}

// -----

func.func @f32(%ctx: !hip.context, %q: memref<1x1x512xf32, 1>,
    %k: memref<1x8x16x64xf32, 1>, %v: memref<1x8x16x64xf32, 1>,
    %out: memref<1x1x512xf32, 1>) {
  // expected-error @+2 {{runtime supports fp16 only}}
  // expected-error @+1 {{failed to legalize operation 'hip.gqa_cached'}}
  hip.gqa_cached(%ctx)
      ins(%q, %k, %v : memref<1x1x512xf32, 1>, memref<1x8x16x64xf32, 1>,
          memref<1x8x16x64xf32, 1>)
      outs(%out : memref<1x1x512xf32, 1>)
      {num_heads = 8 : i64, kv_num_heads = 8 : i64, scale = 0.125 : f32}
  return
}
