// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.kv_attention lowers to a wrap_kv_attention call:
// - the op's own op-state slot (its GEMM descriptor cache)
// - 5 pointers (query, key, value, kv_seqlen, output), null without kv_seqlen
// - num_heads, kv_num_heads and scale as constants
// - batch and query length from query dims 0/1, buffer rows from key dim 2,
//   then the key and value head dims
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
    hip.kv_attention(%ctx)
        ins(%q, %k, %v : memref<1x?x1024xf16, 1>, memref<1x2x?x128xf16, 1>,
            memref<1x2x?x128xf16, 1>)
        kv_seqlen(%lengths : memref<1xi64, 1>)
        outs(%out : memref<1x?x1024xf16, 1>)
        {num_heads = 8 : i64, kv_num_heads = 2 : i64, scale = 0.0625 : f32}
    return
  }

  // CHECK-LABEL: llvm.func @kv_lengths
  // CHECK: %[[SLOT:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[H:.*]] = llvm.mlir.constant(8 : i64) : i64
  // CHECK-NEXT: %[[G:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: %[[SCALE:.*]] = llvm.mlir.constant(6.250000e-02 : f32) : f32
  // CHECK: %[[DK:.*]] = llvm.mlir.constant(128 : i64) : i64
  // CHECK-NEXT: %[[DV:.*]] = llvm.mlir.constant(128 : i64) : i64
  // CHECK-NEXT: %[[KEY:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: llvm.call @wrap_kv_attention(%{{[^,]*}}, %[[SLOT]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[H]], %[[G]], %[[SCALE]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[DK]], %[[DV]], %[[KEY]])
  // CHECK-SAME: (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, i64, i64, i64, i64, i64, i32) -> i32

  // ===== no kv_seqlen: null pointer, static geometry =====
  func.func @all_rows(%ctx: !hip.context,
                      %q: memref<2x1x512xf16, 1>,
                      %k: memref<2x8x77x64xf16, 1>,
                      %v: memref<2x8x77x64xf16, 1>,
                      %out: memref<2x1x512xf16, 1>) {
    hip.kv_attention(%ctx)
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
  // CHECK: %[[NOKEY:.*]] = llvm.mlir.constant(-1 : i32) : i32
  // CHECK-NEXT: llvm.call @wrap_kv_attention(%{{[^,]*}}, %[[SLOT1]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[B]], %[[S]], %[[T]], %{{[^,]*}}, %{{[^,]*}}, %[[NOKEY]])
}

// -----

// Calls reading %l0 share a key until %l0 is written; %l1 has its own. The
// key follows the two head-dim constants (96).
func.func @shared_lengths(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l0: memref<1xi64, 1>, %l1: memref<1xi64, 1>,
    %out: memref<1x4x384xf16, 1>) {
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l1 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  %c0 = arith.constant 0 : index
  %len = arith.constant 37 : i64
  memref.store %len, %l0[%c0] : memref<1xi64, 1>
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l0 : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @shared_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention

// -----

// Lengths in a pool view keep their key across writes to other views of the
// pool; a write through their own view gives a new key.
func.func @pool_lengths(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %pool: memref<64xi8, 1>, %out: memref<1x4x384xf16, 1>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %l = memref.view %pool[%c0][] : memref<64xi8, 1> to memref<1xi64, 1>
  %other = memref.view %pool[%c8][] : memref<64xi8, 1> to memref<1xi64, 1>
  %len = arith.constant 37 : i64
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  memref.store %len, %other[%c0] : memref<1xi64, 1>
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  memref.store %len, %l[%c0] : memref<1xi64, 1>
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

// CHECK-LABEL: llvm.func @pool_lengths
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention

// -----

// Calls that may run more than once per Compute get no key (-1): those in a
// function something references and those in a loop.
func.func private @body(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l: memref<1xi64, 1>, %out: memref<1x4x384xf16, 1>) {
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x4x384xf16, 1>, memref<1x2x64x96xf16, 1>,
          memref<1x2x64x96xf16, 1>)
      kv_seqlen(%l : memref<1xi64, 1>) outs(%out : memref<1x4x384xf16, 1>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.102 : f32}
  return
}

func.func @caller(%ctx: !hip.context, %q: memref<1x4x384xf16, 1>,
    %k: memref<1x2x64x96xf16, 1>, %v: memref<1x2x64x96xf16, 1>,
    %l: memref<1xi64, 1>, %out: memref<1x4x384xf16, 1>) {
  hip.kv_attention(%ctx)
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
  hip.kv_attention(%ctx)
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
// CHECK-NEXT: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention
// CHECK-LABEL: llvm.func @caller(
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention
// CHECK-LABEL: llvm.func @looped(
// CHECK: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.call @wrap_kv_attention

// -----

func.func @split_head_dims(%ctx: !hip.context, %q: memref<1x1x1536xf16, 1>,
    %k: memref<1x8x16x192xf16, 1>, %v: memref<1x8x16x128xf16, 1>,
    %out: memref<1x1x1024xf16, 1>) {
  // expected-error @+2 {{runtime needs one head dim for key and value}}
  // expected-error @+1 {{failed to legalize operation 'hip.kv_attention'}}
  hip.kv_attention(%ctx)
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
  // expected-error @+1 {{failed to legalize operation 'hip.kv_attention'}}
  hip.kv_attention(%ctx)
      ins(%q, %k, %v : memref<1x1x512xf32, 1>, memref<1x8x16x64xf32, 1>,
          memref<1x8x16x64xf32, 1>)
      outs(%out : memref<1x1x512xf32, 1>)
      {num_heads = 8 : i64, kv_num_heads = 8 : i64, scale = 0.125 : f32}
  return
}
