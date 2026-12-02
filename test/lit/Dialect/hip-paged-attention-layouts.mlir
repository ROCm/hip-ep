// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Bufferization may expose views before the normal promotion pass runs.
// Use its default/UVA memory space; explicit address-space ABI conversion is
// covered by the existing Page lowering tests. The full copy path is covered
// by the Split-to-Page pipeline test.
// RUN: hip-mlir-opt --split-input-file --hip-promote-strided-operands %s | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-promote-strided-operands --convert-hip-to-llvm %s | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func.func @test_paged_attention_static
// CHECK: %[[K:.*]] = memref.alloc() : memref<4x128xf16>
// CHECK: memref.copy %{{.*}}, %[[K]]
// CHECK: %[[V:.*]] = memref.alloc() : memref<4x128xf16>
// CHECK: memref.copy %{{.*}}, %[[V]]
// CHECK: hip.paged_attention
// CHECK-SAME: key(%[[K]]
// CHECK-SAME: value(%[[V]]
// CHECK: memref.dealloc %[[K]]
// CHECK: memref.dealloc %[[V]]
// LLVM: llvm.call @wrap_paged_attention
module {
  func.func @test_paged_attention_static(
      %ctx: !hip.context,
      %query: memref<4x256xf16>,
      %key: memref<4x128xf16, strided<[256, 1], offset: 128>>,
      %value: memref<4x128xf16, strided<[256, 1], offset: 128>>,
      %key_cache: memref<8x16x2x64xf16>,
      %value_cache: memref<8x16x2x64xf16>,
      %cum_seq: memref<2xi32>,
      %past_seqlens: memref<1xi32>,
      %block_table: memref<1x8xi32>,
      %output: memref<4x256xf16>,
      %key_cache_out: memref<8x16x2x64xf16>,
      %value_cache_out: memref<8x16x2x64xf16>) {
    hip.paged_attention(%ctx)
        ins(%query, %key_cache, %value_cache, %cum_seq, %past_seqlens,
            %block_table :
            memref<4x256xf16>, memref<8x16x2x64xf16>,
            memref<8x16x2x64xf16>, memref<2xi32>, memref<1xi32>,
            memref<1x8xi32>)
        key(%key : memref<4x128xf16, strided<[256, 1], offset: 128>>)
        value(%value : memref<4x128xf16, strided<[256, 1], offset: 128>>)
        outs(%output, %key_cache_out, %value_cache_out :
             memref<4x256xf16>, memref<8x16x2x64xf16>,
             memref<8x16x2x64xf16>)
        {num_heads = 4 : i64, kv_num_heads = 2 : i64}
    return
  }
}

// -----

// CHECK-LABEL: func.func @paged_mrope_extents
// CHECK: %[[Q:.*]] = memref.alloc({{.*}}) : memref<?x6144xf32>
// CHECK: memref.copy %{{.*}}, %[[Q]]
// CHECK: %[[K:.*]] = memref.alloc({{.*}}) : memref<?x1024xf32>
// CHECK: memref.copy %{{.*}}, %[[K]]
// CHECK: %[[V:.*]] = memref.alloc({{.*}}) : memref<?x1024xf16>
// CHECK: memref.copy %{{.*}}, %[[V]]
// CHECK: hip.paged_mrope_attention
// CHECK-SAME: %[[Q]], %[[K]], %[[V]]
// LLVM: llvm.call @wrap_paged_attention_mrope_v3
module {
  func.func @paged_mrope_extents(%ctx: !hip.context,
      %q: memref<?x6144xf32, strided<[8192, 1]>>, %k: memref<?x1024xf32, strided<[8192, 1], offset: 6144>>, %v: memref<?x1024xf16, strided<[8192, 1], offset: 7168>>,
      %kp: memref<?x?x4x256xf16>, %vp: memref<?x?x4x256xf16>,
      %cum: memref<?xi32>, %past: memref<?xi32>, %table: memref<?x?xi32>,
      %co: memref<8192x32xf32>, %si: memref<8192x32xf32>, %pos: memref<3x?xi64>,
      %out: memref<?x6144xf16>, %ko: memref<?x?x4x256xf16>, %vo: memref<?x?x4x256xf16>) {
    "hip.paged_mrope_attention"(%ctx, %q, %k, %v, %kp, %vp, %cum, %past, %table,
                                %co, %si, %pos, %out, %ko, %vo)
        {num_heads = 24 : i64, kv_num_heads = 4 : i64, rotary_dim = 64 : i64,
         mrope_section = [11, 11, 10], mrope_layout = 1 : i64}
        : (!hip.context, memref<?x6144xf32, strided<[8192, 1]>>, memref<?x1024xf32, strided<[8192, 1], offset: 6144>>, memref<?x1024xf16, strided<[8192, 1], offset: 7168>>,
           memref<?x?x4x256xf16>, memref<?x?x4x256xf16>, memref<?xi32>, memref<?xi32>,
           memref<?x?xi32>, memref<8192x32xf32>, memref<8192x32xf32>, memref<3x?xi64>,
           memref<?x6144xf16>, memref<?x?x4x256xf16>, memref<?x?x4x256xf16>) -> ()
    return
  }
}
