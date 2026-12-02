// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The compact runtime ABI must never silently drop a remaining view's offset
// or strides. This includes output views, which promotion does not copy back.
// RUN: not hip-mlir-opt --split-input-file --convert-hip-to-llvm %s 2>&1 | FileCheck %s

// CHECK: error: loc("ordinary_view"): 'hip.paged_attention' op requires identity-layout compute memrefs after strided operand promotion
module {
  func.func @test_paged_attention_static(
      %ctx: !hip.context,
      %query: memref<4x256xf16, 1>,
      %key: memref<4x128xf16, strided<[256, 1], offset: 128>, 1>,
      %value: memref<4x128xf16, strided<[256, 1], offset: 128>, 1>,
      %key_cache: memref<8x16x2x64xf16, 1>,
      %value_cache: memref<8x16x2x64xf16, 1>,
      %cum_seq: memref<2xi32, 1>,
      %past_seqlens: memref<1xi32, 1>,
      %block_table: memref<1x8xi32, 1>,
      %output: memref<4x256xf16, 1>,
      %key_cache_out: memref<8x16x2x64xf16, 1>,
      %value_cache_out: memref<8x16x2x64xf16, 1>) {
    hip.paged_attention(%ctx)
        ins(%query, %key_cache, %value_cache, %cum_seq, %past_seqlens,
            %block_table :
            memref<4x256xf16, 1>, memref<8x16x2x64xf16, 1>,
            memref<8x16x2x64xf16, 1>, memref<2xi32, 1>, memref<1xi32, 1>,
            memref<1x8xi32, 1>)
        key(%key : memref<4x128xf16, strided<[256, 1], offset: 128>, 1>)
        value(%value : memref<4x128xf16, strided<[256, 1], offset: 128>, 1>)
        outs(%output, %key_cache_out, %value_cache_out :
             memref<4x256xf16, 1>, memref<8x16x2x64xf16, 1>,
             memref<8x16x2x64xf16, 1>)
        {num_heads = 4 : i64, kv_num_heads = 2 : i64} loc("ordinary_view")
    return
  }
}

// -----

// CHECK: error: loc("ordinary_output_view"): 'hip.paged_attention' op requires identity-layout compute memrefs after strided operand promotion
module {
  func.func @test_paged_attention_static(
      %ctx: !hip.context,
      %query: memref<4x256xf16, 1>,
      %key: memref<4x128xf16, 1>,
      %value: memref<4x128xf16, 1>,
      %key_cache: memref<8x16x2x64xf16, 1>,
      %value_cache: memref<8x16x2x64xf16, 1>,
      %cum_seq: memref<2xi32, 1>,
      %past_seqlens: memref<1xi32, 1>,
      %block_table: memref<1x8xi32, 1>,
      %output: memref<4x256xf16, strided<[512, 1], offset: 8>, 1>,
      %key_cache_out: memref<8x16x2x64xf16, 1>,
      %value_cache_out: memref<8x16x2x64xf16, 1>) {
    hip.paged_attention(%ctx)
        ins(%query, %key_cache, %value_cache, %cum_seq, %past_seqlens,
            %block_table :
            memref<4x256xf16, 1>, memref<8x16x2x64xf16, 1>,
            memref<8x16x2x64xf16, 1>, memref<2xi32, 1>, memref<1xi32, 1>,
            memref<1x8xi32, 1>)
        key(%key : memref<4x128xf16, 1>)
        value(%value : memref<4x128xf16, 1>)
        outs(%output, %key_cache_out, %value_cache_out :
             memref<4x256xf16, strided<[512, 1], offset: 8>, 1>, memref<8x16x2x64xf16, 1>,
             memref<8x16x2x64xf16, 1>)
        {num_heads = 4 : i64, kv_num_heads = 2 : i64} loc("ordinary_output_view")
    return
  }
}

// -----

// CHECK: error: loc("mrope_view"): 'hip.paged_mrope_attention' op requires identity-layout compute memrefs after strided operand promotion
module {
  func.func @paged_mrope_extents(%ctx: !hip.context,
      %q: memref<?x6144xf32, strided<[8192, 1]>, 1>, %k: memref<?x1024xf32, strided<[8192, 1], offset: 6144>, 1>, %v: memref<?x1024xf16, strided<[8192, 1], offset: 7168>, 1>,
      %kp: memref<?x?x4x256xf16, 1>, %vp: memref<?x?x4x256xf16, 1>,
      %cum: memref<?xi32, 1>, %past: memref<?xi32, 1>, %table: memref<?x?xi32, 1>,
      %co: memref<8192x32xf32, 1>, %si: memref<8192x32xf32, 1>, %pos: memref<3x?xi64, 1>,
      %out: memref<?x6144xf16, 1>, %ko: memref<?x?x4x256xf16, 1>, %vo: memref<?x?x4x256xf16, 1>) {
    "hip.paged_mrope_attention"(%ctx, %q, %k, %v, %kp, %vp, %cum, %past, %table,
                                %co, %si, %pos, %out, %ko, %vo)
        {num_heads = 24 : i64, kv_num_heads = 4 : i64, rotary_dim = 64 : i64,
         mrope_section = [11, 11, 10], mrope_layout = 1 : i64}
        : (!hip.context, memref<?x6144xf32, strided<[8192, 1]>, 1>, memref<?x1024xf32, strided<[8192, 1], offset: 6144>, 1>, memref<?x1024xf16, strided<[8192, 1], offset: 7168>, 1>,
           memref<?x?x4x256xf16, 1>, memref<?x?x4x256xf16, 1>, memref<?xi32, 1>, memref<?xi32, 1>,
           memref<?x?xi32, 1>, memref<8192x32xf32, 1>, memref<8192x32xf32, 1>, memref<3x?xi64, 1>,
           memref<?x6144xf16, 1>, memref<?x?x4x256xf16, 1>, memref<?x?x4x256xf16, 1>) -> () loc("mrope_view")
    return
  }
}

// -----

// CHECK: error: loc("mrope_output_view"): 'hip.paged_mrope_attention' op requires identity-layout compute memrefs after strided operand promotion
module {
  func.func @paged_mrope_extents(%ctx: !hip.context,
      %q: memref<?x6144xf32, 1>, %k: memref<?x1024xf32, 1>, %v: memref<?x1024xf16, 1>,
      %kp: memref<?x?x4x256xf16, 1>, %vp: memref<?x?x4x256xf16, 1>,
      %cum: memref<?xi32, 1>, %past: memref<?xi32, 1>, %table: memref<?x?xi32, 1>,
      %co: memref<8192x32xf32, 1>, %si: memref<8192x32xf32, 1>, %pos: memref<3x?xi64, 1>,
      %out: memref<?x6144xf16, strided<[8192, 1], offset: 8>, 1>, %ko: memref<?x?x4x256xf16, 1>, %vo: memref<?x?x4x256xf16, 1>) {
    "hip.paged_mrope_attention"(%ctx, %q, %k, %v, %kp, %vp, %cum, %past, %table,
                                %co, %si, %pos, %out, %ko, %vo)
        {num_heads = 24 : i64, kv_num_heads = 4 : i64, rotary_dim = 64 : i64,
         mrope_section = [11, 11, 10], mrope_layout = 1 : i64}
        : (!hip.context, memref<?x6144xf32, 1>, memref<?x1024xf32, 1>, memref<?x1024xf16, 1>,
           memref<?x?x4x256xf16, 1>, memref<?x?x4x256xf16, 1>, memref<?xi32, 1>, memref<?xi32, 1>,
           memref<?x?xi32, 1>, memref<8192x32xf32, 1>, memref<8192x32xf32, 1>, memref<3x?xi64, 1>,
           memref<?x6144xf16, strided<[8192, 1], offset: 8>, 1>, memref<?x?x4x256xf16, 1>, memref<?x?x4x256xf16, 1>) -> () loc("mrope_output_view")
    return
  }
}
