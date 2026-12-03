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
