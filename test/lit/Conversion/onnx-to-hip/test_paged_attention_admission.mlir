// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s
module {
  func.func @main_graph(
      %query: tensor<4x1024xf16>,
      %key: tensor<4x512xf16>,
      %value: tensor<4x512xf16>,
      %key_cache: tensor<8x16x2x256xf16>,
      %value_cache: tensor<8x16x2x256xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>)
      -> (tensor<4x1024xf16>, tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>) {


    // D256 prefill with a positive window remains unsupported.
    // CHECK-LABEL: func.func @main_graph
    // CHECK: onnx.Custom
    // CHECK-NOT: hip.paged_attention
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table)
        <{function_name = "PagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         do_rotary = 0 : si64,
         local_window_size = 8 : si64,
         scale = 2.500000e-01 : f32,
         softcap = 0.000000e+00 : f32,
         k_quant_type = "NONE",
         k_cache_dtype = "\00",
         v_cache_dtype = "\00",
         kv_cache_layout = "SEPARATE"}
        : (tensor<4x1024xf16>, tensor<4x512xf16>, tensor<4x512xf16>,
           tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>)
        -> (tensor<4x1024xf16>, tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>)


    return %0#0, %0#1, %0#2
        : tensor<4x1024xf16>, tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>
  }
  func.func @d256_decode_window(
      %query: tensor<1x1024xf16>,
      %key: tensor<1x512xf16>,
      %value: tensor<1x512xf16>,
      %key_cache: tensor<8x16x2x256xf16>,
      %value_cache: tensor<8x16x2x256xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>)
      -> (tensor<1x1024xf16>, tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>) {


    // CHECK-LABEL: func.func @d256_decode_window
    // CHECK: hip.paged_attention
    // CHECK-NOT: onnx.Custom
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table)
        <{function_name = "PagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         do_rotary = 0 : si64,
         local_window_size = 8 : si64,
         scale = 2.500000e-01 : f32,
         softcap = 0.000000e+00 : f32,
         k_quant_type = "NONE",
         k_cache_dtype = "\00",
         v_cache_dtype = "\00",
         kv_cache_layout = "SEPARATE"}
        : (tensor<1x1024xf16>, tensor<1x512xf16>, tensor<1x512xf16>,
           tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>)
        -> (tensor<1x1024xf16>, tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>)


    return %0#0, %0#1, %0#2
        : tensor<1x1024xf16>, tensor<8x16x2x256xf16>, tensor<8x16x2x256xf16>
  }
  func.func @unsupported_small_head(
      %query: tensor<4x64xf16>,
      %key: tensor<4x32xf16>,
      %value: tensor<4x32xf16>,
      %key_cache: tensor<8x16x2x16xf16>,
      %value_cache: tensor<8x16x2x16xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>)
      -> (tensor<4x64xf16>, tensor<8x16x2x16xf16>, tensor<8x16x2x16xf16>) {


    // CHECK-LABEL: func.func @unsupported_small_head
    // CHECK: onnx.Custom
    // CHECK-NOT: hip.paged_attention
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table)
        <{function_name = "PagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         do_rotary = 0 : si64,
         local_window_size = -1 : si64,
         scale = 2.500000e-01 : f32,
         softcap = 0.000000e+00 : f32,
         k_quant_type = "NONE",
         k_cache_dtype = "\00",
         v_cache_dtype = "\00",
         kv_cache_layout = "SEPARATE"}
        : (tensor<4x64xf16>, tensor<4x32xf16>, tensor<4x32xf16>,
           tensor<8x16x2x16xf16>, tensor<8x16x2x16xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>)
        -> (tensor<4x64xf16>, tensor<8x16x2x16xf16>, tensor<8x16x2x16xf16>)


    return %0#0, %0#1, %0#2
        : tensor<4x64xf16>, tensor<8x16x2x16xf16>, tensor<8x16x2x16xf16>
  }
  func.func @hpg7_decode(
      %query: tensor<1x896xf16>,
      %key: tensor<1x128xf16>,
      %value: tensor<1x128xf16>,
      %key_cache: tensor<8x16x1x128xf16>,
      %value_cache: tensor<8x16x1x128xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>)
      -> (tensor<1x896xf16>, tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>) {


    // CHECK-LABEL: func.func @hpg7_decode
    // CHECK: onnx.Custom
    // CHECK-NOT: hip.paged_attention
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table)
        <{function_name = "PagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 7 : si64,
         kv_num_heads = 1 : si64,
         do_rotary = 0 : si64,
         local_window_size = -1 : si64,
         scale = 2.500000e-01 : f32,
         softcap = 0.000000e+00 : f32,
         k_quant_type = "NONE",
         k_cache_dtype = "\00",
         v_cache_dtype = "\00",
         kv_cache_layout = "SEPARATE"}
        : (tensor<1x896xf16>, tensor<1x128xf16>, tensor<1x128xf16>,
           tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>)
        -> (tensor<1x896xf16>, tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>)


    return %0#0, %0#1, %0#2
        : tensor<1x896xf16>, tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>
  }
  func.func @hpg7_prefill(
      %query: tensor<4x896xf16>,
      %key: tensor<4x128xf16>,
      %value: tensor<4x128xf16>,
      %key_cache: tensor<8x16x1x128xf16>,
      %value_cache: tensor<8x16x1x128xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>)
      -> (tensor<4x896xf16>, tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>) {


    // CHECK-LABEL: func.func @hpg7_prefill
    // CHECK: hip.paged_attention
    // CHECK-NOT: onnx.Custom
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table)
        <{function_name = "PagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 7 : si64,
         kv_num_heads = 1 : si64,
         do_rotary = 0 : si64,
         local_window_size = -1 : si64,
         scale = 2.500000e-01 : f32,
         softcap = 0.000000e+00 : f32,
         k_quant_type = "NONE",
         k_cache_dtype = "\00",
         v_cache_dtype = "\00",
         kv_cache_layout = "SEPARATE"}
        : (tensor<4x896xf16>, tensor<4x128xf16>, tensor<4x128xf16>,
           tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>)
        -> (tensor<4x896xf16>, tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>)


    return %0#0, %0#1, %0#2
        : tensor<4x896xf16>, tensor<8x16x1x128xf16>, tensor<8x16x1x128xf16>
  }
  func.func @unsupported_rotary_offset(
      %query: tensor<4x256xf16>,
      %key: tensor<4x128xf16>,
      %value: tensor<4x128xf16>,
      %key_cache: tensor<8x16x2x64xf16>,
      %value_cache: tensor<8x16x2x64xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>)
      -> (tensor<4x256xf16>, tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>) {


    // CHECK-LABEL: func.func @unsupported_rotary_offset
    // CHECK: onnx.Custom
    // CHECK-NOT: hip.paged_attention
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table)
        <{function_name = "PagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         do_rotary = 0 : si64,
         local_window_size = -1 : si64,
         scale = 2.500000e-01 : f32,
         softcap = 0.000000e+00 : f32,
         rotary_offset = 8 : si64,
         k_quant_type = "NONE",
         k_cache_dtype = "\00",
         v_cache_dtype = "\00",
         kv_cache_layout = "SEPARATE"}
        : (tensor<4x256xf16>, tensor<4x128xf16>, tensor<4x128xf16>,
           tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>)
        -> (tensor<4x256xf16>, tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>)


    return %0#0, %0#1, %0#2
        : tensor<4x256xf16>, tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>
  }
}
