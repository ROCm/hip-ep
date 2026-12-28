// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  func.func @main_graph(
      %query: tensor<4x512xf16>,
      %key: tensor<4x256xf16>,
      %value: tensor<4x256xf16>,
      %key_cache: tensor<8x16x2x128xf16>,
      %value_cache: tensor<8x16x2x128xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>,
      %sel: tensor<4x64xi32>,
      %counts: tensor<4xi32>)
      -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>) {

    // CHECK-LABEL: func.func @main_graph
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context,
    %none = "onnx.NoValue"() {value} : () -> none
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table, %none, %sel,
                          %counts, %none, %none, %none, %none, %none, %none,
                          %none, %none, %none, %none, %none)
        <{function_name = "SparsePagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         attention_mode = "selected_only",
         selected_kv_source = "main",
         k_quant_type = "NONE",
         v_quant_type = "NONE",
         auxiliary_cache_layout = "\00",
         scale = 2.500000e-01 : f32}
        : (tensor<4x512xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
           tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>, none, tensor<4x64xi32>,
           tensor<4xi32>, none, none, none, none, none, none, none, none, none,
           none, none)
        -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>)

    // The present caches are fresh outputs, not the past cache values.
    // CHECK: tensor.empty() : tensor<4x512xf16>
    // CHECK: %[[KCO:.*]] = tensor.empty() : tensor<8x16x2x128xf16>
    // CHECK: %[[VCO:.*]] = tensor.empty() : tensor<8x16x2x128xf16>
    // CHECK: hip.sparse_paged_attention(%[[CTX]])
    // CHECK-SAME: outs(%{{.*}}, %[[KCO]], %[[VCO]] :
    // CHECK-SAME: kv_num_heads = 2
    // CHECK-SAME: num_heads = 4
    // CHECK-SAME: scale = 2.500000e-01
    // CHECK-NOT: metadata(
    // CHECK-NOT: onnx.Custom

    return %0#0, %0#1, %0#2
        : tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  }

  func.func @test_metadata_and_dynamic_tokens(
      %query: tensor<?x512xf16>,
      %key: tensor<?x256xf16>,
      %value: tensor<?x256xf16>,
      %key_cache: tensor<8x16x2x128xf16>,
      %value_cache: tensor<8x16x2x128xf16>,
      %cum_seq: tensor<?xi32>,
      %past_seqlens: tensor<?xi32>,
      %block_table: tensor<?x8xi32>,
      %sel: tensor<?x64xi32>,
      %counts: tensor<?xi32>,
      %metadata: tensor<5xi32>)
      -> (tensor<?x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>) {

    // CHECK-LABEL: func.func @test_metadata_and_dynamic_tokens
    %none = "onnx.NoValue"() {value} : () -> none
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table, %none, %sel,
                          %counts, %none, %none, %none, %none, %none, %none,
                          %none, %none, %none, %none, %metadata)
        <{function_name = "SparsePagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         attention_mode = "selected_only",
         selected_kv_source = "main"}
        : (tensor<?x512xf16>, tensor<?x256xf16>, tensor<?x256xf16>,
           tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<?xi32>,
           tensor<?xi32>, tensor<?x8xi32>, none, tensor<?x64xi32>,
           tensor<?xi32>, none, none, none, none, none, none, none, none, none,
           none, tensor<5xi32>)
        -> (tensor<?x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>)

    // The metadata stays an operand; an unset scale is elided (1 / sqrt(D)).
    // CHECK: tensor.empty(%{{.*}}) : tensor<?x512xf16>
    // CHECK: hip.sparse_paged_attention(%{{.*}}) ins({{.*}}) metadata(%{{.*}} : tensor<5xi32>) outs(
    // CHECK-NOT: scale
    // CHECK-NOT: onnx.Custom

    return %0#0, %0#1, %0#2
        : tensor<?x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  }

  func.func @test_rotary_not_supported(
      %query: tensor<4x512xf16>,
      %key: tensor<4x256xf16>,
      %value: tensor<4x256xf16>,
      %key_cache: tensor<8x16x2x128xf16>,
      %value_cache: tensor<8x16x2x128xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>,
      %sel: tensor<4x64xi32>,
      %counts: tensor<4xi32>)
      -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>) {

    // CHECK-LABEL: func.func @test_rotary_not_supported
    %none = "onnx.NoValue"() {value} : () -> none
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table, %none, %sel,
                          %counts)
        <{function_name = "SparsePagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         do_rotary = 1 : si64}
        : (tensor<4x512xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
           tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>, none, tensor<4x64xi32>,
           tensor<4xi32>)
        -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>)

    // CHECK: onnx.Custom
    // CHECK-NOT: hip.sparse_paged_attention

    return %0#0, %0#1, %0#2
        : tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  }

  func.func @test_other_modes_not_supported(
      %query: tensor<4x512xf16>,
      %key: tensor<4x256xf16>,
      %value: tensor<4x256xf16>,
      %key_cache: tensor<8x16x2x128xf16>,
      %value_cache: tensor<8x16x2x128xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>,
      %sel: tensor<4x64xi32>,
      %counts: tensor<4xi32>)
      -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>) {

    // CHECK-LABEL: func.func @test_other_modes_not_supported
    %none = "onnx.NoValue"() {value} : () -> none
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table, %none, %sel,
                          %counts)
        <{function_name = "SparsePagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         attention_mode = "selected_plus_window"}
        : (tensor<4x512xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
           tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>, none, tensor<4x64xi32>,
           tensor<4xi32>)
        -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>)

    // CHECK: onnx.Custom
    // CHECK-NOT: hip.sparse_paged_attention

    return %0#0, %0#1, %0#2
        : tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  }

  func.func @test_slot_mapping_not_supported(
      %query: tensor<4x512xf16>,
      %key: tensor<4x256xf16>,
      %value: tensor<4x256xf16>,
      %key_cache: tensor<8x16x2x128xf16>,
      %value_cache: tensor<8x16x2x128xf16>,
      %cum_seq: tensor<2xi32>,
      %past_seqlens: tensor<1xi32>,
      %block_table: tensor<1x8xi32>,
      %slots: tensor<4xi32>,
      %sel: tensor<4x64xi32>,
      %counts: tensor<4xi32>)
      -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>) {

    // CHECK-LABEL: func.func @test_slot_mapping_not_supported
    %0:3 = "onnx.Custom"(%query, %key, %value, %key_cache, %value_cache,
                          %cum_seq, %past_seqlens, %block_table, %slots, %sel,
                          %counts)
        <{function_name = "SparsePagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64}
        : (tensor<4x512xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
           tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>, tensor<4xi32>, tensor<4x64xi32>,
           tensor<4xi32>)
        -> (tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>)

    // CHECK: onnx.Custom
    // CHECK-NOT: hip.sparse_paged_attention

    return %0#0, %0#1, %0#2
        : tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  }
}
