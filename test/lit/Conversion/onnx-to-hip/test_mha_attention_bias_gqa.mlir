// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Decoder self-attention as onnxruntime-genai's DirectML-style builder exports
// it: MultiHeadAttention with unidirectional = 0 and an attention_bias
// [B, N, S, T] that carries the causal and padding mask.
//   * @main_graph (with a past): past_key/past_value [?, N, P, d] unshared, present =
//     concat(past, this step): bidirectional hip.gqa with the bias, present
//     buffers of P + S rows (not P, the past's length).
//   * @full_history: the graph concatenates the cache and repeats the KV heads
//     itself, so key/value [?, T, hidden] are the whole history and there is
//     no past: bidirectional hip.gqa over all T keys with seqlens_k = T.
//   * @bias_type_mismatch: a bias of another element type keeps the
//     hip.multi_head_attention lowering.
// ============================================================================

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  // CHECK-LABEL: func.func @main_graph
  func.func @main_graph(
      %q:  tensor<?x?x2048xf16>,
      %k:  tensor<?x?x2048xf16>,
      %v:  tensor<?x?x2048xf16>,
      %bias: tensor<?x16x?x?xf16>,
      %pk: tensor<?x16x?x128xf16>,
      %pv: tensor<?x16x?x128xf16>)
      -> (tensor<?x?x2048xf16>, tensor<?x16x?x128xf16>, tensor<?x16x?x128xf16>) {
    %n = "onnx.NoValue"() {value} : () -> none
    // CHECK: %[[P:.*]] = tensor.dim %{{.*}}, %c2
    // CHECK: %[[S:.*]] = tensor.dim %{{.*}}, %c1
    // CHECK: %[[T:.*]] = arith.addi %[[P]], %[[S]]
    // CHECK: tensor.empty(%{{.*}}, %[[T]]) : tensor<?x16x?x128xf16>
    // CHECK: tensor.empty(%{{.*}}, %[[T]]) : tensor<?x16x?x128xf16>
    // Positional operands: query, key, value, past_key, past_value, seqlens_k,
    // total, attention_bias.
    // CHECK: hip.gqa(%{{.*}}) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}} : {{.*}}tensor<?x16x?x?xf16>)
    // CHECK-SAME: no_causal = true
    // CHECK-NOT: hip.multi_head_attention
    %o, %pk2, %pv2 = "onnx.Custom"(%q, %k, %v, %n, %n, %bias, %pk, %pv)
         <{function_name = "MultiHeadAttention"}>
         {domain_name = "com.microsoft", num_heads = 16 : si64,
          scale = 8.838835e-02 : f32, unidirectional = 0 : si64}
         : (tensor<?x?x2048xf16>, tensor<?x?x2048xf16>, tensor<?x?x2048xf16>,
            none, none, tensor<?x16x?x?xf16>, tensor<?x16x?x128xf16>,
            tensor<?x16x?x128xf16>)
         -> (tensor<?x?x2048xf16>, tensor<?x16x?x128xf16>, tensor<?x16x?x128xf16>)
    return %o, %pk2, %pv2
        : tensor<?x?x2048xf16>, tensor<?x16x?x128xf16>, tensor<?x16x?x128xf16>
  }

  // CHECK-LABEL: func.func @full_history
  func.func @full_history(
      %q:  tensor<?x?x2048xf16>,
      %k:  tensor<?x?x2048xf16>,
      %v:  tensor<?x?x2048xf16>,
      %bias: tensor<?x32x?x?xf16>) -> tensor<?x?x2048xf16> {
    %n = "onnx.NoValue"() {value} : () -> none
    // CHECK: %[[T:.*]] = tensor.dim %{{.*}}, %c1
    // CHECK: %[[T32:.*]] = arith.index_cast %[[T]] : index to i32
    // CHECK: %[[SK:.*]] = tensor.splat %[[T32]][%{{.*}}] : tensor<?xi32>
    // CHECK: tensor.empty(%{{.*}}, %[[T]]) : tensor<?x32x?x64xf16>
    // CHECK: tensor.empty(%{{.*}}, %[[T]]) : tensor<?x32x?x64xf16>
    // Positional operands: query, key, value, seqlens_k, total, attention_bias.
    // CHECK: hip.gqa(%{{.*}}) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %[[SK]], %{{[^,]+}}, %{{[^,]+}} : {{.*}}tensor<?x32x?x?xf16>)
    // CHECK-SAME: kv_num_heads = 32 : i64, no_causal = true, num_heads = 32 : i64
    // CHECK-NOT: hip.multi_head_attention
    %o = "onnx.Custom"(%q, %k, %v, %n, %n, %bias, %n, %n)
         <{function_name = "MultiHeadAttention"}>
         {domain_name = "com.microsoft", num_heads = 32 : si64,
          scale = 1.250000e-01 : f32, unidirectional = 0 : si64}
         : (tensor<?x?x2048xf16>, tensor<?x?x2048xf16>, tensor<?x?x2048xf16>,
            none, none, tensor<?x32x?x?xf16>, none, none) -> tensor<?x?x2048xf16>
    return %o : tensor<?x?x2048xf16>
  }

  // CHECK-LABEL: func.func @bias_type_mismatch
  func.func @bias_type_mismatch(
      %q:  tensor<1x4x2048xf16>,
      %k:  tensor<1x4x2048xf16>,
      %v:  tensor<1x4x2048xf16>,
      %bias: tensor<1x32x4x4xf32>) -> tensor<1x4x2048xf16> {
    %n = "onnx.NoValue"() {value} : () -> none
    // CHECK-NOT: hip.gqa
    // CHECK: hip.multi_head_attention
    %o = "onnx.Custom"(%q, %k, %v, %n, %n, %bias, %n, %n)
         <{function_name = "MultiHeadAttention"}>
         {domain_name = "com.microsoft", num_heads = 32 : si64,
          unidirectional = 0 : si64}
         : (tensor<1x4x2048xf16>, tensor<1x4x2048xf16>, tensor<1x4x2048xf16>,
            none, none, tensor<1x32x4x4xf32>, none, none) -> tensor<1x4x2048xf16>
    return %o : tensor<1x4x2048xf16>
  }

  // CHECK-LABEL: func.func @bias_rank3
  func.func @bias_rank3(
      %q:  tensor<1x4x2048xf16>,
      %k:  tensor<1x4x2048xf16>,
      %v:  tensor<1x4x2048xf16>,
      %bias: tensor<32x4x4xf16>) -> tensor<1x4x2048xf16> {
    %n = "onnx.NoValue"() {value} : () -> none
    // CHECK-NOT: hip.gqa
    // CHECK: hip.multi_head_attention
    %o = "onnx.Custom"(%q, %k, %v, %n, %n, %bias, %n, %n)
         <{function_name = "MultiHeadAttention"}>
         {domain_name = "com.microsoft", num_heads = 32 : si64,
          unidirectional = 0 : si64}
         : (tensor<1x4x2048xf16>, tensor<1x4x2048xf16>, tensor<1x4x2048xf16>,
            none, none, tensor<32x4x4xf16>, none, none) -> tensor<1x4x2048xf16>
    return %o : tensor<1x4x2048xf16>
  }

  // A key whose hidden size is dynamic does not fit the full-history form and
  // keeps the default lowering instead of failing the match.
  // CHECK-LABEL: func.func @full_history_dynamic_hidden
  func.func @full_history_dynamic_hidden(
      %q:  tensor<?x?x2048xf16>,
      %k:  tensor<?x?x?xf16>,
      %v:  tensor<?x?x?xf16>,
      %bias: tensor<?x32x?x?xf16>) -> tensor<?x?x2048xf16> {
    %n = "onnx.NoValue"() {value} : () -> none
    // CHECK-NOT: hip.gqa
    // CHECK: hip.multi_head_attention
    %o = "onnx.Custom"(%q, %k, %v, %n, %n, %bias, %n, %n)
         <{function_name = "MultiHeadAttention"}>
         {domain_name = "com.microsoft", num_heads = 32 : si64,
          unidirectional = 0 : si64}
         : (tensor<?x?x2048xf16>, tensor<?x?x?xf16>, tensor<?x?x?xf16>,
            none, none, tensor<?x32x?x?xf16>, none, none)
         -> tensor<?x?x2048xf16>
    return %o : tensor<?x?x2048xf16>
  }

  // Causal (unidirectional = 1) with a bias and an unshared past.
  // CHECK-LABEL: func.func @causal_with_bias
  func.func @causal_with_bias(
      %q:  tensor<?x?x2048xf16>,
      %k:  tensor<?x?x2048xf16>,
      %v:  tensor<?x?x2048xf16>,
      %bias: tensor<?x16x?x?xf16>,
      %pk: tensor<?x16x?x128xf16>,
      %pv: tensor<?x16x?x128xf16>)
      -> (tensor<?x?x2048xf16>, tensor<?x16x?x128xf16>, tensor<?x16x?x128xf16>) {
    %n = "onnx.NoValue"() {value} : () -> none
    // CHECK: hip.gqa
    // CHECK-NOT: no_causal = true
    // CHECK-NOT: hip.multi_head_attention
    %o, %pk2, %pv2 = "onnx.Custom"(%q, %k, %v, %n, %n, %bias, %pk, %pv)
         <{function_name = "MultiHeadAttention"}>
         {domain_name = "com.microsoft", num_heads = 16 : si64,
          scale = 8.838835e-02 : f32, unidirectional = 1 : si64}
         : (tensor<?x?x2048xf16>, tensor<?x?x2048xf16>, tensor<?x?x2048xf16>,
            none, none, tensor<?x16x?x?xf16>, tensor<?x16x?x128xf16>,
            tensor<?x16x?x128xf16>)
         -> (tensor<?x?x2048xf16>, tensor<?x16x?x128xf16>, tensor<?x16x?x128xf16>)
    return %o, %pk2, %pv2
        : tensor<?x?x2048xf16>, tensor<?x16x?x128xf16>, tensor<?x16x?x128xf16>
  }

  // A bias broadcast over batch and heads, [1, 1, S, T], is accepted.
  // CHECK-LABEL: func.func @broadcast_bias
  func.func @broadcast_bias(
      %q:  tensor<?x?x2048xf16>,
      %k:  tensor<?x?x2048xf16>,
      %v:  tensor<?x?x2048xf16>,
      %bias: tensor<1x1x?x?xf16>) -> tensor<?x?x2048xf16> {
    %n = "onnx.NoValue"() {value} : () -> none
    // CHECK: hip.gqa
    // CHECK-SAME: tensor<1x1x?x?xf16>
    // CHECK-NOT: hip.multi_head_attention
    %o = "onnx.Custom"(%q, %k, %v, %n, %n, %bias, %n, %n)
         <{function_name = "MultiHeadAttention"}>
         {domain_name = "com.microsoft", num_heads = 32 : si64,
          scale = 1.250000e-01 : f32, unidirectional = 0 : si64}
         : (tensor<?x?x2048xf16>, tensor<?x?x2048xf16>, tensor<?x?x2048xf16>,
            none, none, tensor<1x1x?x?xf16>, none, none) -> tensor<?x?x2048xf16>
    return %o : tensor<?x?x2048xf16>
  }
}
