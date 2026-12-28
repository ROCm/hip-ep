// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<1x640xf16>) -> tensor<1x640xf16> {
    return %arg0 : tensor<1x640xf16>
  }

  // The paged-attention export: separate key, a batch of requests with fixed
  // capacity state, the csa-only inputs and the gate buffer output omitted.
  func.func @packed_qsa(
      %q: tensor<?x512xf16>,
      %k: tensor<?x128xf16>,
      %qw: tensor<128xf16>,
      %kw: tensor<128xf16>,
      %cos: tensor<?x?x64xf16>,
      %sin: tensor<?x?x64xf16>,
      %cu: tensor<?xi32>,
      %past: tensor<?xi32>,
      %state: tensor<?x262144x128xf16>,
      %buf: tensor<?x7x128xf16>,
      %lens: tensor<?x2xi32>
  ) -> (tensor<?x2051xi32>, tensor<?xi32>, tensor<?x262144x128xf16>, tensor<?x7x128xf16>, tensor<?x2xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %sel, %counts, %pstate, %pbuf, %pgate, %plens = "onnx.Custom"(%q, %k, %qw, %kw, %cos, %sin, %cu, %past, %none, %none, %none, %none, %state, %buf, %none, %lens) {
      function_name = "PackedSparseAttentionIndexer",
      domain_name = "com.microsoft",
      policy_mode = "qsa",
      compress_ratio = 4 : si64,
      token_budget = 2048 : si64,
      state_capacity = 262144 : si64,
      epsilon = 9.99999997E-7 : f32,
      scale = 0.0883883461 : f32
    } : (tensor<?x512xf16>, tensor<?x128xf16>, tensor<128xf16>, tensor<128xf16>, tensor<?x?x64xf16>, tensor<?x?x64xf16>, tensor<?xi32>, tensor<?xi32>, none, none, none, none, tensor<?x262144x128xf16>, tensor<?x7x128xf16>, none, tensor<?x2xi32>)
      -> (tensor<?x2051xi32>, tensor<?xi32>, tensor<?x262144x128xf16>, tensor<?x7x128xf16>, none, tensor<?x2xi32>)
    return %sel, %counts, %pstate, %pbuf, %plens : tensor<?x2051xi32>, tensor<?xi32>, tensor<?x262144x128xf16>, tensor<?x7x128xf16>, tensor<?x2xi32>
  }

  // CHECK-LABEL: func.func @packed_qsa
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<?x512xf16>, %[[K:.*]]: tensor<?x128xf16>, %[[QW:.*]]: tensor<128xf16>, %[[KW:.*]]: tensor<128xf16>, %[[COS:.*]]: tensor<?x?x64xf16>, %[[SIN:.*]]: tensor<?x?x64xf16>, %[[CU:.*]]: tensor<?xi32>, %[[PAST:.*]]: tensor<?xi32>, %[[STATE:.*]]: tensor<?x262144x128xf16>, %[[BUF:.*]]: tensor<?x7x128xf16>, %[[LENS:.*]]: tensor<?x2xi32>)
  // The inits take their dynamic leading dim from the query or the past state.
  // CHECK: %[[T:.*]] = tensor.dim %[[Q]], %{{.*}}
  // CHECK: %[[SEL:.*]] = tensor.empty(%[[T]]) : tensor<?x2051xi32>
  // CHECK: %[[T2:.*]] = tensor.dim %[[Q]], %{{.*}}
  // CHECK: %[[COUNTS:.*]] = tensor.empty(%[[T2]]) : tensor<?xi32>
  // CHECK: %[[B:.*]] = tensor.dim %[[STATE]], %{{.*}}
  // CHECK: %[[PSTATE:.*]] = tensor.empty(%[[B]]) : tensor<?x262144x128xf16>
  // CHECK: %[[B2:.*]] = tensor.dim %[[BUF]], %{{.*}}
  // CHECK: %[[PBUF:.*]] = tensor.empty(%[[B2]]) : tensor<?x7x128xf16>
  // CHECK: %[[B3:.*]] = tensor.dim %[[LENS]], %{{.*}}
  // CHECK: %[[PLENS:.*]] = tensor.empty(%[[B3]]) : tensor<?x2xi32>
  // CHECK: %[[R:.*]]:5 = hip.packed_sparse_attention_indexer(%[[CTX]]) ins(%[[Q]], %[[QW]], %[[KW]], %[[COS]], %[[SIN]], %[[CU]], %[[PAST]], %[[STATE]], %[[BUF]], %[[LENS]] : tensor<?x512xf16>, tensor<128xf16>, tensor<128xf16>, tensor<?x?x64xf16>, tensor<?x?x64xf16>, tensor<?xi32>, tensor<?xi32>, tensor<?x262144x128xf16>, tensor<?x7x128xf16>, tensor<?x2xi32>) key(%[[K]] : tensor<?x128xf16>) outs(%[[SEL]], %[[COUNTS]], %[[PSTATE]], %[[PBUF]], %[[PLENS]] : tensor<?x2051xi32>, tensor<?xi32>, tensor<?x262144x128xf16>, tensor<?x7x128xf16>, tensor<?x2xi32>) {compress_ratio = 4 : i64, epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32, token_budget = 2048 : i64}
  // CHECK: return %[[R]]#0, %[[R]]#1, %[[R]]#2, %[[R]]#3, %[[R]]#4

  // Without a key operand the query holds the packed query/key projection.
  func.func @packed_qsa_packed_key(
      %qk: tensor<4x640xf32>,
      %qw: tensor<128xf32>,
      %kw: tensor<128xf32>,
      %cos: tensor<64x32xf32>,
      %sin: tensor<64x32xf32>,
      %cu: tensor<3xi32>,
      %past: tensor<2xi32>,
      %state: tensor<2x512x128xf32>,
      %buf: tensor<2x15x128xf32>,
      %lens: tensor<2x2xi32>
  ) -> (tensor<4x71xi32>, tensor<4xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %sel, %counts, %pstate, %pbuf, %pgate, %plens = "onnx.Custom"(%qk, %none, %qw, %kw, %cos, %sin, %cu, %past, %none, %none, %none, %none, %state, %buf, %none, %lens) {
      function_name = "PackedSparseAttentionIndexer",
      domain_name = "com.microsoft",
      policy_mode = "qsa",
      compress_ratio = 8 : si64,
      token_budget = 64 : si64,
      state_capacity = 512 : si64
    } : (tensor<4x640xf32>, none, tensor<128xf32>, tensor<128xf32>, tensor<64x32xf32>, tensor<64x32xf32>, tensor<3xi32>, tensor<2xi32>, none, none, none, none, tensor<2x512x128xf32>, tensor<2x15x128xf32>, none, tensor<2x2xi32>)
      -> (tensor<4x71xi32>, tensor<4xi32>, tensor<2x512x128xf32>, tensor<2x15x128xf32>, none, tensor<2x2xi32>)
    return %sel, %counts : tensor<4x71xi32>, tensor<4xi32>
  }

  // CHECK-LABEL: func.func @packed_qsa_packed_key
  // CHECK: hip.packed_sparse_attention_indexer
  // CHECK-SAME: ins(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<4x640xf32>, tensor<128xf32>, tensor<128xf32>, tensor<64x32xf32>, tensor<64x32xf32>, tensor<3xi32>, tensor<2xi32>, tensor<2x512x128xf32>, tensor<2x15x128xf32>, tensor<2x2xi32>)
  // CHECK-SAME: {compress_ratio = 8 : i64, epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32, token_budget = 64 : i64}

  func.func @packed_csa_policy(
      %q: tensor<1x512xf16>,
      %k: tensor<1x128xf16>,
      %qw: tensor<128xf16>,
      %kw: tensor<128xf16>,
      %cos: tensor<1x8x64xf16>,
      %sin: tensor<1x8x64xf16>,
      %cu: tensor<2xi32>,
      %past: tensor<1xi32>,
      %state: tensor<1x64x128xf16>,
      %buf: tensor<1x7x256xf16>,
      %lens: tensor<1x2xi32>
  ) -> (tensor<1x2051xi32>, tensor<1xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %sel, %counts, %pstate, %pbuf, %pgate, %plens = "onnx.Custom"(%q, %k, %qw, %kw, %cos, %sin, %cu, %past, %none, %none, %none, %none, %state, %buf, %none, %lens) {
      function_name = "PackedSparseAttentionIndexer",
      domain_name = "com.microsoft",
      policy_mode = "csa",
      compress_ratio = 4 : si64,
      index_topk = 512 : si64,
      state_capacity = 64 : si64
    } : (tensor<1x512xf16>, tensor<1x128xf16>, tensor<128xf16>, tensor<128xf16>, tensor<1x8x64xf16>, tensor<1x8x64xf16>, tensor<2xi32>, tensor<1xi32>, none, none, none, none, tensor<1x64x128xf16>, tensor<1x7x256xf16>, none, tensor<1x2xi32>)
      -> (tensor<1x2051xi32>, tensor<1xi32>, tensor<1x64x128xf16>, tensor<1x7x256xf16>, none, tensor<1x2xi32>)
    return %sel, %counts : tensor<1x2051xi32>, tensor<1xi32>
  }

  // CHECK-LABEL: func.func @packed_csa_policy
  // CHECK-NOT: hip.packed_sparse_attention_indexer
  // CHECK: "onnx.Custom"
  // CHECK-SAME: policy_mode = "csa"

  // The csa-only gate input keeps the op on the onnx path.
  func.func @packed_gate_input(
      %q: tensor<1x512xf16>,
      %k: tensor<1x128xf16>,
      %qw: tensor<128xf16>,
      %kw: tensor<128xf16>,
      %cos: tensor<1x8x64xf16>,
      %sin: tensor<1x8x64xf16>,
      %cu: tensor<2xi32>,
      %past: tensor<1xi32>,
      %gate: tensor<1x256xf16>,
      %state: tensor<1x64x128xf16>,
      %buf: tensor<1x7x128xf16>,
      %lens: tensor<1x2xi32>
  ) -> (tensor<1x2051xi32>, tensor<1xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %sel, %counts, %pstate, %pbuf, %pgate, %plens = "onnx.Custom"(%q, %k, %qw, %kw, %cos, %sin, %cu, %past, %gate, %none, %none, %none, %state, %buf, %none, %lens) {
      function_name = "PackedSparseAttentionIndexer",
      domain_name = "com.microsoft",
      policy_mode = "qsa",
      compress_ratio = 4 : si64,
      token_budget = 2048 : si64,
      state_capacity = 64 : si64
    } : (tensor<1x512xf16>, tensor<1x128xf16>, tensor<128xf16>, tensor<128xf16>, tensor<1x8x64xf16>, tensor<1x8x64xf16>, tensor<2xi32>, tensor<1xi32>, tensor<1x256xf16>, none, none, none, tensor<1x64x128xf16>, tensor<1x7x128xf16>, none, tensor<1x2xi32>)
      -> (tensor<1x2051xi32>, tensor<1xi32>, tensor<1x64x128xf16>, tensor<1x7x128xf16>, none, tensor<1x2xi32>)
    return %sel, %counts : tensor<1x2051xi32>, tensor<1xi32>
  }

  // CHECK-LABEL: func.func @packed_gate_input
  // CHECK-NOT: hip.packed_sparse_attention_indexer
  // CHECK: "onnx.Custom"

  // The state capacity attribute must agree with past_key_state.
  func.func @packed_capacity_mismatch(
      %q: tensor<1x512xf16>,
      %k: tensor<1x128xf16>,
      %qw: tensor<128xf16>,
      %kw: tensor<128xf16>,
      %cos: tensor<1x8x64xf16>,
      %sin: tensor<1x8x64xf16>,
      %cu: tensor<2xi32>,
      %past: tensor<1xi32>,
      %state: tensor<1x64x128xf16>,
      %buf: tensor<1x7x128xf16>,
      %lens: tensor<1x2xi32>
  ) -> (tensor<1x2051xi32>, tensor<1xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %sel, %counts, %pstate, %pbuf, %pgate, %plens = "onnx.Custom"(%q, %k, %qw, %kw, %cos, %sin, %cu, %past, %none, %none, %none, %none, %state, %buf, %none, %lens) {
      function_name = "PackedSparseAttentionIndexer",
      domain_name = "com.microsoft",
      policy_mode = "qsa",
      compress_ratio = 4 : si64,
      token_budget = 2048 : si64,
      state_capacity = 128 : si64
    } : (tensor<1x512xf16>, tensor<1x128xf16>, tensor<128xf16>, tensor<128xf16>, tensor<1x8x64xf16>, tensor<1x8x64xf16>, tensor<2xi32>, tensor<1xi32>, none, none, none, none, tensor<1x64x128xf16>, tensor<1x7x128xf16>, none, tensor<1x2xi32>)
      -> (tensor<1x2051xi32>, tensor<1xi32>, tensor<1x64x128xf16>, tensor<1x7x128xf16>, none, tensor<1x2xi32>)
    return %sel, %counts : tensor<1x2051xi32>, tensor<1xi32>
  }

  // CHECK-LABEL: func.func @packed_capacity_mismatch
  // CHECK-NOT: hip.packed_sparse_attention_indexer
  // CHECK: "onnx.Custom"

  // The optional state_status result is not produced.
  func.func @packed_state_status_used(
      %q: tensor<1x512xf16>,
      %k: tensor<1x128xf16>,
      %qw: tensor<128xf16>,
      %kw: tensor<128xf16>,
      %cos: tensor<1x8x64xf16>,
      %sin: tensor<1x8x64xf16>,
      %cu: tensor<2xi32>,
      %past: tensor<1xi32>,
      %state: tensor<1x64x128xf16>,
      %buf: tensor<1x7x128xf16>,
      %lens: tensor<1x2xi32>
  ) -> (tensor<1x2051xi32>, tensor<1xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %sel, %counts, %pstate, %pbuf, %pgate, %plens, %update, %share, %status = "onnx.Custom"(%q, %k, %qw, %kw, %cos, %sin, %cu, %past, %none, %none, %none, %none, %state, %buf, %none, %lens) {
      function_name = "PackedSparseAttentionIndexer",
      domain_name = "com.microsoft",
      policy_mode = "qsa",
      compress_ratio = 4 : si64,
      token_budget = 2048 : si64,
      state_capacity = 64 : si64
    } : (tensor<1x512xf16>, tensor<1x128xf16>, tensor<128xf16>, tensor<128xf16>, tensor<1x8x64xf16>, tensor<1x8x64xf16>, tensor<2xi32>, tensor<1xi32>, none, none, none, none, tensor<1x64x128xf16>, tensor<1x7x128xf16>, none, tensor<1x2xi32>)
      -> (tensor<1x2051xi32>, tensor<1xi32>, tensor<1x64x128xf16>, tensor<1x7x128xf16>, none, tensor<1x2xi32>, none, none, tensor<1xi32>)
    return %sel, %status : tensor<1x2051xi32>, tensor<1xi32>
  }

  // CHECK-LABEL: func.func @packed_state_status_used
  // CHECK-NOT: hip.packed_sparse_attention_indexer
  // CHECK: "onnx.Custom"
}
