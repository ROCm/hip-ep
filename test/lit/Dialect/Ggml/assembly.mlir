// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s -o %t
// RUN: FileCheck %s --check-prefix=CUSTOM --input-file=%t
// RUN: hip-mlir-opt %t -o %t.roundtrip
// RUN: diff %t %t.roundtrip
// RUN: hip-mlir-opt %s --mlir-print-op-generic -o %t.generic
// RUN: FileCheck %s --check-prefix=GENERIC --input-file=%t.generic
// RUN: hip-mlir-opt %t.generic -o %t.from-generic
// RUN: diff %t %t.from-generic
// RUN: hip-mlir-opt %t --mlir-print-op-generic -o %t.roundtrip-generic
// RUN: diff %t.generic %t.roundtrip-generic

#weight = #ggml.layout<ne = [4, 3, 1, 1], nb = [2, 8, 24, 24], offset = 0>
#dynamic = #ggml.layout<ne = [8, 1*token_count, 1, 1], nb = [4, 32, 32*token_count, 32*token_count], offset = 0>

// CUSTOM-LABEL: func.func @projection
// CUSTOM: ggml.mul_mat %{{[^, ]+}}, %{{[^ ]+}}
// CUSTOM-SAME: ggml.value_id = 7 : i64
// CUSTOM-SAME: precision = #ggml.compute_precision<f32>
// CUSTOM: ggml.rms_norm %{{.*}}
// CUSTOM: ggml.add %{{.*}}, %{{.*}}
// CUSTOM: ggml.reshape %{{.*}}
func.func @projection(%weight: tensor<1x1x3x4xf16, #weight>,
    %input: tensor<1x1x2x4xf32>, %bias: tensor<1x1x1x3xf32>)
    -> tensor<1x2x1x3xf32> {
  %product = ggml.mul_mat %weight, %input {
    precision = #ggml.compute_precision<f32>, hint = 0 : i64,
    ggml.source_name = "projection", ggml.value_id = 7 : i64
  } : (tensor<1x1x3x4xf16, #weight>, tensor<1x1x2x4xf32>) -> tensor<1x1x2x3xf32>
  %norm = ggml.rms_norm %product {epsilon = 1.0e-5 : f32}
    : (tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  %sum = ggml.add %norm, %bias
    : (tensor<1x1x2x3xf32>, tensor<1x1x1x3xf32>) -> tensor<1x1x2x3xf32>
  %view = ggml.reshape %sum : (tensor<1x1x2x3xf32>) -> tensor<1x2x1x3xf32>
  return %view : tensor<1x2x1x3xf32>
}

// CUSTOM-LABEL: func.func @dynamic
// CUSTOM: ggml.rms_norm %{{[^ ]+}}
// CUSTOM-SAME: tensor<1x1x?x8xf32, #{{.*}}>
func.func @dynamic(%input: tensor<1x1x?x8xf32, #dynamic>)
    -> tensor<1x1x?x8xf32, #dynamic> {
  %result = ggml.rms_norm %input {epsilon = 1.0e-5 : f32}
    : (tensor<1x1x?x8xf32, #dynamic>) -> tensor<1x1x?x8xf32, #dynamic>
  return %result : tensor<1x1x?x8xf32, #dynamic>
}

// A single optional operand is recovered from the operand list. Default-valued
// properties and explicitly supplied properties survive both spellings.
// CUSTOM-LABEL: func.func @glu
// CUSTOM: ggml.glu %{{.*}} {
// CUSTOM-SAME: split = false
// CUSTOM: ggml.glu %{{.*}}, %{{.*}} {
// CUSTOM: ggml.glu %{{.*}}, %{{.*}} {
// CUSTOM-SAME: glu_kind = #ggml.glu_kind<swiglu_oai>
func.func @glu(%packed: tensor<1x1x2x8xf32>, %up: tensor<1x1x2x4xf32>) {
  %a = ggml.glu %packed {glu_kind = #ggml.glu_kind<swiglu>, split = false}
    : (tensor<1x1x2x8xf32>) -> tensor<1x1x2x4xf32>
  %b = ggml.glu %a, %up {glu_kind = #ggml.glu_kind<swiglu>}
    : (tensor<1x1x2x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
  %c = ggml.glu %a, %up {glu_kind = #ggml.glu_kind<swiglu_oai>,
    alpha = 1.702 : f32, limit = 7.0 : f32}
    : (tensor<1x1x2x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
  return
}

// CUSTOM-LABEL: func.func @attention
// CUSTOM: ggml.flash_attention_ext %{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} {
// CUSTOM: ggml.flash_attention_ext %{{.*}} mask %{{[^ ]+}} {
// CUSTOM: ggml.flash_attention_ext %{{.*}} sinks %{{[^ ]+}} {
// CUSTOM: ggml.flash_attention_ext %{{.*}} mask %{{[^ ]+}} sinks %{{[^ ]+}} {
// GENERIC: "ggml.flash_attention_ext"
// GENERIC-SAME: operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>
// GENERIC: "ggml.flash_attention_ext"
// GENERIC-SAME: operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>
// GENERIC: "ggml.flash_attention_ext"
// GENERIC-SAME: operandSegmentSizes = array<i32: 1, 1, 1, 0, 1>
// GENERIC: "ggml.flash_attention_ext"
// GENERIC-SAME: operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>
func.func @attention(%q: tensor<1x2x3x8xf32>, %k: tensor<1x1x4x8xf16>,
    %v: tensor<1x1x4x8xf16>, %mask: tensor<1x1x3x4xf16>, %sinks: tensor<2xf32>) {
  %a = ggml.flash_attention_ext %q, %k, %v {
    scale = 0.5 : f32, max_bias = 0.0 : f32, logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<default>
  } : (tensor<1x2x3x8xf32>, tensor<1x1x4x8xf16>, tensor<1x1x4x8xf16>) -> tensor<1x3x2x8xf32>
  %b = ggml.flash_attention_ext %q, %k, %v mask %mask {
    scale = 0.5 : f32, max_bias = 0.0 : f32, logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<default>
  } : (tensor<1x2x3x8xf32>, tensor<1x1x4x8xf16>, tensor<1x1x4x8xf16>, tensor<1x1x3x4xf16>) -> tensor<1x3x2x8xf32>
  %c = ggml.flash_attention_ext %q, %k, %v sinks %sinks {
    scale = 0.5 : f32, max_bias = 0.0 : f32, logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<default>
  } : (tensor<1x2x3x8xf32>, tensor<1x1x4x8xf16>, tensor<1x1x4x8xf16>, tensor<2xf32>) -> tensor<1x3x2x8xf32>
  %d = ggml.flash_attention_ext %q, %k, %v mask %mask sinks %sinks {
    scale = 0.5 : f32, max_bias = 0.0 : f32, logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<default>
  } : (tensor<1x2x3x8xf32>, tensor<1x1x4x8xf16>, tensor<1x1x4x8xf16>, tensor<1x1x3x4xf16>, tensor<2xf32>) -> tensor<1x3x2x8xf32>
  return
}

// A mixture of experts' routing ops survive both spellings, the sort order
// and the softmax's optional operands among them.
// CUSTOM-LABEL: func.func @routing
// CUSTOM: ggml.soft_max %{{[^ ]+}} {
// CUSTOM-SAME: max_bias = 0.000000e+00 : f32
// CUSTOM: ggml.argsort %{{.*}} {order = #ggml.sort_order<descending>}
// CUSTOM: ggml.top_k
// CUSTOM: ggml.sum_rows
// CUSTOM: ggml.div
// CUSTOM: ggml.sub
// CUSTOM: ggml.clamp
// CUSTOM: ggml.scale
// GENERIC: "ggml.soft_max"
// GENERIC-SAME: operandSegmentSizes = array<i32: 1, 0, 0>
// GENERIC: "ggml.argsort"
func.func @routing(%logits: tensor<1x1x4x8xf32>, %bias: tensor<1x1x1x8xf32>) {
  %probs = ggml.soft_max %logits {scale = 1.0 : f32, max_bias = 0.0 : f32}
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %sorted = ggml.argsort %probs {order = #ggml.sort_order<descending>}
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xi32>
  %top = ggml.top_k %probs : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xi32>
  %sum = ggml.sum_rows %probs : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x1xf32>
  %quotient = ggml.div %probs, %sum
    : (tensor<1x1x4x8xf32>, tensor<1x1x4x1xf32>) -> tensor<1x1x4x8xf32>
  %difference = ggml.sub %quotient, %bias
    : (tensor<1x1x4x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x4x8xf32>
  %floor = ggml.clamp %difference {minimum = 0.0 : f32, maximum = 1.0 : f32}
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %scaled = ggml.scale %floor {scale = 2.0 : f32, bias = 0.0 : f32}
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  return
}

// Sparse attention: the mask's optional operands say which they are by
// keyword.

// CUSTOM-LABEL: func.func @sparse_attention
// CUSTOM: ggml.lightning_indexer
// CUSTOM: ggml.top_k_mask %{{.*}}, %{{.*}} score %{{.*}} extra %{{.*}} :
// CUSTOM: ggml.top_k_mask %{{.*}}, %{{.*}} blocks %{{.*}} :
// GENERIC: "ggml.top_k_mask"
// GENERIC-SAME: operandSegmentSizes = array<i32: 1, 1, 1, 0, 1>
func.func @sparse_attention(%q: tensor<1x3x2x4xf32>, %k: tensor<1x5x1x4xf32>,
                            %w: tensor<1x1x3x2xf32>,
                            %mask: tensor<1x1x3x5xf16>,
                            %cells: tensor<1x1x1x8xf16>,
                            %picks: tensor<1x1x2x3xi32>,
                            %score: tensor<1x1x2x3xf32>,
                            %blocks: tensor<1x1x4x2xi32>,
                            %extra: tensor<1x1x2x1xi32>) {
  %scores = ggml.lightning_indexer %q, %k, %w, %mask
    : (tensor<1x3x2x4xf32>, tensor<1x5x1x4xf32>, tensor<1x1x3x2xf32>,
       tensor<1x1x3x5xf16>) -> tensor<1x1x3x5xf32>
  %kept = ggml.top_k_mask %cells, %picks score %score extra %extra
    : (tensor<1x1x1x8xf16>, tensor<1x1x2x3xi32>, tensor<1x1x2x3xf32>,
       tensor<1x1x2x1xi32>) -> tensor<1x1x2x8xf16>
  %blocked = ggml.top_k_mask %cells, %picks blocks %blocks
    : (tensor<1x1x1x8xf16>, tensor<1x1x2x3xi32>, tensor<1x1x4x2xi32>)
      -> tensor<1x1x2x8xf16>
  return
}

// Hyper-connections: the mix, an optional operand, says itself by keyword.

// CUSTOM-LABEL: func.func @hyper_connections
// CUSTOM: ggml.dsv4_hc_pre %{{.*}}, %{{.*}} {gated = true, scale = 2.500000e-01 : f32}
// CUSTOM: ggml.dsv4_hc_post %{{.*}}, %{{.*}}, %{{.*}} comb %{{.*}} :
// CUSTOM: ggml.dsv4_hc_post %{{.*}}, %{{.*}}, %{{.*}} :
// GENERIC: "ggml.dsv4_hc_post"
func.func @hyper_connections(%streams: tensor<1x2x4x8xf32>,
                             %post: tensor<1x1x2x4xf32>,
                             %comb: tensor<1x2x4x4xf32>) {
  %mixed = ggml.dsv4_hc_pre %streams, %streams {gated = true, scale = 0.25 : f32}
    : (tensor<1x2x4x8xf32>, tensor<1x2x4x8xf32>) -> tensor<1x1x2x8xf32>
  %back = ggml.dsv4_hc_post %mixed, %streams, %post comb %comb
    : (tensor<1x1x2x8xf32>, tensor<1x2x4x8xf32>, tensor<1x1x2x4xf32>,
       tensor<1x2x4x4xf32>) -> tensor<1x2x4x8xf32>
  %kept = ggml.dsv4_hc_post %mixed, %streams, %post
    : (tensor<1x1x2x8xf32>, tensor<1x2x4x8xf32>, tensor<1x1x2x4xf32>)
      -> tensor<1x2x4x8xf32>
  return
}

// A recurrent layer's ops survive both spellings: the unary function, the
// copy that makes its own destination and the in-place fill among them.
// CUSTOM-LABEL: func.func @recurrent
// CUSTOM: ggml.unary %{{.*}} {unary_kind = #ggml.unary_kind<silu>}
// CUSTOM: ggml.cont
// CUSTOM: ggml.repeat
// CUSTOM: ggml.cpy %{{[^ ]+}} {implicit_destination = true}
// CUSTOM: ggml.fill %{{.*}} {in_place = true, value = 0.000000e+00 : f32}
// CUSTOM: ggml.store
// CUSTOM: ggml.ssm_conv
// CUSTOM: ggml.gated_delta_net
// CUSTOM-SAME: state_snapshot_count = 2 : i64
// CUSTOM: ggml.arange
// GENERIC: "ggml.unary"
// GENERIC: "ggml.gated_delta_net"
func.func @recurrent(%x: tensor<1x1x2x8xf32>, %state: tensor<1x1x4x8xf32>,
                     %conv: tensor<1x1x8x5xf32>, %kernel: tensor<1x1x8x4xf32>,
                     %q: tensor<1x2x1x32xf32>, %g: tensor<1x2x1x1xf32>,
                     %s: tensor<1x1x32x32xf32>) {
  %silu = ggml.unary %x {unary_kind = #ggml.unary_kind<silu>}
    : (tensor<1x1x2x8xf32>) -> tensor<1x1x2x8xf32>
  %dense = ggml.cont %silu : (tensor<1x1x2x8xf32>) -> tensor<1x1x1x16xf32>
  %tiled = ggml.repeat %x : (tensor<1x1x2x8xf32>) -> tensor<1x1x4x8xf32>
  %ids = ggml.cpy %x {implicit_destination = true}
    : (tensor<1x1x2x8xf32>) -> tensor<1x1x2x8xi32>
  %row = ggml.view %state {byte_offset = 0 : i64, byte_strides = [4, 32, 32, 32]}
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x1x8xf32>
  %zeros = ggml.fill %row {in_place = true, value = 0.0 : f32}
    : (tensor<1x1x1x8xf32>) -> tensor<1x1x1x8xf32>
  %cleared = ggml.store %state, %zeros
    : (tensor<1x1x4x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x4x8xf32>
  %convolved = ggml.ssm_conv %conv, %kernel
    : (tensor<1x1x8x5xf32>, tensor<1x1x8x4xf32>) -> tensor<1x1x2x8xf32>
  %attention = ggml.gated_delta_net %q, %q, %q, %g, %g, %s
    {state_snapshot_count = 2 : i64}
    : (tensor<1x2x1x32xf32>, tensor<1x2x1x32xf32>, tensor<1x2x1x32xf32>,
       tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x1x32x32xf32>)
      -> tensor<1x1x66x32xf32>
  %slots = ggml.arange {start = 0.0 : f32, stop = 4.0 : f32, step = 1.0 : f32}
    : () -> tensor<1x1x1x4xf32>
  return
}
