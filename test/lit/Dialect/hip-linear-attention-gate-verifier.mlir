// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The runtime applies g = decay_scale[h] * softplus(decay + decay_bias[h])
// per kv head in fp32 and indexes both vectors by head, so the verifier
// rejects gate operands that do not describe that prologue.
//
// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @gate_ok
// CHECK:         hip.linear_attention
func.func @gate_ok(%ctx: !hip.context, %q: tensor<1x1x256xf16>,
                   %d: tensor<1x1x2xf16>, %bias: tensor<2xf32>,
                   %scale: tensor<2xf32>, %s: tensor<1x2x128x128xf32>)
    -> tensor<1x1x256xf16> {
  %eo = tensor.empty() : tensor<1x1x256xf16>
  %es = tensor.empty() : tensor<1x2x128x128xf32>
  %y:2 = hip.linear_attention(%ctx) ins(%q, %q, %q : tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x256xf16>) past_state(%s : tensor<1x2x128x128xf32>) decay(%d : tensor<1x1x2xf16>) decay_bias(%bias : tensor<2xf32>) decay_scale(%scale : tensor<2xf32>) outs(%eo, %es : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64} : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>
  return %y#0 : tensor<1x1x256xf16>
}

// -----

func.func @bias_without_scale(%ctx: !hip.context, %q: tensor<1x1x256xf16>,
                              %d: tensor<1x1x2xf16>, %bias: tensor<2xf32>,
                              %s: tensor<1x2x128x128xf32>) -> tensor<1x1x256xf16> {
  %eo = tensor.empty() : tensor<1x1x256xf16>
  %es = tensor.empty() : tensor<1x2x128x128xf32>
  // expected-error @+1 {{decay_bias and decay_scale require each other and decay}}
  %y:2 = hip.linear_attention(%ctx) ins(%q, %q, %q : tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x256xf16>) past_state(%s : tensor<1x2x128x128xf32>) decay(%d : tensor<1x1x2xf16>) decay_bias(%bias : tensor<2xf32>) outs(%eo, %es : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64} : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>
  return %y#0 : tensor<1x1x256xf16>
}

// -----

func.func @scale_not_per_head(%ctx: !hip.context, %q: tensor<1x1x256xf16>,
                              %d: tensor<1x1x2xf16>, %bias: tensor<2xf32>,
                              %scale: tensor<4xf32>, %s: tensor<1x2x128x128xf32>)
    -> tensor<1x1x256xf16> {
  %eo = tensor.empty() : tensor<1x1x256xf16>
  %es = tensor.empty() : tensor<1x2x128x128xf32>
  // expected-error @+1 {{decay_bias and decay_scale must be [kv_num_heads] f32}}
  %y:2 = hip.linear_attention(%ctx) ins(%q, %q, %q : tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x256xf16>) past_state(%s : tensor<1x2x128x128xf32>) decay(%d : tensor<1x1x2xf16>) decay_bias(%bias : tensor<2xf32>) decay_scale(%scale : tensor<4xf32>) outs(%eo, %es : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64} : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>
  return %y#0 : tensor<1x1x256xf16>
}

// -----

func.func @decay_type_differs(%ctx: !hip.context, %q: tensor<1x1x256xf16>,
                              %d: tensor<1x1x2xf32>, %bias: tensor<2xf32>,
                              %scale: tensor<2xf32>, %s: tensor<1x2x128x128xf32>)
    -> tensor<1x1x256xf16> {
  %eo = tensor.empty() : tensor<1x1x256xf16>
  %es = tensor.empty() : tensor<1x2x128x128xf32>
  // expected-error @+1 {{a gated decay has the query element type}}
  %y:2 = hip.linear_attention(%ctx) ins(%q, %q, %q : tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x256xf16>) past_state(%s : tensor<1x2x128x128xf32>) decay(%d : tensor<1x1x2xf32>) decay_bias(%bias : tensor<2xf32>) decay_scale(%scale : tensor<2xf32>) outs(%eo, %es : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64} : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>
  return %y#0 : tensor<1x1x256xf16>
}

// -----

func.func @gate_needs_f32_state(%ctx: !hip.context, %q: tensor<1x1x256xf16>,
                                %d: tensor<1x1x2xf16>, %bias: tensor<2xf32>,
                                %scale: tensor<2xf32>, %s: tensor<1x2x128x128xf16>)
    -> tensor<1x1x256xf16> {
  %eo = tensor.empty() : tensor<1x1x256xf16>
  %es = tensor.empty() : tensor<1x2x128x128xf16>
  // expected-error @+1 {{a gated decay requires an f32 state}}
  %y:2 = hip.linear_attention(%ctx) ins(%q, %q, %q : tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x256xf16>) past_state(%s : tensor<1x2x128x128xf16>) decay(%d : tensor<1x1x2xf16>) decay_bias(%bias : tensor<2xf32>) decay_scale(%scale : tensor<2xf32>) outs(%eo, %es : tensor<1x1x256xf16>, tensor<1x2x128x128xf16>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64} : tensor<1x1x256xf16>, tensor<1x2x128x128xf16>
  return %y#0 : tensor<1x1x256xf16>
}
