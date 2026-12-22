// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

// A valid op: separate key, two requests, 64 entries of state.
func.func @packed_valid(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x7x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x2051xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x7x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x2051xi32>, tensor<3xi32>) {
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 2048 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x7x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x2051xi32>, tensor<3xi32>
}

// -----

func.func @packed_too_many_blocks(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x7x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x4099xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x7x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x4099xi32>, tensor<3xi32>) {
  // expected-error @+1 {{token_budget / compress_ratio must be at most 512, got 1024}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x4099xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 4096 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x4099xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x7x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x4099xi32>, tensor<3xi32>
}

// -----

func.func @packed_bad_capacity(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x7x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x2048xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x7x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x2048xi32>, tensor<3xi32>) {
  // expected-error @+1 {{selected_indices dim 1 must be 2051, got 2048}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x2048xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 2048 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x2048xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x7x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x2048xi32>, tensor<3xi32>
}

// -----

func.func @packed_ratio_too_large(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x127x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x127xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x127x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x127xi32>, tensor<3xi32>) {
  // expected-error @+1 {{compress_ratio (64) must be in [1, 32] and token_budget (64) a positive multiple of it}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x127x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x127xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x127x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 64 : i64, token_budget = 64 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x127xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x127x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x127xi32>, tensor<3xi32>
}

// -----

func.func @packed_odd_rotary(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x63xf16>, %sin: tensor<2x8x63xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x7x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x2051xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x7x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x2051xi32>, tensor<3xi32>) {
  // expected-error @+1 {{rotary width must be even and in (0, 128], got 63}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x63xf16>, tensor<2x8x63xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 2048 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x7x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x2051xi32>, tensor<3xi32>
}

// -----

func.func @packed_too_many_heads(%ctx: !hip.context,
    %q: tensor<3x1152xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x7x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x2051xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x7x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x2051xi32>, tensor<3xi32>) {
  // expected-error @+1 {{query width must be N * 128 with 1 <= N <= 8, got 1152}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x1152xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 2048 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x7x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x2051xi32>, tensor<3xi32>
}

// -----

func.func @packed_cumulative_length(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<2xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x7x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x2051xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x7x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x2051xi32>, tensor<3xi32>) {
  // expected-error @+1 {{cumulative_sequence_lengths dim 0 must be 3, got 2}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<2xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 2048 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x7x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x2051xi32>, tensor<3xi32>
}

// -----

func.func @packed_buffer_rows(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x4x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x2051xi32>, %counts: tensor<3xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x4x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x2051xi32>, tensor<3xi32>) {
  // expected-error @+1 {{past_kv_buffer dim 1 must be 7, got 4}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x4x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
          tensor<2x4x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 2048 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x2051xi32>, tensor<3xi32>, tensor<2x64x128xf16>,
        tensor<2x4x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x2051xi32>, tensor<3xi32>
}

// -----

func.func @packed_counts_shape(%ctx: !hip.context,
    %q: tensor<3x512xf16>, %k: tensor<3x128xf16>, %qw: tensor<128xf16>,
    %kw: tensor<128xf16>, %cos: tensor<2x8x64xf16>, %sin: tensor<2x8x64xf16>,
    %cu: tensor<3xi32>, %past: tensor<2xi32>, %state: tensor<2x64x128xf16>,
    %buf: tensor<2x7x128xf16>, %lens: tensor<2x2xi32>,
    %sel: tensor<3x2051xi32>, %counts: tensor<2xi32>,
    %pstate: tensor<2x64x128xf16>, %pbuf: tensor<2x7x128xf16>,
    %plens: tensor<2x2xi32>)
    -> (tensor<3x2051xi32>, tensor<2xi32>) {
  // expected-error @+1 {{selected_counts dim 0 must be 3, got 2}}
  %r:5 = hip.packed_sparse_attention_indexer(%ctx)
      ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
          tensor<3x512xf16>, tensor<128xf16>,
          tensor<128xf16>, tensor<2x8x64xf16>, tensor<2x8x64xf16>,
          tensor<3xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      key(%k : tensor<3x128xf16>)
      outs(%sel, %counts, %pstate, %pbuf, %plens :
          tensor<3x2051xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
          tensor<2x7x128xf16>, tensor<2x2xi32>)
      {compress_ratio = 4 : i64, token_budget = 2048 : i64,
       epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
      : tensor<3x2051xi32>, tensor<2xi32>, tensor<2x64x128xf16>,
        tensor<2x7x128xf16>, tensor<2x2xi32>
  return %r#0, %r#1 : tensor<3x2051xi32>, tensor<2xi32>
}
