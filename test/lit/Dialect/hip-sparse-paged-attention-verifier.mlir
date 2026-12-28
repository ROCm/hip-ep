// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

// A valid op: GQA 4:2, head size 128, one request with 8 blocks of 16.
func.func @spa_valid(%ctx: !hip.context,
    %q: tensor<4x512xf16>, %k: tensor<4x256xf16>, %v: tensor<4x256xf16>,
    %kc: tensor<8x16x2x128xf16>, %vc: tensor<8x16x2x128xf16>,
    %cu: tensor<2xi32>, %past: tensor<1xi32>, %bt: tensor<1x8xi32>,
    %sel: tensor<4x64xi32>, %counts: tensor<4xi32>,
    %out: tensor<4x512xf16>, %kco: tensor<8x16x2x128xf16>,
    %vco: tensor<8x16x2x128xf16>) -> tensor<4x512xf16> {
  %r:3 = hip.sparse_paged_attention(%ctx)
      ins(%q, %k, %v, %kc, %vc, %cu, %past, %bt, %sel, %counts :
          tensor<4x512xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
          tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
          tensor<1xi32>, tensor<1x8xi32>, tensor<4x64xi32>, tensor<4xi32>)
      outs(%out, %kco, %vco : tensor<4x512xf16>, tensor<8x16x2x128xf16>,
           tensor<8x16x2x128xf16>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.0 : f32}
      : tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  return %r#0 : tensor<4x512xf16>
}

// -----

func.func @spa_bad_head_size(%ctx: !hip.context,
    %q: tensor<4x256xf16>, %k: tensor<4x128xf16>, %v: tensor<4x128xf16>,
    %kc: tensor<8x16x2x64xf16>, %vc: tensor<8x16x2x64xf16>,
    %cu: tensor<2xi32>, %past: tensor<1xi32>, %bt: tensor<1x8xi32>,
    %sel: tensor<4x64xi32>, %counts: tensor<4xi32>,
    %out: tensor<4x256xf16>, %kco: tensor<8x16x2x64xf16>,
    %vco: tensor<8x16x2x64xf16>) -> tensor<4x256xf16> {
  // expected-error @+1 {{head size}}
  %r:3 = hip.sparse_paged_attention(%ctx)
      ins(%q, %k, %v, %kc, %vc, %cu, %past, %bt, %sel, %counts :
          tensor<4x256xf16>, tensor<4x128xf16>, tensor<4x128xf16>,
          tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>, tensor<2xi32>,
          tensor<1xi32>, tensor<1x8xi32>, tensor<4x64xi32>, tensor<4xi32>)
      outs(%out, %kco, %vco : tensor<4x256xf16>, tensor<8x16x2x64xf16>,
           tensor<8x16x2x64xf16>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.0 : f32}
      : tensor<4x256xf16>, tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>
  return %r#0 : tensor<4x256xf16>
}

// -----

func.func @spa_bad_heads(%ctx: !hip.context,
    %q: tensor<4x384xf16>, %k: tensor<4x256xf16>, %v: tensor<4x256xf16>,
    %kc: tensor<8x16x2x128xf16>, %vc: tensor<8x16x2x128xf16>,
    %cu: tensor<2xi32>, %past: tensor<1xi32>, %bt: tensor<1x8xi32>,
    %sel: tensor<4x64xi32>, %counts: tensor<4xi32>,
    %out: tensor<4x384xf16>, %kco: tensor<8x16x2x128xf16>,
    %vco: tensor<8x16x2x128xf16>) -> tensor<4x384xf16> {
  // expected-error @+1 {{multiple of kv_num_heads}}
  %r:3 = hip.sparse_paged_attention(%ctx)
      ins(%q, %k, %v, %kc, %vc, %cu, %past, %bt, %sel, %counts :
          tensor<4x384xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
          tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
          tensor<1xi32>, tensor<1x8xi32>, tensor<4x64xi32>, tensor<4xi32>)
      outs(%out, %kco, %vco : tensor<4x384xf16>, tensor<8x16x2x128xf16>,
           tensor<8x16x2x128xf16>)
      {num_heads = 3 : i64, kv_num_heads = 2 : i64, scale = 0.0 : f32}
      : tensor<4x384xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  return %r#0 : tensor<4x384xf16>
}

// -----

func.func @spa_bad_block_table(%ctx: !hip.context,
    %q: tensor<4x512xf16>, %k: tensor<4x256xf16>, %v: tensor<4x256xf16>,
    %kc: tensor<8x16x2x128xf16>, %vc: tensor<8x16x2x128xf16>,
    %cu: tensor<2xi32>, %past: tensor<1xi32>, %bt: tensor<2x8xi32>,
    %sel: tensor<4x64xi32>, %counts: tensor<4xi32>,
    %out: tensor<4x512xf16>, %kco: tensor<8x16x2x128xf16>,
    %vco: tensor<8x16x2x128xf16>) -> tensor<4x512xf16> {
  // expected-error @+1 {{block_table}}
  %r:3 = hip.sparse_paged_attention(%ctx)
      ins(%q, %k, %v, %kc, %vc, %cu, %past, %bt, %sel, %counts :
          tensor<4x512xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
          tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
          tensor<1xi32>, tensor<2x8xi32>, tensor<4x64xi32>, tensor<4xi32>)
      outs(%out, %kco, %vco : tensor<4x512xf16>, tensor<8x16x2x128xf16>,
           tensor<8x16x2x128xf16>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.0 : f32}
      : tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  return %r#0 : tensor<4x512xf16>
}

// -----

func.func @spa_bad_selected_counts(%ctx: !hip.context,
    %q: tensor<4x512xf16>, %k: tensor<4x256xf16>, %v: tensor<4x256xf16>,
    %kc: tensor<8x16x2x128xf16>, %vc: tensor<8x16x2x128xf16>,
    %cu: tensor<2xi32>, %past: tensor<1xi32>, %bt: tensor<1x8xi32>,
    %sel: tensor<4x64xi32>, %counts: tensor<3xi32>,
    %out: tensor<4x512xf16>, %kco: tensor<8x16x2x128xf16>,
    %vco: tensor<8x16x2x128xf16>) -> tensor<4x512xf16> {
  // expected-error @+1 {{selected_counts}}
  %r:3 = hip.sparse_paged_attention(%ctx)
      ins(%q, %k, %v, %kc, %vc, %cu, %past, %bt, %sel, %counts :
          tensor<4x512xf16>, tensor<4x256xf16>, tensor<4x256xf16>,
          tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>, tensor<2xi32>,
          tensor<1xi32>, tensor<1x8xi32>, tensor<4x64xi32>, tensor<3xi32>)
      outs(%out, %kco, %vco : tensor<4x512xf16>, tensor<8x16x2x128xf16>,
           tensor<8x16x2x128xf16>)
      {num_heads = 4 : i64, kv_num_heads = 2 : i64, scale = 0.0 : f32}
      : tensor<4x512xf16>, tensor<8x16x2x128xf16>, tensor<8x16x2x128xf16>
  return %r#0 : tensor<4x512xf16>
}
