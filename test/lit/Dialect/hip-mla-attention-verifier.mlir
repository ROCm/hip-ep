// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @scales_without_block(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %ks: memref<2048xf16, 1>, %vs: memref<4096xf16, 1>,
    %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{k_b_scales and v_b_scales are required exactly when block_size > 0}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      k_b_scales(%ks : memref<2048xf16, 1>)
      v_b_scales(%vs : memref<4096xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @cache_width(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x256xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{cache must be [B, 1, T, kv_lora_rank + qk_rope_dim]}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x256xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @cache_heads(%ctx: !hip.context,
    %q: memref<2x1x4096xf16, 1>, %cache: memref<2x2x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %out: memref<2x1x4096xf16, 1>) {
  // expected-error @+1 {{cache must be [B, 1, T, kv_lora_rank + qk_rope_dim]}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<2x1x4096xf16, 1>,
          memref<2x2x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      outs(%out : memref<2x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @small_block(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<2048x64x2xui8, 1>, %vb: memref<4096x64x2xui8, 1>,
    %ks: memref<131072xf16, 1>, %vs: memref<262144xf16, 1>,
    %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{block_size must be 0 or a power of two >= 16 that divides kv_lora_rank}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<2048x64x2xui8, 1>,
          memref<4096x64x2xui8, 1>)
      k_b_scales(%ks : memref<131072xf16, 1>)
      v_b_scales(%vs : memref<262144xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32,
       block_size = 4 : i64}
  return
}

// -----

func.func @scale_size(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<2048x2x64xui8, 1>, %vb: memref<4096x2x64xui8, 1>,
    %ks: memref<1xf16, 1>, %vs: memref<8192xf16, 1>,
    %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{k_b_scales/v_b_scales must hold num_heads * dim * (kv_lora_rank / block_size) elements}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<2048x2x64xui8, 1>,
          memref<4096x2x64xui8, 1>)
      k_b_scales(%ks : memref<1xf16, 1>)
      v_b_scales(%vs : memref<8192xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32,
       block_size = 128 : i64}
  return
}

// -----

func.func @zero_points_without_block(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %kz: memref<2048xui8, 1>, %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{zero points need block_size > 0}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      k_b_zero_points(%kz : memref<2048xui8, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

// Two blocks per row pack into one byte: 4096 rows of v_b take 4096 bytes.
func.func @zero_point_size(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<2048x2x64xui8, 1>, %vb: memref<4096x2x64xui8, 1>,
    %ks: memref<4096xf16, 1>, %vs: memref<8192xf16, 1>,
    %vz: memref<8192xui8, 1>, %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{k_b_zero_points/v_b_zero_points must be packed uint8}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<2048x2x64xui8, 1>,
          memref<4096x2x64xui8, 1>)
      k_b_scales(%ks : memref<4096xf16, 1>)
      v_b_scales(%vs : memref<8192xf16, 1>)
      v_b_zero_points(%vz : memref<8192xui8, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32,
       block_size = 128 : i64}
  return
}

// -----

func.func @zero_point_type(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<2048x2x64xui8, 1>, %vb: memref<4096x2x64xui8, 1>,
    %ks: memref<4096xf16, 1>, %vs: memref<8192xf16, 1>,
    %kz: memref<2048xf16, 1>, %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{k_b_zero_points/v_b_zero_points must be packed uint8}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<2048x2x64xui8, 1>,
          memref<4096x2x64xui8, 1>)
      k_b_scales(%ks : memref<4096xf16, 1>)
      v_b_scales(%vs : memref<8192xf16, 1>)
      k_b_zero_points(%kz : memref<2048xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32,
       block_size = 128 : i64}
  return
}

// -----

func.func @int4_weight_shape(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<2048x4x32xui8, 1>, %vb: memref<4096x2x64xui8, 1>,
    %ks: memref<4096xf16, 1>, %vs: memref<8192xf16, 1>,
    %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{k_b/v_b must be fp16 [kv_lora_rank, num_heads * dim] or int4-packed}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<2048x4x32xui8, 1>,
          memref<4096x2x64xui8, 1>)
      k_b_scales(%ks : memref<4096xf16, 1>)
      v_b_scales(%vs : memref<8192xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32,
       block_size = 128 : i64}
  return
}

// -----

func.func @value_dim(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x2048xf16, 1>,
    %out: memref<1x1x2048xf16, 1>) {
  // expected-error @+1 {{v_dim must equal qk_nope_dim + qk_rope_dim}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x2048xf16, 1>)
      outs(%out : memref<1x1x2048xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 64 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @f32_operands(%ctx: !hip.context,
    %q: memref<1x1x4096xf32, 1>, %cache: memref<1x1x8x320xf32, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %out: memref<1x1x4096xf32, 1>) {
  // expected-error @+1 {{query, cache, output and scales must be fp16}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf32, 1>,
          memref<1x1x8x320xf32, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      outs(%out : memref<1x1x4096xf32, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @kv_seqlen_type(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %lengths: memref<1xi32, 1>, %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{kv_seqlen must be [B] int64}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      kv_seqlen(%lengths : memref<1xi32, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @zero_scale(%ctx: !hip.context,
    %q: memref<1x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{scale must be positive}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.0 : f32}
  return
}

// -----

func.func @kv_seqlen_batch(%ctx: !hip.context,
    %q: memref<2x1x4096xf16, 1>, %cache: memref<2x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %lengths: memref<1xi64, 1>, %out: memref<2x1x4096xf16, 1>) {
  // expected-error @+1 {{kv_seqlen must be [B] int64}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<2x1x4096xf16, 1>,
          memref<2x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      kv_seqlen(%lengths : memref<1xi64, 1>)
      outs(%out : memref<2x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

// A dynamic query batch does not hide two static batches that differ.
func.func @cache_batch_dynamic_query(%ctx: !hip.context,
    %q: memref<?x1x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %out: memref<2x1x4096xf16, 1>) {
  // expected-error @+1 {{query, cache and output must have the same batch}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<?x1x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      outs(%out : memref<2x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @output_seq(%ctx: !hip.context,
    %q: memref<1x4x4096xf16, 1>, %cache: memref<1x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %out: memref<1x1x4096xf16, 1>) {
  // expected-error @+1 {{query and output must have the same sequence length}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<1x4x4096xf16, 1>,
          memref<1x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      outs(%out : memref<1x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}

// -----

func.func @kv_seqlen_batch_dynamic_query(%ctx: !hip.context,
    %q: memref<?x1x4096xf16, 1>, %cache: memref<2x1x8x320xf16, 1>,
    %kb: memref<256x2048xf16, 1>, %vb: memref<256x4096xf16, 1>,
    %lengths: memref<1xi64, 1>, %out: memref<?x1x4096xf16, 1>) {
  // expected-error @+1 {{kv_seqlen must be [B] int64}}
  hip.mla_attention(%ctx)
      ins(%q, %cache, %kb, %vb : memref<?x1x4096xf16, 1>,
          memref<2x1x8x320xf16, 1>, memref<256x2048xf16, 1>,
          memref<256x4096xf16, 1>)
      kv_seqlen(%lengths : memref<1xi64, 1>)
      outs(%out : memref<?x1x4096xf16, 1>)
      {num_heads = 32 : i64, kv_lora_rank = 256 : i64, qk_nope_dim = 64 : i64,
       qk_rope_dim = 64 : i64, v_dim = 128 : i64, scale = 0.195 : f32}
  return
}
