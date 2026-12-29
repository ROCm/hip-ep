// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s

func.func @invalid_geglu(%ctx: !hip.context,
    %input: memref<1x1x64xf16, 1>,
    %router: memref<1x8xf16, 1>,
    %fc1_w: memref<8x128x32xui8, 1>,
    %fc1_s: memref<8x128x2xf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xf16, 1>,
    %output: memref<1x1x64xf16, 1>) {
  // expected-error@+1 {{unsupported activation_type/swiglu_fusion combination}}
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
      memref<8x128x32xui8, 1>, memref<8x128x2xf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xf16, 1>)
      outs(%output : memref<1x1x64xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 0 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "geglu"}
  return
}

// -----

func.func @invalid_relu2(%ctx: !hip.context,
    %input: memref<1x1x64xf16, 1>,
    %router: memref<1x8xf16, 1>,
    %fc1_w: memref<8x128x32xui8, 1>,
    %fc1_s: memref<8x128x2xf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xf16, 1>,
    %output: memref<1x1x64xf16, 1>) {
  // expected-error@+1 {{unsupported activation_type/swiglu_fusion combination}}
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
      memref<8x128x32xui8, 1>, memref<8x128x2xf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xf16, 1>)
      outs(%output : memref<1x1x64xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "relu2"}
  return
}

// -----

func.func @invalid_gelu(%ctx: !hip.context,
    %input: memref<1x1x64xf16, 1>,
    %router: memref<1x8xf16, 1>,
    %fc1_w: memref<8x128x32xui8, 1>,
    %fc1_s: memref<8x128x2xf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xf16, 1>,
    %output: memref<1x1x64xf16, 1>) {
  // expected-error@+1 {{unsupported activation_type/swiglu_fusion combination}}
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
      memref<8x128x32xui8, 1>, memref<8x128x2xf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xf16, 1>)
      outs(%output : memref<1x1x64xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "gelu"}
  return
}

// -----

func.func @invalid_unfused_swiglu(%ctx: !hip.context,
    %input: memref<1x1x64xf16, 1>,
    %router: memref<1x8xf16, 1>,
    %fc1_w: memref<8x128x32xui8, 1>,
    %fc1_s: memref<8x128x2xf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xf16, 1>,
    %output: memref<1x1x64xf16, 1>) {
  // expected-error@+1 {{unsupported activation_type/swiglu_fusion combination}}
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
      memref<8x128x32xui8, 1>, memref<8x128x2xf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xf16, 1>)
      outs(%output : memref<1x1x64xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 0 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "swiglu"}
  return
}

// -----

func.func @odd_geglu_fc1(%ctx: !hip.context,
    %input: memref<1x1x64xf16, 1>,
    %router: memref<1x8xf16, 1>,
    %fc1_w: memref<8x129x32xui8, 1>,
    %fc1_s: memref<8x129x2xf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xf16, 1>,
    %output: memref<1x1x64xf16, 1>) {
  // expected-error@+1 {{interleaved gate/up requires an even FC1 output width}}
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
      memref<8x129x32xui8, 1>, memref<8x129x2xf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xf16, 1>)
      outs(%output : memref<1x1x64xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "geglu"}
  return
}

// -----

func.func @bf16_geglu(%ctx: !hip.context,
    %input: memref<1x1x64xbf16, 1>,
    %router: memref<1x8xbf16, 1>,
    %fc1_w: memref<8x128x32xui8, 1>,
    %fc1_s: memref<8x128x2xbf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xbf16, 1>,
    %output: memref<1x1x64xbf16, 1>) {
  // expected-error@+1 {{expected FP16 QMoE data tensors}}
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xbf16, 1>, memref<1x8xbf16, 1>,
      memref<8x128x32xui8, 1>, memref<8x128x2xbf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xbf16, 1>)
      outs(%output : memref<1x1x64xbf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "geglu"}
  return
}

// -----

func.func @bf16_fc2_scale(%ctx: !hip.context,
    %input: memref<1x1x64xf16, 1>,
    %router: memref<1x8xf16, 1>,
    %fc1_w: memref<8x128x32xui8, 1>,
    %fc1_s: memref<8x128x2xf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xbf16, 1>,
    %output: memref<1x1x64xf16, 1>) {
  // expected-error@+1 {{expected FP16 QMoE data tensors}}
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
      memref<8x128x32xui8, 1>, memref<8x128x2xf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xbf16, 1>)
      outs(%output : memref<1x1x64xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "geglu"}
  return
}

// -----

func.func @dynamic_geglu_fc1(%ctx: !hip.context,
    %input: memref<1x1x64xf16, 1>,
    %router: memref<1x8xf16, 1>,
    %fc1_w: memref<8x?x32xui8, 1>,
    %fc1_s: memref<8x?x2xf16, 1>,
    %fc2_w: memref<8x64x32xui8, 1>,
    %fc2_s: memref<8x64x2xf16, 1>,
    %output: memref<1x1x64xf16, 1>) {
  hip.qmoe(%ctx) ins(
      %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
      memref<8x?x32xui8, 1>, memref<8x?x2xf16, 1>,
      memref<8x64x32xui8, 1>, memref<8x64x2xf16, 1>)
      outs(%output : memref<1x1x64xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64,
       activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
       swiglu_limit = 0x7F800000 : f32, activation_type = "geglu"}
  return
}
