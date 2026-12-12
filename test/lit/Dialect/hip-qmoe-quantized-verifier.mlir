// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @quantized_block_size(%ctx: !hip.context,
    %input: memref<1x1x256xf16, 1>, %probs: memref<1x16xf16, 1>,
    %fc1_w: memref<16x256x128xui8, 1>, %fc1_s: memref<16x256x2xf16, 1>,
    %fc2_w: memref<16x256x64xui8, 1>, %fc2_s: memref<16x256x1xf16, 1>,
    %q: memref<1x1x256xi8, 1>, %qs: memref<1x1x8xf32, 1>,
    %output: memref<1x1x256xf16, 1>) {
  // expected-error @+1 {{a quantized input copy needs block_size 32, got 128}}
  hip.qmoe(%ctx) ins(%input, %probs, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x256xf16, 1>, memref<1x16xf16, 1>,
      memref<16x256x128xui8, 1>, memref<16x256x2xf16, 1>,
      memref<16x256x64xui8, 1>, memref<16x256x1xf16, 1>)
      quantized(%q, %qs : memref<1x1x256xi8, 1>, memref<1x1x8xf32, 1>)
      outs(%output : memref<1x1x256xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 4 : i64, block_size = 128 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
       activation_beta = 0.0 : f32, swiglu_limit = 7.0 : f32,
       activation_type = "swiglu"}
  return
}

// -----

func.func @quantized_scale_type(%ctx: !hip.context,
    %input: memref<1x1x256xf16, 1>, %probs: memref<1x16xf16, 1>,
    %fc1_w: memref<16x256x128xui8, 1>, %fc1_s: memref<16x256x8xf16, 1>,
    %fc2_w: memref<16x256x64xui8, 1>, %fc2_s: memref<16x256x4xf16, 1>,
    %q: memref<1x1x256xi8, 1>, %qs: memref<1x1x8xf16, 1>,
    %output: memref<1x1x256xf16, 1>) {
  // expected-error @+1 {{input_quant must be int8 and input_scale fp32}}
  hip.qmoe(%ctx) ins(%input, %probs, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
      memref<1x1x256xf16, 1>, memref<1x16xf16, 1>,
      memref<16x256x128xui8, 1>, memref<16x256x8xf16, 1>,
      memref<16x256x64xui8, 1>, memref<16x256x4xf16, 1>)
      quantized(%q, %qs : memref<1x1x256xi8, 1>, memref<1x1x8xf16, 1>)
      outs(%output : memref<1x1x256xf16, 1>)
      {expert_weight_bits = 4 : i64, k = 4 : i64, block_size = 32 : i64,
       normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
       use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
       activation_beta = 0.0 : f32, swiglu_limit = 7.0 : f32,
       activation_type = "swiglu"}
  return
}
