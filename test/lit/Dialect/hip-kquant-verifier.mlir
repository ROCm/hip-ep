// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.quantize_q8_1, hip.skip_rms_norm_q8_1, hip.kquant_matmul,
// hip.kquant_matmul_q8_1, hip.kquant_swiglu_q8_1, hip.moe_route and
// hip.token_major_gqa: their printed forms parse back, and their verifiers.
// hip.kquant_matmul_q8_1, hip.kquant_swiglu_q8_1, the routed
// hip.kquant_mul_mat_id_*, hip.moe_route, hip.token_major_gqa and
// hip.ssm_scan: their printed forms parse back, and their verifiers; and
// hip.set_rows into columns of wider state rows, and hip.quantize_q8_1 and
// hip.head_norm_rope reading column windows of wider rows, and
// hip.kquant_mul_mat_id_q8_1 and hip.head_norm_rope writing them.
//
// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @projections
// CHECK: hip.skip_rms_norm_q8_1
// CHECK: hip.kquant_matmul_q8_1
// CHECK-SAME: format = "q4_k"
// CHECK: hip.kquant_swiglu_q8_1
// CHECK-SAME: gate_format = "q4_k"
// CHECK-SAME: up_format = "q6_k"
// CHECK: hip.quantize_q8_1
// CHECK: hip.kquant_matmul
// CHECK-SAME: format = "q5_k"
func.func @projections(
    %ctx: !hip.context, %x: tensor<1x1x4x512xf32>, %skip: tensor<1x1x4x512xf32>,
    %gamma: tensor<512xf32>, %sum: tensor<1x1x4x512xf32>,
    %q: tensor<1x1x4x576xui8>, %q4: tensor<864xui8>, %q5: tensor<1056xui8>,
    %q6: tensor<1260xui8>, %y: tensor<1x1x4x3xf32>)
    -> (tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>) {
  %s:2 = hip.skip_rms_norm_q8_1(%ctx)
    ins(%x, %skip, %gamma : tensor<1x1x4x512xf32>, tensor<1x1x4x512xf32>,
        tensor<512xf32>)
    outs(%sum, %q : tensor<1x1x4x512xf32>, tensor<1x1x4x576xui8>)
    {K = 512 : i64, epsilon = 1.0e-05 : f32}
      : tensor<1x1x4x512xf32>, tensor<1x1x4x576xui8>
  %a = hip.kquant_matmul_q8_1(%ctx)
    ins(%s#1, %q4 : tensor<1x1x4x576xui8>, tensor<864xui8>)
    outs(%y : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k"} : tensor<1x1x4x3xf32>
  %b = hip.kquant_swiglu_q8_1(%ctx)
    ins(%s#1, %q4, %q6 : tensor<1x1x4x576xui8>, tensor<864xui8>,
        tensor<1260xui8>)
    outs(%y : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, gate_format = "q4_k", up_format = "q6_k"}
      : tensor<1x1x4x3xf32>
  %c = hip.quantize_q8_1(%ctx)
    ins(%s#0 : tensor<1x1x4x512xf32>) outs(%q : tensor<1x1x4x576xui8>)
    {K = 512 : i64} : tensor<1x1x4x576xui8>
  %d = hip.kquant_matmul(%ctx)
    ins(%x, %q5 : tensor<1x1x4x512xf32>, tensor<1056xui8>)
    outs(%y : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q5_k"} : tensor<1x1x4x3xf32>
  return %a, %b, %d : tensor<1x1x4x3xf32>, tensor<1x1x4x3xf32>,
                      tensor<1x1x4x3xf32>
}

// -----

// CHECK-LABEL: func.func @attention
// CHECK: hip.token_major_gqa
// CHECK-SAME: rows(
func.func @attention(
    %ctx: !hip.context, %q: tensor<1x?x8x64xf32>, %k: tensor<1x?x2x64xf16>,
    %v: tensor<1x?x2x64xf16>, %mask: tensor<1x1x?x?xf16>,
    %rows: tensor<1x1x1x?xi64>, %o: tensor<1x?x8x64xf32>)
    -> tensor<1x?x8x64xf32> {
  %r = hip.token_major_gqa(%ctx)
    ins(%q, %k, %v, %mask : tensor<1x?x8x64xf32>, tensor<1x?x2x64xf16>,
        tensor<1x?x2x64xf16>, tensor<1x1x?x?xf16>)
    rows(%rows : tensor<1x1x1x?xi64>)
    outs(%o : tensor<1x?x8x64xf32>) {scale = 0.125 : f32}
      : tensor<1x?x8x64xf32>
  return %r : tensor<1x?x8x64xf32>
}

// -----

func.func @wrong_weight_bytes(%ctx: !hip.context, %x: tensor<1x4x512xf32>,
                              %w: tensor<863xui8>, %y: tensor<1x4x3xf32>) {
  // expected-error @+1 {{packed_weights has 863 bytes but q4_k [3, 512] has 864}}
  %r = hip.kquant_matmul(%ctx) ins(%x, %w : tensor<1x4x512xf32>, tensor<863xui8>)
    outs(%y : tensor<1x4x3xf32>) {K = 512 : i64, N = 3 : i64, format = "q4_k"}
      : tensor<1x4x3xf32>
  return
}

// -----

func.func @unknown_format(%ctx: !hip.context, %x: tensor<1x4x512xf32>,
                          %w: tensor<864xui8>, %y: tensor<1x4x3xf32>) {
  // expected-error @+1 {{requires a known packed_weights format, not 'q9_0'}}
  %r = hip.kquant_matmul(%ctx) ins(%x, %w : tensor<1x4x512xf32>, tensor<864xui8>)
    outs(%y : tensor<1x4x3xf32>) {K = 512 : i64, N = 3 : i64, format = "q9_0"}
      : tensor<1x4x3xf32>
  return
}

// -----

func.func @q8_row_bytes(%ctx: !hip.context, %x: tensor<1x4x512xf32>,
                        %q: tensor<1x4x512xui8>) {
  // expected-error @+1 {{requires the Q8_1 innermost dimension to be 576 bytes for K=512}}
  %p = hip.quantize_q8_1(%ctx) ins(%x : tensor<1x4x512xf32>)
    outs(%q : tensor<1x4x512xui8>) {K = 512 : i64} : tensor<1x4x512xui8>
  return
}

// -----

func.func @swiglu_q5_q6(%ctx: !hip.context, %q: tensor<1x1x4x576xui8>,
                        %g: tensor<1056xui8>, %u: tensor<1260xui8>,
                        %y: tensor<1x1x4x3xf32>) {
  // expected-error @+1 {{has no fused kernel for gate format 'q5_k' with up format 'q6_k'}}
  %r = hip.kquant_swiglu_q8_1(%ctx)
    ins(%q, %g, %u : tensor<1x1x4x576xui8>, tensor<1056xui8>, tensor<1260xui8>)
    outs(%y : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, gate_format = "q5_k", up_format = "q6_k"}
      : tensor<1x1x4x3xf32>
  return
}

// -----

// A part of a fused projection reads its rows of a weight of whole rows.
// CHECK-LABEL: func.func @weight_rows
// CHECK: hip.kquant_matmul_q8_1
// CHECK-SAME: row_offset = 3
func.func @weight_rows(%ctx: !hip.context, %q: tensor<1x1x4x576xui8>,
                       %w: tensor<1728xui8>, %y: tensor<1x1x4x3xf32>) {
  %r = hip.kquant_matmul_q8_1(%ctx)
    ins(%q, %w : tensor<1x1x4x576xui8>, tensor<1728xui8>)
    outs(%y : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k", row_offset = 3 : i64}
      : tensor<1x1x4x3xf32>
  return
}

// -----

func.func @weight_rows_past_end(%ctx: !hip.context, %q: tensor<1x1x4x576xui8>,
                                %w: tensor<1728xui8>, %y: tensor<1x1x4x3xf32>) {
  // expected-error @+1 {{packed_weights has 1728 bytes, not rows 4 to 7 of q4_k [3, 512] (864 bytes)}}
  %r = hip.kquant_matmul_q8_1(%ctx)
    ins(%q, %w : tensor<1x1x4x576xui8>, tensor<1728xui8>)
    outs(%y : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k", row_offset = 4 : i64}
      : tensor<1x1x4x3xf32>
  return
}

// -----

func.func @swiglu_activation(%ctx: !hip.context, %q: tensor<1x1x4x576xui8>,
                             %g: tensor<864xui8>, %u: tensor<864xui8>,
                             %y: tensor<1x1x4x3xf32>) {
  // expected-error @+1 {{requires activation "silu" or "gelu_tanh", got "relu"}}
  %r = hip.kquant_swiglu_q8_1(%ctx)
    ins(%q, %g, %u : tensor<1x1x4x576xui8>, tensor<864xui8>, tensor<864xui8>)
    outs(%y : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, gate_format = "q4_k", up_format = "q4_k",
     activation = "relu"}
      : tensor<1x1x4x3xf32>
  return
}

// -----

// An f32 A by a bf16 B (a weight kept in bf16, widened by the product), its
// B a weight of the model.
// CHECK-LABEL: func.func @dense_weight_matmul
// CHECK: hip.matmul
// CHECK-SAME: constant_b
func.func @dense_weight_matmul(%ctx: !hip.context, %x: tensor<1x1x?x64xf32>,
                               %w: tensor<1x1x8x64xbf16>,
                               %y: tensor<1x1x?x8xf32>) -> tensor<1x1x?x8xf32> {
  %r = hip.matmul(%ctx)
    ins(%x, %w : tensor<1x1x?x64xf32>, tensor<1x1x8x64xbf16>)
    outs(%y : tensor<1x1x?x8xf32>) {transB = 1 : i64, constant_b}
      : tensor<1x1x?x8xf32>
  return %r : tensor<1x1x?x8xf32>
}

// -----

func.func @dense_weight_matmul_half_output(
    %ctx: !hip.context, %x: tensor<1x1x2x64xf32>, %w: tensor<1x1x8x64xbf16>,
    %y: tensor<1x1x2x8xbf16>) -> tensor<1x1x2x8xbf16> {
  // expected-error @+1 {{an f16 or bf16 B by an f32 A requires an f32 output}}
  %r = hip.matmul(%ctx)
    ins(%x, %w : tensor<1x1x2x64xf32>, tensor<1x1x8x64xbf16>)
    outs(%y : tensor<1x1x2x8xbf16>) {transB = 1 : i64} : tensor<1x1x2x8xbf16>
  return %r : tensor<1x1x2x8xbf16>
}

func.func @head_dimension(%ctx: !hip.context, %q: tensor<1x4x8x48xf32>,
                          %k: tensor<1x16x2x48xf16>, %mask: tensor<1x1x4x16xf16>,
                          %o: tensor<1x4x8x48xf32>) {
  // expected-error @+1 {{requires D and the output's D to be a pair the kernel has, one of 40/40 64/64 72/72 80/80 96/96 112/112 128/128 192/128 256/256 320/256 512/512 576/512}}
  %r = hip.token_major_gqa(%ctx)
    ins(%q, %k, %k, %mask : tensor<1x4x8x48xf32>, tensor<1x16x2x48xf16>,
        tensor<1x16x2x48xf16>, tensor<1x1x4x16xf16>)
    outs(%o : tensor<1x4x8x48xf32>) {scale = 0.125 : f32}
      : tensor<1x4x8x48xf32>
  return
}

// -----

func.func @wide_heads_capacity(%ctx: !hip.context, %q: tensor<1x4x8x512xf32>,
                               %k: tensor<1x16x2x512xf16>,
                               %mask: tensor<1x1x4x16xf16>,
                               %o: tensor<1x4x8x512xf32>) {
  // expected-error @+1 {{requires a cache of whole 256-row tiles for 512-wide keys}}
  %r = hip.token_major_gqa(%ctx)
    ins(%q, %k, %k, %mask : tensor<1x4x8x512xf32>, tensor<1x16x2x512xf16>,
        tensor<1x16x2x512xf16>, tensor<1x1x4x16xf16>)
    outs(%o : tensor<1x4x8x512xf32>) {scale = 0.125 : f32}
      : tensor<1x4x8x512xf32>
  return
}

// -----

// A latent attention's values: the first 256 columns of its 320-wide keys.
// CHECK-LABEL: func.func @latent_values
// CHECK: hip.token_major_gqa
func.func @latent_values(%ctx: !hip.context, %q: tensor<1x4x32x320xf32>,
                         %k: tensor<1x256x1x320xf16>,
                         %mask: tensor<1x1x4x256xf16>,
                         %o: tensor<1x4x32x256xf32>) {
  %r = hip.token_major_gqa(%ctx)
    ins(%q, %k, %k, %mask : tensor<1x4x32x320xf32>, tensor<1x256x1x320xf16>,
        tensor<1x256x1x320xf16>, tensor<1x1x4x256xf16>)
    outs(%o : tensor<1x4x32x256xf32>) {scale = 0.125 : f32}
      : tensor<1x4x32x256xf32>
  return
}

// -----

func.func @value_width(%ctx: !hip.context, %q: tensor<1x4x32x320xf32>,
                       %k: tensor<1x256x1x320xf16>,
                       %v: tensor<1x256x1x128xf16>,
                       %mask: tensor<1x1x4x256xf16>,
                       %o: tensor<1x4x32x256xf32>) {
  // expected-error @+1 {{requires the output's D to be at most value_cache's}}
  %r = hip.token_major_gqa(%ctx)
    ins(%q, %k, %v, %mask : tensor<1x4x32x320xf32>, tensor<1x256x1x320xf16>,
        tensor<1x256x1x128xf16>, tensor<1x1x4x256xf16>)
    outs(%o : tensor<1x4x32x256xf32>) {scale = 0.125 : f32}
      : tensor<1x4x32x256xf32>
  return
}

// -----

func.func @mask_shape(%ctx: !hip.context, %q: tensor<1x4x8x64xf32>,
                      %k: tensor<1x16x2x64xf16>, %mask: tensor<1x1x4x8xf16>,
                      %o: tensor<1x4x8x64xf32>) {
  // expected-error @+1 {{requires a [1|B, 1, S, C] mask}}
  %r = hip.token_major_gqa(%ctx)
    ins(%q, %k, %k, %mask : tensor<1x4x8x64xf32>, tensor<1x16x2x64xf16>,
        tensor<1x16x2x64xf16>, tensor<1x1x4x8xf16>)
    outs(%o : tensor<1x4x8x64xf32>) {scale = 0.125 : f32}
      : tensor<1x4x8x64xf32>
  return
}

// -----

// The routed products: E matrices [N, K] in one buffer, chosen by expert ids.
func.func @quantize_unknown_activation(%ctx: !hip.context,
                                       %x: tensor<1x4x64xf32>,
                                       %q: tensor<1x4x72xui8>) {
  // expected-error @+1 {{requires input_activation "none", "silu" or "relu_sqr"}}
  %r = hip.quantize_q8_1(%ctx) ins(%x : tensor<1x4x64xf32>)
      outs(%q : tensor<1x4x72xui8>) {K = 64 : i64, input_activation = "gelu"}
      : tensor<1x4x72xui8>
  return
}

// -----

func.func @quantize_gate_shape(%ctx: !hip.context, %x: tensor<1x4x64xf32>,
                               %g: tensor<1x2x64xf32>,
                               %q: tensor<1x4x72xui8>) {
  // expected-error @+1 {{requires an identity-layout f32 gate of the activation's shape}}
  %r = hip.quantize_q8_1(%ctx) ins(%x : tensor<1x4x64xf32>)
      gate(%g : tensor<1x2x64xf32>) outs(%q : tensor<1x4x72xui8>)
      {K = 64 : i64} : tensor<1x4x72xui8>
  return
}

// -----

func.func @rms_norm_q8_1_group(%ctx: !hip.context, %x: tensor<1x4x256xf32>,
                               %w: tensor<100xf32>,
                               %q: tensor<1x4x288xui8>) {
  // expected-error @+1 {{requires a group width of whole Q8_1 blocks that}}
  %r = hip.rms_norm_q8_1(%ctx) ins(%x, %w : tensor<1x4x256xf32>, tensor<100xf32>)
      outs(%q : tensor<1x4x288xui8>)
      {K = 256 : i64, group_width = 100 : i64, epsilon = 1.0e-05 : f32}
      : tensor<1x4x288xui8>
  return
}

// -----

// CHECK-LABEL: func.func @routed
// CHECK: hip.kquant_mul_mat_id_q8_1
// CHECK-SAME: expert_count = 2 : i64
// CHECK: hip.kquant_mul_mat_id_swiglu_q8_1
// CHECK: hip.kquant_mul_mat_id_weighted_sum_q8_1
// CHECK: hip.kquant_mul_mat_id_weighted_sum_q8_1
// CHECK-SAME: addend(%{{.*}} : tensor<1x1x4x3xf32>) addend_gate(%{{.*}} : tensor<1x1x4x1xf32>)
func.func @routed(
    %ctx: !hip.context, %q: tensor<1x4x1x576xui8>, %qr: tensor<1x4x2x576xui8>,
    %q4: tensor<1728xui8>, %q6: tensor<2520xui8>, %ids: tensor<1x1x4x2xi32>,
    %w: tensor<1x1x4x2xf32>, %y: tensor<1x4x2x3xf32>, %z: tensor<1x1x4x3xf32>,
    %g: tensor<1x1x4x1xf32>)
    -> (tensor<1x4x2x3xf32>, tensor<1x4x2x3xf32>, tensor<1x1x4x3xf32>) {
  %a = hip.kquant_mul_mat_id_q8_1(%ctx)
    ins(%q, %q4, %ids : tensor<1x4x1x576xui8>, tensor<1728xui8>,
        tensor<1x1x4x2xi32>)
    outs(%y : tensor<1x4x2x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q4_k"}
      : tensor<1x4x2x3xf32>
  %b = hip.kquant_mul_mat_id_swiglu_q8_1(%ctx)
    ins(%q, %q4, %q6, %ids : tensor<1x4x1x576xui8>, tensor<1728xui8>,
        tensor<2520xui8>, tensor<1x1x4x2xi32>)
    outs(%y : tensor<1x4x2x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64,
     gate_format = "q4_k", up_format = "q6_k"} : tensor<1x4x2x3xf32>
  %c = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : tensor<1x4x2x576xui8>, tensor<2520xui8>,
        tensor<1x1x4x2xi32>, tensor<1x1x4x2xf32>)
    outs(%z : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x1x4x3xf32>
  %d = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : tensor<1x4x2x576xui8>, tensor<2520xui8>,
        tensor<1x1x4x2xi32>, tensor<1x1x4x2xf32>)
    addend(%c : tensor<1x1x4x3xf32>) addend_gate(%g : tensor<1x1x4x1xf32>)
    outs(%z : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x1x4x3xf32>
  return %a, %b, %d : tensor<1x4x2x3xf32>, tensor<1x4x2x3xf32>,
      tensor<1x1x4x3xf32>
}

// -----

func.func @gate_without_addend(
    %ctx: !hip.context, %qr: tensor<1x4x2x576xui8>, %q6: tensor<2520xui8>,
    %ids: tensor<1x1x4x2xi32>, %w: tensor<1x1x4x2xf32>,
    %g: tensor<1x1x4x1xf32>, %z: tensor<1x1x4x3xf32>) -> tensor<1x1x4x3xf32> {
  // expected-error @+1 {{requires an addend for an addend_gate}}
  %c = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : tensor<1x4x2x576xui8>, tensor<2520xui8>,
        tensor<1x1x4x2xi32>, tensor<1x1x4x2xf32>)
    addend_gate(%g : tensor<1x1x4x1xf32>)
    outs(%z : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x1x4x3xf32>
  return %c : tensor<1x1x4x3xf32>
}

// -----

func.func @addend_gate_per_value(
    %ctx: !hip.context, %qr: tensor<1x4x2x576xui8>, %q6: tensor<2520xui8>,
    %ids: tensor<1x1x4x2xi32>, %w: tensor<1x1x4x2xf32>,
    %s: tensor<1x1x4x3xf32>, %g: tensor<1x1x4x3xf32>,
    %z: tensor<1x1x4x3xf32>) -> tensor<1x1x4x3xf32> {
  // expected-error @+1 {{requires an f32 addend_gate of one value a token}}
  %c = hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : tensor<1x4x2x576xui8>, tensor<2520xui8>,
        tensor<1x1x4x2xi32>, tensor<1x1x4x2xf32>)
    addend(%s : tensor<1x1x4x3xf32>) addend_gate(%g : tensor<1x1x4x3xf32>)
    outs(%z : tensor<1x1x4x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
      : tensor<1x1x4x3xf32>
  return %c : tensor<1x1x4x3xf32>
}

// -----

// The weights hold every expert's matrix.
func.func @routed_weight_bytes(
    %ctx: !hip.context, %q: tensor<1x4x1x576xui8>, %q4: tensor<864xui8>,
    %ids: tensor<1x1x4x2xi32>, %y: tensor<1x4x2x3xf32>) -> tensor<1x4x2x3xf32> {
  // expected-error @below {{packed_weights has 864 bytes but q4_k [6, 512] has 1728}}
  %a = hip.kquant_mul_mat_id_q8_1(%ctx)
    ins(%q, %q4, %ids : tensor<1x4x1x576xui8>, tensor<864xui8>,
        tensor<1x1x4x2xi32>)
    outs(%y : tensor<1x4x2x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q4_k"}
      : tensor<1x4x2x3xf32>
  return %a : tensor<1x4x2x3xf32>
}

// -----

// Three routes cannot share two activation rows.
func.func @routed_routes(
    %ctx: !hip.context, %q: tensor<1x4x2x576xui8>, %q4: tensor<1728xui8>,
    %ids: tensor<1x1x4x3xi32>, %y: tensor<1x4x3x3xf32>) -> tensor<1x4x3x3xf32> {
  // expected-error @below {{requires the selected routes to be a multiple of the activation's}}
  %a = hip.kquant_mul_mat_id_q8_1(%ctx)
    ins(%q, %q4, %ids : tensor<1x4x2x576xui8>, tensor<1728xui8>,
        tensor<1x1x4x3xi32>)
    outs(%y : tensor<1x4x3x3xf32>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q4_k"}
      : tensor<1x4x3x3xf32>
  return %a : tensor<1x4x3x3xf32>
}

// -----

// CHECK-LABEL: func.func @routing
// CHECK: hip.moe_route
// CHECK-SAME: gate = "softmax"
// CHECK: hip.moe_route
// CHECK-SAME: delayed_softmax = true
func.func @routing(%ctx: !hip.context, %logits: tensor<1x1x?x128xf32>,
                   %w: tensor<1x1x?x8xf32>, %ids: tensor<1x1x?x8xi32>,
                   %gpt: tensor<1x1x?x32xf32>, %w4: tensor<1x1x?x4xf32>,
                   %ids4: tensor<1x1x?x4xi32>)
    -> (tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>, tensor<1x1x?x4xf32>,
        tensor<1x1x?x4xi32>) {
  %r:2 = hip.moe_route(%ctx) ins(%logits : tensor<1x1x?x128xf32>)
    outs(%w, %ids : tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>)
    {k = 8 : i64, gate = "softmax", denominator_floor = 6.1e-05 : f32}
      : tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>
  %s:2 = hip.moe_route(%ctx) ins(%gpt : tensor<1x1x?x32xf32>)
    outs(%w4, %ids4 : tensor<1x1x?x4xf32>, tensor<1x1x?x4xi32>)
    {k = 4 : i64, gate = "none", denominator_floor = 0.0 : f32,
     delayed_softmax = true} : tensor<1x1x?x4xf32>, tensor<1x1x?x4xi32>
  return %r#0, %r#1, %s#0, %s#1 : tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>,
                                  tensor<1x1x?x4xf32>, tensor<1x1x?x4xi32>
}

// -----

// CHECK-LABEL: func.func @sigmoid_routing
// CHECK: hip.moe_route
// CHECK-SAME: bias(
// CHECK-SAME: gate = "sigmoid"
func.func @sigmoid_routing(%ctx: !hip.context, %logits: tensor<1x1x?x256xf32>,
                           %bias: tensor<1x1x1x256xf32>,
                           %w: tensor<1x1x?x8xf32>, %ids: tensor<1x1x?x8xi32>)
    -> (tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>) {
  %r:2 = hip.moe_route(%ctx) ins(%logits : tensor<1x1x?x256xf32>)
    bias(%bias : tensor<1x1x1x256xf32>)
    outs(%w, %ids : tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>)
    {k = 8 : i64, gate = "sigmoid", denominator_floor = 6.1e-05 : f32,
     scale = 2.5 : f32} : tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>
  return %r#0, %r#1 : tensor<1x1x?x8xf32>, tensor<1x1x?x8xi32>
}

// -----

func.func @sigmoid_without_bias(%ctx: !hip.context, %l: tensor<4x32xf32>,
                                %w: tensor<4x4xf32>, %ids: tensor<4x4xi32>) {
  // expected-error @+1 {{requires a bias exactly with gate "sigmoid"}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w, %ids : tensor<4x4xf32>, tensor<4x4xi32>)
    {k = 4 : i64, gate = "sigmoid", denominator_floor = 0.0 : f32}
      : tensor<4x4xf32>, tensor<4x4xi32>
  return
}

// -----

func.func @bias_extent(%ctx: !hip.context, %l: tensor<4x32xf32>,
                       %b: tensor<16xf32>, %w: tensor<4x4xf32>,
                       %ids: tensor<4x4xi32>) {
  // expected-error @+1 {{requires an F32 bias of one value an expert}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>) bias(%b : tensor<16xf32>)
    outs(%w, %ids : tensor<4x4xf32>, tensor<4x4xi32>)
    {k = 4 : i64, gate = "sigmoid", denominator_floor = 0.0 : f32}
      : tensor<4x4xf32>, tensor<4x4xi32>
  return
}

// -----

func.func @too_many_experts(%ctx: !hip.context, %l: tensor<4x513xf32>,
                            %w: tensor<4x8xf32>, %ids: tensor<4x8xi32>) {
  // expected-error @+1 {{requires a static count of at most 512 experts}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x513xf32>)
    outs(%w, %ids : tensor<4x8xf32>, tensor<4x8xi32>)
    {k = 8 : i64, gate = "softmax", denominator_floor = 0.0 : f32}
      : tensor<4x8xf32>, tensor<4x8xi32>
  return
}

// -----

func.func @too_many_selected(%ctx: !hip.context, %l: tensor<4x8xf32>,
                             %w: tensor<4x9xf32>, %ids: tensor<4x9xi32>) {
  // expected-error @+1 {{requires k in [1, min(32, experts)]}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x8xf32>)
    outs(%w, %ids : tensor<4x9xf32>, tensor<4x9xi32>)
    {k = 9 : i64, gate = "softmax", denominator_floor = 0.0 : f32}
      : tensor<4x9xf32>, tensor<4x9xi32>
  return
}

// -----

func.func @selection_extent(%ctx: !hip.context, %l: tensor<4x32xf32>,
                            %w: tensor<4x8xf32>, %ids: tensor<4x8xi32>) {
  // expected-error @+1 {{requires k weights and expert ids per row}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w, %ids : tensor<4x8xf32>, tensor<4x8xi32>)
    {k = 4 : i64, gate = "softmax", denominator_floor = 0.0 : f32}
      : tensor<4x8xf32>, tensor<4x8xi32>
  return
}

// -----

func.func @rows(%ctx: !hip.context, %l: tensor<4x32xf32>, %w: tensor<5x4xf32>,
                %ids: tensor<4x4xi32>) {
  // expected-error @+1 {{requires the outputs' rows to be the logits'}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w, %ids : tensor<5x4xf32>, tensor<4x4xi32>)
    {k = 4 : i64, gate = "softmax", denominator_floor = 0.0 : f32}
      : tensor<5x4xf32>, tensor<4x4xi32>
  return
}

// -----

func.func @id_type(%ctx: !hip.context, %l: tensor<4x32xf32>, %w: tensor<4x4xf32>,
                   %ids: tensor<4x4xi64>) {
  // expected-error @+1 {{requires f32 logits and weights and i32 expert ids}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w, %ids : tensor<4x4xf32>, tensor<4x4xi64>)
    {k = 4 : i64, gate = "softmax", denominator_floor = 0.0 : f32}
      : tensor<4x4xf32>, tensor<4x4xi64>
  return
}

// -----

func.func @gate(%ctx: !hip.context, %l: tensor<4x32xf32>, %w: tensor<4x4xf32>,
                %ids: tensor<4x4xi32>) {
  // expected-error @+1 {{requires gate "softmax", "sigmoid" or "none"}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w, %ids : tensor<4x4xf32>, tensor<4x4xi32>)
    {k = 4 : i64, gate = "relu", denominator_floor = 0.0 : f32}
      : tensor<4x4xf32>, tensor<4x4xi32>
  return
}

// -----

func.func @negative_floor(%ctx: !hip.context, %l: tensor<4x32xf32>,
                          %w: tensor<4x4xf32>, %ids: tensor<4x4xi32>) {
  // expected-error @+1 {{requires a finite non-negative floor and a finite scale}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w, %ids : tensor<4x4xf32>, tensor<4x4xi32>)
    {k = 4 : i64, gate = "softmax", denominator_floor = -1.0 : f32}
      : tensor<4x4xf32>, tensor<4x4xi32>
  return
}

// -----

func.func @delayed_softmax(%ctx: !hip.context, %l: tensor<4x32xf32>,
                           %w: tensor<4x4xf32>, %ids: tensor<4x4xi32>) {
  // expected-error @+1 {{requires gate "none" and no floor for a softmax over the selection}}
  %r:2 = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w, %ids : tensor<4x4xf32>, tensor<4x4xi32>)
    {k = 4 : i64, gate = "softmax", denominator_floor = 0.0 : f32,
     delayed_softmax = true} : tensor<4x4xf32>, tensor<4x4xi32>
  return
}

// -----

func.func @one_output(%ctx: !hip.context, %l: tensor<4x32xf32>,
                      %w: tensor<4x4xf32>) {
  // expected-error @+1 {{requires two outputs: the weights and the expert ids}}
  %r = hip.moe_route(%ctx) ins(%l : tensor<4x32xf32>)
    outs(%w : tensor<4x4xf32>)
    {k = 4 : i64, gate = "softmax", denominator_floor = 0.0 : f32}
      : tensor<4x4xf32>
  return
}

// -----

// B=1, T=5, H=4, D=8, G=2, S=16: the packed output holds B*H*D*(T+S) = 672
// values.
// CHECK-LABEL: func.func @scan
// CHECK: hip.ssm_scan
// CHECK-SAME: skip(
// CHECK-SAME: dt_bias(
func.func @scan(
    %ctx: !hip.context, %s: tensor<3x4x8x16xf32>, %x: tensor<1x5x4x8xf32>,
    %dt: tensor<1x1x5x4xf32>, %a: tensor<1x1x4x1xf32>,
    %b: tensor<1x5x2x16xf32>, %c: tensor<1x5x2x16xf32>,
    %ids: tensor<1x1x1x1xi32>, %d: tensor<4xf32>, %bias: tensor<4xf32>,
    %out: tensor<1x1x1x672xf32>, %final: tensor<1x4x8x16xf32>)
    -> (tensor<1x1x1x672xf32>, tensor<1x4x8x16xf32>) {
  %r:2 = hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : tensor<3x4x8x16xf32>, tensor<1x5x4x8xf32>, tensor<1x1x5x4xf32>,
        tensor<1x1x4x1xf32>, tensor<1x5x2x16xf32>, tensor<1x5x2x16xf32>,
        tensor<1x1x1x1xi32>)
    skip(%d : tensor<4xf32>) dt_bias(%bias : tensor<4xf32>)
    outs(%out, %final : tensor<1x1x1x672xf32>, tensor<1x4x8x16xf32>)
      : tensor<1x1x1x672xf32>, tensor<1x4x8x16xf32>
  return %r#0, %r#1 : tensor<1x1x1x672xf32>, tensor<1x4x8x16xf32>
}

// -----

func.func @scan_short_output(
    %ctx: !hip.context, %s: tensor<3x4x8x16xf32>, %x: tensor<1x5x4x8xf32>,
    %dt: tensor<1x1x5x4xf32>, %a: tensor<1x1x4x1xf32>,
    %b: tensor<1x5x2x16xf32>, %c: tensor<1x5x2x16xf32>,
    %ids: tensor<1x1x1x1xi32>, %out: tensor<1x1x1x671xf32>)
    -> tensor<1x1x1x671xf32> {
  // expected-error @+1 {{requires a packed output of B*T*H*D + B*H*D*S values}}
  %r = hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : tensor<3x4x8x16xf32>, tensor<1x5x4x8xf32>, tensor<1x1x5x4xf32>,
        tensor<1x1x4x1xf32>, tensor<1x5x2x16xf32>, tensor<1x5x2x16xf32>,
        tensor<1x1x1x1xi32>)
    outs(%out : tensor<1x1x1x671xf32>) : tensor<1x1x1x671xf32>
  return %r : tensor<1x1x1x671xf32>
}

// -----

// Four heads cannot share three groups.
func.func @scan_groups(
    %ctx: !hip.context, %s: tensor<3x4x8x16xf32>, %x: tensor<1x5x4x8xf32>,
    %dt: tensor<1x1x5x4xf32>, %a: tensor<1x1x4x1xf32>,
    %b: tensor<1x5x3x16xf32>, %c: tensor<1x5x3x16xf32>,
    %ids: tensor<1x1x1x1xi32>, %out: tensor<1x1x1x672xf32>)
    -> tensor<1x1x1x672xf32> {
  // expected-error @+1 {{requires static heads, widths and groups, heads a multiple of groups}}
  %r = hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : tensor<3x4x8x16xf32>, tensor<1x5x4x8xf32>, tensor<1x1x5x4xf32>,
        tensor<1x1x4x1xf32>, tensor<1x5x3x16xf32>, tensor<1x5x3x16xf32>,
        tensor<1x1x1x1xi32>)
    outs(%out : tensor<1x1x1x672xf32>) : tensor<1x1x1x672xf32>
  return %r : tensor<1x1x1x672xf32>
}

// -----

func.func @scan_dt_heads(
    %ctx: !hip.context, %s: tensor<3x4x8x16xf32>, %x: tensor<1x5x4x8xf32>,
    %dt: tensor<1x1x5x2xf32>, %a: tensor<1x1x4x1xf32>,
    %b: tensor<1x5x2x16xf32>, %c: tensor<1x5x2x16xf32>,
    %ids: tensor<1x1x1x1xi32>, %out: tensor<1x1x1x672xf32>)
    -> tensor<1x1x1x672xf32> {
  // expected-error @+1 {{requires dt [1, B, T, H] and one decay a head}}
  %r = hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : tensor<3x4x8x16xf32>, tensor<1x5x4x8xf32>, tensor<1x1x5x2xf32>,
        tensor<1x1x4x1xf32>, tensor<1x5x2x16xf32>, tensor<1x5x2x16xf32>,
        tensor<1x1x1x1xi32>)
    outs(%out : tensor<1x1x1x672xf32>) : tensor<1x1x1x672xf32>
  return %r : tensor<1x1x1x672xf32>
}

// -----

func.func @scan_final_states(
    %ctx: !hip.context, %s: tensor<3x4x8x16xf32>, %x: tensor<1x5x4x8xf32>,
    %dt: tensor<1x1x5x4xf32>, %a: tensor<1x1x4x1xf32>,
    %b: tensor<1x5x2x16xf32>, %c: tensor<1x5x2x16xf32>,
    %ids: tensor<1x1x1x1xi32>, %out: tensor<1x1x1x672xf32>,
    %final: tensor<1x4x8x8xf32>)
    -> (tensor<1x1x1x672xf32>, tensor<1x4x8x8xf32>) {
  // expected-error @+1 {{requires F32 final states of B * H * D * S values}}
  %r:2 = hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : tensor<3x4x8x16xf32>, tensor<1x5x4x8xf32>, tensor<1x1x5x4xf32>,
        tensor<1x1x4x1xf32>, tensor<1x5x2x16xf32>, tensor<1x5x2x16xf32>,
        tensor<1x1x1x1xi32>)
    outs(%out, %final : tensor<1x1x1x672xf32>, tensor<1x4x8x8xf32>)
      : tensor<1x1x1x672xf32>, tensor<1x4x8x8xf32>
  return %r#0, %r#1 : tensor<1x1x1x672xf32>, tensor<1x4x8x8xf32>
}

// -----

func.func @scan_skip(
    %ctx: !hip.context, %s: tensor<3x4x8x16xf32>, %x: tensor<1x5x4x8xf32>,
    %dt: tensor<1x1x5x4xf32>, %a: tensor<1x1x4x1xf32>,
    %b: tensor<1x5x2x16xf32>, %c: tensor<1x5x2x16xf32>,
    %ids: tensor<1x1x1x1xi32>, %d: tensor<3xf32>,
    %out: tensor<1x1x1x672xf32>) -> tensor<1x1x1x672xf32> {
  // expected-error @+1 {{requires an F32 skip of one value a head}}
  %r = hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : tensor<3x4x8x16xf32>, tensor<1x5x4x8xf32>, tensor<1x1x5x4xf32>,
        tensor<1x1x4x1xf32>, tensor<1x5x2x16xf32>, tensor<1x5x2x16xf32>,
        tensor<1x1x1x1xi32>)
    skip(%d : tensor<3xf32>)
    outs(%out : tensor<1x1x1x672xf32>) : tensor<1x1x1x672xf32>
  return %r : tensor<1x1x1x672xf32>
}

// -----

func.func @select_top_k_too_many(%ctx: !hip.context, %x: tensor<4x16xf32>,
                                 %picks: tensor<4x32xi32>) {
  // expected-error @+1 {{requires k at most the row's length}}
  %r = hip.select_top_k(%ctx) ins(%x : tensor<4x16xf32>)
      outs(%picks : tensor<4x32xi32>) : tensor<4x32xi32>
  return
}

// -----

// Rows written into columns of wider state rows: a part of a row.
// CHECK-LABEL: func.func @set_rows_columns
// CHECK: hip.set_rows
// CHECK-SAME: column_offset = 16 : i64
func.func @set_rows_columns(%ctx: !hip.context, %rows: tensor<3x8xf32>,
                            %ids: tensor<3xi64>, %state: tensor<8x24xf16>)
    -> tensor<8x24xf16> {
  %r = hip.set_rows(%ctx) ins(%rows, %ids, %state
      : tensor<3x8xf32>, tensor<3xi64>, tensor<8x24xf16>)
      outs(%state : tensor<8x24xf16>) {column_offset = 16 : i64}
      : tensor<8x24xf16>
  return %r : tensor<8x24xf16>
}

// -----

func.func @set_rows_columns_past_row(%ctx: !hip.context, %rows: tensor<3x8xf32>,
                                     %ids: tensor<3xi64>,
                                     %state: tensor<8x24xf16>)
    -> tensor<8x24xf16> {
  // expected-error @+1 {{requires the rows' static width within the state's from column_offset}}
  %r = hip.set_rows(%ctx) ins(%rows, %ids, %state
      : tensor<3x8xf32>, tensor<3xi64>, tensor<8x24xf16>)
      outs(%state : tensor<8x24xf16>) {column_offset = 20 : i64}
      : tensor<8x24xf16>
  return %r : tensor<8x24xf16>
}

// -----

// A plain quantization of a column window of wider rows, and heads read
// from their shares of wider rows.
// CHECK-LABEL: func.func @column_windows
// CHECK: hip.quantize_q8_1
// CHECK-SAME: input_offset = 16 : i64
// CHECK: hip.head_norm_rope
// CHECK-SAME: input_offset = 32 : i64
func.func @column_windows(%ctx: !hip.context, %x: tensor<1x3x2x48xf32>,
                          %q: tensor<1x3x2x36xui8>, %rows: tensor<3x96xf32>,
                          %cos: tensor<1x3x8xf32>, %sin: tensor<1x3x8xf32>,
                          %out: tensor<3x32xf32>)
    -> (tensor<1x3x2x36xui8>, tensor<3x32xf32>) {
  %a = hip.quantize_q8_1(%ctx) ins(%x : tensor<1x3x2x48xf32>)
      outs(%q : tensor<1x3x2x36xui8>) {K = 32 : i64, input_offset = 16 : i64}
      : tensor<1x3x2x36xui8>
  %b = hip.head_norm_rope(%ctx) ins(%rows : tensor<3x96xf32>)
      cos(%cos : tensor<1x3x8xf32>) sin(%sin : tensor<1x3x8xf32>)
      outs(%out : tensor<3x32xf32>)
      {input_offset = 32 : i64, rope_heads = 2 : i64, rotary_dim = 16 : i64}
      : tensor<3x32xf32>
  return %a, %b : tensor<1x3x2x36xui8>, tensor<3x32xf32>
}

// -----

func.func @quantize_window_past_row(%ctx: !hip.context,
                                    %x: tensor<1x3x2x48xf32>,
                                    %q: tensor<1x3x2x36xui8>)
    -> tensor<1x3x2x36xui8> {
  // expected-error @+1 {{requires the activation's innermost dimension to be K, or a plain quantization's static rows holding K values from input_offset}}
  %a = hip.quantize_q8_1(%ctx) ins(%x : tensor<1x3x2x48xf32>)
      outs(%q : tensor<1x3x2x36xui8>) {K = 32 : i64, input_offset = 32 : i64}
      : tensor<1x3x2x36xui8>
  return %a : tensor<1x3x2x36xui8>
}

// -----

func.func @quantize_window_prologue(%ctx: !hip.context,
                                    %x: tensor<1x3x2x48xf32>,
                                    %q: tensor<1x3x2x36xui8>)
    -> tensor<1x3x2x36xui8> {
  // expected-error @+1 {{requires the activation's innermost dimension to be K, or a plain quantization's static rows holding K values from input_offset}}
  %a = hip.quantize_q8_1(%ctx) ins(%x : tensor<1x3x2x48xf32>)
      outs(%q : tensor<1x3x2x36xui8>)
      {K = 32 : i64, input_activation = "silu"} : tensor<1x3x2x36xui8>
  return %a : tensor<1x3x2x36xui8>
}

// -----

func.func @head_window_past_share(%ctx: !hip.context, %rows: tensor<3x96xf32>,
                                  %cos: tensor<1x3x8xf32>,
                                  %sin: tensor<1x3x8xf32>,
                                  %out: tensor<3x32xf32>) -> tensor<3x32xf32> {
  // expected-error @+1 {{requires the rows to hold each head's values within its share of a row from input_offset}}
  %b = hip.head_norm_rope(%ctx) ins(%rows : tensor<3x96xf32>)
      cos(%cos : tensor<1x3x8xf32>) sin(%sin : tensor<1x3x8xf32>)
      outs(%out : tensor<3x32xf32>)
      {input_offset = 40 : i64, rope_heads = 2 : i64, rotary_dim = 16 : i64}
      : tensor<3x32xf32>
  return %b : tensor<3x32xf32>
}

// -----

// Parts written into concatenated rows: a routed product's rows from a
// column, and heads into their shares of wider rows.
// CHECK-LABEL: func.func @concatenated_parts
// CHECK: hip.kquant_mul_mat_id_q8_1
// CHECK-SAME: output_offset = 16 : i64
// CHECK: hip.head_norm_rope
// CHECK-SAME: head_width = 16 : i64
// CHECK-SAME: output_offset = 32 : i64
func.func @concatenated_parts(%ctx: !hip.context, %q: tensor<1x3x2x36xui8>,
                              %w: tensor<2176xui8>,
                              %ids: tensor<1x1x3x2xi32>,
                              %out: tensor<1x3x2x48xf32>,
                              %rows: tensor<3x32xf32>, %cos: tensor<1x3x8xf32>,
                              %sin: tensor<1x3x8xf32>, %heads: tensor<3x96xf32>)
    -> (tensor<1x3x2x48xf32>, tensor<3x96xf32>) {
  %a = hip.kquant_mul_mat_id_q8_1(%ctx) ins(%q, %w, %ids
      : tensor<1x3x2x36xui8>, tensor<2176xui8>, tensor<1x1x3x2xi32>)
      outs(%out : tensor<1x3x2x48xf32>)
      {K = 32 : i64, N = 32 : i64, expert_count = 2 : i64, format = "q8_0",
       output_offset = 16 : i64} : tensor<1x3x2x48xf32>
  %b = hip.head_norm_rope(%ctx) ins(%rows : tensor<3x32xf32>)
      cos(%cos : tensor<1x3x8xf32>) sin(%sin : tensor<1x3x8xf32>)
      outs(%heads : tensor<3x96xf32>)
      {head_width = 16 : i64, output_offset = 32 : i64, rope_heads = 2 : i64,
       rotary_dim = 16 : i64} : tensor<3x96xf32>
  return %a, %b : tensor<1x3x2x48xf32>, tensor<3x96xf32>
}

// -----

func.func @product_columns_past_row(%ctx: !hip.context,
                                    %q: tensor<1x3x2x36xui8>,
                                    %w: tensor<2176xui8>,
                                    %ids: tensor<1x1x3x2xi32>,
                                    %out: tensor<1x3x2x48xf32>)
    -> tensor<1x3x2x48xf32> {
  // expected-error @+1 {{requires the output's innermost dimension to be N, or static and holding N columns from output_offset}}
  %a = hip.kquant_mul_mat_id_q8_1(%ctx) ins(%q, %w, %ids
      : tensor<1x3x2x36xui8>, tensor<2176xui8>, tensor<1x1x3x2xi32>)
      outs(%out : tensor<1x3x2x48xf32>)
      {K = 32 : i64, N = 32 : i64, expert_count = 2 : i64, format = "q8_0",
       output_offset = 24 : i64} : tensor<1x3x2x48xf32>
  return %a : tensor<1x3x2x48xf32>
}

// -----

func.func @head_output_offset_without_width(%ctx: !hip.context,
                                            %rows: tensor<3x32xf32>,
                                            %cos: tensor<1x3x8xf32>,
                                            %sin: tensor<1x3x8xf32>,
                                            %out: tensor<3x32xf32>)
    -> tensor<3x32xf32> {
  // expected-error @+1 {{requires head_width for output_offset}}
  %b = hip.head_norm_rope(%ctx) ins(%rows : tensor<3x32xf32>)
      cos(%cos : tensor<1x3x8xf32>) sin(%sin : tensor<1x3x8xf32>)
      outs(%out : tensor<3x32xf32>)
      {output_offset = 8 : i64, rope_heads = 2 : i64, rotary_dim = 16 : i64}
      : tensor<3x32xf32>
  return %b : tensor<3x32xf32>
}

// -----

func.func @head_width_negative(%ctx: !hip.context, %rows: tensor<3x32xf32>,
                               %cos: tensor<1x3x8xf32>,
                               %sin: tensor<1x3x8xf32>,
                               %out: tensor<3x32xf32>) -> tensor<3x32xf32> {
  // expected-error @+1 {{requires a rotation's heads for head_width}}
  %b = hip.head_norm_rope(%ctx) ins(%rows : tensor<3x32xf32>)
      cos(%cos : tensor<1x3x8xf32>) sin(%sin : tensor<1x3x8xf32>)
      outs(%out : tensor<3x32xf32>)
      {head_width = -16 : i64, rope_heads = 2 : i64, rotary_dim = 16 : i64}
      : tensor<3x32xf32>
  return %b : tensor<3x32xf32>
}

// -----

func.func @head_columns_past_share(%ctx: !hip.context, %rows: tensor<3x32xf32>,
                                   %cos: tensor<1x3x8xf32>,
                                   %sin: tensor<1x3x8xf32>,
                                   %out: tensor<3x96xf32>)
    -> tensor<3x96xf32> {
  // expected-error @+1 {{requires the output to hold each head's values within its share of a row from output_offset}}
  %b = hip.head_norm_rope(%ctx) ins(%rows : tensor<3x32xf32>)
      cos(%cos : tensor<1x3x8xf32>) sin(%sin : tensor<1x3x8xf32>)
      outs(%out : tensor<3x96xf32>)
      {head_width = 16 : i64, output_offset = 40 : i64, rope_heads = 2 : i64,
       rotary_dim = 16 : i64} : tensor<3x96xf32>
  return %b : tensor<3x96xf32>
}
