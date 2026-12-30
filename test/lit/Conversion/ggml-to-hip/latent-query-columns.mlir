// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A latent query's projection holds each head's part for the latent product
// and its rotated part side by side. Each part is read where the projection
// wrote it: the product's quantization reads the first columns of each
// head's share of the row, the rotation the last ones; no part is copied out
// of the rows, and the permutes about the per-head product cancel.
// CHECK-LABEL: func.func @main_graph(
// CHECK-SAME: %[[Q:[^:]*]]: tensor<1x1x3x96xf32>
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: hip.transpose
// CHECK: hip.quantize_q8_1(%{{.*}}) ins(%{{.*}} : tensor<1x3x2x48xf32>)
// CHECK-SAME: K = 32 : i64
// CHECK-NOT: input_offset
// CHECK: hip.kquant_mul_mat_id_q8_1
// CHECK: hip.head_norm_rope(%{{.*}}) ins(%{{.*}} : tensor<3x96xf32>)
// CHECK-SAME: outs(%{{.*}} : tensor<3x32xf32>)
// CHECK-SAME: input_offset = 32 : i64
// CHECK-SAME: rope_heads = 2 : i64, rotary_dim = 16 : i64
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: hip.transpose

#q = #ggml.layout<ne = [96, 3, 1, 1], nb = [4, 384, 1152, 1152], offset = 0>
#q_heads = #ggml.layout<ne = [48, 2, 3, 1], nb = [4, 192, 384, 1152], offset = 0>
#nope = #ggml.layout<ne = [32, 2, 3, 1], nb = [4, 192, 384, 1152], offset = 0>
#nope_h = #ggml.layout<ne = [32, 3, 2, 1], nb = [4, 384, 192, 1152], offset = 0>
#k_b = #ggml.layout<ne = [32, 8, 2, 1], nb = [34, 34, 272, 544], offset = 0, storage = "q8_0">
#absorbed_h = #ggml.layout<ne = [8, 3, 2, 1], nb = [4, 32, 96, 192], offset = 0>
#absorbed = #ggml.layout<ne = [8, 2, 3, 1], nb = [4, 96, 32, 192], offset = 0>
#pe = #ggml.layout<ne = [16, 2, 3, 1], nb = [4, 192, 384, 1152], offset = 128>
#roped = #ggml.layout<ne = [16, 2, 3, 1], nb = [4, 64, 128, 384], offset = 0>
#positions = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 0>

func.func @main_graph(
    %q: tensor<1x1x3x96xf32, #q>,
    %k_b: tensor<1x2x8x32xf32, #k_b> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %positions: tensor<1x1x1x3xi32, #positions>)
    -> (tensor<1x3x2x8xf32, #absorbed>, tensor<1x3x2x16xf32, #roped>) {
  %heads = "ggml.reshape"(%q) : (tensor<1x1x3x96xf32, #q>) -> tensor<1x3x2x48xf32, #q_heads>
  %nope = "ggml.view"(%heads) : (tensor<1x3x2x48xf32, #q_heads>) -> tensor<1x3x2x32xf32, #nope>
  %nope_h = "ggml.permute"(%nope) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x2x32xf32, #nope>) -> tensor<1x2x3x32xf32, #nope_h>
  %product = ggml.mul_mat %k_b, %nope_h {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x8x32xf32, #k_b>, tensor<1x2x3x32xf32, #nope_h>) -> tensor<1x2x3x8xf32, #absorbed_h>
  %absorbed = "ggml.permute"(%product) <{axes = [0, 2, 1, 3]}> : (tensor<1x2x3x8xf32, #absorbed_h>) -> tensor<1x3x2x8xf32, #absorbed>
  %pe = "ggml.view"(%heads) : (tensor<1x3x2x48xf32, #q_heads>) -> tensor<1x3x2x16xf32, #pe>
  %roped = "ggml.rope"(%pe, %positions) <{
    attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
    beta_slow = 1.0 : f32, dimensions = 16 : i64,
    extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
    frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<normal>,
    original_context = 8 : i64
  }> : (tensor<1x3x2x16xf32, #pe>, tensor<1x1x1x3xi32, #positions>) -> tensor<1x3x2x16xf32, #roped>
  return %absorbed, %roped : tensor<1x3x2x8xf32, #absorbed>, tensor<1x3x2x16xf32, #roped>
}
