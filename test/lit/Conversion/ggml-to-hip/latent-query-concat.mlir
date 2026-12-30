// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A latent query: each head's latent product, then its rotated part,
// concatenated. Both are written into the concatenated rows by what makes
// them - the product into each row's first 8 columns, the rotation into the
// last 16 of each head's share of a token's row - one after the other, the
// product's result the rotation's destination; no concatenation is left.
// CHECK-LABEL: func.func @main_graph(
// CHECK-NOT: tensor.concat
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1x3x2x24xf32>
// CHECK: %[[PRODUCT:.*]] = hip.kquant_mul_mat_id_q8_1
// CHECK-SAME: outs(%[[EMPTY]] : tensor<1x3x2x24xf32>)
// CHECK-NOT: output_offset
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[PRODUCT]]
// CHECK: %[[ROWS:.*]] = tensor.expand_shape %[[FLAT]] {{.*}} into tensor<3x48xf32>
// CHECK: hip.head_norm_rope(%{{.*}}) ins(%{{.*}} : tensor<3x96xf32>)
// CHECK-SAME: outs(%[[ROWS]] : tensor<3x48xf32>)
// CHECK-SAME: head_width = 16 : i64, input_offset = 32 : i64
// CHECK-SAME: output_offset = 8 : i64
// CHECK-NOT: tensor.concat

#q = #ggml.layout<ne = [96, 3, 1, 1], nb = [4, 384, 1152, 1152], offset = 0>
#q_heads = #ggml.layout<ne = [48, 2, 3, 1], nb = [4, 192, 384, 1152], offset = 0>
#nope = #ggml.layout<ne = [32, 2, 3, 1], nb = [4, 192, 384, 1152], offset = 0>
#nope_h = #ggml.layout<ne = [32, 3, 2, 1], nb = [4, 384, 192, 1152], offset = 0>
#k_b = #ggml.layout<ne = [32, 8, 2, 1], nb = [34, 34, 272, 544], offset = 0, storage = "q8_0">
#absorbed_h = #ggml.layout<ne = [8, 3, 2, 1], nb = [4, 32, 96, 192], offset = 0>
#absorbed = #ggml.layout<ne = [8, 2, 3, 1], nb = [4, 96, 32, 192], offset = 0>
#pe = #ggml.layout<ne = [16, 2, 3, 1], nb = [4, 192, 384, 1152], offset = 128>
#roped = #ggml.layout<ne = [16, 2, 3, 1], nb = [4, 64, 128, 384], offset = 0>
#query = #ggml.layout<ne = [24, 2, 3, 1], nb = [4, 96, 192, 576], offset = 0>
#positions = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 0>

func.func @main_graph(
    %q: tensor<1x1x3x96xf32, #q>,
    %k_b: tensor<1x2x8x32xf32, #k_b> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %positions: tensor<1x1x1x3xi32, #positions>)
    -> tensor<1x3x2x24xf32, #query> {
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
  %query = "ggml.concat"(%absorbed, %roped) <{dimension = 0 : i64}> : (tensor<1x3x2x8xf32, #absorbed>, tensor<1x3x2x16xf32, #roped>) -> tensor<1x3x2x24xf32, #query>
  return %query : tensor<1x3x2x24xf32, #query>
}
