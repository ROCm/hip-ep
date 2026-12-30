// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A latent key's row is its normalized part then its rotated part,
// concatenated and written into the cache: each part is written into its
// columns of the cache's rows, the norm and the rotation done by its write,
// and no concatenated row is made.
// CHECK-LABEL: func.func @latent_key_rows(
// CHECK-NOT: tensor.concat
// CHECK-NOT: hip.rms_norm
// CHECK-NOT: hip.rope
// CHECK: %[[NORMED:.*]] = hip.set_rows
// CHECK-SAME: tensor<3x16xf32>, tensor<3xi64>, tensor<8x24xf16>
// CHECK-SAME: norm(
// CHECK-NOT: column_offset
// CHECK: hip.set_rows
// CHECK-SAME: tensor<3x8xf32>, tensor<3xi64>, tensor<8x24xf16>
// CHECK-SAME: cos(
// CHECK-SAME: outs(%[[NORMED]] : tensor<8x24xf16>)
// CHECK-SAME: column_offset = 16 : i64
// CHECK-SAME: rotary_dim = 8 : i64
// CHECK-NOT: tensor.concat

#kv = #ggml.layout<ne = [24, 3, 1, 1], nb = [4, 96, 288, 288], offset = 0>
#kv_c = #ggml.layout<ne = [16, 3, 1, 1], nb = [4, 96, 288, 288], offset = 0>
#normed = #ggml.layout<ne = [16, 3, 1, 1], nb = [4, 64, 192, 192], offset = 0>
#normed_t = #ggml.layout<ne = [16, 1, 3, 1], nb = [4, 64, 64, 192], offset = 0>
#kv_pe = #ggml.layout<ne = [8, 1, 3, 1], nb = [4, 96, 96, 288], offset = 64>
#roped = #ggml.layout<ne = [8, 1, 3, 1], nb = [4, 32, 32, 96], offset = 0>
#rows_t = #ggml.layout<ne = [24, 1, 3, 1], nb = [4, 96, 96, 288], offset = 0>
#rows = #ggml.layout<ne = [24, 3, 1, 1], nb = [4, 96, 288, 288], offset = 0>
#weight = #ggml.layout<ne = [16, 1, 1, 1], nb = [4, 64, 64, 64], offset = 0>
#cache = #ggml.layout<ne = [24, 8, 1, 1], nb = [2, 48, 384, 384], offset = 0>
#ids = #ggml.layout<ne = [3, 1, 1, 1], nb = [8, 24, 24, 24], offset = 0>
#positions = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 0>

func.func @latent_key_rows(%kv: tensor<1x1x3x24xf32, #kv>,
                           %w: tensor<1x1x1x16xf32, #weight>,
                           %positions: tensor<1x1x1x3xi32, #positions>,
                           %indices: tensor<1x1x1x3xi64, #ids>,
                           %cache: tensor<1x1x8x24xf16, #cache>)
    -> tensor<1x1x8x24xf16, #cache> {
  %c = "ggml.view"(%kv) : (tensor<1x1x3x24xf32, #kv>) -> tensor<1x1x3x16xf32, #kv_c>
  %n = "ggml.rms_norm"(%c) <{epsilon = 1.0e-6 : f32}> : (tensor<1x1x3x16xf32, #kv_c>) -> tensor<1x1x3x16xf32, #normed>
  %m = "ggml.mul"(%n, %w) : (tensor<1x1x3x16xf32, #normed>, tensor<1x1x1x16xf32, #weight>) -> tensor<1x1x3x16xf32, #normed>
  %mt = "ggml.reshape"(%m) : (tensor<1x1x3x16xf32, #normed>) -> tensor<1x3x1x16xf32, #normed_t>
  %pe = "ggml.view"(%kv) : (tensor<1x1x3x24xf32, #kv>) -> tensor<1x3x1x8xf32, #kv_pe>
  %r = "ggml.rope"(%pe, %positions) <{
    attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
    beta_slow = 1.0 : f32, dimensions = 8 : i64,
    extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
    frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<normal>,
    original_context = 8 : i64
  }> : (tensor<1x3x1x8xf32, #kv_pe>, tensor<1x1x1x3xi32, #positions>) -> tensor<1x3x1x8xf32, #roped>
  %cat = "ggml.concat"(%mt, %r) <{dimension = 0 : i64}> : (tensor<1x3x1x16xf32, #normed_t>, tensor<1x3x1x8xf32, #roped>) -> tensor<1x3x1x24xf32, #rows_t>
  %rows = "ggml.view"(%cat) : (tensor<1x3x1x24xf32, #rows_t>) -> tensor<1x1x3x24xf32, #rows>
  %u = "ggml.set_rows"(%rows, %indices, %cache) : (tensor<1x1x3x24xf32, #rows>, tensor<1x1x1x3xi64, #ids>, tensor<1x1x8x24xf16, #cache>) -> tensor<1x1x8x24xf16, #cache>
  return %u : tensor<1x1x8x24xf16, #cache>
}
