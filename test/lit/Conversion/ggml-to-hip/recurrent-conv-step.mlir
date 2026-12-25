// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A speculative step's convolution: over the transposed copy of its
// token-major columns, and with its window read from a cache of token-major
// rows.

// SSM_CONV over the transposed copy of token-major columns (the window, then
// the step's tokens): the convolution reads the columns where they are,
// channels last, its past state their first K - 1 rows, and takes the SiLU
// after it.

#rows = #ggml.layout<ne = [2, 6, 1, 1], nb = [4, 8, 48, 48], offset = 0>
#cols = #ggml.layout<ne = [6, 2, 1, 1], nb = [8, 4, 48, 48], offset = 0>
#conv = #ggml.layout<ne = [6, 2, 1, 1], nb = [4, 24, 48, 48], offset = 0>
#kernel = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#out = #ggml.layout<ne = [2, 3, 1, 1], nb = [4, 8, 24, 24], offset = 0>

// CHECK-LABEL: func.func @ssm_conv_token_major(
// CHECK-SAME: %[[ROWS:[^:]+]]: tensor<1x1x6x2xf32>
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[ROWS]] {{\[}}[0, 1], [2], [3]]
// CHECK: %[[PAST:.*]] = tensor.extract_slice %[[FLAT]][0, 0, 0] [1, 3, 2] [1, 1, 1]
// CHECK: %[[NOW:.*]] = tensor.extract_slice %[[FLAT]][0, 3, 0] [1, 3, 2] [1, 1, 1]
// CHECK: %[[CONV:.*]]:2 = hip.causal_conv_with_state(%{{.*}}) ins(%[[NOW]], %{{.*}}) past_state(%[[PAST]] :
// CHECK-SAME: activation = "silu", channels_last = true, state_channels_last = true
// CHECK: %[[RESULT:.*]] = tensor.expand_shape %[[CONV]]#0
// CHECK-NOT: hip.transpose
// CHECK: return %[[RESULT]]
func.func @ssm_conv_token_major(%x: tensor<1x1x6x2xf32, #rows>,
                                %w: tensor<1x1x2x4xf32, #kernel>)
    -> tensor<1x1x3x2xf32, #out> {
  %t = ggml.permute %x {axes = [1, 0, 2, 3]}
    : (tensor<1x1x6x2xf32, #rows>) -> tensor<1x1x2x6xf32, #cols>
  %c = ggml.cont %t : (tensor<1x1x2x6xf32, #cols>) -> tensor<1x1x2x6xf32, #conv>
  %y = ggml.ssm_conv %c, %w
    : (tensor<1x1x2x6xf32, #conv>, tensor<1x1x2x4xf32, #kernel>) -> tensor<1x1x3x2xf32, #out>
  %a = ggml.unary %y {unary_kind = #ggml.unary_kind<silu>}
    : (tensor<1x1x3x2xf32, #out>) -> tensor<1x1x3x2xf32, #out>
  return %a : tensor<1x1x3x2xf32, #out>
}

// -----

// The window gathered from a cache concatenated with the step's tokens,
// convolved and written back over the cache's first rows: the convolution
// over the cache in place, its window the rows named - nothing gathered,
// concatenated or copied apart.

#cache = #ggml.layout<ne = [16, 1, 1, 1], nb = [4, 64, 64, 64], offset = 0>
#cells = #ggml.layout<ne = [2, 8, 1, 1], nb = [4, 8, 64, 64], offset = 0>
#ids = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 0>
#past = #ggml.layout<ne = [2, 3, 1, 1], nb = [4, 8, 24, 24], offset = 0>
#now = #ggml.layout<ne = [2, 1*s0, 1, 1], nb = [4, 8, 8*s0, 8*s0], offset = 0>
#rows = #ggml.layout<ne = [2, 1*s0 + 3, 1, 1], nb = [4, 8, 8*s0 + 24, 8*s0 + 24], offset = 0>
#slots = #ggml.layout<ne = [2, 1*s0 + 3, 1, 1], nb = [4, 8, 8*s0 + 24, 8*s0 + 24], offset = 0>
#cols = #ggml.layout<ne = [1*s0 + 3, 2, 1, 1], nb = [8, 4, 8*s0 + 24, 8*s0 + 24], offset = 0>
#conv = #ggml.layout<ne = [1*s0 + 3, 2, 1, 1], nb = [4, 4*s0 + 12, 8*s0 + 24, 8*s0 + 24], offset = 0>
#kernel = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#out = #ggml.layout<ne = [2, 1*s0, 1, 1], nb = [4, 8, 8*s0, 8*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "x", scale = 1 : i64}], maximum = 5 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @ssm_conv_window_and_step(
// CHECK-SAME: %[[CACHE:[^:]+]]: tensor<1x1x1x16xf32>, %[[IDS:[^:]+]]: tensor<1x1x1x3xi32>, %[[X:[^:]+]]: tensor<1x1x?x2xf32>
// CHECK-NOT: hip.gather
// CHECK: %[[WINDOW:.*]] = tensor.reshape %[[IDS]]
// CHECK: %[[CONV:.*]]:2 = hip.ssm_conv_ggml_cache(%{{.*}}) ins(%[[X]], %{{.*}}, %[[CACHE]] : {{.*}}) window(%[[WINDOW]] : tensor<3xi32>)
// CHECK-SAME: activation = "silu"
// CHECK-NOT: tensor.concat
// CHECK-NOT: hip.tensor_scatter
// CHECK: return %[[CONV]]#0, %[[CONV]]#1
func.func @ssm_conv_window_and_step(%cache: tensor<1x1x1x16xf32, #cache>,
                                    %ids: tensor<1x1x1x3xi32, #ids>,
                                    %x: tensor<1x1x?x2xf32, #now> {ggml.source_name = "x"},
                                    %w: tensor<1x1x2x4xf32, #kernel>)
    -> (tensor<1x1x?x2xf32, #out>, tensor<1x1x1x16xf32, #cache>) {
  %cells = ggml.reshape %cache : (tensor<1x1x1x16xf32, #cache>) -> tensor<1x1x8x2xf32, #cells>
  %p = ggml.get_rows %cells, %ids : (tensor<1x1x8x2xf32, #cells>, tensor<1x1x1x3xi32, #ids>) -> tensor<1x1x3x2xf32, #past>
  %r = ggml.concat %p, %x {dimension = 1 : i64} : (tensor<1x1x3x2xf32, #past>, tensor<1x1x?x2xf32, #now>) -> tensor<1x1x?x2xf32, #rows>
  %all = ggml.view %r : (tensor<1x1x?x2xf32, #rows>) -> tensor<1x1x?x2xf32, #rows>
  %cells2 = ggml.reshape %cache : (tensor<1x1x1x16xf32, #cache>) -> tensor<1x1x8x2xf32, #cells>
  %first = ggml.view %cells2 : (tensor<1x1x8x2xf32, #cells>) -> tensor<1x1x?x2xf32, #slots>
  %wr = ggml.cpy %all, %first : (tensor<1x1x?x2xf32, #rows>, tensor<1x1x?x2xf32, #slots>) -> tensor<1x1x?x2xf32, #slots>
  %s = ggml.store %cache, %wr : (tensor<1x1x1x16xf32, #cache>, tensor<1x1x?x2xf32, #slots>) -> tensor<1x1x1x16xf32, #cache>
  %t = ggml.permute %r {axes = [1, 0, 2, 3]} : (tensor<1x1x?x2xf32, #rows>) -> tensor<1x1x2x?xf32, #cols>
  %c = ggml.cont %t : (tensor<1x1x2x?xf32, #cols>) -> tensor<1x1x2x?xf32, #conv>
  %y = ggml.ssm_conv %c, %w : (tensor<1x1x2x?xf32, #conv>, tensor<1x1x2x4xf32, #kernel>) -> tensor<1x1x?x2xf32, #out>
  %a = ggml.unary %y {unary_kind = #ggml.unary_kind<silu>} : (tensor<1x1x?x2xf32, #out>) -> tensor<1x1x?x2xf32, #out>
  return %a, %s : tensor<1x1x?x2xf32, #out>, tensor<1x1x1x16xf32, #cache>
}
}
