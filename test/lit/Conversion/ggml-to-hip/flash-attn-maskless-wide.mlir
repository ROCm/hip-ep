// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s

// Unmasked self-attention of a width of 144: not taken as
// hip.mha_flash_prefill (the fused kernel was measured faster only up to a
// width of 128), and the token-major path takes masked attention only, so
// nothing lowers it.

#q = #ggml.layout<ne = [144, 2, 4, 1], nb = [4, 576, 1152, 4608], offset = 0>
#qh = #ggml.layout<ne = [144, 4, 2, 1], nb = [4, 1152, 576, 4608], offset = 0>
#kh16 = #ggml.layout<ne = [144, 4, 2, 1], nb = [2, 288, 1152, 2304], offset = 0>

// CHECK: error: failed to legalize operation 'ggml.flash_attention_ext'
func.func @maskless_attention_wide(%query: tensor<1x4x2x144xf32, #q>,
                                   %key: tensor<1x4x2x144xf32, #q>,
                                   %value: tensor<1x4x2x144xf32, #q>)
    -> tensor<1x4x2x144xf32, #q> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x4x2x144xf32, #q>) -> tensor<1x2x4x144xf32, #qh>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> : (tensor<1x4x2x144xf32, #q>) -> tensor<1x2x4x144xf32, #qh>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> : (tensor<1x4x2x144xf32, #q>) -> tensor<1x2x4x144xf32, #qh>
  %key16 = ggml.cpy %key_h {implicit_destination = true}
    : (tensor<1x2x4x144xf32, #qh>) -> tensor<1x2x4x144xf16, #kh16>
  %value16 = ggml.cpy %value_h {implicit_destination = true}
    : (tensor<1x2x4x144xf32, #qh>) -> tensor<1x2x4x144xf16, #kh16>
  %result = "ggml.flash_attention_ext"(%query_h, %key16, %value16) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>,
    scale = 0.0833333358 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> : (tensor<1x2x4x144xf32, #qh>, tensor<1x2x4x144xf16, #kh16>, tensor<1x2x4x144xf16, #kh16>) -> tensor<1x4x2x144xf32, #q>
  return %result : tensor<1x4x2x144xf32, #q>
}
