// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Unmasked self-attention of 2 heads of 72 over 4 tokens, the keys and the
// values cast to F16 head-major copies: hip.mha_flash_prefill on the F16
// query, its F16 result cast back to F32.

#q = #ggml.layout<ne = [72, 2, 4, 1], nb = [4, 288, 576, 2304], offset = 0>
#qh = #ggml.layout<ne = [72, 4, 2, 1], nb = [4, 576, 288, 2304], offset = 0>
#kh16 = #ggml.layout<ne = [72, 4, 2, 1], nb = [2, 144, 576, 1152], offset = 0>

// CHECK-LABEL: func.func @maskless_attention(
// CHECK: hip.cast{{.*}}outs(%{{.*}} : tensor<1x4x2x72xf16>)
// CHECK: hip.mha_flash_prefill(%arg0) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x4x2x72xf16>, tensor<1x2x4x72xf16>, tensor<1x2x4x72xf16>)
// CHECK-SAME: scale = 0.117851131
// CHECK: hip.cast{{.*}}outs(%{{.*}} : tensor<1x4x2x72xf32>)
// CHECK-NOT: hip.token_major_gqa
// CHECK-NOT: ggml.flash_attention_ext
func.func @maskless_attention(%query: tensor<1x4x2x72xf32, #q>,
                              %key: tensor<1x4x2x72xf32, #q>,
                              %value: tensor<1x4x2x72xf32, #q>)
    -> tensor<1x4x2x72xf32, #q> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x4x2x72xf32, #q>) -> tensor<1x2x4x72xf32, #qh>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> : (tensor<1x4x2x72xf32, #q>) -> tensor<1x2x4x72xf32, #qh>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> : (tensor<1x4x2x72xf32, #q>) -> tensor<1x2x4x72xf32, #qh>
  %key16 = ggml.cpy %key_h {implicit_destination = true}
    : (tensor<1x2x4x72xf32, #qh>) -> tensor<1x2x4x72xf16, #kh16>
  %value16 = ggml.cpy %value_h {implicit_destination = true}
    : (tensor<1x2x4x72xf32, #qh>) -> tensor<1x2x4x72xf16, #kh16>
  %result = "ggml.flash_attention_ext"(%query_h, %key16, %value16) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>,
    scale = 0.117851131 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> : (tensor<1x2x4x72xf32, #qh>, tensor<1x2x4x72xf16, #kh16>, tensor<1x2x4x72xf16, #kh16>) -> tensor<1x4x2x72xf32, #q>
  return %result : tensor<1x4x2x72xf32, #q>
}
