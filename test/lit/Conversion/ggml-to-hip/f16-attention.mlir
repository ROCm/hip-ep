// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// GGML's explicit mask controls visibility. GQA's lengths are the last
// valid index, while total_seq_len is the full cache capacity.
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s
// CHECK-LABEL: func.func @f16_attention
// CHECK-NOT: hip.cast
// CHECK-DAG: arith.constant dense<255> : tensor<1xi32>
// CHECK-DAG: arith.constant dense<256> : tensor<i32>
// CHECK: hip.gqa
// CHECK-SAME: tensor<1x3x4096xf16>
// CHECK-SAME: tensor<1x1x3x256xf16>
// CHECK-SAME: no_causal = true
// CHECK-SAME: uniform_seqlens_k
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.token_major_gqa
// CHECK: return

#q = #ggml.layout<ne = [128, 32, 3, 1], nb = [2, 256, 8192, 24576], offset = 0>
#qh = #ggml.layout<ne = [128, 3, 32, 1], nb = [2, 8192, 256, 24576], offset = 0>
#kv = #ggml.layout<ne = [128, 8, 256, 1], nb = [2, 256, 2048, 524288], offset = 0>
#kvh = #ggml.layout<ne = [128, 256, 8, 1], nb = [2, 2048, 256, 524288], offset = 0>
func.func @f16_attention(%query: tensor<1x3x32x128xf16, #q>,
                         %key: tensor<1x256x8x128xf16, #kv>,
                         %value: tensor<1x256x8x128xf16, #kv>,
                         %mask: tensor<1x1x3x256xf16>) -> tensor<1x3x32x128xf16, #q> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> :
      (tensor<1x3x32x128xf16, #q>) -> tensor<1x32x3x128xf16, #qh>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> :
      (tensor<1x256x8x128xf16, #kv>) -> tensor<1x8x256x128xf16, #kvh>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> :
      (tensor<1x256x8x128xf16, #kv>) -> tensor<1x8x256x128xf16, #kvh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
      scale = 0.0883883476 : f32, max_bias = 0.0 : f32,
      logit_softcap = 0.0 : f32, precision = #ggml.compute_precision<f32>
  }> : (tensor<1x32x3x128xf16, #qh>, tensor<1x8x256x128xf16, #kvh>,
        tensor<1x8x256x128xf16, #kvh>, tensor<1x1x3x256xf16>) -> tensor<1x3x32x128xf16, #q>
  return %result : tensor<1x3x32x128xf16, #q>
}
