// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-ggml-to-hip | FileCheck %s

// llama.cpp's rescaling of a routed activation before its quantization
// (build_amax_src1_f16): each row divided by
// exp(c5 * clamp(ceil(c2 * log(c1 * max|row|)), c4, c3)), then quantized. One
// hip.quantize_q8_1_row_scaled makes the Q8_1 rows and the divisors, which the
// product multiplied back reads.
// CHECK-LABEL: func.func @rescaled_rows
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[ROWS:.*]]: tensor<1x4x2x64xf32>
// CHECK-NOT: hip.reduce_max
// CHECK-NOT: hip.div
// CHECK: %[[FUSED:.*]]:2 = hip.quantize_q8_1_row_scaled(%[[CTX]]) ins(%[[ROWS]] : tensor<1x4x2x64xf32>)
// CHECK-SAME: K = 64 : i64
// CHECK-SAME: amax_scale = 9.765625E-4 : f32
// CHECK-SAME: exp_scale = 0.693147182 : f32
// CHECK-SAME: exponent_max = 1.270000e+02 : f32
// CHECK-SAME: exponent_min = 0.000000e+00 : f32
// CHECK-SAME: log_scale = 1.44269502 : f32
// CHECK: return %[[FUSED]]#0, %[[FUSED]]#1
func.func @rescaled_rows(%ctx: !hip.context, %rows: tensor<1x4x2x64xf32>)
    -> (tensor<1x4x2x72xui8>, tensor<1x4x2x1xf32>) {
  %abs = hip.abs(%ctx) ins(%rows : tensor<1x4x2x64xf32>)
      outs(%rows : tensor<1x4x2x64xf32>) : tensor<1x4x2x64xf32>
  %expanded = tensor.expand_shape %abs [[0], [1], [2], [3, 4]]
      output_shape [1, 4, 2, 1, 64]
      : tensor<1x4x2x64xf32> into tensor<1x4x2x1x64xf32>
  %axes = arith.constant dense<-1> : tensor<1xi64>
  %init = tensor.empty() : tensor<1x4x2x1xf32>
  %amax = hip.reduce_max(%ctx) ins(%expanded, %axes
      : tensor<1x4x2x1x64xf32>, tensor<1xi64>)
      outs(%init : tensor<1x4x2x1xf32>) {keepdims = 0 : i64}
      : tensor<1x4x2x1xf32>
  %c1 = hip.constant {value = dense<9.765625E-4> : tensor<1x1x1x1xf32>}
      : tensor<1x1x1x1xf32>
  %scaled = hip.mul(%ctx) ins(%amax, %c1
      : tensor<1x4x2x1xf32>, tensor<1x1x1x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) -> tensor<1x4x2x1xf32>
  %log = hip.log(%ctx) ins(%scaled : tensor<1x4x2x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) : tensor<1x4x2x1xf32>
  %c2 = hip.constant {value = dense<1.44269502> : tensor<1x1x1x1xf32>}
      : tensor<1x1x1x1xf32>
  %log2 = hip.mul(%ctx) ins(%log, %c2
      : tensor<1x4x2x1xf32>, tensor<1x1x1x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) -> tensor<1x4x2x1xf32>
  %ceil = hip.ceil(%ctx) ins(%log2 : tensor<1x4x2x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) : tensor<1x4x2x1xf32>
  %c3 = hip.constant {value = dense<127.0> : tensor<1x1x1x1xf32>}
      : tensor<1x1x1x1xf32>
  %upper = hip.min(%ctx) ins(%ceil, %c3
      : tensor<1x4x2x1xf32>, tensor<1x1x1x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) : tensor<1x4x2x1xf32>
  %c4 = hip.constant {value = dense<0.0> : tensor<1x1x1x1xf32>}
      : tensor<1x1x1x1xf32>
  %lower = hip.max(%ctx) ins(%upper, %c4
      : tensor<1x4x2x1xf32>, tensor<1x1x1x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) : tensor<1x4x2x1xf32>
  %c5 = hip.constant {value = dense<0.693147182> : tensor<1x1x1x1xf32>}
      : tensor<1x1x1x1xf32>
  %exponent = hip.mul(%ctx) ins(%lower, %c5
      : tensor<1x4x2x1xf32>, tensor<1x1x1x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) -> tensor<1x4x2x1xf32>
  %divisors = hip.exp(%ctx) ins(%exponent : tensor<1x4x2x1xf32>)
      outs(%init : tensor<1x4x2x1xf32>) : tensor<1x4x2x1xf32>
  %divided = hip.div(%ctx) ins(%rows, %divisors
      : tensor<1x4x2x64xf32>, tensor<1x4x2x1xf32>)
      outs(%rows : tensor<1x4x2x64xf32>) : tensor<1x4x2x64xf32>
  %q8init = tensor.empty() : tensor<1x4x2x72xui8>
  %q8 = hip.quantize_q8_1(%ctx) ins(%divided : tensor<1x4x2x64xf32>)
      outs(%q8init : tensor<1x4x2x72xui8>) {K = 64 : i64}
      : tensor<1x4x2x72xui8>
  return %q8, %divisors : tensor<1x4x2x72xui8>, tensor<1x4x2x1xf32>
}
