// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-ggml-to-hip | FileCheck %s --check-prefix=QUANTIZED-OUT

// A feed-forward's GLU projected down, and a projection's squared ReLU
// quantized: the GLU and the projection write their outputs in Q8_1 too.
// QUANTIZED-OUT-LABEL: func.func @quantized_output(
// QUANTIZED-OUT: %[[GLU:.*]]:2 = hip.kquant_swiglu_q8_1
// QUANTIZED-OUT-SAME: quantized(
// QUANTIZED-OUT: hip.kquant_matmul_q8_1(%{{.*}}) ins(%[[GLU]]#1,
// QUANTIZED-OUT: %[[RELU:.*]]:2 = hip.kquant_matmul_q8_1
// QUANTIZED-OUT-SAME: quantized(
// QUANTIZED-OUT-SAME: output_activation = "relu_sqr"
// QUANTIZED-OUT-NOT: hip.quantize_q8_1
// QUANTIZED-OUT: return %{{.*}}, %[[RELU]]#1

func.func @quantized_output(
    %ctx: !hip.context, %q8: tensor<1x1x2x288xui8>, %wg: tensor<36864xui8>,
    %wu: tensor<36864xui8>, %wd: tensor<36864xui8>)
    -> (tensor<1x1x2x256xf32>, tensor<1x1x2x288xui8>) {
  %e0 = tensor.empty() : tensor<1x1x2x256xf32>
  %g = hip.kquant_swiglu_q8_1(%ctx) ins(%q8, %wg, %wu : tensor<1x1x2x288xui8>, tensor<36864xui8>, tensor<36864xui8>)
    outs(%e0 : tensor<1x1x2x256xf32>) {K = 256 : i64, N = 256 : i64, gate_format = "q4_k", up_format = "q4_k"} : tensor<1x1x2x256xf32>
  %e1 = tensor.empty() : tensor<1x1x2x256xf32>
  %d = hip.kquant_matmul(%ctx) ins(%g, %wd : tensor<1x1x2x256xf32>, tensor<36864xui8>)
    outs(%e1 : tensor<1x1x2x256xf32>) {K = 256 : i64, N = 256 : i64, format = "q4_k"} : tensor<1x1x2x256xf32>
  %e2 = tensor.empty() : tensor<1x1x2x256xf32>
  %u = hip.kquant_matmul_q8_1(%ctx) ins(%q8, %wu : tensor<1x1x2x288xui8>, tensor<36864xui8>)
    outs(%e2 : tensor<1x1x2x256xf32>) {K = 256 : i64, N = 256 : i64, format = "q4_k"} : tensor<1x1x2x256xf32>
  %e3 = tensor.empty() : tensor<1x1x2x288xui8>
  %r = hip.quantize_q8_1(%ctx) ins(%u : tensor<1x1x2x256xf32>)
    outs(%e3 : tensor<1x1x2x288xui8>) {K = 256 : i64, input_activation = "relu_sqr"} : tensor<1x1x2x288xui8>
  return %d, %r : tensor<1x1x2x256xf32>, tensor<1x1x2x288xui8>
}
