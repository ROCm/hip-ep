// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The Q8_1 quantization of a hyper-connection's pre-mix output or
// post-mix-norm `normed` (llama.cpp's Qwen3.8 hyper-connections, before a
// packed projection), written by the hyper-connection as one more output.

// RUN: hip-mlir-opt %s --split-input-file --convert-ggml-to-hip | FileCheck %s

// CHECK-LABEL: func.func @pre_mix(
// CHECK: %[[MIX:.*]]:2 = hip.hyper_connection_pre_mix
// CHECK-SAME: quant_outs(%{{.*}} : tensor<1x?x2880xui8>)
// CHECK-SAME: quant_block_size = 32
// CHECK-NOT: hip.quantize_q8_1
// CHECK: hip.kquant_matmul_q8_1(%{{.*}}) ins(%[[MIX]]#1,
// CHECK: return %[[MIX]]#0
func.func @pre_mix(
    %ctx: !hip.context, %x: tensor<1x?x4x2560xf32>, %g: tensor<1x?x4x2560xf32>,
    %w: tensor<2720xui8>) -> (tensor<1x?x2560xf32>, tensor<1x?x1xf32>) {
  %c1 = arith.constant 1 : index
  %t = tensor.dim %x, %c1 : tensor<1x?x4x2560xf32>
  %e0 = tensor.empty(%t) : tensor<1x?x2560xf32>
  %m = hip.hyper_connection_pre_mix(%ctx)
      ins(%x, %g : tensor<1x?x4x2560xf32>, tensor<1x?x4x2560xf32>)
      outs(%e0 : tensor<1x?x2560xf32>)
      {branches = 4 : i64, flattened = 0 : i64, gate_layout = "feature",
       hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32,
       gate_sigmoid = 1 : i64} : tensor<1x?x2560xf32>
  %e1 = tensor.empty(%t) : tensor<1x?x2880xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%m : tensor<1x?x2560xf32>)
      outs(%e1 : tensor<1x?x2880xui8>) {K = 2560 : i64} : tensor<1x?x2880xui8>
  %e2 = tensor.empty(%t) : tensor<1x?x1xf32>
  %p = hip.kquant_matmul_q8_1(%ctx) ins(%q, %w : tensor<1x?x2880xui8>, tensor<2720xui8>)
      outs(%e2 : tensor<1x?x1xf32>) {K = 2560 : i64, N = 1 : i64, format = "q8_0"}
      : tensor<1x?x1xf32>
  return %m, %p : tensor<1x?x2560xf32>, tensor<1x?x1xf32>
}

// -----

// A packed projection of `normed` reshaped to its flattened rows quantizes
// inside: the post-mix-norm does it.
// CHECK-LABEL: func.func @post_mix_norm(
// CHECK: %[[POST:.*]]:3 = hip.hyper_connection_post_mix_norm
// CHECK-SAME: quant_outs(%{{.*}} : tensor<1x1x?x11520xui8>)
// CHECK-NOT: hip.kquant_matmul(
// CHECK: hip.kquant_matmul_q8_1(%{{.*}}) ins(%[[POST]]#2,
// CHECK: hip.matmul
func.func @post_mix_norm(
    %ctx: !hip.context, %x: tensor<1x?x4x2560xf32>, %b: tensor<1x?x2560xf32>,
    %g: tensor<1x?x4xf32>, %s: tensor<10240xf32>, %w: tensor<10880xui8>,
    %inject: tensor<1x1x4x10240xf32>)
    -> (tensor<1x?x4x2560xf32>, tensor<1x?x4x2560xf32>, tensor<1x1x?x1xf32>,
        tensor<1x1x?x4xf32>) {
  %c1 = arith.constant 1 : index
  %t = tensor.dim %x, %c1 : tensor<1x?x4x2560xf32>
  %e0 = tensor.empty(%t) : tensor<1x?x4x2560xf32>
  %e1 = tensor.empty(%t) : tensor<1x?x4x2560xf32>
  %r:2 = hip.hyper_connection_post_mix_norm(%ctx)
      ins(%x, %b, %g, %s : tensor<1x?x4x2560xf32>, tensor<1x?x2560xf32>,
          tensor<1x?x4xf32>, tensor<10240xf32>)
      outs(%e0, %e1 : tensor<1x?x4x2560xf32>, tensor<1x?x4x2560xf32>)
      {branches = 4 : i64, epsilon = 1.0e-06 : f32, flattened = 0 : i64,
       gate_activation = 1 : i64, gate_layout = "branch", hidden = 2560 : i64}
      : tensor<1x?x4x2560xf32>, tensor<1x?x4x2560xf32>
  %ti = arith.index_cast %t : index to i64
  %one = arith.constant 1 : i64
  %k = arith.constant 10240 : i64
  %shape = tensor.from_elements %one, %one, %ti, %k : tensor<4xi64>
  %flat = tensor.reshape %r#1(%shape) : (tensor<1x?x4x2560xf32>, tensor<4xi64>) -> tensor<1x1x?x10240xf32>
  %e2 = tensor.empty(%t) : tensor<1x1x?x1xf32>
  %p = hip.kquant_matmul(%ctx) ins(%flat, %w : tensor<1x1x?x10240xf32>, tensor<10880xui8>)
      outs(%e2 : tensor<1x1x?x1xf32>) {K = 10240 : i64, N = 1 : i64, format = "q8_0"}
      : tensor<1x1x?x1xf32>
  // The flattened rows read by an F32 product too (the next combine's
  // injection weights) stay.
  %e3 = tensor.empty(%t) : tensor<1x1x?x4xf32>
  %i = hip.matmul(%ctx) ins(%flat, %inject : tensor<1x1x?x10240xf32>, tensor<1x1x4x10240xf32>)
      outs(%e3 : tensor<1x1x?x4xf32>) {transB = 1 : i64} : tensor<1x1x?x4xf32>
  return %r#0, %r#1, %p, %i : tensor<1x?x4x2560xf32>, tensor<1x?x4x2560xf32>, tensor<1x1x?x1xf32>, tensor<1x1x?x4xf32>
}

// -----

// A quantization of rows other than the hyper-connection's stays its own.
// CHECK-LABEL: func.func @other_rows(
// CHECK: hip.hyper_connection_post_mix_norm
// CHECK-NOT: quant_outs
// CHECK: hip.quantize_q8_1
func.func @other_rows(
    %ctx: !hip.context, %x: tensor<1x1x4x2560xf32>, %b: tensor<1x1x2560xf32>,
    %g: tensor<1x1x4xf32>, %s: tensor<10240xf32>)
    -> (tensor<1x1x4x2560xf32>, tensor<1x1x4x2880xui8>) {
  %e0 = tensor.empty() : tensor<1x1x4x2560xf32>
  %e1 = tensor.empty() : tensor<1x1x4x2560xf32>
  %r:2 = hip.hyper_connection_post_mix_norm(%ctx)
      ins(%x, %b, %g, %s : tensor<1x1x4x2560xf32>, tensor<1x1x2560xf32>,
          tensor<1x1x4xf32>, tensor<10240xf32>)
      outs(%e0, %e1 : tensor<1x1x4x2560xf32>, tensor<1x1x4x2560xf32>)
      {branches = 4 : i64, epsilon = 1.0e-06 : f32, flattened = 0 : i64,
       gate_activation = 1 : i64, gate_layout = "branch", hidden = 2560 : i64}
      : tensor<1x1x4x2560xf32>, tensor<1x1x4x2560xf32>
  %e2 = tensor.empty() : tensor<1x1x4x2880xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%r#1 : tensor<1x1x4x2560xf32>)
      outs(%e2 : tensor<1x1x4x2880xui8>) {K = 2560 : i64} : tensor<1x1x4x2880xui8>
  return %r#0, %q : tensor<1x1x4x2560xf32>, tensor<1x1x4x2880xui8>
}
