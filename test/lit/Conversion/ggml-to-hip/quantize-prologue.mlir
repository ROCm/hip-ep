// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/silu.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=SILU
// RUN: hip-mlir-opt %t/gate.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATE
// RUN: hip-mlir-opt %t/relu-sqr.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=RELU-SQR
// RUN: hip-mlir-opt %t/fold-scale.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=FOLD-SCALE
// RUN: hip-mlir-opt %t/shared.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=SHARED
// RUN: hip-mlir-opt %t/read-elsewhere.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=ELSEWHERE
// RUN: hip-mlir-opt %t/gated-norm-q8.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATED-NORM

// A SiLU of a value scaled by a constant (a hyper-connection's low-rank mix):
// the quantization's input_scale and input_activation.
// SILU-LABEL: func.func @silu(
// SILU-SAME: %[[CTX:.*]]: !hip.context, %[[X:[^:]*]]: tensor<1x1x4x256xf32>
// SILU-NOT: hip.swish
// SILU-NOT: hip.mul
// SILU: hip.quantize_q8_1(%[[CTX]]) ins(%[[X]] : tensor<1x1x4x256xf32>)
// SILU-SAME: input_activation = "silu"
// SILU-SAME: input_scale = 5.000000e-01 : f32

// A value times the sigmoid of a gate (an attention's output gate): the
// quantization's gate.
// GATE-LABEL: func.func @gate(
// GATE-SAME: %[[CTX:.*]]: !hip.context, %[[X:[^:]*]]: tensor<1x1x4x256xf32>, %[[G:[^:]*]]: tensor<1x1x4x256xf32>
// GATE-NOT: hip.sigmoid
// GATE: hip.quantize_q8_1(%[[CTX]]) ins(%[[X]] : tensor<1x1x4x256xf32>) gate(%[[G]] : tensor<1x1x4x256xf32>)
// GATE-NOT: gate_activation = "none"
// GATE-NOT: hip.mul

// A squared ReLU (GGML's relu then sqr) done by the quantization that reads
// it: rows quantized, and a packed projection's activation (the product's
// own quantization made explicit).
// RELU-SQR-LABEL: func.func @relu_sqr(
// RELU-SQR: hip.quantize_q8_1
// RELU-SQR-SAME: input_activation = "relu_sqr"
// RELU-SQR: hip.quantize_q8_1
// RELU-SQR-SAME: input_activation = "relu_sqr"
// RELU-SQR: hip.kquant_matmul_q8_1(
// RELU-SQR-NOT: hip.leaky_relu
// RELU-SQR-NOT: hip.mul

// A quantization with a prologue of a value scaled by a constant: the
// constant folded into its input_scale.
// FOLD-SCALE-LABEL: func.func @fold_scale(
// FOLD-SCALE-NOT: hip.mul
// FOLD-SCALE: hip.quantize_q8_1
// FOLD-SCALE-SAME: input_activation = "silu"
// FOLD-SCALE-SAME: input_scale = 1.500000e+00 : f32

// A packed projection of rows quantized for something else reads their
// Q8_1 blocks.
// SHARED-LABEL: func.func @shared(
// SHARED: %[[Q:.*]] = hip.quantize_q8_1
// SHARED-NOT: hip.quantize_q8_1
// SHARED: hip.kquant_matmul_q8_1(%{{.*}}) ins(%[[Q]],
// SHARED-NOT: hip.kquant_matmul(

// A SiLU read by something else besides the quantization stays, and the
// quantization reads it as it is.
// ELSEWHERE-LABEL: func.func @read_elsewhere(
// ELSEWHERE: %[[S:.*]] = hip.swish
// ELSEWHERE: hip.quantize_q8_1(%{{.*}}) ins(%[[S]] : tensor<1x1x4x256xf32>)
// ELSEWHERE-NOT: input_activation = "silu"

// Mamba-2's gated norm of groups (the gate's SiLU times the input, each
// group RMS-normalized by its weight) read by a packed projection: the norm
// quantizes it.
// GATED-NORM-LABEL: func.func @gated_norm_q8(
// GATED-NORM: %[[Q:.*]] = hip.rms_norm_q8_1(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x2x4x64xf32>, tensor<2x128xf32>)
// GATED-NORM-SAME: gate(
// GATED-NORM-SAME: K = 256 : i64
// GATED-NORM-SAME: group_width = 128 : i64
// GATED-NORM: hip.kquant_matmul_q8_1(%{{.*}}) ins(%[[Q]],
// GATED-NORM-NOT: hip.swiglu
// GATED-NORM-NOT: hip.rms_norm(

//--- silu.mlir
func.func @silu(%ctx: !hip.context, %x: tensor<1x1x4x256xf32>)
    -> tensor<1x1x4x288xui8> {
  %half = hip.constant {value = dense<0.5> : tensor<1x1x1x1xf32>}
      : tensor<1x1x1x1xf32>
  %e0 = tensor.empty() : tensor<1x1x4x256xf32>
  %scaled = hip.mul(%ctx) ins(%x, %half : tensor<1x1x4x256xf32>, tensor<1x1x1x1xf32>)
    outs(%e0 : tensor<1x1x4x256xf32>) -> tensor<1x1x4x256xf32>
  %e1 = tensor.empty() : tensor<1x1x4x256xf32>
  %silu = hip.swish(%ctx) ins(%scaled : tensor<1x1x4x256xf32>)
    outs(%e1 : tensor<1x1x4x256xf32>) : tensor<1x1x4x256xf32>
  %e2 = tensor.empty() : tensor<1x1x4x288xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%silu : tensor<1x1x4x256xf32>)
    outs(%e2 : tensor<1x1x4x288xui8>) {K = 256 : i64} : tensor<1x1x4x288xui8>
  return %q : tensor<1x1x4x288xui8>
}

//--- gate.mlir
func.func @gate(%ctx: !hip.context, %x: tensor<1x1x4x256xf32>,
                %g: tensor<1x1x4x256xf32>) -> tensor<1x1x4x288xui8> {
  %e0 = tensor.empty() : tensor<1x1x4x256xf32>
  %sigmoid = hip.sigmoid(%ctx) ins(%g : tensor<1x1x4x256xf32>)
    outs(%e0 : tensor<1x1x4x256xf32>) : tensor<1x1x4x256xf32>
  %e1 = tensor.empty() : tensor<1x1x4x256xf32>
  %gated = hip.mul(%ctx) ins(%x, %sigmoid : tensor<1x1x4x256xf32>, tensor<1x1x4x256xf32>)
    outs(%e1 : tensor<1x1x4x256xf32>) -> tensor<1x1x4x256xf32>
  %e2 = tensor.empty() : tensor<1x1x4x288xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%gated : tensor<1x1x4x256xf32>)
    outs(%e2 : tensor<1x1x4x288xui8>) {K = 256 : i64} : tensor<1x1x4x288xui8>
  return %q : tensor<1x1x4x288xui8>
}

//--- relu-sqr.mlir
func.func @relu_sqr(
    %ctx: !hip.context, %x: tensor<1x1x4x256xf32>, %h: tensor<1x1x4x256xf32>,
    %w: tensor<36864xui8>) -> (tensor<1x1x4x288xui8>, tensor<1x1x4x256xf32>) {
  %e0 = tensor.empty() : tensor<1x1x4x256xf32>
  %r0 = hip.leaky_relu(%ctx) ins(%x : tensor<1x1x4x256xf32>)
    outs(%e0 : tensor<1x1x4x256xf32>) {alpha = 0.0 : f64} : tensor<1x1x4x256xf32>
  %e1 = tensor.empty() : tensor<1x1x4x256xf32>
  %s0 = hip.mul(%ctx) ins(%r0, %r0 : tensor<1x1x4x256xf32>, tensor<1x1x4x256xf32>)
    outs(%e1 : tensor<1x1x4x256xf32>) -> tensor<1x1x4x256xf32>
  %e2 = tensor.empty() : tensor<1x1x4x288xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%s0 : tensor<1x1x4x256xf32>)
    outs(%e2 : tensor<1x1x4x288xui8>) {K = 256 : i64} : tensor<1x1x4x288xui8>
  %e3 = tensor.empty() : tensor<1x1x4x256xf32>
  %r1 = hip.leaky_relu(%ctx) ins(%h : tensor<1x1x4x256xf32>)
    outs(%e3 : tensor<1x1x4x256xf32>) {alpha = 0.0 : f64} : tensor<1x1x4x256xf32>
  %e4 = tensor.empty() : tensor<1x1x4x256xf32>
  %s1 = hip.mul(%ctx) ins(%r1, %r1 : tensor<1x1x4x256xf32>, tensor<1x1x4x256xf32>)
    outs(%e4 : tensor<1x1x4x256xf32>) -> tensor<1x1x4x256xf32>
  %e5 = tensor.empty() : tensor<1x1x4x256xf32>
  %y = hip.kquant_matmul(%ctx) ins(%s1, %w : tensor<1x1x4x256xf32>, tensor<36864xui8>)
    outs(%e5 : tensor<1x1x4x256xf32>) {K = 256 : i64, N = 256 : i64, format = "q4_k"} : tensor<1x1x4x256xf32>
  return %q, %y : tensor<1x1x4x288xui8>, tensor<1x1x4x256xf32>
}

//--- fold-scale.mlir
func.func @fold_scale(%ctx: !hip.context, %x: tensor<1x1x4x256xf32>)
    -> tensor<1x1x4x288xui8> {
  %three = hip.constant {value = dense<3.0> : tensor<1x1x1x1xf32>}
      : tensor<1x1x1x1xf32>
  %e0 = tensor.empty() : tensor<1x1x4x256xf32>
  %scaled = hip.mul(%ctx) ins(%x, %three : tensor<1x1x4x256xf32>, tensor<1x1x1x1xf32>)
    outs(%e0 : tensor<1x1x4x256xf32>) -> tensor<1x1x4x256xf32>
  %e1 = tensor.empty() : tensor<1x1x4x288xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%scaled : tensor<1x1x4x256xf32>)
    outs(%e1 : tensor<1x1x4x288xui8>)
    {K = 256 : i64, input_activation = "silu", input_scale = 0.5 : f32}
      : tensor<1x1x4x288xui8>
  return %q : tensor<1x1x4x288xui8>
}

//--- shared.mlir
func.func @shared(
    %ctx: !hip.context, %x: tensor<1x1x4x256xf32>, %w: tensor<36864xui8>)
    -> (tensor<1x1x4x288xui8>, tensor<1x1x4x256xf32>) {
  %e0 = tensor.empty() : tensor<1x1x4x288xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%x : tensor<1x1x4x256xf32>)
    outs(%e0 : tensor<1x1x4x288xui8>) {K = 256 : i64} : tensor<1x1x4x288xui8>
  %e1 = tensor.empty() : tensor<1x1x4x256xf32>
  %y = hip.kquant_matmul(%ctx) ins(%x, %w : tensor<1x1x4x256xf32>, tensor<36864xui8>)
    outs(%e1 : tensor<1x1x4x256xf32>) {K = 256 : i64, N = 256 : i64, format = "q4_k"} : tensor<1x1x4x256xf32>
  return %q, %y : tensor<1x1x4x288xui8>, tensor<1x1x4x256xf32>
}

//--- read-elsewhere.mlir
func.func @read_elsewhere(%ctx: !hip.context, %x: tensor<1x1x4x256xf32>)
    -> (tensor<1x1x4x288xui8>, tensor<1x1x4x256xf32>) {
  %e0 = tensor.empty() : tensor<1x1x4x256xf32>
  %silu = hip.swish(%ctx) ins(%x : tensor<1x1x4x256xf32>)
    outs(%e0 : tensor<1x1x4x256xf32>) : tensor<1x1x4x256xf32>
  %e1 = tensor.empty() : tensor<1x1x4x288xui8>
  %q = hip.quantize_q8_1(%ctx) ins(%silu : tensor<1x1x4x256xf32>)
    outs(%e1 : tensor<1x1x4x288xui8>) {K = 256 : i64} : tensor<1x1x4x288xui8>
  return %q, %silu : tensor<1x1x4x288xui8>, tensor<1x1x4x256xf32>
}

//--- gated-norm-q8.mlir
func.func @gated_norm_q8(
    %ctx: !hip.context, %z: tensor<1x2x4x64xf32>, %y: tensor<1x2x4x64xf32>,
    %norm: tensor<2x128xf32>, %w: tensor<36864xui8>) -> tensor<1x1x2x256xf32> {
  %e0 = tensor.empty() : tensor<1x2x4x64xf32>
  %g = hip.swiglu(%ctx) ins(%z, %y : tensor<1x2x4x64xf32>, tensor<1x2x4x64xf32>)
    outs(%e0 : tensor<1x2x4x64xf32>) : tensor<1x2x4x64xf32>
  %s0 = arith.constant dense<[1, 2, 2, 128]> : tensor<4xi64>
  %groups = tensor.reshape %g(%s0) : (tensor<1x2x4x64xf32>, tensor<4xi64>) -> tensor<1x2x2x128xf32>
  %e1 = tensor.empty() : tensor<1x2x2x128xf32>
  %n = hip.rms_norm(%ctx) ins(%groups, %norm : tensor<1x2x2x128xf32>, tensor<2x128xf32>)
    outs(%e1 : tensor<1x2x2x128xf32>) {axis = -1 : i64, epsilon = 1.0e-05 : f32, stash_type = 1 : i64} : tensor<1x2x2x128xf32>
  %s1 = arith.constant dense<[1, 1, 2, 256]> : tensor<4xi64>
  %rows = tensor.reshape %n(%s1) : (tensor<1x2x2x128xf32>, tensor<4xi64>) -> tensor<1x1x2x256xf32>
  %e2 = tensor.empty() : tensor<1x1x2x256xf32>
  %out = hip.kquant_matmul(%ctx) ins(%rows, %w : tensor<1x1x2x256xf32>, tensor<36864xui8>)
    outs(%e2 : tensor<1x1x2x256xf32>) {K = 256 : i64, N = 256 : i64, format = "q4_k"} : tensor<1x1x2x256xf32>
  return %out : tensor<1x1x2x256xf32>
}
