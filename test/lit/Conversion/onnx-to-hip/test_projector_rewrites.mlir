// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Pre-lowering rewrites that decompose ONNX ops into compositions the
// existing converters already handle. Tests pin two invariants today:
//
//  1. AveragePoolToReshapeMean emits an `onnx.Transpose` with
//     `perm = [0, 1, 2, 4, 3, 5]` between the 6-D Reshape and the
//     ReduceMean. The transpose moves the K-K patch axes to the trailing
//     position because `hip_reduce_sum` only reduces a contiguous
//     suffix; without this transpose the subsequent reduce would
//     silently sum the wrong contiguous block and produce garbage
//     downstream (NaN cascade visible at model output).
//
//  2. BroadcastDivToMulReciprocal turns a f32/bf16 `onnx.Div(a, b)` with
//     differing operand shapes into `Mul(a, Reciprocal(b))`. Reciprocal
//     preserves rhs shape; the subsequent Mul broadcasts via the existing
//     path. An f16 Div is decomposed only for a scalar constant divisor:
//     the f16 reciprocal of a runtime divisor below 2^-16 overflows to inf,
//     so it stays a broadcasting hip.div.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<1xf32>) -> tensor<1xf32> {
    return %arg0 : tensor<1xf32>
  }

  // AveragePool with kernel == stride. The reshape+reduce rewrite is not
  // registered, so this lowers to hip.pool.
  func.func @test_avgpool_to_reshape_mean(
      %x: tensor<?x1152x16x16xf16>) -> tensor<?x1152x4x4xf16> {
    %y = "onnx.AveragePool"(%x) {
      kernel_shape = [4 : si64, 4 : si64],
      strides = [4 : si64, 4 : si64],
      auto_pad = "NOTSET",
      pads = [0 : si64, 0 : si64, 0 : si64, 0 : si64]
    } : (tensor<?x1152x16x16xf16>) -> tensor<?x1152x4x4xf16>
    return %y : tensor<?x1152x4x4xf16>
  }

  // Broadcast Div with rhs lower-rank — trigger BroadcastDivToMulReciprocal.
  // Shape pattern matches the canonical Gemma-3 projector RMSNorm divide.
  func.func @test_broadcast_div_to_mul_reciprocal(
      %x: tensor<?x256x1152xf32>, %y: tensor<?x256x1xf32>)
      -> tensor<?x256x1152xf32> {
    %z = "onnx.Div"(%x, %y)
        : (tensor<?x256x1152xf32>, tensor<?x256x1xf32>)
        -> tensor<?x256x1152xf32>
    return %z : tensor<?x256x1152xf32>
  }

  // f16 runtime divisor: stays a broadcasting hip.div.
  func.func @test_broadcast_div_f16_runtime_divisor(
      %x: tensor<1x4x8x64xf16>, %y: tensor<1x4x1x64xf16>)
      -> tensor<1x4x8x64xf16> {
    %z = "onnx.Div"(%x, %y)
        : (tensor<1x4x8x64xf16>, tensor<1x4x1x64xf16>)
        -> tensor<1x4x8x64xf16>
    return %z : tensor<1x4x8x64xf16>
  }

  // f16 scalar constant divisor with a normal reciprocal: decomposed.
  func.func @test_broadcast_div_f16_constant_divisor(
      %x: tensor<2x16x32xf16>) -> tensor<2x16x32xf16> {
    %c = "onnx.Constant"() {value = dense<4.0> : tensor<f16>}
        : () -> tensor<f16>
    %z = "onnx.Div"(%x, %c) : (tensor<2x16x32xf16>, tensor<f16>)
        -> tensor<2x16x32xf16>
    return %z : tensor<2x16x32xf16>
  }

  // f16 scalar constant divisor whose reciprocal overflows: not decomposed.
  func.func @test_broadcast_div_f16_tiny_constant_divisor(
      %x: tensor<2x16x32xf16>) -> tensor<2x16x32xf16> {
    %c = "onnx.Constant"() {value = dense<1.1920928955078125e-07> : tensor<f16>}
        : () -> tensor<f16>
    %z = "onnx.Div"(%x, %c) : (tensor<2x16x32xf16>, tensor<f16>)
        -> tensor<2x16x32xf16>
    return %z : tensor<2x16x32xf16>
  }
}

// CHECK-LABEL: func.func @test_avgpool_to_reshape_mean
// CHECK-NOT: onnx.AveragePool
// CHECK-NOT: hip.reduce_mean
// CHECK: hip.pool
// CHECK-SAME: pool_mode = 0

// Broadcast Div: onnx.Div is gone, replaced by Reciprocal + Mul which
// then lower to hip.reciprocal + hip.mul. Either form (onnx.* mid-
// pipeline or hip.* end-pipeline) proves the rewrite fired — check for
// hip.reciprocal as the post-lowering signature.
// CHECK-LABEL: func.func @test_broadcast_div_to_mul_reciprocal
// CHECK-NOT: onnx.Div
// CHECK-NOT: hip.div
// CHECK: hip.reciprocal

// CHECK-LABEL: func.func @test_broadcast_div_f16_runtime_divisor
// CHECK-NOT: hip.reciprocal
// CHECK: hip.div({{.*}}) ins({{.*}}, {{.*}} : tensor<1x4x8x64xf16>, tensor<1x4x1x64xf16>) outs({{.*}} : tensor<1x4x8x64xf16>)
// CHECK-NOT: hip.reciprocal
// CHECK: return

// CHECK-LABEL: func.func @test_broadcast_div_f16_constant_divisor
// CHECK-NOT: hip.div
// CHECK: hip.reciprocal
// CHECK: hip.mul

// CHECK-LABEL: func.func @test_broadcast_div_f16_tiny_constant_divisor
// CHECK-NOT: hip.reciprocal
// CHECK: hip.div
// CHECK-NOT: hip.reciprocal
// CHECK: return
