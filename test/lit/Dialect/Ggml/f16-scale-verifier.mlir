// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics

func.func @mixed_result(%x: tensor<1x1x2x8xf16>) -> tensor<1x1x2x8xf32> {
  // expected-error @+1 {{requires matching f32 or f16 input and result tensors}}
  %y = "ggml.scale"(%x) {scale = 0.0883883461 : f32, bias = 0.0 : f32} : (tensor<1x1x2x8xf16>) -> tensor<1x1x2x8xf32>
  return %y : tensor<1x1x2x8xf32>
}

// -----

func.func @mixed_output(%ctx: !hip.context, %x: memref<2x8xf16>, %y: memref<2x8xf32>) {
  // expected-error @+1 {{requires matching f16 or f32 input and output shapes}}
  hip.scale(%ctx) ins(%x : memref<2x8xf16>) outs(%y : memref<2x8xf32>) {scale = 1.0 : f32}
  return
}

// -----

func.func @wrong_shape(%ctx: !hip.context, %x: memref<2x8xf16>, %y: memref<3x8xf16>) {
  // expected-error @+1 {{requires matching f16 or f32 input and output shapes}}
  hip.scale(%ctx) ins(%x : memref<2x8xf16>) outs(%y : memref<3x8xf16>) {scale = 1.0 : f32}
  return
}

// -----

func.func @infinite_scale(%ctx: !hip.context, %x: memref<2x8xf16>, %y: memref<2x8xf16>) {
  // expected-error @+1 {{requires finite F32 scale and bias}}
  hip.scale(%ctx) ins(%x : memref<2x8xf16>) outs(%y : memref<2x8xf16>) {scale = 0x7F800000 : f32}
  return
}
