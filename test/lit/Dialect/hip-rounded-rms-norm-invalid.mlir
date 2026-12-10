// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s

func.func @dynamic_width(%ctx: !hip.context, %x: memref<2x?xf16>, %g: memref<64xf16>, %y: memref<2x?xf16>) {
  // expected-error @+1 {{requires matching width-64 f16 input/output shapes and a 64-element f16 gain}}
  hip.rounded_rms_norm(%ctx) ins(%x, %g : memref<2x?xf16>, memref<64xf16>) outs(%y : memref<2x?xf16>) {epsilon = 1.0e-6 : f32}
  return
}

// -----

func.func @wrong_gain(%ctx: !hip.context, %x: tensor<9x64xf16>, %g: tensor<64xf32>, %y: tensor<9x64xf16>) -> tensor<9x64xf16> {
  // expected-error @+1 {{requires matching width-64 f16 input/output shapes and a 64-element f16 gain}}
  %n = hip.rounded_rms_norm(%ctx) ins(%x, %g : tensor<9x64xf16>, tensor<64xf32>) outs(%y : tensor<9x64xf16>) {epsilon = 1.0e-6 : f32} : tensor<9x64xf16>
  return %n : tensor<9x64xf16>
}

// -----

func.func @per_row_scale(%ctx: !hip.context, %x: memref<9x64xf16>, %g: memref<64xf16>, %s: memref<9x1xf16>, %y: memref<9x64xf16>) {
  // expected-error @+1 {{requires a singleton f16 post-scale}}
  hip.rounded_rms_norm(%ctx) ins(%x, %g, %s : memref<9x64xf16>, memref<64xf16>, memref<9x1xf16>) outs(%y : memref<9x64xf16>) {epsilon = 1.0e-6 : f32}
  return
}
