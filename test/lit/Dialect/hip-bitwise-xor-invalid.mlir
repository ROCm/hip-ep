// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s

func.func @logical_xor(%ctx: !hip.context, %a: memref<2xi1>, %b: memref<2xi1>, %out: memref<2xi1>) {
  // expected-error @+1 {{requires matching 8/16/32/64-bit integer elements}}
  hip.bitwise_xor(%ctx) ins(%a, %b : memref<2xi1>, memref<2xi1>) outs(%out : memref<2xi1>)
  return
}

// -----

func.func @mixed_widths(%ctx: !hip.context, %a: memref<2xi64>, %b: memref<2xi32>, %out: memref<2xi64>) {
  // expected-error @+1 {{requires matching 8/16/32/64-bit integer elements}}
  hip.bitwise_xor(%ctx) ins(%a, %b : memref<2xi64>, memref<2xi32>) outs(%out : memref<2xi64>)
  return
}

// -----

func.func @wrong_shape(%ctx: !hip.context, %a: memref<2x1xi64>, %b: memref<3xi64>, %out: memref<2x1xi64>) {
  // expected-error @+1 {{dim 1 of result mismatch}}
  hip.bitwise_xor(%ctx) ins(%a, %b : memref<2x1xi64>, memref<3xi64>) outs(%out : memref<2x1xi64>)
  return
}
