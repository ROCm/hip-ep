// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @axes_apart(%ctx: !hip.context, %a: memref<4x8x16xf32, 1>,
    %y: memref<8xf32, 1>) {
  // expected-error @+1 {{reduced_axes must be ascending, adjacent axes of the broadcast shape}}
  hip.reduce_product(%ctx) ins(%a, %a : memref<4x8x16xf32, 1>, memref<4x8x16xf32, 1>)
      outs(%y : memref<8xf32, 1>) {reduced_axes = array<i64: 0, 2>, keepdims = 0 : i64}
  return
}

// -----

func.func @partly_broadcast(%ctx: !hip.context, %a: memref<4x8x16xf32, 1>,
    %b: memref<4x1x16xf32, 1>, %y: memref<4xf32, 1>) {
  // expected-error @+1 {{along reduced_axes an operand has the broadcast extents or extent 1 throughout}}
  hip.reduce_product(%ctx) ins(%a, %b : memref<4x8x16xf32, 1>, memref<4x1x16xf32, 1>)
      outs(%y : memref<4xf32, 1>) {reduced_axes = array<i64: 1, 2>, keepdims = 0 : i64}
  return
}

// -----

func.func @output_shape(%ctx: !hip.context, %a: memref<4x8x16xf32, 1>,
    %y: memref<4x8xf32, 1>) {
  // expected-error @+1 {{output shape does not match the reduced broadcast shape}}
  hip.reduce_product(%ctx) ins(%a, %a : memref<4x8x16xf32, 1>, memref<4x8x16xf32, 1>)
      outs(%y : memref<4x8xf32, 1>) {reduced_axes = array<i64: 2>, keepdims = 1 : i64}
  return
}

// -----

func.func @integers(%ctx: !hip.context, %a: memref<4x64xi32, 1>,
    %y: memref<4xi32, 1>) {
  // expected-error @+1 {{expected lhs, rhs and output of one element type, f16 or f32}}
  hip.reduce_product(%ctx) ins(%a, %a : memref<4x64xi32, 1>, memref<4x64xi32, 1>)
      outs(%y : memref<4xi32, 1>) {reduced_axes = array<i64: 1>, keepdims = 0 : i64}
  return
}
