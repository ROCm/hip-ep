// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @weights_wrong_dim(%ctx: !hip.context, %w: memref<2x3x6x8xf32, 1>,
    %x: memref<2x4x6x8xf32, 1>, %out: memref<2x4x6xf32, 1>) {
  // expected-error@+1 {{weights dim 1 is neither 1 nor the extent of the product}}
  hip.mul_reduce_sum(%ctx) ins(%w, %x : memref<2x3x6x8xf32, 1>, memref<2x4x6x8xf32, 1>)
                           outs(%out : memref<2x4x6xf32, 1>)
                           {reduced_axes = array<i64: 3>}
  return
}

// -----

func.func @several_inputs_need_last_axis(%ctx: !hip.context,
    %w: memref<2x1x6x4xf32, 1>, %a: memref<2x4x6x2xf32, 1>,
    %b: memref<2x4x6x2xf32, 1>, %out: memref<2x6x2xf32, 1>) {
  // expected-error@+1 {{several inputs need the last axis as the only reduced axis}}
  hip.mul_reduce_sum(%ctx) ins(%w, %a, %b : memref<2x1x6x4xf32, 1>,
                               memref<2x4x6x2xf32, 1>, memref<2x4x6x2xf32, 1>)
                           outs(%out : memref<2x6x2xf32, 1>)
                           {reduced_axes = array<i64: 1>}
  return
}

// -----

func.func @axes_not_a_run(%ctx: !hip.context, %w: memref<2x4x6x8xf32, 1>,
    %x: memref<2x4x6x8xf32, 1>, %out: memref<4x8xf32, 1>) {
  // expected-error@+1 {{reduced_axes must be one run of consecutive axes}}
  hip.mul_reduce_sum(%ctx) ins(%w, %x : memref<2x4x6x8xf32, 1>, memref<2x4x6x8xf32, 1>)
                           outs(%out : memref<4x8xf32, 1>)
                           {reduced_axes = array<i64: 0, 2>}
  return
}

// -----

func.func @output_shape(%ctx: !hip.context, %w: memref<2x1x6x8xf32, 1>,
    %x: memref<2x4x6x8xf32, 1>, %out: memref<2x4x8xf32, 1>) {
  // expected-error@+1 {{output shape is not the input shape without the reduced axes}}
  hip.mul_reduce_sum(%ctx) ins(%w, %x : memref<2x1x6x8xf32, 1>, memref<2x4x6x8xf32, 1>)
                           outs(%out : memref<2x4x8xf32, 1>)
                           {reduced_axes = array<i64: 3>}
  return
}

// -----

func.func @count_shapes_differ(%ctx: !hip.context, %w: memref<2x1x6x8xf32, 1>,
    %x: memref<2x4x6x8xf32, 1>, %sum: memref<2x4x6xf32, 1>,
    %count: memref<2x6x8xf32, 1>) {
  // expected-error@+1 {{the sum and the count must have one shape}}
  hip.mul_reduce_sum_count(%ctx) ins(%w, %x : memref<2x1x6x8xf32, 1>, memref<2x4x6x8xf32, 1>)
                                 outs(%sum, %count : memref<2x4x6xf32, 1>, memref<2x6x8xf32, 1>)
                                 {reduced_axes = array<i64: 3>}
  return
}

// -----

func.func @count_weights_wrong_dim(%ctx: !hip.context, %w: memref<2x3x6x8xf32, 1>,
    %x: memref<2x4x6x8xf32, 1>, %sum: memref<2x4x6xf32, 1>,
    %count: memref<2x4x6xf32, 1>) {
  // expected-error@+1 {{weights dim 1 is neither 1 nor the extent of the product}}
  hip.mul_reduce_sum_count(%ctx) ins(%w, %x : memref<2x3x6x8xf32, 1>, memref<2x4x6x8xf32, 1>)
                                 outs(%sum, %count : memref<2x4x6xf32, 1>, memref<2x4x6xf32, 1>)
                                 {reduced_axes = array<i64: 3>}
  return
}
