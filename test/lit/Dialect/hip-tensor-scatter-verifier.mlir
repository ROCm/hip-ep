// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @batch_axis(%ctx: !hip.context, %data: memref<4x16x8xf16, 1>,
    %updates: memref<1x16x8xf16, 1>, %out: memref<4x16x8xf16, 1>) {
  // expected-error @+1 {{axis must be in [1, rank)}}
  hip.tensor_scatter(%ctx) ins(%data, %updates : memref<4x16x8xf16, 1>,
                               memref<1x16x8xf16, 1>)
      outs(%out : memref<4x16x8xf16, 1>) {axis = 0 : i64}
  return
}

// -----

func.func @updates_row_width(%ctx: !hip.context, %data: memref<1x16x8xf16, 1>,
    %updates: memref<1x2x4xf16, 1>, %out: memref<1x16x8xf16, 1>) {
  // expected-error @+1 {{updates and output must match data outside axis, output everywhere}}
  hip.tensor_scatter(%ctx) ins(%data, %updates : memref<1x16x8xf16, 1>,
                               memref<1x2x4xf16, 1>)
      outs(%out : memref<1x16x8xf16, 1>) {axis = 1 : i64}
  return
}

// -----

func.func @offsets_type(%ctx: !hip.context, %data: memref<1x16x8xf16, 1>,
    %updates: memref<1x2x8xf16, 1>, %offsets: memref<1xi32, 1>,
    %out: memref<1x16x8xf16, 1>) {
  // expected-error @+1 {{offsets must be [B] int64}}
  hip.tensor_scatter(%ctx) ins(%data, %updates : memref<1x16x8xf16, 1>,
                               memref<1x2x8xf16, 1>)
      offsets(%offsets : memref<1xi32, 1>)
      outs(%out : memref<1x16x8xf16, 1>) {axis = 1 : i64}
  return
}

// -----

func.func @updates_rows(%ctx: !hip.context, %data: memref<1x4x8xf16, 1>,
    %updates: memref<1x5x8xf16, 1>, %out: memref<1x4x8xf16, 1>) {
  // expected-error @+1 {{updates must have at most as many rows along axis as data}}
  hip.tensor_scatter(%ctx) ins(%data, %updates : memref<1x4x8xf16, 1>,
                               memref<1x5x8xf16, 1>)
      outs(%out : memref<1x4x8xf16, 1>) {axis = 1 : i64, circular = true}
  return
}

// -----

func.func @offsets_batch(%ctx: !hip.context,
    %data: memref<2x16x8xf16, 1>, %updates: memref<2x2x8xf16, 1>,
    %offsets: memref<1xi64, 1>, %out: memref<2x16x8xf16, 1>) {
  // expected-error @+1 {{offsets must be [B] int64}}
  hip.tensor_scatter(%ctx) ins(%data, %updates : memref<2x16x8xf16, 1>,
                               memref<2x2x8xf16, 1>)
      offsets(%offsets : memref<1xi64, 1>)
      outs(%out : memref<2x16x8xf16, 1>) {axis = 1 : i64}
  return
}
