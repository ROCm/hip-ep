// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// The residual of a hip.group_norm has the input's element type and a shape
// compatible with the input's. The two types may differ in which extents are
// static: a fold matches the residual against the norm's result, whose type
// can be refined past the input's.
// ============================================================================

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

// Accepted: a static residual extent where the input's is dynamic.
func.func @residual_refined(%ctx: !hip.context, %x: memref<?x8x4x4xf32, 1>,
                            %s: memref<8xf32, 1>, %b: memref<8xf32, 1>,
                            %r: memref<1x8x4x4xf32, 1>,
                            %y: memref<1x8x4x4xf32, 1>) {
  hip.group_norm(%ctx)
      ins(%x, %s, %b : memref<?x8x4x4xf32, 1>, memref<8xf32, 1>,
          memref<8xf32, 1>)
      residual(%r : memref<1x8x4x4xf32, 1>)
      outs(%y : memref<1x8x4x4xf32, 1>)
      {channels_last = 0 : i64, groups = 4 : i64}
  return
}

// -----

// Accepted: a static input extent where the residual's is dynamic.
func.func @input_refined(%ctx: !hip.context, %x: memref<1x8x4x4xf32, 1>,
                         %s: memref<8xf32, 1>, %b: memref<8xf32, 1>,
                         %r: memref<?x8x?x4xf32, 1>,
                         %y: memref<1x8x4x4xf32, 1>) {
  hip.group_norm(%ctx)
      ins(%x, %s, %b : memref<1x8x4x4xf32, 1>, memref<8xf32, 1>,
          memref<8xf32, 1>)
      residual(%r : memref<?x8x?x4xf32, 1>)
      outs(%y : memref<1x8x4x4xf32, 1>)
      {channels_last = 0 : i64, groups = 4 : i64}
  return
}

// -----

func.func @static_extents_differ(%ctx: !hip.context,
                                 %x: memref<2x8x4x4xf32, 1>,
                                 %s: memref<8xf32, 1>, %b: memref<8xf32, 1>,
                                 %r: memref<1x8x4x4xf32, 1>,
                                 %y: memref<2x8x4x4xf32, 1>) {
  // expected-error @+1 {{residual type 'memref<1x8x4x4xf32, 1>' must have the element type of the input type 'memref<2x8x4x4xf32, 1>' and a shape compatible with it}}
  hip.group_norm(%ctx)
      ins(%x, %s, %b : memref<2x8x4x4xf32, 1>, memref<8xf32, 1>,
          memref<8xf32, 1>)
      residual(%r : memref<1x8x4x4xf32, 1>)
      outs(%y : memref<2x8x4x4xf32, 1>)
      {channels_last = 0 : i64, groups = 4 : i64}
  return
}

// -----

func.func @rank_differs(%ctx: !hip.context, %x: memref<?x8x4x4xf32, 1>,
                        %s: memref<8xf32, 1>, %b: memref<8xf32, 1>,
                        %r: memref<8x4x4xf32, 1>,
                        %y: memref<?x8x4x4xf32, 1>) {
  // expected-error @+1 {{and a shape compatible with it}}
  hip.group_norm(%ctx)
      ins(%x, %s, %b : memref<?x8x4x4xf32, 1>, memref<8xf32, 1>,
          memref<8xf32, 1>)
      residual(%r : memref<8x4x4xf32, 1>)
      outs(%y : memref<?x8x4x4xf32, 1>)
      {channels_last = 0 : i64, groups = 4 : i64}
  return
}

// -----

func.func @element_type_differs(%ctx: !hip.context,
                                %x: memref<1x8x4x4xf32, 1>,
                                %s: memref<8xf32, 1>, %b: memref<8xf32, 1>,
                                %r: memref<1x8x4x4xf16, 1>,
                                %y: memref<1x8x4x4xf32, 1>) {
  // expected-error @+1 {{must have the element type of the input type}}
  hip.group_norm(%ctx)
      ins(%x, %s, %b : memref<1x8x4x4xf32, 1>, memref<8xf32, 1>,
          memref<8xf32, 1>)
      residual(%r : memref<1x8x4x4xf16, 1>)
      outs(%y : memref<1x8x4x4xf32, 1>)
      {channels_last = 0 : i64, groups = 4 : i64}
  return
}
