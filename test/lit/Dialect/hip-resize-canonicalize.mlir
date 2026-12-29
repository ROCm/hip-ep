// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A hip.resize to the input's own extents is replaced by its input
// (lib/Dialect/Hip/IR/HipResizeCanonicalize.cpp). Each KEEP case below differs from
// a folded one in the single fact that makes the resize resample, or that
// leaves the fold unproven.

// Equal extents: a linear half_pixel resize samples each input element.
// CHECK-LABEL: func.func @resize_linear_same_extents
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x16x16xf16>)
// CHECK-NOT: hip.resize
// CHECK: return %[[X]] : tensor<1x8x16x16xf16>
func.func @resize_linear_same_extents(%ctx: !hip.context,
    %x: tensor<1x8x16x16xf16>) -> tensor<1x8x16x16xf16> {
  %e = tensor.empty() : tensor<1x8x16x16xf16>
  %y = hip.resize(%ctx) ins(%x : tensor<1x8x16x16xf16>)
      outs(%e : tensor<1x8x16x16xf16>)
      {mode = 1 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64}
      : tensor<1x8x16x16xf16>
  return %y : tensor<1x8x16x16xf16>
}

// So does a nearest asymmetric one, with supplied scales of 1.
// CHECK-LABEL: func.func @resize_nearest_unit_scales
// CHECK-NOT: hip.resize
// CHECK: return %{{.*}} : tensor<1x8x16x16xf32>
func.func @resize_nearest_unit_scales(%ctx: !hip.context,
    %x: tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32> {
  %e = tensor.empty() : tensor<1x8x16x16xf32>
  %y = hip.resize(%ctx) ins(%x : tensor<1x8x16x16xf32>)
      outs(%e : tensor<1x8x16x16xf32>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 0 : i64,
       scales = [1.0, 1.0, 1.0, 1.0]} : tensor<1x8x16x16xf32>
  return %y : tensor<1x8x16x16xf32>
}

// align_corners samples by the extents and ignores the supplied scales.
// CHECK-LABEL: func.func @resize_align_corners_ignores_scales
// CHECK-NOT: hip.resize
// CHECK: return %{{.*}} : tensor<1x8x3x3xf32>
func.func @resize_align_corners_ignores_scales(%ctx: !hip.context,
    %x: tensor<1x8x3x3xf32>) -> tensor<1x8x3x3xf32> {
  %e = tensor.empty() : tensor<1x8x3x3xf32>
  %y = hip.resize(%ctx) ins(%x : tensor<1x8x3x3xf32>)
      outs(%e : tensor<1x8x3x3xf32>)
      {mode = 1 : i64, coord_transform = 2 : i64, nearest_mode = 0 : i64,
       scales = [1.0, 1.0, 1.2, 1.2]} : tensor<1x8x3x3xf32>
  return %y : tensor<1x8x3x3xf32>
}

// KEEP: floor(3 * 1.2) is 3, and half_pixel still samples with scale 1.2.
// CHECK-LABEL: func.func @resize_fractional_scale_same_extents
// CHECK: hip.resize
func.func @resize_fractional_scale_same_extents(%ctx: !hip.context,
    %x: tensor<1x8x3x3xf32>) -> tensor<1x8x3x3xf32> {
  %e = tensor.empty() : tensor<1x8x3x3xf32>
  %y = hip.resize(%ctx) ins(%x : tensor<1x8x3x3xf32>)
      outs(%e : tensor<1x8x3x3xf32>)
      {mode = 1 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64,
       scales = [1.0, 1.0, 1.2, 1.2]} : tensor<1x8x3x3xf32>
  return %y : tensor<1x8x3x3xf32>
}

// KEEP: a runtime scale is not known to be 1.
// CHECK-LABEL: func.func @resize_runtime_scales
// CHECK: hip.resize
func.func @resize_runtime_scales(%ctx: !hip.context, %s: f64,
    %x: tensor<1x8x3x3xf32>) -> tensor<1x8x3x3xf32> {
  %e = tensor.empty() : tensor<1x8x3x3xf32>
  %y = hip.resize(%ctx) ins(%x : tensor<1x8x3x3xf32>) scales(%s, %s : f64, f64)
      outs(%e : tensor<1x8x3x3xf32>)
      {mode = 1 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64,
       prefix_count = 2 : i64, spatial_rank = 2 : i64} : tensor<1x8x3x3xf32>
  return %y : tensor<1x8x3x3xf32>
}

// KEEP: equal dynamic types do not give equal extents.
// CHECK-LABEL: func.func @resize_dynamic
// CHECK: hip.resize
func.func @resize_dynamic(%ctx: !hip.context, %x: tensor<1x8x?x?xf32>,
    %e: tensor<1x8x?x?xf32>) -> tensor<1x8x?x?xf32> {
  %y = hip.resize(%ctx) ins(%x : tensor<1x8x?x?xf32>)
      outs(%e : tensor<1x8x?x?xf32>)
      {mode = 1 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64}
      : tensor<1x8x?x?xf32>
  return %y : tensor<1x8x?x?xf32>
}

// KEEP: a real upsample.
// CHECK-LABEL: func.func @resize_upsamples
// CHECK: hip.resize
func.func @resize_upsamples(%ctx: !hip.context, %x: tensor<1x8x16x16xf16>)
    -> tensor<1x8x32x32xf16> {
  %e = tensor.empty() : tensor<1x8x32x32xf16>
  %y = hip.resize(%ctx) ins(%x : tensor<1x8x16x16xf16>)
      outs(%e : tensor<1x8x32x32xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 0 : i64}
      : tensor<1x8x32x32xf16>
  return %y : tensor<1x8x32x32xf16>
}

// KEEP: in memref form the op writes a buffer and has no result to forward.
// CHECK-LABEL: func.func @resize_memref
// CHECK: hip.resize
func.func @resize_memref(%ctx: !hip.context, %x: memref<1x8x4x4xf32>,
    %y: memref<1x8x4x4xf32>) {
  hip.resize(%ctx) ins(%x : memref<1x8x4x4xf32>)
      outs(%y : memref<1x8x4x4xf32>)
      {mode = 1 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64}
  return
}
