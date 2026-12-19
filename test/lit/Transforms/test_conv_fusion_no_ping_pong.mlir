// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-merge-conv-add and hip-split-conv-over-concat are inverses. Verify that
// a site keeps the form the first pass gave it, in either order: the conv
// that one pass writes carries the derived mark, which the other respects.
//
// Test cases:
// 1. @sum    merge, then split: the merged conv is not split again
//            (MERGE-SPLIT); the last pass removes the mark (STRIP)
// 2. @concat split, then merge: the two halves are not merged again
//            (SPLIT-MERGE)
// 3. @concat split with strip-derived, then merge: without the mark the site
//            goes back to one conv (UNMARKED), which is what the mark prevents
// ============================================================================

// RUN: hip-mlir-opt %s --hip-merge-conv-add="layout-params=gfx1151:force" --hip-split-conv-over-concat="min-window-channels=8" | FileCheck %s --check-prefix=MERGE-SPLIT
// RUN: hip-mlir-opt %s --hip-merge-conv-add="layout-params=gfx1151:force" --hip-split-conv-over-concat="min-window-channels=8 strip-derived=true" | FileCheck %s --check-prefix=STRIP
// RUN: hip-mlir-opt %s --hip-split-conv-over-concat="min-window-channels=8" --hip-merge-conv-add="layout-params=gfx1151:force" | FileCheck %s --check-prefix=SPLIT-MERGE
// RUN: hip-mlir-opt %s --hip-split-conv-over-concat="min-window-channels=8 strip-derived=true" --hip-merge-conv-add="layout-params=gfx1151:force" | FileCheck %s --check-prefix=UNMARKED

// MERGE-SPLIT-LABEL: func.func @sum
// MERGE-SPLIT: tensor.insert_slice
// MERGE-SPLIT: tensor.insert_slice
// MERGE-SPLIT: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x32x4x4xf16>, tensor<16x32x1x1xf16>)
// MERGE-SPLIT-SAME: hip.fusion_derived
// MERGE-SPLIT-NOT: hip.conv
// MERGE-SPLIT-NOT: hip.add
// MERGE-SPLIT: return

// STRIP-LABEL: func.func @sum
// STRIP: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x32x4x4xf16>, tensor<16x32x1x1xf16>)
// STRIP-NOT: hip.add
// STRIP: return
// STRIP-NOT: hip.fusion_derived
func.func @sum(%ctx: !hip.context, %x: tensor<1x16x4x4xf16>,
               %z: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x16x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x16x4x4xf16>) outs(%ea : tensor<1x16x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x16x4x4xf16>
  %eb = tensor.empty() : tensor<1x16x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x16x4x4xf16>) outs(%eb : tensor<1x16x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x16x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x16x1x1xf16>} : tensor<16x16x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x16x1x1xf16>} : tensor<16x16x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// SPLIT-MERGE-LABEL: func.func @concat
// SPLIT-MERGE-NOT: tensor.insert_slice
// SPLIT-MERGE: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>)
// SPLIT-MERGE-SAME: hip.fusion_derived
// SPLIT-MERGE: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>)
// SPLIT-MERGE-SAME: hip.fusion_derived
// SPLIT-MERGE: hip.add

// UNMARKED-LABEL: func.func @concat
// UNMARKED: tensor.insert_slice
// UNMARKED: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x32x4x4xf16>, tensor<16x32x1x1xf16>)
// UNMARKED-NOT: hip.add
func.func @concat(%ctx: !hip.context, %x: tensor<1x16x4x4xf16>,
                  %z: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x16x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x16x4x4xf16>) outs(%ea : tensor<1x16x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x16x4x4xf16>
  %eb = tensor.empty() : tensor<1x16x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x16x4x4xf16>) outs(%eb : tensor<1x16x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x16x4x4xf16>
  %w = hip.constant {value = dense<0.5> : tensor<16x32x1x1xf16>} : tensor<16x32x1x1xf16>
  %e = tensor.empty() : tensor<1x32x4x4xf16>
  %s0 = tensor.insert_slice %a into %e[0, 0, 0, 0] [1, 16, 4, 4] [1, 1, 1, 1] : tensor<1x16x4x4xf16> into tensor<1x32x4x4xf16>
  %s1 = tensor.insert_slice %b into %s0[0, 16, 0, 0] [1, 16, 4, 4] [1, 1, 1, 1] : tensor<1x16x4x4xf16> into tensor<1x32x4x4xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.conv(%ctx) ins(%s1, %w : tensor<1x32x4x4xf16>, tensor<16x32x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}
