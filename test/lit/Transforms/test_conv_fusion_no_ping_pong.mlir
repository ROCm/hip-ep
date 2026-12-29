// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-merge-conv-add and hip-split-conv-over-concat are inverses, and both
// are structural: each takes every site of its form. Verify that a site
// keeps the form the first pass gave it, in either order: the conv that one
// pass writes carries the derived mark, which the others respect. The convs
// are 3x3 over 80 + 48 channels at 64x64, a shape the Winograd gate admits,
// so the split takes the one-conv form and the merge the two-conv form.
//
// Test cases:
// 1. @sum    merge, then split: the merged conv is not split again
//            (MERGE-SPLIT); the last pass removes the mark (STRIP)
// 2. @concat split, then merge: the two halves are not merged again
//            (SPLIT-MERGE)
// 3. @concat split with strip-derived, then merge: without the mark the site
//            goes back to one conv (UNMARKED), which is what the mark prevents
// 4. @main_graph sibling merge, then split: the merged group conv, the one
//            reader of the concat now, is not split (SIBLING)
// ============================================================================

// RUN: hip-mlir-opt %s --hip-merge-conv-add --hip-split-conv-over-concat="winograd=true" | FileCheck %s --check-prefix=MERGE-SPLIT
// RUN: hip-mlir-opt %s --hip-merge-conv-add --hip-split-conv-over-concat="winograd=true strip-derived=true" | FileCheck %s --check-prefix=STRIP
// RUN: hip-mlir-opt %s --hip-split-conv-over-concat="winograd=true" --hip-merge-conv-add | FileCheck %s --check-prefix=SPLIT-MERGE
// RUN: hip-mlir-opt %s --hip-split-conv-over-concat="winograd=true strip-derived=true" --hip-merge-conv-add | FileCheck %s --check-prefix=UNMARKED
// RUN: hip-mlir-opt %s --hip-rocmlir-merge-sibling-anchors="shared-readers=true mark-derived=true" --hip-split-conv-over-concat="winograd=true" | FileCheck %s --check-prefix=SIBLING

// MERGE-SPLIT-LABEL: func.func @sum
// MERGE-SPLIT: tensor.insert_slice
// MERGE-SPLIT: tensor.insert_slice
// MERGE-SPLIT: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x128x64x64xf16>, tensor<48x128x3x3xf16>)
// MERGE-SPLIT-SAME: hip.fusion_derived
// MERGE-SPLIT-NOT: hip.conv
// MERGE-SPLIT-NOT: hip.add
// MERGE-SPLIT: return

// STRIP-LABEL: func.func @sum
// STRIP: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x128x64x64xf16>, tensor<48x128x3x3xf16>)
// STRIP-NOT: hip.add
// STRIP: return
// STRIP-NOT: hip.fusion_derived
func.func @sum(%ctx: !hip.context, %x: tensor<1x80x64x64xf16>,
               %z: tensor<1x48x64x64xf16>) -> tensor<1x48x64x64xf16> {
  %ea = tensor.empty() : tensor<1x80x64x64xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x80x64x64xf16>) outs(%ea : tensor<1x80x64x64xf16>) {alpha = 0.1 : f64} : tensor<1x80x64x64xf16>
  %eb = tensor.empty() : tensor<1x48x64x64xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x48x64x64xf16>) outs(%eb : tensor<1x48x64x64xf16>) {alpha = 0.1 : f64} : tensor<1x48x64x64xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<48x80x3x3xf16>} : tensor<48x80x3x3xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %e0 = tensor.empty() : tensor<1x48x64x64xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x80x64x64xf16>, tensor<48x80x3x3xf16>) outs(%e0 : tensor<1x48x64x64xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x48x64x64xf16>
  %e1 = tensor.empty() : tensor<1x48x64x64xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x48x64x64xf16>, tensor<48x48x3x3xf16>) outs(%e1 : tensor<1x48x64x64xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x48x64x64xf16>
  %e2 = tensor.empty() : tensor<1x48x64x64xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x48x64x64xf16>, tensor<1x48x64x64xf16>) outs(%e2 : tensor<1x48x64x64xf16>) -> tensor<1x48x64x64xf16>
  return %y : tensor<1x48x64x64xf16>
}

// SPLIT-MERGE-LABEL: func.func @concat
// SPLIT-MERGE-NOT: tensor.insert_slice
// SPLIT-MERGE: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x80x64x64xf16>, tensor<48x80x3x3xf16>)
// SPLIT-MERGE-SAME: hip.fusion_derived
// SPLIT-MERGE: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x48x64x64xf16>, tensor<48x48x3x3xf16>)
// SPLIT-MERGE-SAME: hip.fusion_derived
// SPLIT-MERGE: hip.add

// UNMARKED-LABEL: func.func @concat
// UNMARKED: tensor.insert_slice
// UNMARKED: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x128x64x64xf16>, tensor<48x128x3x3xf16>)
// UNMARKED-NOT: hip.add
// UNMARKED: return
func.func @concat(%ctx: !hip.context, %x: tensor<1x80x64x64xf16>,
                  %z: tensor<1x48x64x64xf16>) -> tensor<1x48x64x64xf16> {
  %ea = tensor.empty() : tensor<1x80x64x64xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x80x64x64xf16>) outs(%ea : tensor<1x80x64x64xf16>) {alpha = 0.1 : f64} : tensor<1x80x64x64xf16>
  %eb = tensor.empty() : tensor<1x48x64x64xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x48x64x64xf16>) outs(%eb : tensor<1x48x64x64xf16>) {alpha = 0.1 : f64} : tensor<1x48x64x64xf16>
  %w = hip.constant {value = dense<0.5> : tensor<48x128x3x3xf16>} : tensor<48x128x3x3xf16>
  %e = tensor.empty() : tensor<1x128x64x64xf16>
  %s0 = tensor.insert_slice %a into %e[0, 0, 0, 0] [1, 80, 64, 64] [1, 1, 1, 1] : tensor<1x80x64x64xf16> into tensor<1x128x64x64xf16>
  %s1 = tensor.insert_slice %b into %s0[0, 80, 0, 0] [1, 48, 64, 64] [1, 1, 1, 1] : tensor<1x48x64x64xf16> into tensor<1x128x64x64xf16>
  %e0 = tensor.empty() : tensor<1x48x64x64xf16>
  %y = hip.conv(%ctx) ins(%s1, %w : tensor<1x128x64x64xf16>, tensor<48x128x3x3xf16>) outs(%e0 : tensor<1x48x64x64xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x48x64x64xf16>
  return %y : tensor<1x48x64x64xf16>
}

// SIBLING-LABEL: func.func @main_graph
// SIBLING: tensor.insert_slice
// SIBLING: tensor.insert_slice
// SIBLING: %[[M:.*]] = hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x128x64x64xf16>, tensor<48x128x3x3xf16>)
// SIBLING-SAME: hip.fusion_derived
// SIBLING-NOT: hip.add
// SIBLING: tensor.extract_slice %[[M]]
// SIBLING: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x80x64x64xf16>,
                      %z: tensor<1x48x64x64xf16>) -> tensor<1x48x64x64xf16> {
  %ea = tensor.empty() : tensor<1x80x64x64xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x80x64x64xf16>) outs(%ea : tensor<1x80x64x64xf16>) {alpha = 0.1 : f64} : tensor<1x80x64x64xf16>
  %eb = tensor.empty() : tensor<1x48x64x64xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x48x64x64xf16>) outs(%eb : tensor<1x48x64x64xf16>) {alpha = 0.1 : f64} : tensor<1x48x64x64xf16>
  %w0 = hip.constant {value = dense<0.5> : tensor<24x128x3x3xf16>} : tensor<24x128x3x3xf16>
  %w1 = hip.constant {value = dense<0.25> : tensor<24x128x3x3xf16>} : tensor<24x128x3x3xf16>
  %e = tensor.empty() : tensor<1x128x64x64xf16>
  %s0 = tensor.insert_slice %a into %e[0, 0, 0, 0] [1, 80, 64, 64] [1, 1, 1, 1] : tensor<1x80x64x64xf16> into tensor<1x128x64x64xf16>
  %s1 = tensor.insert_slice %b into %s0[0, 80, 0, 0] [1, 48, 64, 64] [1, 1, 1, 1] : tensor<1x48x64x64xf16> into tensor<1x128x64x64xf16>
  %e0 = tensor.empty() : tensor<1x24x64x64xf16>
  %p = hip.conv(%ctx) ins(%s1, %w0 : tensor<1x128x64x64xf16>, tensor<24x128x3x3xf16>) outs(%e0 : tensor<1x24x64x64xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x24x64x64xf16>
  %e1 = tensor.empty() : tensor<1x24x64x64xf16>
  %q = hip.conv(%ctx) ins(%s1, %w1 : tensor<1x128x64x64xf16>, tensor<24x128x3x3xf16>) outs(%e1 : tensor<1x24x64x64xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x24x64x64xf16>
  %eo = tensor.empty() : tensor<1x48x64x64xf16>
  %o0 = tensor.insert_slice %p into %eo[0, 0, 0, 0] [1, 24, 64, 64] [1, 1, 1, 1] : tensor<1x24x64x64xf16> into tensor<1x48x64x64xf16>
  %o1 = tensor.insert_slice %q into %o0[0, 24, 0, 0] [1, 24, 64, 64] [1, 1, 1, 1] : tensor<1x24x64x64xf16> into tensor<1x48x64x64xf16>
  return %o1 : tensor<1x48x64x64xf16>
}
