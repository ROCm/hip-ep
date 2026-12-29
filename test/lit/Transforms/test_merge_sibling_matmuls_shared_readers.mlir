// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify the shared-reader members of hip-rocmlir-merge-sibling-anchors
// (shared-readers): a conv joins the merged group of the convs on its input
// when a channel concat reads it, or several anchors. Nothing is priced; the
// merged conv carries the derived mark (mark-derived). Without the options
// the pass is as before.
//
// Test cases:
// 1. two_concat_bound  - two convs that feed a concat: one conv
// 2. concat_and_kernel - a concat-bound conv next to a kernel-read one: one
//                        conv
// 3. two_anchors       - a conv read by two convs next to a kernel-read one:
//                        one conv
// 4. own_activation    - the concat-bound conv has an activation the other
//                        has not: it would stay on the slice; kept
// 5. graph_output      - a conv that the function returns: another kind of
//                        reader; kept
// 6. derived           - a conv with the derived mark is no sibling; kept
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-rocmlir-merge-sibling-anchors="shared-readers=true mark-derived=true" | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-rocmlir-merge-sibling-anchors | FileCheck %s --check-prefix=OFF

// OFF-NOT: tensor.extract_slice

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x4x2x2xf16>, tensor<6x4x1x1xf16>)
// CHECK-SAME: hip.fusion_derived
// CHECK-DAG: %[[P:.*]] = tensor.extract_slice %[[M]][0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1]
// CHECK-DAG: %[[Q:.*]] = tensor.extract_slice %[[M]][0, 2, 0, 0] [1, 4, 2, 2] [1, 1, 1, 1]
// CHECK: tensor.insert_slice %[[P]] into
// CHECK: tensor.insert_slice %[[Q]] into
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x2x2xf16>) -> tensor<1x6x2x2xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<2x4x1x1xf16>} : tensor<2x4x1x1xf16>
  %w1 = hip.constant {value = dense<0.25> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %e0 = tensor.empty() : tensor<1x2x2x2xf16>
  %e1 = tensor.empty() : tensor<1x4x2x2xf16>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x4x2x2xf16>, tensor<2x4x1x1xf16>) outs(%e0 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e1 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %e = tensor.empty() : tensor<1x6x2x2xf16>
  %s0 = tensor.insert_slice %p into %e[0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1] : tensor<1x2x2x2xf16> into tensor<1x6x2x2xf16>
  %s1 = tensor.insert_slice %q into %s0[0, 2, 0, 0] [1, 4, 2, 2] [1, 1, 1, 1] : tensor<1x4x2x2xf16> into tensor<1x6x2x2xf16>
  return %s1 : tensor<1x6x2x2xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x4x2x2xf16>, tensor<6x4x1x1xf16>)
// CHECK-DAG: %[[P:.*]] = tensor.extract_slice %[[M]][0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1]
// CHECK-DAG: %[[Q:.*]] = tensor.extract_slice %[[M]][0, 2, 0, 0] [1, 4, 2, 2] [1, 1, 1, 1]
// CHECK: %[[R:.*]] = hip.conv(%arg0) ins(%[[Q]],
// CHECK: tensor.insert_slice %[[P]] into
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x2x2xf16>) -> tensor<1x6x2x2xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<2x4x1x1xf16>} : tensor<2x4x1x1xf16>
  %w1 = hip.constant {value = dense<0.25> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %wr = hip.constant {value = dense<2.0> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %e0 = tensor.empty() : tensor<1x2x2x2xf16>
  %e1 = tensor.empty() : tensor<1x4x2x2xf16>
  %e2 = tensor.empty() : tensor<1x4x2x2xf16>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x4x2x2xf16>, tensor<2x4x1x1xf16>) outs(%e0 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e1 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %r = hip.conv(%ctx) ins(%q, %wr : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e2 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %e = tensor.empty() : tensor<1x6x2x2xf16>
  %s0 = tensor.insert_slice %p into %e[0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1] : tensor<1x2x2x2xf16> into tensor<1x6x2x2xf16>
  %s1 = tensor.insert_slice %r into %s0[0, 2, 0, 0] [1, 4, 2, 2] [1, 1, 1, 1] : tensor<1x4x2x2xf16> into tensor<1x6x2x2xf16>
  return %s1 : tensor<1x6x2x2xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x4x2x2xf16>, tensor<6x4x1x1xf16>)
// CHECK-DAG: %[[P:.*]] = tensor.extract_slice %[[M]][0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1]
// CHECK-DAG: %[[Q:.*]] = tensor.extract_slice %[[M]][0, 2, 0, 0] [1, 4, 2, 2] [1, 1, 1, 1]
// CHECK: hip.conv(%arg0) ins(%[[P]],
// CHECK: hip.conv(%arg0) ins(%[[P]],
// CHECK: hip.conv(%arg0) ins(%[[Q]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x2x2xf16>) -> (tensor<1x2x2x2xf16>, tensor<1x2x2x2xf16>, tensor<1x4x2x2xf16>) {
  %w0 = hip.constant {value = dense<0.5> : tensor<2x4x1x1xf16>} : tensor<2x4x1x1xf16>
  %w1 = hip.constant {value = dense<0.25> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %wa = hip.constant {value = dense<2.0> : tensor<2x2x1x1xf16>} : tensor<2x2x1x1xf16>
  %wb = hip.constant {value = dense<3.0> : tensor<2x2x1x1xf16>} : tensor<2x2x1x1xf16>
  %wr = hip.constant {value = dense<2.0> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %e0 = tensor.empty() : tensor<1x2x2x2xf16>
  %e1 = tensor.empty() : tensor<1x4x2x2xf16>
  %e2 = tensor.empty() : tensor<1x2x2x2xf16>
  %e3 = tensor.empty() : tensor<1x2x2x2xf16>
  %e4 = tensor.empty() : tensor<1x4x2x2xf16>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x4x2x2xf16>, tensor<2x4x1x1xf16>) outs(%e0 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e1 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %a = hip.conv(%ctx) ins(%p, %wa : tensor<1x2x2x2xf16>, tensor<2x2x1x1xf16>) outs(%e2 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %b = hip.conv(%ctx) ins(%p, %wb : tensor<1x2x2x2xf16>, tensor<2x2x1x1xf16>) outs(%e3 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %r = hip.conv(%ctx) ins(%q, %wr : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e4 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  return %a, %b, %r : tensor<1x2x2x2xf16>, tensor<1x2x2x2xf16>, tensor<1x4x2x2xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x2x2xf16>) -> tensor<1x6x2x2xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<2x4x1x1xf16>} : tensor<2x4x1x1xf16>
  %w1 = hip.constant {value = dense<0.25> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %wr = hip.constant {value = dense<2.0> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %e0 = tensor.empty() : tensor<1x2x2x2xf16>
  %e1 = tensor.empty() : tensor<1x4x2x2xf16>
  %e2 = tensor.empty() : tensor<1x4x2x2xf16>
  %e3 = tensor.empty() : tensor<1x2x2x2xf16>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x4x2x2xf16>, tensor<2x4x1x1xf16>) outs(%e0 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %pa = hip.leaky_relu(%ctx) ins(%p : tensor<1x2x2x2xf16>) outs(%e3 : tensor<1x2x2x2xf16>) {alpha = 0.1 : f64} : tensor<1x2x2x2xf16>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e1 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %r = hip.conv(%ctx) ins(%q, %wr : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e2 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %e = tensor.empty() : tensor<1x6x2x2xf16>
  %s0 = tensor.insert_slice %pa into %e[0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1] : tensor<1x2x2x2xf16> into tensor<1x6x2x2xf16>
  %s1 = tensor.insert_slice %r into %s0[0, 2, 0, 0] [1, 4, 2, 2] [1, 1, 1, 1] : tensor<1x4x2x2xf16> into tensor<1x6x2x2xf16>
  return %s1 : tensor<1x6x2x2xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x2x2xf16>) -> (tensor<1x2x2x2xf16>, tensor<1x4x2x2xf16>) {
  %w0 = hip.constant {value = dense<0.5> : tensor<2x4x1x1xf16>} : tensor<2x4x1x1xf16>
  %w1 = hip.constant {value = dense<0.25> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %wr = hip.constant {value = dense<2.0> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %e0 = tensor.empty() : tensor<1x2x2x2xf16>
  %e1 = tensor.empty() : tensor<1x4x2x2xf16>
  %e2 = tensor.empty() : tensor<1x4x2x2xf16>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x4x2x2xf16>, tensor<2x4x1x1xf16>) outs(%e0 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e1 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %r = hip.conv(%ctx) ins(%q, %wr : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e2 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  return %p, %r : tensor<1x2x2x2xf16>, tensor<1x4x2x2xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x2x2xf16>) -> tensor<1x6x2x2xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<2x4x1x1xf16>} : tensor<2x4x1x1xf16>
  %w1 = hip.constant {value = dense<0.25> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %wr = hip.constant {value = dense<2.0> : tensor<4x4x1x1xf16>} : tensor<4x4x1x1xf16>
  %e0 = tensor.empty() : tensor<1x2x2x2xf16>
  %e1 = tensor.empty() : tensor<1x4x2x2xf16>
  %e2 = tensor.empty() : tensor<1x4x2x2xf16>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x4x2x2xf16>, tensor<2x4x1x1xf16>) outs(%e0 : tensor<1x2x2x2xf16>) {dilations = [1, 1], group = 1 : i64, hip.fusion_derived, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf16>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e1 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %r = hip.conv(%ctx) ins(%q, %wr : tensor<1x4x2x2xf16>, tensor<4x4x1x1xf16>) outs(%e2 : tensor<1x4x2x2xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x2x2xf16>
  %e = tensor.empty() : tensor<1x6x2x2xf16>
  %s0 = tensor.insert_slice %p into %e[0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1] : tensor<1x2x2x2xf16> into tensor<1x6x2x2xf16>
  %s1 = tensor.insert_slice %r into %s0[0, 2, 0, 0] [1, 4, 2, 2] [1, 1, 1, 1] : tensor<1x4x2x2xf16> into tensor<1x6x2x2xf16>
  return %s1 : tensor<1x6x2x2xf16>
}
