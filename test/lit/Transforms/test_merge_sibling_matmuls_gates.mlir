// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// The reader gate of --hip-merge-sibling-matmuls. A sibling joins only when
// its one reader is an anchor, through fusable views and pointwise ops, so
// that the rocMLIR anchor fusion reads the slice in place.
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-merge-sibling-matmuls | FileCheck %s

// One sibling's reader is a matmul; the other's reaches a matmul through a
// pointwise add and a transpose.
// CHECK-LABEL: func.func @main_graph
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<4x2xf32>, tensor<2x2xf32>)
// CHECK:         tensor.extract_slice %[[M]][0, 0] [4, 1] [1, 1]
// CHECK:         tensor.extract_slice %[[M]][0, 1] [4, 1] [1, 1]
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x3xf32>, tensor<1x3xf32>) {
  %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<[[5.0, 6.0, 7.0]]> : tensor<1x3xf32>} : tensor<1x3xf32>
  %w3 = hip.constant {value = dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 1.0, 1.0]]> : tensor<4x3xf32>} : tensor<4x3xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %ae = tensor.empty() : tensor<4x1xf32>
  %a = hip.max(%ctx) ins(%q, %zero : tensor<4x1xf32>, tensor<f32>) outs(%ae : tensor<4x1xf32>) : tensor<4x1xf32>
  %te = tensor.empty() : tensor<1x4xf32>
  %t = hip.transpose(%ctx) ins(%a : tensor<4x1xf32>)
      outs(%te : tensor<1x4xf32>) {perm = [1, 0]} : tensor<1x4xf32>
  %e3 = tensor.empty() : tensor<1x3xf32>
  %r1 = hip.matmul(%ctx) ins(%t, %w3 : tensor<1x4xf32>, tensor<4x3xf32>) outs(%e3 : tensor<1x3xf32>) : tensor<1x3xf32>
  return %r0, %r1 : tensor<4x3xf32>, tensor<1x3xf32>
}

// -----

// A graph output would copy its slice, so that sibling stays and the other is
// left alone.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x3xf32>) {
  %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<[[5.0, 6.0, 7.0]]> : tensor<1x3xf32>} : tensor<1x3xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %r = hip.matmul(%ctx) ins(%q, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  return %p, %r : tensor<4x1xf32>, tensor<4x3xf32>
}

// -----

// A sibling with two readers stays: the anchor fusion would not take the
// slice into either kernel.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x3xf32>, tensor<4x3xf32>, tensor<4x3xf32>) {
  %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<[[5.0, 6.0, 7.0]]> : tensor<1x3xf32>} : tensor<1x3xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %e3 = tensor.empty() : tensor<4x3xf32>
  %e4 = tensor.empty() : tensor<4x3xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  %r1 = hip.matmul(%ctx) ins(%q, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e3 : tensor<4x3xf32>) : tensor<4x3xf32>
  %r2 = hip.matmul(%ctx) ins(%q, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e4 : tensor<4x3xf32>) : tensor<4x3xf32>
  return %r0, %r1, %r2 : tensor<4x3xf32>, tensor<4x3xf32>, tensor<4x3xf32>
}

// -----

// Convolution siblings whose readers are convolutions (anchors) merge.
// CHECK-LABEL: func.func @main_graph
// CHECK:         %[[C:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>)
// CHECK:         tensor.extract_slice %[[C]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK:         tensor.extract_slice %[[C]][0, 1, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
    -> (tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %r0w = hip.constant {value = dense<3.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %r1w = hip.constant {value = dense<4.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %e0 = tensor.empty() : tensor<1x1x2x2xf32>
  %e1 = tensor.empty() : tensor<1x1x2x2xf32>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e0 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e1 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %e2 = tensor.empty() : tensor<1x1x2x2xf32>
  %e3 = tensor.empty() : tensor<1x1x2x2xf32>
  %r0 = hip.conv(%ctx) ins(%p, %r0w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e2 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %r1 = hip.conv(%ctx) ins(%q, %r1w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e3 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  return %r0, %r1 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>
}

// -----

// A convolution whose result is inserted into a concatenation is not read by
// a kernel, so it stays, and the other is then alone.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
    -> (tensor<1x2x2x2xf32>, tensor<1x1x2x2xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %rw = hip.constant {value = dense<3.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %e0 = tensor.empty() : tensor<1x1x2x2xf32>
  %e1 = tensor.empty() : tensor<1x1x2x2xf32>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e0 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e1 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %cat = tensor.empty() : tensor<1x2x2x2xf32>
  %ins = tensor.insert_slice %p into %cat[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x1x2x2xf32> into tensor<1x2x2x2xf32>
  %e2 = tensor.empty() : tensor<1x1x2x2xf32>
  %r = hip.conv(%ctx) ins(%q, %rw : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e2 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  return %ins, %r : tensor<1x2x2x2xf32>, tensor<1x1x2x2xf32>
}

// -----

// The Relu that follows each convolution the same way runs once on the merged
// result, before the slices, so the readers take plain channel slices.
// CHECK-LABEL: func.func @main_graph
// CHECK:         %[[C:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>) outs(%{{.*}} : tensor<1x2x2x2xf32>)
// CHECK:         %[[R:.*]] = hip.max(%arg0) ins(%[[C]], %{{.*}} : tensor<1x2x2x2xf32>, tensor<f32>) outs(%{{.*}} : tensor<1x2x2x2xf32>) : tensor<1x2x2x2xf32>
// CHECK:         %[[P:.*]] = tensor.extract_slice %[[R]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[R]][0, 1, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK-NOT:     hip.max
// CHECK:         hip.conv(%arg0) ins(%[[P]], %{{.*}} :
// CHECK:         hip.conv(%arg0) ins(%[[Q]], %{{.*}} :
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
    -> (tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %r0w = hip.constant {value = dense<3.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %r1w = hip.constant {value = dense<4.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %zero0 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %zero1 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x1x2x2xf32>
  %e1 = tensor.empty() : tensor<1x1x2x2xf32>
  %e2 = tensor.empty() : tensor<1x1x2x2xf32>
  %e3 = tensor.empty() : tensor<1x1x2x2xf32>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e0 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %pr = hip.max(%ctx) ins(%p, %zero0 : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e1 : tensor<1x1x2x2xf32>) : tensor<1x1x2x2xf32>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e2 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %qr = hip.max(%ctx) ins(%q, %zero1 : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e3 : tensor<1x1x2x2xf32>) : tensor<1x1x2x2xf32>
  %e4 = tensor.empty() : tensor<1x1x2x2xf32>
  %e5 = tensor.empty() : tensor<1x1x2x2xf32>
  %r0 = hip.conv(%ctx) ins(%pr, %r0w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e4 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %r1 = hip.conv(%ctx) ins(%qr, %r1w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e5 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  return %r0, %r1 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>
}

// -----

// Only the leading ops that every member shares move: both members apply the
// Relu, but each scales the result by its own constant, which stays on the
// slice: a scale after the shared Relu is not folded into the filter.
// CHECK-LABEL: func.func @main_graph
// CHECK:         %[[C:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>)
// CHECK:         %[[R:.*]] = hip.max(%arg0) ins(%[[C]], %{{.*}} : tensor<1x2x2x2xf32>, tensor<f32>)
// CHECK:         %[[P:.*]] = tensor.extract_slice %[[R]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[R]][0, 1, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK-NOT:     hip.max
// CHECK:         %[[SP:.*]] = hip.mul(%arg0) ins(%[[P]], %{{.*}} : tensor<1x1x2x2xf32>, tensor<f32>)
// CHECK:         %[[SQ:.*]] = hip.mul(%arg0) ins(%[[Q]], %{{.*}} : tensor<1x1x2x2xf32>, tensor<f32>)
// CHECK:         hip.conv(%arg0) ins(%[[SP]], %{{.*}} :
// CHECK:         hip.conv(%arg0) ins(%[[SQ]], %{{.*}} :
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
    -> (tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %r0w = hip.constant {value = dense<3.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %r1w = hip.constant {value = dense<4.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %zero0 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %zero1 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %s0 = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %s1 = hip.constant {value = dense<3.0> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x1x2x2xf32>
  %e1 = tensor.empty() : tensor<1x1x2x2xf32>
  %e2 = tensor.empty() : tensor<1x1x2x2xf32>
  %e3 = tensor.empty() : tensor<1x1x2x2xf32>
  %e4 = tensor.empty() : tensor<1x1x2x2xf32>
  %e5 = tensor.empty() : tensor<1x1x2x2xf32>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e0 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %pr = hip.max(%ctx) ins(%p, %zero0 : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e1 : tensor<1x1x2x2xf32>) : tensor<1x1x2x2xf32>
  %ps = hip.mul(%ctx) ins(%pr, %s0 : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e2 : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e3 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %qr = hip.max(%ctx) ins(%q, %zero1 : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e4 : tensor<1x1x2x2xf32>) : tensor<1x1x2x2xf32>
  %qs = hip.mul(%ctx) ins(%qr, %s1 : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e5 : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %e6 = tensor.empty() : tensor<1x1x2x2xf32>
  %e7 = tensor.empty() : tensor<1x1x2x2xf32>
  %r0 = hip.conv(%ctx) ins(%ps, %r0w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e6 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %r1 = hip.conv(%ctx) ins(%qs, %r1w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e7 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  return %r0, %r1 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>
}

// -----

// Members that follow with different ops share no epilogue, so the wide
// convolution is sliced right away. The Relu stays on its slice; the second
// member's own scale is folded into its filter (2 * 0.25 = 0.5).
// CHECK-LABEL: func.func @main_graph
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[\[\[}}1.000000e+00]], {{\[\[}}1.000000e+00]]], {{\[\[\[}}5.000000e-01]], {{\[\[}}5.000000e-01]]]]> : tensor<2x2x1x1xf32>}
// CHECK:         %[[C:.*]] = hip.conv(%arg0) ins(%arg1, %[[W]] : tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>)
// CHECK-NEXT:    %[[P:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK-NEXT:    %[[Q:.*]] = tensor.extract_slice %[[C]][0, 1, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK:         %[[PR:.*]] = hip.max(%arg0) ins(%[[P]], %{{.*}} :
// CHECK-NOT:     hip.mul
// CHECK:         hip.conv(%arg0) ins(%[[PR]], %{{.*}} :
// CHECK:         hip.conv(%arg0) ins(%[[Q]], %{{.*}} :
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
    -> (tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %r0w = hip.constant {value = dense<3.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %r1w = hip.constant {value = dense<4.0> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %s = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x1x2x2xf32>
  %e1 = tensor.empty() : tensor<1x1x2x2xf32>
  %e2 = tensor.empty() : tensor<1x1x2x2xf32>
  %e3 = tensor.empty() : tensor<1x1x2x2xf32>
  %p = hip.conv(%ctx) ins(%x, %w0 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e0 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %pr = hip.max(%ctx) ins(%p, %zero : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e1 : tensor<1x1x2x2xf32>) : tensor<1x1x2x2xf32>
  %q = hip.conv(%ctx) ins(%x, %w1 : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e2 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %qs = hip.mul(%ctx) ins(%q, %s : tensor<1x1x2x2xf32>, tensor<f32>) outs(%e3 : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %e4 = tensor.empty() : tensor<1x1x2x2xf32>
  %e5 = tensor.empty() : tensor<1x1x2x2xf32>
  %r0 = hip.conv(%ctx) ins(%pr, %r0w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e4 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %r1 = hip.conv(%ctx) ins(%qs, %r1w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e5 : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  return %r0, %r1 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>
}

// -----

// A pointwise add with a second static tensor input (a bias, say) takes the
// slice as one input. The prologue module takes the bias as a kernel input, so
// the siblings still merge and the readers take their slices in place.
// CHECK-LABEL: func.func @main_graph
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<4x2xf32>, tensor<2x2xf32>)
// CHECK:         tensor.extract_slice %[[M]][0, 0] [4, 1] [1, 1]
// CHECK:         tensor.extract_slice %[[M]][0, 1] [4, 1] [1, 1]
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>,
                      %b: tensor<4x1xf32>) -> (tensor<4x3xf32>, tensor<1x3xf32>) {
  %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<[[5.0, 6.0, 7.0]]> : tensor<1x3xf32>} : tensor<1x3xf32>
  %w3 = hip.constant {value = dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 1.0, 1.0]]> : tensor<4x3xf32>} : tensor<4x3xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  %ae = tensor.empty() : tensor<4x1xf32>
  %a = hip.add(%ctx) ins(%q, %b : tensor<4x1xf32>, tensor<4x1xf32>) outs(%ae : tensor<4x1xf32>) -> tensor<4x1xf32>
  %te = tensor.empty() : tensor<1x4xf32>
  %t = hip.transpose(%ctx) ins(%a : tensor<4x1xf32>) outs(%te : tensor<1x4xf32>) {perm = [1, 0]} : tensor<1x4xf32>
  %e3 = tensor.empty() : tensor<1x3xf32>
  %r1 = hip.matmul(%ctx) ins(%t, %w3 : tensor<1x4xf32>, tensor<4x3xf32>) outs(%e3 : tensor<1x3xf32>) : tensor<1x3xf32>
  return %r0, %r1 : tensor<4x3xf32>, tensor<1x3xf32>
}

// -----

// A dynamic-M activation makes the reader matmuls dynamic. The anchor fusion
// outlines no anchor with a dynamic operand, so the slices would be copied.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<?x2xf32>)
    -> (tensor<?x2xf32>, tensor<?x2xf32>) {
  %c0 = arith.constant 0 : index
  %d = tensor.dim %x, %c0 : tensor<?x2xf32>
  %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<[[5.0, 6.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
  %w3 = hip.constant {value = dense<[[7.0, 8.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
  %e0 = tensor.empty(%d) : tensor<?x1xf32>
  %e1 = tensor.empty(%d) : tensor<?x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<?x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<?x1xf32>) : tensor<?x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<?x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<?x1xf32>) : tensor<?x1xf32>
  %e2 = tensor.empty(%d) : tensor<?x2xf32>
  %e3 = tensor.empty(%d) : tensor<?x2xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<?x1xf32>, tensor<1x2xf32>) outs(%e2 : tensor<?x2xf32>) : tensor<?x2xf32>
  %r1 = hip.matmul(%ctx) ins(%q, %w3 : tensor<?x1xf32>, tensor<1x2xf32>) outs(%e3 : tensor<?x2xf32>) : tensor<?x2xf32>
  return %r0, %r1 : tensor<?x2xf32>, tensor<?x2xf32>
}

// -----

// Both siblings are read inside a loop body, which the anchor fusion does not
// plan. Their slices would be copied on every iteration, so both stay.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>) -> tensor<4x3xf32> {
  %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<[[5.0, 6.0, 7.0]]> : tensor<1x3xf32>} : tensor<1x3xf32>
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %init = tensor.empty() : tensor<4x3xf32>
  %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %init) -> (tensor<4x3xf32>) {
    %me = tensor.empty() : tensor<4x1xf32>
    %m = hip.max(%ctx) ins(%p, %zero : tensor<4x1xf32>, tensor<f32>) outs(%me : tensor<4x1xf32>) : tensor<4x1xf32>
    %s = hip.matmul(%ctx) ins(%m, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%acc : tensor<4x3xf32>) : tensor<4x3xf32>
    %te = tensor.empty() : tensor<4x3xf32>
    %t = hip.matmul(%ctx) ins(%q, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%te : tensor<4x3xf32>) : tensor<4x3xf32>
    %ae = tensor.empty() : tensor<4x3xf32>
    %sum = hip.add(%ctx) ins(%s, %t : tensor<4x3xf32>, tensor<4x3xf32>) outs(%ae : tensor<4x3xf32>) -> tensor<4x3xf32>
    scf.yield %sum : tensor<4x3xf32>
  }
  return %r : tensor<4x3xf32>
}

// -----

// A full-size runtime bias on the pointwise add costs two full loads, and the
// reader matmul has 640 columns, so the anchor fusion reloads each activation
// element five times: 2 x 5 loads exceed its budget. The add would stay a HIP
// op and need a contiguous copy of the slice, so the sibling stays.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>,
                      %b: tensor<4x1xf32>) -> (tensor<4x640xf32>, tensor<4x640xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<3.0> : tensor<1x640xf32>} : tensor<1x640xf32>
  %w3 = hip.constant {value = dense<4.0> : tensor<1x640xf32>} : tensor<1x640xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x640xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x640xf32>) outs(%e2 : tensor<4x640xf32>) : tensor<4x640xf32>
  %ae = tensor.empty() : tensor<4x1xf32>
  %a = hip.add(%ctx) ins(%q, %b : tensor<4x1xf32>, tensor<4x1xf32>) outs(%ae : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e3 = tensor.empty() : tensor<4x640xf32>
  %r1 = hip.matmul(%ctx) ins(%a, %w3 : tensor<4x1xf32>, tensor<1x640xf32>) outs(%e3 : tensor<4x640xf32>) : tensor<4x640xf32>
  return %r0, %r1 : tensor<4x640xf32>, tensor<4x640xf32>
}

// -----

// A floating-point mod does not lower inside a kernel, so it stays a HIP op
// whose slice would be copied: that sibling stays and the other is alone.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<[[5.0, 6.0, 7.0]]> : tensor<1x3xf32>} : tensor<1x3xf32>
  %d = hip.constant {value = dense<3.0> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %me = tensor.empty() : tensor<4x1xf32>
  %m = hip.mod(%ctx) ins(%q, %d : tensor<4x1xf32>, tensor<f32>) outs(%me : tensor<4x1xf32>) {fmod = 1 : i64} : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %e3 = tensor.empty() : tensor<4x3xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  %r1 = hip.matmul(%ctx) ins(%m, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e3 : tensor<4x3xf32>) : tensor<4x3xf32>
  return %r0, %r1 : tensor<4x3xf32>, tensor<4x3xf32>
}

// -----

// The merged matmul has 64 columns and a reduction of 1024, which rocMLIR
// splits across workgroups, and that keeps only linear epilogue ops. A relu on
// the merged result would be a kernel of its own; on the slices it is the
// prologue of each reader. The merge stays and the relus stay on the slices.
// CHECK-LABEL: func.func @main_graph
// CHECK:         hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<4x1024xf32>, tensor<1024x64xf32>)
// CHECK-NOT:     hip.max
// CHECK:         tensor.extract_slice
// CHECK:         hip.max
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x1024xf32>)
    -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<1024x32xf32>} : tensor<1024x32xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<1024x32xf32>} : tensor<1024x32xf32>
  %w2 = hip.constant {value = dense<3.0> : tensor<32x3xf32>} : tensor<32x3xf32>
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<4x32xf32>
  %e1 = tensor.empty() : tensor<4x32xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x1024xf32>, tensor<1024x32xf32>) outs(%e0 : tensor<4x32xf32>) : tensor<4x32xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x1024xf32>, tensor<1024x32xf32>) outs(%e1 : tensor<4x32xf32>) : tensor<4x32xf32>
  %pe = tensor.empty() : tensor<4x32xf32>
  %qe = tensor.empty() : tensor<4x32xf32>
  %pr = hip.max(%ctx) ins(%p, %zero : tensor<4x32xf32>, tensor<f32>) outs(%pe : tensor<4x32xf32>) : tensor<4x32xf32>
  %qr = hip.max(%ctx) ins(%q, %zero : tensor<4x32xf32>, tensor<f32>) outs(%qe : tensor<4x32xf32>) : tensor<4x32xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %e3 = tensor.empty() : tensor<4x3xf32>
  %r0 = hip.matmul(%ctx) ins(%pr, %w2 : tensor<4x32xf32>, tensor<32x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  %r1 = hip.matmul(%ctx) ins(%qr, %w2 : tensor<4x32xf32>, tensor<32x3xf32>) outs(%e3 : tensor<4x3xf32>) : tensor<4x3xf32>
  return %r0, %r1 : tensor<4x3xf32>, tensor<4x3xf32>
}

// -----

// The anchor fusion splits a prologue at a broadcast, so the add before the
// expand and the add after it are two modules, and the second one's two
// full-size loads are repeated on each of the five reloads of the 640-column
// reader: 2 x 5 loads exceed the budget although neither add alone has a full
// bias. The slice would be copied, so the sibling stays.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>,
                      %b: tensor<4x1xf32>, %c: tensor<4x4xf32>)
    -> (tensor<4x640xf32>, tensor<4x640xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<3.0> : tensor<1x640xf32>} : tensor<1x640xf32>
  %w3 = hip.constant {value = dense<4.0> : tensor<4x640xf32>} : tensor<4x640xf32>
  %shape = arith.constant dense<[4, 4]> : tensor<2xi64>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x640xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x640xf32>) outs(%e2 : tensor<4x640xf32>) : tensor<4x640xf32>
  %ae = tensor.empty() : tensor<4x1xf32>
  %a = hip.add(%ctx) ins(%q, %b : tensor<4x1xf32>, tensor<4x1xf32>) outs(%ae : tensor<4x1xf32>) -> tensor<4x1xf32>
  %xe = tensor.empty() : tensor<4x4xf32>
  %x4 = hip.expand(%ctx) ins(%a, %shape : tensor<4x1xf32>, tensor<2xi64>) outs(%xe : tensor<4x4xf32>) : tensor<4x4xf32>
  %se = tensor.empty() : tensor<4x4xf32>
  %s = hip.add(%ctx) ins(%x4, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%se : tensor<4x4xf32>) -> tensor<4x4xf32>
  %e3 = tensor.empty() : tensor<4x640xf32>
  %r1 = hip.matmul(%ctx) ins(%s, %w3 : tensor<4x4xf32>, tensor<4x640xf32>) outs(%e3 : tensor<4x640xf32>) : tensor<4x640xf32>
  return %r0, %r1 : tensor<4x640xf32>, tensor<4x640xf32>
}

// -----

// An expand to a shape computed at run time cannot be cloned into the kernel,
// so it stays in main_graph and copies the slice it reads.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>,
                      %shape: tensor<2xi64>)
    -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<3.0> : tensor<1x3xf32>} : tensor<1x3xf32>
  %w3 = hip.constant {value = dense<4.0> : tensor<3x3xf32>} : tensor<3x3xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  %xe = tensor.empty() : tensor<4x3xf32>
  %x3 = hip.expand(%ctx) ins(%q, %shape : tensor<4x1xf32>, tensor<2xi64>) outs(%xe : tensor<4x3xf32>) : tensor<4x3xf32>
  %e3 = tensor.empty() : tensor<4x3xf32>
  %r1 = hip.matmul(%ctx) ins(%x3, %w3 : tensor<4x3xf32>, tensor<3x3xf32>) outs(%e3 : tensor<4x3xf32>) : tensor<4x3xf32>
  return %r0, %r1 : tensor<4x3xf32>, tensor<4x3xf32>
}

// -----

// A pointwise op that takes a second tensor joins an elementwise module only
// when its init is a tensor.empty. This add writes into a graph input, so it
// stays a HIP op that needs a contiguous copy of the slice.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf32>,
                      %b: tensor<4x1xf32>, %init: tensor<4x1xf32>)
    -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<3.0> : tensor<1x3xf32>} : tensor<1x3xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %a = hip.add(%ctx) ins(%q, %b : tensor<4x1xf32>, tensor<4x1xf32>) outs(%init : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %e3 = tensor.empty() : tensor<4x3xf32>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e2 : tensor<4x3xf32>) : tensor<4x3xf32>
  %r1 = hip.matmul(%ctx) ins(%a, %w2 : tensor<4x1xf32>, tensor<1x3xf32>) outs(%e3 : tensor<4x3xf32>) : tensor<4x3xf32>
  return %r0, %r1 : tensor<4x3xf32>, tensor<4x3xf32>
}

// -----

// A kernel carries no f64 tensor, so the slices would be copied.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x2xf64>)
    -> (tensor<4x3xf64>, tensor<4x3xf64>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<2x1xf64>} : tensor<2x1xf64>
  %w1 = hip.constant {value = dense<2.0> : tensor<2x1xf64>} : tensor<2x1xf64>
  %w2 = hip.constant {value = dense<3.0> : tensor<1x3xf64>} : tensor<1x3xf64>
  %e0 = tensor.empty() : tensor<4x1xf64>
  %e1 = tensor.empty() : tensor<4x1xf64>
  %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf64>, tensor<2x1xf64>) outs(%e0 : tensor<4x1xf64>) : tensor<4x1xf64>
  %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf64>, tensor<2x1xf64>) outs(%e1 : tensor<4x1xf64>) : tensor<4x1xf64>
  %e2 = tensor.empty() : tensor<4x3xf64>
  %e3 = tensor.empty() : tensor<4x3xf64>
  %r0 = hip.matmul(%ctx) ins(%p, %w2 : tensor<4x1xf64>, tensor<1x3xf64>) outs(%e2 : tensor<4x3xf64>) : tensor<4x3xf64>
  %r1 = hip.matmul(%ctx) ins(%q, %w2 : tensor<4x1xf64>, tensor<1x3xf64>) outs(%e3 : tensor<4x3xf64>) : tensor<4x3xf64>
  return %r0, %r1 : tensor<4x3xf64>, tensor<4x3xf64>
}
