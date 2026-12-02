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
// CHECK-LABEL: func.func @merge_anchor_readers
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<4x2xf32>, tensor<2x2xf32>)
// CHECK:         tensor.extract_slice %[[M]][0, 0] [4, 1] [1, 1]
// CHECK:         tensor.extract_slice %[[M]][0, 1] [4, 1] [1, 1]
func.func @merge_anchor_readers(%ctx: !hip.context, %x: tensor<4x2xf32>,
                                %b: tensor<4x1xf32>)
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
  %ae = tensor.empty() : tensor<4x1xf32>
  %a = hip.add(%ctx) ins(%q, %b : tensor<4x1xf32>, tensor<4x1xf32>)
      outs(%ae : tensor<4x1xf32>) -> tensor<4x1xf32>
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
// CHECK-LABEL: func.func @keep_output_reader
// CHECK-NOT:     tensor.extract_slice
func.func @keep_output_reader(%ctx: !hip.context, %x: tensor<4x2xf32>)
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
// CHECK-LABEL: func.func @keep_two_readers
// CHECK-NOT:     tensor.extract_slice
func.func @keep_two_readers(%ctx: !hip.context, %x: tensor<4x2xf32>)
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
// CHECK-LABEL: func.func @merge_conv_readers
// CHECK:         %[[C:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>)
// CHECK:         tensor.extract_slice %[[C]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK:         tensor.extract_slice %[[C]][0, 1, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1]
func.func @merge_conv_readers(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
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
// CHECK-LABEL: func.func @keep_conv_concat_reader
// CHECK-NOT:     tensor.extract_slice
func.func @keep_conv_concat_reader(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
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
