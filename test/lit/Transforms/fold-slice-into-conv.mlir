// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-slice-into-conv makes a convolution compute only the outputs that
// a slice of its result reads.

// RUN: hip-mlir-opt %s --hip-fold-slice-into-conv --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fold-slice-into-conv --verify-each -o %t.again
// RUN: diff %t %t.again
// RUN: hip-mlir-opt %s --hip-fold-slice-into-conv="fold-steps=false" --verify-each | FileCheck %s --check-prefix=NOSTEP

// Output channels 2, 4, ..., 8 of 10: the filter rows and bias entries of
// those channels (filter row c holds c, bias entry c holds 10 + c).
// CHECK-LABEL: func.func @channels
// NOSTEP-LABEL: func.func @channels
// NOSTEP-NOT: tensor.extract_slice
// NOSTEP: hip.conv
// CHECK-SAME: %[[X:[^:]*]]: tensor<1x2x4x4xf32>
// CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[\[\[\[}}2.000000e+00]], {{\[\[}}2.000000e+00]]], {{\[\[\[}}4.000000e+00]], {{\[\[}}4.000000e+00]]], {{\[\[\[}}6.000000e+00]], {{\[\[}}6.000000e+00]]], {{\[\[\[}}8.000000e+00]], {{\[\[}}8.000000e+00]]]]> : tensor<4x2x1x1xf32>}
// CHECK: %[[B:.*]] = hip.constant {value = dense<[1.200000e+01, 1.400000e+01, 1.600000e+01, 1.800000e+01]> : tensor<4xf32>}
// CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %[[W]], %[[B]] : tensor<1x2x4x4xf32>, tensor<4x2x1x1xf32>, tensor<4xf32>) outs(%{{.*}} : tensor<1x4x4x4xf32>)
// CHECK-NOT: tensor.extract_slice
// CHECK: return %[[Y]]
func.func @channels(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>)
    -> tensor<1x4x4x4xf32> {
  %w = hip.constant {value = dense<[[[[0.0]], [[0.0]]], [[[1.0]], [[1.0]]], [[[2.0]], [[2.0]]], [[[3.0]], [[3.0]]], [[[4.0]], [[4.0]]], [[[5.0]], [[5.0]]], [[[6.0]], [[6.0]]], [[[7.0]], [[7.0]]], [[[8.0]], [[8.0]]], [[[9.0]], [[9.0]]]]> : tensor<10x2x1x1xf32>} : tensor<10x2x1x1xf32>
  %b = hip.constant {value = dense<[10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]> : tensor<10xf32>} : tensor<10xf32>
  %e = tensor.empty() : tensor<1x10x4x4xf32>
  %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x2x4x4xf32>, tensor<10x2x1x1xf32>, tensor<10xf32>) outs(%e : tensor<1x10x4x4xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x10x4x4xf32>
  %s = tensor.extract_slice %y[0, 2, 0, 0] [1, 4, 4, 4] [1, 2, 1, 1] : tensor<1x10x4x4xf32> to tensor<1x4x4x4xf32>
  return %s : tensor<1x4x4x4xf32>
}

// A crop of a 3x3 / 1, pad 1 conv of a 16x16 input to rows 4..11 and
// columns 0..7: the input rows 3..12 and columns 0..8 with pads (0, 1) on
// the columns' left side only.
// CHECK-LABEL: func.func @crop
// CHECK-SAME: %[[X:[^:]*]]: tensor<1x3x16x16xf16>
// CHECK: %[[C:.*]] = tensor.extract_slice %[[X]][0, 0, 3, 0] [1, 3, 10, 9] [1, 1, 1, 1] : tensor<1x3x16x16xf16> to tensor<1x3x10x9xf16>
// CHECK: hip.conv(%{{.*}}) ins(%[[C]], %{{.*}} : tensor<1x3x10x9xf16>, tensor<8x3x3x3xf16>) outs(%{{.*}} : tensor<1x8x8x8xf16>)
// CHECK-SAME: pads = [0, 1, 0, 0]
// CHECK-SAME: strides = [1, 1]
func.func @crop(%ctx: !hip.context, %x: tensor<1x3x16x16xf16>)
    -> tensor<1x8x8x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<8x3x3x3xf16>} : tensor<8x3x3x3xf16>
  %e = tensor.empty() : tensor<1x8x16x16xf16>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x3x16x16xf16>, tensor<8x3x3x3xf16>) outs(%e : tensor<1x8x16x16xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x8x16x16xf16>
  %s = tensor.extract_slice %y[0, 0, 4, 0] [1, 8, 8, 8] [1, 1, 1, 1] : tensor<1x8x16x16xf16> to tensor<1x8x8x8xf16>
  return %s : tensor<1x8x8x8xf16>
}

// Every second output position: the step joins the stride (1 * 2), and the
// input needs no crop, only the pads change (the last window ends at row 15).
// CHECK-LABEL: func.func @strided_positions
// With fold-steps=false the step stays a slice of the stride-1 result.
// NOSTEP-LABEL: func.func @strided_positions
// NOSTEP: hip.conv
// NOSTEP-SAME: strides = [1, 1]
// NOSTEP: tensor.extract_slice %{{.*}}[0, 0, 0, 0] [1, 4, 8, 8] [1, 1, 2, 2]
// CHECK-SAME: %[[X:[^:]*]]: tensor<1x3x16x16xf32>
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.conv(%{{.*}}) ins(%[[X]], %{{.*}} : tensor<1x3x16x16xf32>, tensor<4x3x3x3xf32>) outs(%{{.*}} : tensor<1x4x8x8xf32>)
// CHECK-SAME: pads = [1, 1, 0, 0]
// CHECK-SAME: strides = [2, 2]
func.func @strided_positions(%ctx: !hip.context, %x: tensor<1x3x16x16xf32>)
    -> tensor<1x4x8x8xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<4x3x3x3xf32>} : tensor<4x3x3x3xf32>
  %e = tensor.empty() : tensor<1x4x16x16xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x3x16x16xf32>, tensor<4x3x3x3xf32>) outs(%e : tensor<1x4x16x16xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x4x16x16xf32>
  %s = tensor.extract_slice %y[0, 0, 0, 0] [1, 4, 8, 8] [1, 1, 2, 2] : tensor<1x4x16x16xf32> to tensor<1x4x8x8xf32>
  return %s : tensor<1x4x8x8xf32>
}

// KEEP: a crop that keeps most outputs (12x12 of 16x16) would copy most of
// the input to save little.
// CHECK-LABEL: func.func @small_crop_kept
// CHECK: hip.conv
// CHECK-SAME: tensor<1x4x16x16xf32>
// CHECK: tensor.extract_slice
func.func @small_crop_kept(%ctx: !hip.context, %x: tensor<1x3x16x16xf32>)
    -> tensor<1x4x12x12xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<4x3x3x3xf32>} : tensor<4x3x3x3xf32>
  %e = tensor.empty() : tensor<1x4x16x16xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x3x16x16xf32>, tensor<4x3x3x3xf32>) outs(%e : tensor<1x4x16x16xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x4x16x16xf32>
  %s = tensor.extract_slice %y[0, 0, 2, 2] [1, 4, 12, 12] [1, 1, 1, 1] : tensor<1x4x16x16xf32> to tensor<1x4x12x12xf32>
  return %s : tensor<1x4x12x12xf32>
}

// KEEP: the conv result is also returned.
// CHECK-LABEL: func.func @result_read_twice_kept
// CHECK: hip.conv
// CHECK-SAME: tensor<1x10x4x4xf32>
func.func @result_read_twice_kept(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>)
    -> (tensor<1x4x4x4xf32>, tensor<1x10x4x4xf32>) {
  %w = hip.constant {value = dense<1.0> : tensor<10x2x1x1xf32>} : tensor<10x2x1x1xf32>
  %e = tensor.empty() : tensor<1x10x4x4xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x2x4x4xf32>, tensor<10x2x1x1xf32>) outs(%e : tensor<1x10x4x4xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x10x4x4xf32>
  %s = tensor.extract_slice %y[0, 0, 0, 0] [1, 4, 4, 4] [1, 1, 1, 1] : tensor<1x10x4x4xf32> to tensor<1x4x4x4xf32>
  return %s, %y : tensor<1x4x4x4xf32>, tensor<1x10x4x4xf32>
}

// KEEP: a channel slice of a filter that is an argument.
// CHECK-LABEL: func.func @filter_argument_kept
// CHECK: tensor.extract_slice
func.func @filter_argument_kept(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>,
                                %w: tensor<10x2x1x1xf32>) -> tensor<1x4x4x4xf32> {
  %e = tensor.empty() : tensor<1x10x4x4xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x2x4x4xf32>, tensor<10x2x1x1xf32>) outs(%e : tensor<1x10x4x4xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x10x4x4xf32>
  %s = tensor.extract_slice %y[0, 0, 0, 0] [1, 4, 4, 4] [1, 1, 1, 1] : tensor<1x10x4x4xf32> to tensor<1x4x4x4xf32>
  return %s : tensor<1x4x4x4xf32>
}
