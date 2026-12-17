// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --canonicalize %s | FileCheck %s

// What this file tests
// --------------------
// `FoldTransposeReshapeTranspose` -- two transposes separated by an
// expand_shape or collapse_shape compose into one when the reshape can move to
// the other side of one of them. See
// lib/Dialect/Hip/IR/HipTransposeReshapeCanonicalize.cpp.

module {
  // The rewrite works on the shapes, so it has no bound on the tensor: this one
  // has more elements than hip-recognize-permutation follows (2^24).
  // CHECK-LABEL: func.func @split_large_tensor
  // CHECK:         %[[E:.*]] = tensor.expand_shape %arg1 {{\[\[0\], \[1, 2\], \[3, 4\], \[5\]\]}} output_shape [1, 128, 4, 128, 4, 65]
  // CHECK:         %[[T:.*]] = hip.transpose(%arg0) ins(%[[E]] : tensor<1x128x4x128x4x65xf16>)
  // CHECK-SAME:      {perm = [0, 2, 4, 5, 1, 3]}
  // CHECK-NOT:     hip.transpose
  // CHECK:         return %[[T]]
  func.func @split_large_tensor(%ctx: !hip.context, %x: tensor<1x512x512x65xf16>) -> tensor<1x4x4x65x128x128xf16> {
    %d0 = tensor.empty() : tensor<1x65x512x512xf16>
    %0 = hip.transpose(%ctx) ins(%x : tensor<1x512x512x65xf16>) outs(%d0 : tensor<1x65x512x512xf16>) {perm = [0, 3, 1, 2]} : tensor<1x65x512x512xf16>
    %e = tensor.expand_shape %0 [[0], [1], [2, 3], [4, 5]] output_shape [1, 65, 128, 4, 128, 4] : tensor<1x65x512x512xf16> into tensor<1x65x128x4x128x4xf16>
    %d1 = tensor.empty() : tensor<1x4x4x65x128x128xf16>
    %1 = hip.transpose(%ctx) ins(%e : tensor<1x65x128x4x128x4xf16>) outs(%d1 : tensor<1x4x4x65x128x128xf16>) {perm = [0, 3, 5, 1, 2, 4]} : tensor<1x4x4x65x128x128xf16>
    return %1 : tensor<1x4x4x65x128x128xf16>
  }

  // Positive, split: the expand moves onto the input, which splits the dims it
  // came from; the two permutations compose into one.
  // CHECK-LABEL: func.func @split_epilogue
  // CHECK:         %[[E:.*]] = tensor.expand_shape %arg1 {{\[\[0\], \[1, 2\], \[3, 4\], \[5\]\]}} output_shape [1, 16, 4, 24, 4, 3]
  // CHECK:         %[[T:.*]] = hip.transpose(%arg0) ins(%[[E]] : tensor<1x16x4x24x4x3xf16>)
  // CHECK-SAME:      {perm = [0, 2, 4, 5, 1, 3]}
  // CHECK-NOT:     hip.transpose
  // CHECK:         return %[[T]]
  func.func @split_epilogue(%ctx: !hip.context, %x: tensor<1x64x96x3xf16>) -> tensor<1x4x4x3x16x24xf16> {
    %d0 = tensor.empty() : tensor<1x3x64x96xf16>
    %0 = hip.transpose(%ctx) ins(%x : tensor<1x64x96x3xf16>) outs(%d0 : tensor<1x3x64x96xf16>) {perm = [0, 3, 1, 2]} : tensor<1x3x64x96xf16>
    %e = tensor.expand_shape %0 [[0], [1], [2, 3], [4, 5]] output_shape [1, 3, 16, 4, 24, 4] : tensor<1x3x64x96xf16> into tensor<1x3x16x4x24x4xf16>
    %d1 = tensor.empty() : tensor<1x4x4x3x16x24xf16>
    %1 = hip.transpose(%ctx) ins(%e : tensor<1x3x16x4x24x4xf16>) outs(%d1 : tensor<1x4x4x3x16x24xf16>) {perm = [0, 3, 5, 1, 2, 4]} : tensor<1x4x4x3x16x24xf16>
    return %1 : tensor<1x4x4x3x16x24xf16>
  }

  // Positive, split only: the composition is the identity, so no transpose is
  // left, only the moved expand.
  // CHECK-LABEL: func.func @split_to_identity
  // CHECK-NOT:     hip.transpose
  // CHECK:         %[[E:.*]] = tensor.expand_shape %arg1 {{\[\[0\], \[1\], \[2, 3\]\]}}
  // CHECK:         return %[[E]]
  func.func @split_to_identity(%ctx: !hip.context, %x: tensor<2x3x8xf32>) -> tensor<2x3x2x4xf32> {
    %d0 = tensor.empty() : tensor<2x8x3xf32>
    %0 = hip.transpose(%ctx) ins(%x : tensor<2x3x8xf32>) outs(%d0 : tensor<2x8x3xf32>) {perm = [0, 2, 1]} : tensor<2x8x3xf32>
    %e = tensor.expand_shape %0 [[0], [1, 2], [3]] output_shape [2, 2, 4, 3] : tensor<2x8x3xf32> into tensor<2x2x4x3xf32>
    %d1 = tensor.empty() : tensor<2x3x2x4xf32>
    %1 = hip.transpose(%ctx) ins(%e : tensor<2x2x4x3xf32>) outs(%d1 : tensor<2x3x2x4xf32>) {perm = [0, 3, 1, 2]} : tensor<2x3x2x4xf32>
    return %1 : tensor<2x3x2x4xf32>
  }

  // Positive, merge: the merged dims (input dims 2 and 3) are adjacent and in
  // order in the first transpose's input, so the collapse moves onto it.
  // CHECK-LABEL: func.func @merge_in_order
  // CHECK:         %[[C:.*]] = tensor.collapse_shape %arg1 {{\[\[0\], \[1\], \[2, 3\]\]}} : tensor<2x3x4x5xf32> into tensor<2x3x20xf32>
  // CHECK:         %[[T:.*]] = hip.transpose(%arg0) ins(%[[C]] : tensor<2x3x20xf32>)
  // CHECK-SAME:      {perm = [2, 0, 1]}
  // CHECK-NOT:     hip.transpose
  // CHECK:         return %[[T]]
  func.func @merge_in_order(%ctx: !hip.context, %x: tensor<2x3x4x5xf32>) -> tensor<20x2x3xf32> {
    %d0 = tensor.empty() : tensor<2x4x5x3xf32>
    %0 = hip.transpose(%ctx) ins(%x : tensor<2x3x4x5xf32>) outs(%d0 : tensor<2x4x5x3xf32>) {perm = [0, 2, 3, 1]} : tensor<2x4x5x3xf32>
    %c = tensor.collapse_shape %0 [[0], [1, 2], [3]] : tensor<2x4x5x3xf32> into tensor<2x20x3xf32>
    %d1 = tensor.empty() : tensor<20x2x3xf32>
    %1 = hip.transpose(%ctx) ins(%c : tensor<2x20x3xf32>) outs(%d1 : tensor<20x2x3xf32>) {perm = [1, 0, 2]} : tensor<20x2x3xf32>
    return %1 : tensor<20x2x3xf32>
  }

  // The merged dims are reversed in the first transpose's input, so the collapse
  // cannot move up; it moves down past the second transpose instead (a merge
  // always moves down).
  // CHECK-LABEL: func.func @merge_out_of_order
  // CHECK-NOT:     tensor.collapse_shape %arg1
  // CHECK:         %[[T:.*]] = hip.transpose(%arg0) ins(%arg1 : tensor<2x3x4x5xf32>)
  // CHECK-SAME:      {perm = [1, 0, 3, 2]} : tensor<3x2x5x4xf32>
  // CHECK:         %[[C:.*]] = tensor.collapse_shape %[[T]] {{\[\[0\], \[1\], \[2, 3\]\]}}
  // CHECK-NOT:     hip.transpose
  // CHECK:         return %[[C]]
  func.func @merge_out_of_order(%ctx: !hip.context, %x: tensor<2x3x4x5xf32>) -> tensor<3x2x20xf32> {
    %d0 = tensor.empty() : tensor<2x5x4x3xf32>
    %0 = hip.transpose(%ctx) ins(%x : tensor<2x3x4x5xf32>) outs(%d0 : tensor<2x5x4x3xf32>) {perm = [0, 3, 2, 1]} : tensor<2x5x4x3xf32>
    %c = tensor.collapse_shape %0 [[0], [1, 2], [3]] : tensor<2x5x4x3xf32> into tensor<2x20x3xf32>
    %d1 = tensor.empty() : tensor<3x2x20xf32>
    %1 = hip.transpose(%ctx) ins(%c : tensor<2x20x3xf32>) outs(%d1 : tensor<3x2x20xf32>) {perm = [2, 0, 1]} : tensor<3x2x20xf32>
    return %1 : tensor<3x2x20xf32>
  }

  // Three transposes with a split and a merge between them become one: the
  // first pair folds up, the merge then moves down.
  // CHECK-LABEL: func.func @three_transposes
  // CHECK:         %[[E:.*]] = tensor.expand_shape %arg1 {{\[\[0\], \[1\], \[2\], \[3, 4, 5\]\]}}
  // CHECK:         %[[T:.*]] = hip.transpose(%arg0) ins(%[[E]] : tensor<1x6x8x2x2x3xf16>)
  // CHECK-SAME:      {perm = [0, 1, 3, 2, 4, 5]}
  // CHECK:         %[[C:.*]] = tensor.collapse_shape %[[T]] {{\[\[0\], \[1, 2\], \[3, 4\], \[5\]\]}}
  // CHECK-NOT:     hip.transpose
  // CHECK:         return %[[C]]
  func.func @three_transposes(%ctx: !hip.context, %x: tensor<1x6x8x12xf16>) -> tensor<1x12x16x3xf16> {
    %d0 = tensor.empty() : tensor<1x12x6x8xf16>
    %0 = hip.transpose(%ctx) ins(%x : tensor<1x6x8x12xf16>) outs(%d0 : tensor<1x12x6x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x12x6x8xf16>
    %e = tensor.expand_shape %0 [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 3, 6, 8] : tensor<1x12x6x8xf16> into tensor<1x2x2x3x6x8xf16>
    %d1 = tensor.empty() : tensor<1x3x6x2x8x2xf16>
    %1 = hip.transpose(%ctx) ins(%e : tensor<1x2x2x3x6x8xf16>) outs(%d1 : tensor<1x3x6x2x8x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x3x6x2x8x2xf16>
    %c = tensor.collapse_shape %1 [[0], [1], [2, 3], [4, 5]] : tensor<1x3x6x2x8x2xf16> into tensor<1x3x12x16xf16>
    %d2 = tensor.empty() : tensor<1x12x16x3xf16>
    %2 = hip.transpose(%ctx) ins(%c : tensor<1x3x12x16xf16>) outs(%d2 : tensor<1x12x16x3xf16>) {perm = [0, 2, 3, 1]} : tensor<1x12x16x3xf16>
    return %2 : tensor<1x12x16x3xf16>
  }

  // The composed transpose only moves a unit dim, so the unit-dim pattern turns
  // it into reshapes; the patterns terminate with no transpose.
  // CHECK-LABEL: func.func @unit_dim_result
  // CHECK-NOT:     hip.transpose
  // CHECK:         %[[E:.*]] = tensor.expand_shape %arg1 {{\[\[0\], \[1, 2\]\]}} output_shape [4, 1, 8]
  // CHECK:         return %[[E]]
  func.func @unit_dim_result(%ctx: !hip.context, %x: tensor<4x8xf32>) -> tensor<4x1x8xf32> {
    %d0 = tensor.empty() : tensor<8x4xf32>
    %0 = hip.transpose(%ctx) ins(%x : tensor<4x8xf32>) outs(%d0 : tensor<8x4xf32>) {perm = [1, 0]} : tensor<8x4xf32>
    %e = tensor.expand_shape %0 [[0, 1], [2]] output_shape [8, 1, 4] : tensor<8x4xf32> into tensor<8x1x4xf32>
    %d1 = tensor.empty() : tensor<4x1x8xf32>
    %1 = hip.transpose(%ctx) ins(%e : tensor<8x1x4xf32>) outs(%d1 : tensor<4x1x8xf32>) {perm = [2, 1, 0]} : tensor<4x1x8xf32>
    return %1 : tensor<4x1x8xf32>
  }

  // Negative: the first transpose has another reader, so folding would add a
  // transpose rather than remove one.
  // CHECK-LABEL: func.func @multi_use_transpose
  // CHECK-COUNT-2: hip.transpose
  // CHECK-NOT:     hip.transpose
  func.func @multi_use_transpose(%ctx: !hip.context, %x: tensor<2x3x8xf32>) -> (tensor<2x3x2x4xf32>, tensor<2x8x3xf32>) {
    %d0 = tensor.empty() : tensor<2x8x3xf32>
    %0 = hip.transpose(%ctx) ins(%x : tensor<2x3x8xf32>) outs(%d0 : tensor<2x8x3xf32>) {perm = [0, 2, 1]} : tensor<2x8x3xf32>
    %e = tensor.expand_shape %0 [[0], [1, 2], [3]] output_shape [2, 2, 4, 3] : tensor<2x8x3xf32> into tensor<2x2x4x3xf32>
    %d1 = tensor.empty() : tensor<2x3x2x4xf32>
    %1 = hip.transpose(%ctx) ins(%e : tensor<2x2x4x3xf32>) outs(%d1 : tensor<2x3x2x4xf32>) {perm = [0, 3, 1, 2]} : tensor<2x3x2x4xf32>
    return %1, %0 : tensor<2x3x2x4xf32>, tensor<2x8x3xf32>
  }

  // Negative: the reshape has another reader.
  // CHECK-LABEL: func.func @multi_use_reshape
  // CHECK-COUNT-2: hip.transpose
  // CHECK-NOT:     hip.transpose
  func.func @multi_use_reshape(%ctx: !hip.context, %x: tensor<2x3x8xf32>) -> (tensor<2x3x2x4xf32>, tensor<2x2x4x3xf32>) {
    %d0 = tensor.empty() : tensor<2x8x3xf32>
    %0 = hip.transpose(%ctx) ins(%x : tensor<2x3x8xf32>) outs(%d0 : tensor<2x8x3xf32>) {perm = [0, 2, 1]} : tensor<2x8x3xf32>
    %e = tensor.expand_shape %0 [[0], [1, 2], [3]] output_shape [2, 2, 4, 3] : tensor<2x8x3xf32> into tensor<2x2x4x3xf32>
    %d1 = tensor.empty() : tensor<2x3x2x4xf32>
    %1 = hip.transpose(%ctx) ins(%e : tensor<2x2x4x3xf32>) outs(%d1 : tensor<2x3x2x4xf32>) {perm = [0, 3, 1, 2]} : tensor<2x3x2x4xf32>
    return %1, %e : tensor<2x3x2x4xf32>, tensor<2x2x4x3xf32>
  }

  // Negative: moving the split up gives a rank-9 transpose, over the limit, and
  // the second transpose separates the split dims, so it cannot move down.
  // CHECK-LABEL: func.func @rank_over_eight
  // CHECK-COUNT-2: hip.transpose
  // CHECK-NOT:     hip.transpose
  func.func @rank_over_eight(%ctx: !hip.context, %x: tensor<4x4x4x8xf16>) -> tensor<2x2x2x2x2x2x2x2x2xf16> {
    %d0 = tensor.empty() : tensor<8x4x4x4xf16>
    %0 = hip.transpose(%ctx) ins(%x : tensor<4x4x4x8xf16>) outs(%d0 : tensor<8x4x4x4xf16>) {perm = [3, 2, 1, 0]} : tensor<8x4x4x4xf16>
    %e = tensor.expand_shape %0 [[0, 1, 2], [3, 4], [5, 6], [7, 8]] output_shape [2, 2, 2, 2, 2, 2, 2, 2, 2] : tensor<8x4x4x4xf16> into tensor<2x2x2x2x2x2x2x2x2xf16>
    %d1 = tensor.empty() : tensor<2x2x2x2x2x2x2x2x2xf16>
    %1 = hip.transpose(%ctx) ins(%e : tensor<2x2x2x2x2x2x2x2x2xf16>) outs(%d1 : tensor<2x2x2x2x2x2x2x2x2xf16>) {perm = [8, 7, 6, 5, 4, 3, 2, 1, 0]} : tensor<2x2x2x2x2x2x2x2x2xf16>
    return %1 : tensor<2x2x2x2x2x2x2x2x2xf16>
  }

  // Negative: dynamic shapes.
  // CHECK-LABEL: func.func @dynamic
  // CHECK-COUNT-2: hip.transpose
  // CHECK-NOT:     hip.transpose
  func.func @dynamic(%ctx: !hip.context, %x: tensor<?x3x8xf32>, %n: index) -> tensor<?x3x2x4xf32> {
    %d0 = tensor.empty(%n) : tensor<?x8x3xf32>
    %0 = hip.transpose(%ctx) ins(%x : tensor<?x3x8xf32>) outs(%d0 : tensor<?x8x3xf32>) {perm = [0, 2, 1]} : tensor<?x8x3xf32>
    %e = tensor.expand_shape %0 [[0], [1, 2], [3]] output_shape [%n, 2, 4, 3] : tensor<?x8x3xf32> into tensor<?x2x4x3xf32>
    %d1 = tensor.empty(%n) : tensor<?x3x2x4xf32>
    %1 = hip.transpose(%ctx) ins(%e : tensor<?x2x4x3xf32>) outs(%d1 : tensor<?x3x2x4xf32>) {perm = [0, 3, 1, 2]} : tensor<?x3x2x4xf32>
    return %1 : tensor<?x3x2x4xf32>
  }
}
