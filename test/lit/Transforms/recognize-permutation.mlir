// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-recognize-permutation replaces a group of slices, reshapes, transposes
// and concatenations of one tensor by reshapes around at most one transpose,
// when the group only permutes that tensor. It follows the elements, so the
// spelling of the group does not matter.

// RUN: hip-mlir-opt %s --hip-recognize-permutation --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-recognize-permutation --verify-each -o %t.again
// RUN: diff %t %t.again

// An exported layout change: four slices of two channels, stacked on a new
// axis, transposed and reshaped. Result element (0, h, w, 2 * g + c) is
// x[0, 2 * g + c, h, w], so the group is one NCHW -> NHWC transpose.
// CHECK-LABEL: func.func @split_stack_transpose
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x3x5xf32>)
// CHECK: %[[F:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1, 2, 3]] : tensor<1x8x3x5xf32> into tensor<120xf32>
// CHECK: %[[V:.*]] = tensor.expand_shape %[[F]] {{\[}}[0, 1, 2]] output_shape [8, 3, 5] : tensor<120xf32> into tensor<8x3x5xf32>
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[V]] : tensor<8x3x5xf32>) outs(%{{.*}} : tensor<3x5x8xf32>) {perm = [1, 2, 0]}
// CHECK: %[[G:.*]] = tensor.collapse_shape %[[T]] {{\[}}[0, 1, 2]] : tensor<3x5x8xf32> into tensor<120xf32>
// CHECK: %[[Y:.*]] = tensor.expand_shape %[[G]] {{\[}}[0, 1, 2, 3]] output_shape [1, 3, 5, 8] : tensor<120xf32> into tensor<1x3x5x8xf32>
// CHECK-NOT: hip.concat
// CHECK-NOT: tensor.extract_slice
// CHECK: return %[[Y]]
func.func @split_stack_transpose(%ctx: !hip.context, %x: tensor<1x8x3x5xf32>)
    -> tensor<1x3x5x8xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 2, 3, 5] [1, 1, 1, 1] : tensor<1x8x3x5xf32> to tensor<1x2x3x5xf32>
  %s1 = tensor.extract_slice %x[0, 2, 0, 0] [1, 2, 3, 5] [1, 1, 1, 1] : tensor<1x8x3x5xf32> to tensor<1x2x3x5xf32>
  %s2 = tensor.extract_slice %x[0, 4, 0, 0] [1, 2, 3, 5] [1, 1, 1, 1] : tensor<1x8x3x5xf32> to tensor<1x2x3x5xf32>
  %s3 = tensor.extract_slice %x[0, 6, 0, 0] [1, 2, 3, 5] [1, 1, 1, 1] : tensor<1x8x3x5xf32> to tensor<1x2x3x5xf32>
  %e0 = tensor.expand_shape %s0 [[0], [1], [2, 3], [4]] output_shape [1, 2, 1, 3, 5] : tensor<1x2x3x5xf32> into tensor<1x2x1x3x5xf32>
  %e1 = tensor.expand_shape %s1 [[0], [1], [2, 3], [4]] output_shape [1, 2, 1, 3, 5] : tensor<1x2x3x5xf32> into tensor<1x2x1x3x5xf32>
  %e2 = tensor.expand_shape %s2 [[0], [1], [2, 3], [4]] output_shape [1, 2, 1, 3, 5] : tensor<1x2x3x5xf32> into tensor<1x2x1x3x5xf32>
  %e3 = tensor.expand_shape %s3 [[0], [1], [2, 3], [4]] output_shape [1, 2, 1, 3, 5] : tensor<1x2x3x5xf32> into tensor<1x2x1x3x5xf32>
  %ec = tensor.empty() : tensor<1x2x4x3x5xf32>
  %c = hip.concat(%ctx) ins(%e0, %e1, %e2, %e3 : tensor<1x2x1x3x5xf32>, tensor<1x2x1x3x5xf32>, tensor<1x2x1x3x5xf32>, tensor<1x2x1x3x5xf32>)
      outs(%ec : tensor<1x2x4x3x5xf32>) {axis = 2 : i64} : tensor<1x2x4x3x5xf32>
  %et = tensor.empty() : tensor<1x3x5x4x2xf32>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x2x4x3x5xf32>) outs(%et : tensor<1x3x5x4x2xf32>) {perm = [0, 3, 4, 2, 1]} : tensor<1x3x5x4x2xf32>
  %y = tensor.collapse_shape %t [[0], [1], [2], [3, 4]] : tensor<1x3x5x4x2xf32> into tensor<1x3x5x8xf32>
  return %y : tensor<1x3x5x8xf32>
}

// Eight pieces of one channel each: the same layout change.
// CHECK-LABEL: func.func @eight_pieces
// CHECK: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<8x2x3xf16>) outs(%{{.*}} : tensor<2x3x8xf16>) {perm = [1, 2, 0]}
// CHECK-NOT: hip.concat
// CHECK: return
func.func @eight_pieces(%ctx: !hip.context, %x: tensor<1x8x2x3xf16>)
    -> tensor<1x2x3x8xf16> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %s1 = tensor.extract_slice %x[0, 1, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %s2 = tensor.extract_slice %x[0, 2, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %s3 = tensor.extract_slice %x[0, 3, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %s4 = tensor.extract_slice %x[0, 4, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %s5 = tensor.extract_slice %x[0, 5, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %s6 = tensor.extract_slice %x[0, 6, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %s7 = tensor.extract_slice %x[0, 7, 0, 0] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x8x2x3xf16> to tensor<1x1x2x3xf16>
  %e0 = tensor.expand_shape %s0 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %e1 = tensor.expand_shape %s1 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %e2 = tensor.expand_shape %s2 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %e3 = tensor.expand_shape %s3 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %e4 = tensor.expand_shape %s4 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %e5 = tensor.expand_shape %s5 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %e6 = tensor.expand_shape %s6 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %e7 = tensor.expand_shape %s7 [[0], [1], [2, 3], [4]] output_shape [1, 1, 1, 2, 3] : tensor<1x1x2x3xf16> into tensor<1x1x1x2x3xf16>
  %ec = tensor.empty() : tensor<1x1x8x2x3xf16>
  %c = hip.concat(%ctx) ins(%e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7 : tensor<1x1x1x2x3xf16>, tensor<1x1x1x2x3xf16>, tensor<1x1x1x2x3xf16>, tensor<1x1x1x2x3xf16>, tensor<1x1x1x2x3xf16>, tensor<1x1x1x2x3xf16>, tensor<1x1x1x2x3xf16>, tensor<1x1x1x2x3xf16>)
      outs(%ec : tensor<1x1x8x2x3xf16>) {axis = 2 : i64} : tensor<1x1x8x2x3xf16>
  %et = tensor.empty() : tensor<1x2x3x8x1xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x1x8x2x3xf16>) outs(%et : tensor<1x2x3x8x1xf16>) {perm = [0, 3, 4, 2, 1]} : tensor<1x2x3x8x1xf16>
  %y = tensor.collapse_shape %t [[0], [1], [2], [3, 4]] : tensor<1x2x3x8x1xf16> into tensor<1x2x3x8xf16>
  return %y : tensor<1x2x3x8xf16>
}

// The same stacking written as insert_slices into an empty tensor, on the
// outermost axis, then a transpose: still one transpose of x.
// CHECK-LABEL: func.func @insert_slices_then_transpose
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<6x4xf16>)
// CHECK: hip.transpose(%[[CTX]]) ins(%{{.*}} : tensor<6x4xf16>) outs(%{{.*}} : tensor<4x6xf16>) {perm = [1, 0]}
// CHECK-NOT: tensor.insert_slice
// CHECK-NOT: tensor.extract_slice
// CHECK: return
func.func @insert_slices_then_transpose(%ctx: !hip.context, %x: tensor<6x4xf16>)
    -> tensor<4x6xf16> {
  %a = tensor.extract_slice %x[0, 0] [3, 4] [1, 1] : tensor<6x4xf16> to tensor<3x4xf16>
  %b = tensor.extract_slice %x[3, 0] [3, 4] [1, 1] : tensor<6x4xf16> to tensor<3x4xf16>
  %e = tensor.empty() : tensor<6x4xf16>
  %i0 = tensor.insert_slice %a into %e[0, 0] [3, 4] [1, 1] : tensor<3x4xf16> into tensor<6x4xf16>
  %i1 = tensor.insert_slice %b into %i0[3, 0] [3, 4] [1, 1] : tensor<3x4xf16> into tensor<6x4xf16>
  %et = tensor.empty() : tensor<4x6xf16>
  %t = hip.transpose(%ctx) ins(%i1 : tensor<6x4xf16>) outs(%et : tensor<4x6xf16>) {perm = [1, 0]} : tensor<4x6xf16>
  return %t : tensor<4x6xf16>
}

// Two halves put back in their order: the group copies the tensor and is
// replaced by a reshape, with no transpose left.
// CHECK-LABEL: func.func @halves_in_order
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x6x5xf32>)
// CHECK-NOT: hip.concat
// CHECK-NOT: hip.transpose
// CHECK: return %[[X]]
func.func @halves_in_order(%ctx: !hip.context, %x: tensor<2x6x5xf32>) -> tensor<2x6x5xf32> {
  %a = tensor.extract_slice %x[0, 0, 0] [2, 3, 5] [1, 1, 1] : tensor<2x6x5xf32> to tensor<2x3x5xf32>
  %b = tensor.extract_slice %x[0, 3, 0] [2, 3, 5] [1, 1, 1] : tensor<2x6x5xf32> to tensor<2x3x5xf32>
  %e = tensor.empty() : tensor<2x6x5xf32>
  %c = hip.concat(%ctx) ins(%a, %b : tensor<2x3x5xf32>, tensor<2x3x5xf32>) outs(%e : tensor<2x6x5xf32>) {axis = 1 : i64} : tensor<2x6x5xf32>
  return %c : tensor<2x6x5xf32>
}

// KEEP: the halves swapped. Element (n, c, w) is x[n, (c + 3) mod 6, w],
// which no single transpose of a reshape gives.
// CHECK-LABEL: func.func @halves_swapped
// CHECK: hip.concat
// CHECK: return
func.func @halves_swapped(%ctx: !hip.context, %x: tensor<2x6x5xf32>) -> tensor<2x6x5xf32> {
  %a = tensor.extract_slice %x[0, 0, 0] [2, 3, 5] [1, 1, 1] : tensor<2x6x5xf32> to tensor<2x3x5xf32>
  %b = tensor.extract_slice %x[0, 3, 0] [2, 3, 5] [1, 1, 1] : tensor<2x6x5xf32> to tensor<2x3x5xf32>
  %e = tensor.empty() : tensor<2x6x5xf32>
  %c = hip.concat(%ctx) ins(%b, %a : tensor<2x3x5xf32>, tensor<2x3x5xf32>) outs(%e : tensor<2x6x5xf32>) {axis = 1 : i64} : tensor<2x6x5xf32>
  return %c : tensor<2x6x5xf32>
}

// KEEP: the slices drop a channel, so the result is not all of x.
// CHECK-LABEL: func.func @slices_drop_part
// CHECK: hip.concat
// CHECK: return
func.func @slices_drop_part(%ctx: !hip.context, %x: tensor<2x7x5xf32>) -> tensor<2x6x5xf32> {
  %a = tensor.extract_slice %x[0, 0, 0] [2, 3, 5] [1, 1, 1] : tensor<2x7x5xf32> to tensor<2x3x5xf32>
  %b = tensor.extract_slice %x[0, 3, 0] [2, 3, 5] [1, 1, 1] : tensor<2x7x5xf32> to tensor<2x3x5xf32>
  %e = tensor.empty() : tensor<2x6x5xf32>
  %c = hip.concat(%ctx) ins(%a, %b : tensor<2x3x5xf32>, tensor<2x3x5xf32>) outs(%e : tensor<2x6x5xf32>) {axis = 1 : i64} : tensor<2x6x5xf32>
  return %c : tensor<2x6x5xf32>
}

// KEEP: a single transpose between reshapes already is the replacement.
// CHECK-LABEL: func.func @one_transpose
// CHECK: tensor.expand_shape
// CHECK: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<2x3x4xf32>) outs(%{{.*}} : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
// CHECK: tensor.collapse_shape
func.func @one_transpose(%ctx: !hip.context, %x: tensor<6x4xf32>) -> tensor<12x2xf32> {
  %v = tensor.expand_shape %x [[0, 1], [2]] output_shape [2, 3, 4] : tensor<6x4xf32> into tensor<2x3x4xf32>
  %e = tensor.empty() : tensor<3x4x2xf32>
  %t = hip.transpose(%ctx) ins(%v : tensor<2x3x4xf32>) outs(%e : tensor<3x4x2xf32>) {perm = [1, 2, 0]} : tensor<3x4x2xf32>
  %y = tensor.collapse_shape %t [[0, 1], [2]] : tensor<3x4x2xf32> into tensor<12x2xf32>
  return %y : tensor<12x2xf32>
}

// Transpose, Reshape, Transpose around channels-last data: NCHW -> NHWC,
// merge W and C, move the merged axis forward. Its axis of 15 steps by C
// three times, then by W; split into those factors, the group is one
// transpose of x to [N, W, C, H].
// CHECK-LABEL: func.func @transpose_reshape_transpose
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3x4x5xf32>)
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[X]] : tensor<2x3x4x5xf32>) outs(%{{.*}} : tensor<2x5x3x4xf32>) {perm = [0, 3, 1, 2]}
// CHECK-NOT: hip.transpose
// CHECK: return
func.func @transpose_reshape_transpose(%ctx: !hip.context, %x: tensor<2x3x4x5xf32>) -> tensor<2x15x4xf32> {
  %e0 = tensor.empty() : tensor<2x4x5x3xf32>
  %t0 = hip.transpose(%ctx) ins(%x : tensor<2x3x4x5xf32>) outs(%e0 : tensor<2x4x5x3xf32>) {perm = [0, 2, 3, 1]} : tensor<2x4x5x3xf32>
  %r = tensor.collapse_shape %t0 [[0], [1], [2, 3]] : tensor<2x4x5x3xf32> into tensor<2x4x15xf32>
  %e1 = tensor.empty() : tensor<2x15x4xf32>
  %t1 = hip.transpose(%ctx) ins(%r : tensor<2x4x15xf32>) outs(%e1 : tensor<2x15x4xf32>) {perm = [0, 2, 1]} : tensor<2x15x4xf32>
  return %t1 : tensor<2x15x4xf32>
}

// Transpose, Reshape, Transpose that only flattens H and W: a reshape.
// CHECK-LABEL: func.func @transpose_reshape_transpose_identity
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x6x4xf32>)
// CHECK-NOT: hip.transpose
// CHECK: tensor.collapse_shape %[[X]]
// CHECK-NOT: hip.transpose
// CHECK: return
func.func @transpose_reshape_transpose_identity(%ctx: !hip.context, %x: tensor<1x8x6x4xf32>) -> tensor<1x8x24xf32> {
  %e0 = tensor.empty() : tensor<1x6x4x8xf32>
  %t0 = hip.transpose(%ctx) ins(%x : tensor<1x8x6x4xf32>) outs(%e0 : tensor<1x6x4x8xf32>) {perm = [0, 2, 3, 1]} : tensor<1x6x4x8xf32>
  %r = tensor.collapse_shape %t0 [[0], [1, 2], [3]] : tensor<1x6x4x8xf32> into tensor<1x24x8xf32>
  %e1 = tensor.empty() : tensor<1x8x24xf32>
  %t1 = hip.transpose(%ctx) ins(%r : tensor<1x24x8xf32>) outs(%e1 : tensor<1x8x24xf32>) {perm = [0, 2, 1]} : tensor<1x8x24xf32>
  return %t1 : tensor<1x8x24xf32>
}

// KEEP: a slice is also a graph output, so the pieces are needed anyway.
// CHECK-LABEL: func.func @piece_has_another_reader
// CHECK: hip.concat
// CHECK: return
func.func @piece_has_another_reader(%ctx: !hip.context, %x: tensor<2x6x5xf32>)
    -> (tensor<5x2x6xf32>, tensor<2x3x5xf32>) {
  %a = tensor.extract_slice %x[0, 0, 0] [2, 3, 5] [1, 1, 1] : tensor<2x6x5xf32> to tensor<2x3x5xf32>
  %b = tensor.extract_slice %x[0, 3, 0] [2, 3, 5] [1, 1, 1] : tensor<2x6x5xf32> to tensor<2x3x5xf32>
  %e = tensor.empty() : tensor<2x6x5xf32>
  %c = hip.concat(%ctx) ins(%a, %b : tensor<2x3x5xf32>, tensor<2x3x5xf32>) outs(%e : tensor<2x6x5xf32>) {axis = 1 : i64} : tensor<2x6x5xf32>
  %et = tensor.empty() : tensor<5x2x6xf32>
  %t = hip.transpose(%ctx) ins(%c : tensor<2x6x5xf32>) outs(%et : tensor<5x2x6xf32>) {perm = [2, 0, 1]} : tensor<5x2x6xf32>
  return %t, %a : tensor<5x2x6xf32>, tensor<2x3x5xf32>
}

// KEEP: pieces of two different tensors.
// CHECK-LABEL: func.func @two_tensors
// CHECK: hip.concat
// CHECK: return
func.func @two_tensors(%ctx: !hip.context, %x: tensor<2x3x5xf32>, %z: tensor<2x3x5xf32>) -> tensor<5x2x6xf32> {
  %e = tensor.empty() : tensor<2x6x5xf32>
  %c = hip.concat(%ctx) ins(%x, %z : tensor<2x3x5xf32>, tensor<2x3x5xf32>) outs(%e : tensor<2x6x5xf32>) {axis = 1 : i64} : tensor<2x6x5xf32>
  %et = tensor.empty() : tensor<5x2x6xf32>
  %t = hip.transpose(%ctx) ins(%c : tensor<2x6x5xf32>) outs(%et : tensor<5x2x6xf32>) {perm = [2, 0, 1]} : tensor<5x2x6xf32>
  return %t : tensor<5x2x6xf32>
}

// KEEP: an insert_slice chain that leaves part of the empty tensor unwritten.
// CHECK-LABEL: func.func @partly_written
// CHECK: tensor.insert_slice
// CHECK: return
func.func @partly_written(%ctx: !hip.context, %x: tensor<6x4xf16>) -> tensor<4x8xf16> {
  %a = tensor.extract_slice %x[0, 0] [3, 4] [1, 1] : tensor<6x4xf16> to tensor<3x4xf16>
  %b = tensor.extract_slice %x[3, 0] [3, 4] [1, 1] : tensor<6x4xf16> to tensor<3x4xf16>
  %e = tensor.empty() : tensor<8x4xf16>
  %i0 = tensor.insert_slice %a into %e[0, 0] [3, 4] [1, 1] : tensor<3x4xf16> into tensor<8x4xf16>
  %i1 = tensor.insert_slice %b into %i0[3, 0] [3, 4] [1, 1] : tensor<3x4xf16> into tensor<8x4xf16>
  %et = tensor.empty() : tensor<4x8xf16>
  %t = hip.transpose(%ctx) ins(%i1 : tensor<8x4xf16>) outs(%et : tensor<4x8xf16>) {perm = [1, 0]} : tensor<4x8xf16>
  return %t : tensor<4x8xf16>
}

// KEEP: the first transpose reverses four axes of extent 2 and the second,
// behind a reshape, the other five. For the rank-9 result they are one
// transpose of nine axes, more than the kernel takes, so the two that run
// stay.
// CHECK-LABEL: func.func @more_axes_than_the_kernel
// CHECK-COUNT-2: hip.transpose
func.func @more_axes_than_the_kernel(%ctx: !hip.context, %x: tensor<16x32xf32>)
    -> tensor<2x2x2x2x2x2x2x2x2xf32> {
  %a = tensor.expand_shape %x [[0, 1, 2, 3], [4]] output_shape [2, 2, 2, 2, 32] : tensor<16x32xf32> into tensor<2x2x2x2x32xf32>
  %e0 = tensor.empty() : tensor<2x2x2x2x32xf32>
  %t0 = hip.transpose(%ctx) ins(%a : tensor<2x2x2x2x32xf32>) outs(%e0 : tensor<2x2x2x2x32xf32>) {perm = [3, 2, 1, 0, 4]} : tensor<2x2x2x2x32xf32>
  %c = tensor.collapse_shape %t0 [[0, 1, 2, 3], [4]] : tensor<2x2x2x2x32xf32> into tensor<16x32xf32>
  %b = tensor.expand_shape %c [[0], [1, 2, 3, 4, 5]] output_shape [16, 2, 2, 2, 2, 2] : tensor<16x32xf32> into tensor<16x2x2x2x2x2xf32>
  %e1 = tensor.empty() : tensor<16x2x2x2x2x2xf32>
  %t1 = hip.transpose(%ctx) ins(%b : tensor<16x2x2x2x2x2xf32>) outs(%e1 : tensor<16x2x2x2x2x2xf32>) {perm = [0, 5, 4, 3, 2, 1]} : tensor<16x2x2x2x2x2xf32>
  %y = tensor.expand_shape %t1 [[0, 1, 2, 3], [4], [5], [6], [7], [8]] output_shape [2, 2, 2, 2, 2, 2, 2, 2, 2] : tensor<16x2x2x2x2x2xf32> into tensor<2x2x2x2x2x2x2x2x2xf32>
  return %y : tensor<2x2x2x2x2x2x2x2x2xf32>
}
